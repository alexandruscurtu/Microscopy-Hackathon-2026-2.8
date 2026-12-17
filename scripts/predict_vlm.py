"""Inference with the fine-tuned VLM inverse model (+ optional Analysis-by-Synthesis rerank/refine).

Examples:
  # internal held-out val: metrics only
  python scripts/predict_vlm.py --adapter checkpoints/vlm_lora/best --split val
  # val with K=8 candidates reranked + refined by the forward model
  python scripts/predict_vlm.py --adapter checkpoints/vlm_lora/best --split val --num-samples 7 \
      --forward-checkpoint checkpoints/forward_stem_hybrid.pt --refine
  # HF test split -> JARVIS-Leaderboard AtomGen csv.zip (no labels are read)
  python scripts/predict_vlm.py --adapter checkpoints/vlm_lora/best --split test --num-samples 7 \
      --forward-checkpoint checkpoints/forward_stem_hybrid.pt --refine

Run several shards in parallel on separate GPUs with --shard i/n, then merge with --merge-shards.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import SYM_TO_Z, CrystalStructure2D, parse_structure_text
from src.vlm_data import (
    DARK_MAX_PIXEL,
    STEMStructureDataset,
    composition_matches_formula,
    formula_from_question,
    internal_split,
    load_hf_dataset,
    load_or_compute_hints,
)
from src.vlm_infer import generate_texts, load_processor, load_vlm, score_structure, summarize_scores, try_parse


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="LoRA adapter dir (e.g. checkpoints/vlm_lora/best)")
    ap.add_argument("--base-model", default=None, help="defaults to the adapter's base_model_name_or_path")
    ap.add_argument("--split", default="val", choices=["val", "train_fit", "test"])
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--hints", default="data/lattice_hints.json")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--image-size", type=int, default=None, help="defaults to the training run_config")
    ap.add_argument("--no-hint", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-samples", type=int, default=0, help="sampled candidates in addition to greedy")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=448)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th sample starting at i")
    ap.add_argument("--merge-shards", action="store_true", help="merge shard outputs in --out-dir and exit")
    ap.add_argument("--forward-checkpoint", default=None, help="HybridSTEMGenerator ckpt for AbS reranking")
    ap.add_argument("--refine", action="store_true", help="AbS-refine the selected candidate")
    return ap.parse_args()


def fallback_structure(question: str, hint: Dict) -> CrystalStructure2D:
    """Last resort when no candidate parses: hint lattice + formula atoms spread on a grid."""
    formula = formula_from_question(question) or {"C": 1}
    els = [el for el, n in formula.items() for _ in range(n)]
    a = hint.get("a_vis") or 3.5
    b = hint.get("b_vis") or a
    g = hint.get("gamma_vis") or 90.0
    k = len(els)
    fc = np.array([[(i + 0.5) / k, (i + 0.5) / k, 0.5] for i in range(k)])
    z_nums = np.array([SYM_TO_Z.get(el, 6) for el in els], dtype=np.int64)
    return CrystalStructure2D(a=a, b=b, c=18.0, alpha=90, beta=90, gamma=g, elements=els,
                              z_nums=z_nums, frac_coords=fc)


def select_candidate(texts: List[str], question: str, sample_id: str, img_u8: np.ndarray, fwd_model,
                     refine: bool) -> Dict:
    formula = formula_from_question(question)
    parsed, seen = [], set()
    for t in texts:
        s = try_parse(t, sample_id)
        if s is None:
            continue
        key = s.to_answer_text()
        if key in seen:
            continue
        seen.add(key)
        parsed.append(s)
    valid = [s for s in parsed if composition_matches_formula(s.elements, formula)] or parsed
    sane_density = [
        s for s in valid
        if 0.6 <= (s.a * s.b * np.sin(np.radians(s.gamma)) / max(s.num_atoms, 1)) <= 10.5
    ]
    valid = sane_density or valid
    info: Dict = {"n_candidates": len(texts), "n_parsed": len(parsed), "n_valid": len(valid), "source": "greedy"}
    if not valid:
        info["source"] = "none"
        return {"structure": None, **info}
    chosen = valid[0]

    # Guard against blank/corrupted dark images (avoid optimizing AbS on pure background noise)
    if fwd_model is not None and int(img_u8.max()) < DARK_MAX_PIXEL:
        info["source"] = "greedy_dark_skip_abs"
        return {"structure": chosen, **info}

    if fwd_model is not None and (len(valid) > 1 or refine):
        from src.analysis_by_synthesis import refine_structure, rerank_candidates

        target = torch.from_numpy(img_u8.astype(np.float32) / 255.0).to(next(fwd_model.parameters()).device)
        before_rmse: Optional[float] = None
        if len(valid) > 1:
            ranked = rerank_candidates(fwd_model, target, valid)
            chosen = ranked[0].structure
            info["source"] = f"abs_rerank(idx={ranked[0].index})"
            info["rerank_mse"] = float(ranked[0].score)
            before_rmse = float(ranked[0].metrics.get("rmse_255", float("nan")))
        if refine:
            try:
                refined_s, _, m = refine_structure(fwd_model, target, chosen)
                if before_rmse is None:
                    before_rmse = float(m.get("init_rmse_255", float("nan")))
                info["before_rmse_255"] = before_rmse
                sane = (
                    1.5 <= refined_s.a <= 20.0
                    and 1.5 <= refined_s.b <= 20.0
                    and 45.0 <= refined_s.gamma <= 140.0
                    and bool(np.all(np.isfinite(refined_s.frac_coords)))
                )
                reverted = bool(m.get("reverted", 0.0) > 0.5)
                if sane and not reverted:
                    chosen = refined_s
                    info["source"] += "+refine"
                    info["refine_rmse_255"] = float(m.get("rmse_255", float("nan")))
                    info["snapped"] = bool(m.get("snapped", 0.0) > 0.5)
                else:
                    info["source"] += "+refine_reverted"
                    info["refine_rmse_255"] = before_rmse
                    info["snapped"] = False
            except Exception as e:  # keep the unrefined candidate
                info["refine_error"] = repr(e)
    return {"structure": chosen, **info}


def main():
    args = parse_args()
    adapter = Path(args.adapter)
    out_dir = Path(args.out_dir or f"outputs/vlm_{args.split}_{adapter.parent.name}_{adapter.name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_hf_dataset(args.data_dir)
    hints = load_or_compute_hints(ds, args.hints)

    if args.merge_shards:
        return finalize(args, ds, out_dir)

    run_cfg_path = adapter.parent / "run_config.json"
    run_cfg = json.load(open(run_cfg_path)) if run_cfg_path.exists() else {}
    image_size = args.image_size or run_cfg.get("image_size", 448)
    use_hint = not (args.no_hint or run_cfg.get("no_hint", False))

    if args.split == "test":
        split_name, indices = "test", list(range(len(ds["test"])))
    else:
        train_fit, val, _ = internal_split(hints)
        split_name, indices = "train", (val if args.split == "val" else train_fit)
    if args.limit > 0:
        indices = indices[: args.limit]
    si, sn = (int(x) for x in args.shard.split("/"))
    indices = indices[si::sn]

    data = STEMStructureDataset(ds[split_name], hints[split_name], indices, split_name, image_size=image_size,
                                use_hint=use_hint, augment=False, with_answer=(args.split != "test"))

    from peft import PeftModel

    base = args.base_model or json.load(open(adapter / "adapter_config.json"))["base_model_name_or_path"]
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = load_vlm(base, dtype=dtype, attn_impl=args.attn)
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload().to(args.device).eval()
    processor = load_processor(str(adapter) if (adapter / "preprocessor_config.json").exists() else base)

    fwd = None
    if args.forward_checkpoint:
        from src.forward_model import HybridSTEMGenerator

        fwd, _ = HybridSTEMGenerator.load_checkpoint(args.forward_checkpoint, device=args.device)
        fwd.eval()

    t0 = time.time()
    shard_path = out_dir / f"predictions.shard{si}of{sn}.jsonl"
    with open(shard_path, "w") as fout:
        for s in range(0, len(data), args.batch_size):
            items = [data[i] for i in range(s, min(s + args.batch_size, len(data)))]
            outs = generate_texts(model, processor, [it["image"] for it in items], [it["prompt"] for it in items],
                                  max_new_tokens=args.max_new_tokens, num_samples=args.num_samples,
                                  temperature=args.temperature, top_p=args.top_p)
            for it, texts in zip(items, outs):
                row = ds[split_name][it["idx"]]
                img_u8 = np.asarray(row["image"])
                img_u8 = img_u8[:, :, 0] if img_u8.ndim == 3 else img_u8
                sel = select_candidate(texts, row["question"], it["id"], img_u8, fwd, args.refine)
                struct = sel.pop("structure")
                if struct is None:
                    struct = fallback_structure(row["question"], hints[split_name][it["idx"]])
                    sel["source"] = "fallback"
                rec = {"id": it["id"], "idx": it["idx"], "prediction": struct.to_answer_text().strip(),
                       "greedy": texts[0], "candidates": texts[1:], **sel}
                fout.write(json.dumps(rec) + "\n")
            done = min(s + args.batch_size, len(data))
            print(f"  {done}/{len(data)} ({time.time() - t0:.0f}s)", flush=True)

    if sn == 1:
        finalize(args, ds, out_dir)
    else:
        print(f"Wrote shard {shard_path}; run again with --merge-shards when all shards finish.")


def finalize(args, ds, out_dir: Path):
    recs: List[Dict] = []
    for p in sorted(out_dir.glob("predictions.shard*.jsonl")):
        recs.extend(json.loads(l) for l in open(p))
    recs.sort(key=lambda r: r["idx"])
    with open(out_dir / "predictions.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    sources = {}
    for r in recs:
        sources[r["source"].split("(")[0]] = sources.get(r["source"].split("(")[0], 0) + 1
    print(f"{len(recs)} predictions; selection sources: {sources}")

    if args.split == "test":
        from src.jarvis_export import export_atomgen_csv_zip

        preds = [(r["id"], parse_structure_text(r["prediction"], r["id"]), None) for r in recs]
        z = export_atomgen_csv_zip(preds, out_dir / "AI-AtomGen-stem-c2db-test-rmsd.csv.zip")
        print(f"JARVIS submission -> {z}")
        return

    train = ds["train"]
    final_rows, greedy_rows, oracle_rows = [], [], []
    for r in recs:
        true = parse_structure_text(train[r["idx"]]["answer"])
        final_rows.append(score_structure(try_parse(r["prediction"]), true))
        greedy_rows.append(score_structure(try_parse(r["greedy"]), true))
        cand_scores = [score_structure(try_parse(t), true) for t in [r["greedy"]] + r["candidates"]]
        ok = [c for c in cand_scores if c["rmsd"] is not None]
        oracle_rows.append(min(ok, key=lambda c: c["rmsd"]) if ok else cand_scores[0])
    metrics = {"final": summarize_scores(final_rows), "greedy": summarize_scores(greedy_rows),
               "oracle_best_of_candidates": summarize_scores(oracle_rows)}
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    for k, m in metrics.items():
        print(f"[{k:>26s}] " + " ".join(f"{n}={v:.4f}" if isinstance(v, float) else f"{n}={v}" for n, v in m.items()))
    print(f"Saved {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
