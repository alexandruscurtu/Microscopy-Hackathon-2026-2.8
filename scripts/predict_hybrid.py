"""Hybrid inverse model: VLM answers + physics prototype retrieval, judged by one physics score.

For every image, the candidate pool is
  - the prototype candidates of `PhysicsPrototypeRetriever` (feat/physics-retrieval-abs), and
  - the VLM's greedy answer and sampled answers (vlm-lattice-hint `predictions.jsonl`), kept only if
    they parse, match the formula in the question and have a plausible atom density.
All candidates are rendered by the trained forward model (`HybridSTEMGenerator`), aligned to the
image and scored by the retriever's own objective (image MSE + FFT loss + priors). The winner is
refined by analysis-by-synthesis. Input is only (image, question) + the VLM's text: no labels.

  # val: score against the held-out answers (same split and metrics as the VLM results)
  python scripts/predict_hybrid.py --split val \
      --vlm-predictions result/vlm_qwen25vl-7b_hint/val_eval/predictions.jsonl --out-dir outputs/hybrid_val
  python scripts/predict_hybrid.py --split val --no-vlm --out-dir outputs/retrieval_val   # ablation

  # test: predictions.jsonl + AtomGen csv.zip (then run scripts/postprocess_predictions.py on it)
  python scripts/predict_hybrid.py --split test --vlm-predictions outputs/final_7b_test/predictions.jsonl \
      --retriever-ckpt checkpoints/physics_retriever_full.pt --out-dir outputs/hybrid_test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import CrystalStructure2D, parse_structure_text
from src.forward_model import HybridSTEMGenerator
from src.jarvis_export import export_atomgen_csv_zip
from src.prototype_retrieval import PhysicsPrototypeRetriever
from src.vlm_data import composition_matches_formula, formula_from_question
from src.vlm_infer import score_structure, summarize_scores, try_parse

MIN_AREA_PER_ATOM, MAX_AREA_PER_ATOM = 0.6, 10.5  # same density guard as scripts/predict_vlm.py

_G: Dict = {}


def vlm_candidates(rec: Optional[Dict], question: str, max_n: int) -> List[Tuple[CrystalStructure2D, str]]:
    """Parsed, formula-consistent, de-duplicated VLM answers (greedy first)."""
    if not rec:
        return []
    texts = [rec.get("greedy") or rec.get("prediction") or ""] + list(rec.get("candidates") or [])
    formula = formula_from_question(question)
    out, seen = [], set()
    for k, t in enumerate(texts):
        s = try_parse(t)
        if s is None or not composition_matches_formula(s.elements, formula):
            continue
        area = s.a * s.b * np.sin(np.radians(s.gamma)) / max(s.num_atoms, 1)
        if not (MIN_AREA_PER_ATOM <= area <= MAX_AREA_PER_ATOM):
            continue
        key = s.to_answer_text()
        if key in seen:
            continue
        seen.add(key)
        out.append((s, "vlm_greedy" if k == 0 else f"vlm_s{k}"))
        if len(out) >= max_n:
            break
    return out


def _init(fwd_ckpt: str, ret_ckpt: str, cfg: Dict) -> None:
    torch.set_num_threads(1)
    fwd, _ = HybridSTEMGenerator.load_checkpoint(fwd_ckpt, device="cpu")
    fwd.eval()
    _G.update(fwd=fwd, ret=PhysicsPrototypeRetriever.load(ret_ckpt), cfg=cfg)


def _run_chunk(items: List[Dict]) -> List[Dict]:
    cfg, out = _G["cfg"], []
    for it in items:
        img = np.frombuffer(it["img"], dtype=np.uint8).reshape(256, 256)
        extras = vlm_candidates(it["vlm"], it["question"], cfg["max_vlm"]) if cfg["use_vlm"] else []
        try:
            s, _, info = _G["ret"].predict(
                _G["fwd"], img, it["question"], sample_id=it["id"], top_k_full=cfg["top_k"],
                do_refine=cfg["refine"], extra_candidates=extras, extra_prior=cfg["extra_prior"],
                use_prototypes=cfg["use_retrieval"],
            )
            text = s.to_answer_text().strip()
        except Exception as e:  # no candidate at all: fall back to the VLM's own answer if any
            info = {"source": "fallback", "error": repr(e)}
            text = extras[0][0].to_answer_text().strip() if extras else (it["vlm"] or {}).get("prediction", "")
        out.append({"id": it["id"], "idx": it["idx"], "prediction": text,
                    "source": info.get("source", "?"), "info": info})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--vlm-predictions", default=None, help="VLM predictions.jsonl (greedy + candidates)")
    ap.add_argument("--no-vlm", action="store_true", help="retrieval-only ablation")
    ap.add_argument("--no-retrieval", action="store_true", help="judge only the VLM answers (no prototype candidates)")
    ap.add_argument("--max-vlm", type=int, default=4, help="max VLM candidates per image")
    ap.add_argument("--extra-prior", type=float, default=0.0, help="score offset for VLM candidates (<0 favours them)")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--aligned-json", default="data/train_aligned.json")
    ap.add_argument("--forward-ckpt", default="checkpoints/forward_stem_hybrid.pt")
    ap.add_argument("--retriever-ckpt", default="checkpoints/physics_retriever.pt")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    if args.split == "test" and args.retriever_ckpt == "checkpoints/physics_retriever.pt":
        print("note: for the final test run, use the retriever fitted on all train (--full-train)", flush=True)

    t0 = time.time()
    use_vlm = not args.no_vlm
    vlm: Dict[str, Dict] = {}
    if use_vlm:
        if not args.vlm_predictions:
            raise SystemExit("--vlm-predictions is required unless --no-vlm")
        vlm = {str(r["id"]): r for r in map(json.loads, open(args.vlm_predictions)) if r}

    ds = load_from_disk(args.data_dir)
    if args.split == "val":
        recs = json.load(open(args.aligned_json))["records"]
        indices = [int(r["train_idx"]) for r in recs
                   if r.get("internal_split") == "val" and not r.get("is_corrupted_dark", False)]
        rows = ds["train"]
    else:
        rows = ds["test"]
        indices = list(range(len(rows)))
    if args.limit:
        indices = indices[: args.limit]

    items = []
    for i in indices:
        r = rows[i]
        sid = str(r["id"])
        items.append({"idx": i, "id": sid, "question": r["question"], "vlm": vlm.get(sid),
                      "img": np.asarray(r["image"], dtype=np.uint8).reshape(256, 256).tobytes()})
    if use_vlm:
        missing = sum(1 for it in items if it["vlm"] is None)
        print(f"VLM predictions found for {len(items) - missing}/{len(items)} images", flush=True)
        if missing > 0.05 * len(items):
            raise SystemExit(f"{missing}/{len(items)} images have no VLM prediction in {args.vlm_predictions}: "
                             "the VLM run is incomplete or ids do not match")

    if args.no_vlm and args.no_retrieval:
        raise SystemExit("--no-vlm and --no-retrieval leave no candidates")
    cfg = {"use_vlm": use_vlm, "use_retrieval": not args.no_retrieval, "max_vlm": args.max_vlm, "extra_prior": args.extra_prior,
           "top_k": args.top_k, "refine": not args.no_refine}
    print(f"{args.split}: {len(items)} images, cfg={cfg}, workers={args.workers}", flush=True)
    n_chunks = max(1, args.workers * 4)
    chunks = [items[k::n_chunks] for k in range(n_chunks) if items[k::n_chunks]]
    results: List[Dict] = []
    if args.workers == 1:
        _init(args.forward_ckpt, args.retriever_ckpt, cfg)
        for ch in chunks:
            results += _run_chunk(ch)
            print(f"  {len(results)}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                                 initargs=(args.forward_ckpt, args.retriever_ckpt, cfg)) as ex:
            for res in ex.map(_run_chunk, chunks):
                results += res
                print(f"  {len(results)}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
    order = {i: k for k, i in enumerate(indices)}
    results.sort(key=lambda r: order[r["idx"]])

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    src = Counter(r["source"] for r in results)
    print(f"winner source: {dict(src)}  ({time.time() - t0:.0f}s)", flush=True)

    if args.split == "val":
        truth = {i: parse_structure_text(rows[i]["answer"], sample_id=rows[i]["id"]) for i in indices}
        metrics = {"final": summarize_scores([score_structure(try_parse(r["prediction"]), truth[r["idx"]])
                                              for r in results]),
                   "winner_source": dict(src), "cfg": cfg}
        if use_vlm:
            def _greedy(sid: str) -> str:
                rec = vlm.get(sid) or {}
                return rec.get("greedy") or rec.get("prediction") or ""

            metrics["vlm_greedy"] = summarize_scores(
                [score_structure(try_parse(_greedy(r["id"])), truth[r["idx"]]) for r in results])
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        for k in ("vlm_greedy", "final"):
            if k in metrics:
                m = metrics[k]
                print(f"[{k:10s}] mae_a={m['mae_a']:.4f} comp={m['comp_match_rate']:.3f} "
                      f"rmsd<0.1={m['rmsd_below_0.1A']:.3f} rmsd_mean={m['rmsd_mean']:.4f} "
                      f"score={m['score_capped_rmsd']:.4f} rmsd3d<0.1={m['rmsd_3d_below_0.1A']:.3f}")
    else:
        preds = [(r["id"], parse_structure_text(r["prediction"], r["id"]), None) for r in results if r["prediction"]]
        z = export_atomgen_csv_zip(preds, out_dir / "AI-AtomGen-stem-c2db-test-rmsd.csv.zip")
        print(f"exported {len(preds)}/{len(results)} -> {z}")


if __name__ == "__main__":
    main()
