"""Multi-VLM candidate pooling + Analysis-by-Synthesis reranking/refinement + JARVIS export.

Combines candidate texts from one or more `predictions.jsonl` files (e.g., Qwen2.5-VL-7B
and Qwen3-VL-8B), deduplicates candidates, runs improved `select_candidate` (dark-image guard,
formula filter, `rerank_candidates`, and safe `refine_structure`), and writes:
  - `predictions.jsonl`
  - on `test`: `AI-AtomGen-stem-c2db-test-rmsd.csv.zip` + POSCAR integrity check
  - on `val`/`train_fit`: full 2D + 3D + per-symmetry diagnostics (`metrics_3d.json`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.predict_vlm import fallback_structure, select_candidate
from src.crystal import parse_structure_text
from src.forward_model import HybridSTEMGenerator
from src.jarvis_export import export_atomgen_csv_zip
from src.metrics_3d import (
    evaluate_pair_3d,
    summarize_3d_results,
    summarize_by_symmetry,
    validate_poscar_structure,
)
from src.vlm_data import load_hf_dataset, load_or_compute_hints
from src.vlm_infer import try_parse


def _load_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = OrderedDict()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            out[str(rec["id"])] = rec
    return out


def _pool_texts(records_for_id: List[Dict[str, Any]]) -> List[str]:
    pooled: List[str] = []
    seen = set()
    for r in records_for_id:
        texts: List[str] = []
        if r.get("greedy"):
            texts.append(str(r["greedy"]))
        for c in r.get("candidates", []):
            if c:
                texts.append(str(c))
        if r.get("prediction"):
            texts.append(str(r["prediction"]))
        for t in texts:
            key = t.strip()
            if key and key not in seen:
                seen.add(key)
                pooled.append(t)
    return pooled


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Ensemble candidate pooling + AbS rerank/refine.")
    ap.add_argument("--inputs", nargs="+", required=True, help="One or more predictions.jsonl files")
    ap.add_argument("--split", default="val", choices=["val", "train_fit", "test"])
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--hints", default="data/lattice_hints.json")
    ap.add_argument("--forward-checkpoint", default="checkpoints/forward_stem_hybrid.pt")
    ap.add_argument("--refine", action="store_true", help="Run differentiable AbS refinement after reranking")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-pymatgen", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    input_paths = [Path(p) for p in args.inputs]
    out_dir = Path(args.out_dir or f"outputs/ensemble_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_hf_dataset(args.data_dir)
    hints = load_or_compute_hints(ds, args.hints)
    hf_split = "test" if args.split == "test" else "train"
    split_ds = ds[hf_split]
    split_hints = hints[hf_split]

    maps = [_load_jsonl_map(p) for p in input_paths]
    all_ids: List[str] = list(maps[0].keys())
    seen_ids = set(all_ids)
    for m in maps[1:]:
        for sid in m.keys():
            if sid not in seen_ids:
                seen_ids.add(sid)
                all_ids.append(sid)

    id_to_hf_idx = {str(split_ds[i]["id"]): i for i in range(len(split_ds))}

    fwd = None
    if args.forward_checkpoint and Path(args.forward_checkpoint).exists():
        print(f"Loading Forward STEM model from {args.forward_checkpoint} on {args.device}...")
        fwd, _ = HybridSTEMGenerator.load_checkpoint(args.forward_checkpoint, device=args.device)
        fwd.eval()
    else:
        print(f"Warning: forward checkpoint {args.forward_checkpoint!r} not found; selecting first valid candidate.")

    t0 = time.time()
    out_records: List[Dict[str, Any]] = []
    sources: Dict[str, int] = {}

    for pos, sid in enumerate(all_ids, 1):
        recs_for_id = [m[sid] for m in maps if sid in m]
        pooled = _pool_texts(recs_for_id)
        hf_idx = recs_for_id[0].get("idx")
        if hf_idx is None:
            hf_idx = id_to_hf_idx[sid]
        hf_idx = int(hf_idx)

        row = split_ds[hf_idx]
        img_u8 = np.asarray(row["image"])
        img_u8 = img_u8[:, :, 0] if img_u8.ndim == 3 else img_u8

        sel = select_candidate(pooled, row["question"], sid, img_u8, fwd, args.refine)
        struct = sel.pop("structure")
        if struct is None:
            struct = fallback_structure(row["question"], split_hints[hf_idx])
            sel["source"] = "fallback"

        src_key = str(sel["source"]).split("(")[0]
        sources[src_key] = sources.get(src_key, 0) + 1

        out_records.append({
            "id": sid,
            "idx": hf_idx,
            "prediction": struct.to_answer_text().strip(),
            "greedy": pooled[0] if pooled else "",
            "candidates": pooled[1:],
            **sel,
        })
        if pos % 50 == 0 or pos == len(all_ids):
            print(f"  processed {pos}/{len(all_ids)} ({time.time() - t0:.1f}s)", flush=True)

    out_jsonl = out_dir / "predictions.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in out_records:
            f.write(json.dumps(rec) + "\n")
    print(f"Saved {len(out_records)} ensemble predictions -> {out_jsonl.resolve()}")
    print(f"Selection sources: {sources}")

    if args.split == "test":
        preds = []
        n_valid, n_overlap = 0, 0
        for rec in out_records:
            s = parse_structure_text(rec["prediction"], rec["id"])
            v = validate_poscar_structure(s)
            if v["poscar_valid"]:
                n_valid += 1
            if v["has_atom_overlap"]:
                n_overlap += 1
            preds.append((rec["id"], s, None))
        zip_path = export_atomgen_csv_zip(preds, out_dir / "AI-AtomGen-stem-c2db-test-rmsd.csv.zip")
        print(f"JARVIS submission -> {zip_path.resolve()} (valid_poscar={n_valid}/{len(preds)}, overlaps={n_overlap})")
        return

    final_rows, greedy_rows, oracle_rows = [], [], []
    for rec in out_records:
        true_s = parse_structure_text(split_ds[rec["idx"]]["answer"], sample_id=rec["id"])
        final_rows.append(
            evaluate_pair_3d(try_parse(rec["prediction"], rec["id"]), true_s, run_pymatgen=not args.no_pymatgen)
        )
        greedy_rows.append(
            evaluate_pair_3d(try_parse(rec["greedy"], rec["id"]), true_s, run_pymatgen=not args.no_pymatgen)
        )
        c_evals = [
            evaluate_pair_3d(try_parse(t, rec["id"]), true_s, run_pymatgen=False)
            for t in [rec["greedy"]] + rec["candidates"]
        ]
        ok3 = [c for c in c_evals if c.get("rmsd_3d") is not None]
        ok2 = [c for c in c_evals if c.get("rmsd_2d") is not None]
        oracle_rows.append(
            min(ok3, key=lambda c: float(c["rmsd_3d"])) if ok3
            else (min(ok2, key=lambda c: float(c["rmsd_2d"])) if ok2 else c_evals[0])
        )

    metrics = {
        "inputs": [str(p) for p in input_paths],
        "final": summarize_3d_results(final_rows),
        "by_symmetry": summarize_by_symmetry(final_rows),
        "greedy_first_input": summarize_3d_results(greedy_rows),
        "oracle_pooled_candidates": summarize_3d_results(oracle_rows),
    }
    metrics_path = out_dir / "metrics_3d.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fin = metrics["final"]
    print(
        f"\n[Ensemble Final] N={fin['n']} | comp={fin['comp_match_rate']*100:.1f}% | "
        f"MAE(a)={fin['mae_a']:.4f}A | 2D_RMSD={fin['rmsd_2d_mean']:.4f}A | 3D_RMSD={fin['rmsd_3d_mean']:.4f}A"
    )
    print(f"Saved full 3D metrics -> {metrics_path.resolve()}")


if __name__ == "__main__":
    main()
