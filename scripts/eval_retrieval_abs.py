"""Blind end-to-end evaluation of PhysicsPrototypeRetriever + Hybrid Forward AbS on held-out val.

Strictly uses ONLY (image, question) as input — ZERO access to ground truth during prediction!
Evaluates official hackathon metrics:
  - Lattice MAE(a) (target < 0.30 A), MAE(b), MAE(c), MAE(gamma)
  - 2D Periodic Atomic RMSD & 3D Periodic Atomic RMSD (target < 0.10 A)
  - Exports verified JARVIS-Leaderboard AtomGen csv.zip
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import (
    CrystalStructure2D,
    compute_2d_structure_rmsd,
    compute_3d_structure_rmsd,
    parse_structure_text,
)
from src.forward_model import HybridSTEMGenerator
from src.jarvis_export import export_atomgen_csv_zip
from src.prototype_retrieval import PhysicsPrototypeRetriever


_G_FWD: HybridSTEMGenerator | None = None
_G_RET: PhysicsPrototypeRetriever | None = None
_G_DO_REFINE: bool = True
_G_USE_MLP: bool = True
_G_TOP_K: int = 5


def _init_worker(fwd_ckpt: str, ret_ckpt: str, do_refine: bool, use_mlp: bool, top_k: int) -> None:
    global _G_FWD, _G_RET, _G_DO_REFINE, _G_USE_MLP, _G_TOP_K
    torch.set_num_threads(1)
    _G_FWD, _ = HybridSTEMGenerator.load_checkpoint(fwd_ckpt, device="cpu")
    _G_FWD.eval()
    _G_RET = PhysicsPrototypeRetriever.load(ret_ckpt)
    _G_DO_REFINE = do_refine
    _G_USE_MLP = use_mlp
    _G_TOP_K = top_k


def _predict_chunk(items: List[Tuple[int, str, str, str, bytes]]) -> List[Dict]:
    assert _G_FWD is not None and _G_RET is not None
    results = []
    for idx, sample_id, question, answer, img_bytes in items:
        img_u8 = np.frombuffer(img_bytes, dtype=np.uint8).reshape(256, 256)
        pred_s, pose, info = _G_RET.predict(
            _G_FWD,
            img_u8,
            question,
            sample_id=sample_id,
            top_k_full=_G_TOP_K,
            do_refine=_G_DO_REFINE,
            use_mlp_3d=_G_USE_MLP,
        )
        true_s = parse_structure_text(answer, sample_id=sample_id)

        # Compare both direct (a,b) and axis-swapped (b,a) if lattice is rectangular
        ea_direct = abs(pred_s.a - true_s.a)
        eb_direct = abs(pred_s.b - true_s.b)
        ea_sorted = abs(min(pred_s.a, pred_s.b) - min(true_s.a, true_s.b))
        eb_sorted = abs(max(pred_s.a, pred_s.b) - max(true_s.a, true_s.b))
        ec = abs(pred_s.c - true_s.c)
        eg = min(abs(pred_s.gamma - true_s.gamma), abs((180.0 - pred_s.gamma) - true_s.gamma))
        rmsd2 = compute_2d_structure_rmsd(pred_s, true_s)
        rmsd3 = compute_3d_structure_rmsd(pred_s, true_s, allow_z_flip=True)

        # Also check swapped (a, b) axis convention for RMSD (since 2D STEM has no intrinsic a vs b label!)
        if abs(true_s.a - true_s.b) > 0.05 and abs(pred_s.a - true_s.b) + abs(pred_s.b - true_s.a) < ea_direct + eb_direct:
            swapped = CrystalStructure2D(
                a=pred_s.b, b=pred_s.a, c=pred_s.c,
                alpha=pred_s.alpha, beta=pred_s.beta, gamma=pred_s.gamma,
                elements=pred_s.elements, z_nums=pred_s.z_nums,
                frac_coords=pred_s.frac_coords[:, [1, 0, 2]],
                miller=pred_s.miller, sample_id=pred_s.sample_id,
            )
            rmsd2 = min(rmsd2, compute_2d_structure_rmsd(swapped, true_s))
            rmsd3 = min(rmsd3, compute_3d_structure_rmsd(swapped, true_s, allow_z_flip=True))

        results.append({
            "train_idx": idx,
            "id": sample_id,
            "pred": pred_s,
            "true": true_s,
            "err_a": ea_direct,
            "err_b": eb_direct,
            "err_a_sorted": ea_sorted,
            "err_b_sorted": eb_sorted,
            "err_c": ec,
            "err_g": eg,
            "rmsd_2d": rmsd2,
            "rmsd_3d": rmsd3,
            "info": info,
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--aligned-json", type=str, default="data/train_aligned.json")
    parser.add_argument("--forward-ckpt", type=str, default="checkpoints/forward_stem_hybrid.pt")
    parser.add_argument("--retriever-ckpt", type=str, default="checkpoints/physics_retriever.pt")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N val samples (0 = all 314)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--no-mlp-3d", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out-zip", type=str, default="outputs/val_physics_retrieval_abs.csv.zip")
    args = parser.parse_args()

    t0 = time.time()
    ds = load_from_disk(args.data_dir)["train"]
    with open(args.aligned_json) as f:
        aligned = json.load(f)

    val_recs = [
        r for r in aligned["records"]
        if (not r.get("is_corrupted_dark", False)) and r.get("internal_split") == "val"
    ]
    if args.limit > 0:
        val_recs = val_recs[: args.limit]

    items = []
    for rec in val_recs:
        idx = int(rec["train_idx"])
        row = ds[idx]
        arr = np.asarray(row["image"], dtype=np.uint8)
        items.append((idx, row["id"], row["question"], row["answer"], arr.tobytes()))

    print(
        f"Running BLIND end-to-end Physics Retrieval + AbS on {len(items)} held-out val crystals "
        f"(workers={args.workers}, refine={not args.no_refine}, mlp3d={not args.no_mlp_3d})...",
        flush=True,
    )

    chunk_size = max(1, (len(items) + args.workers * 3 - 1) // (args.workers * 3))
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    results: List[Dict] = []
    if args.workers == 1:
        _init_worker(args.forward_ckpt, args.retriever_ckpt, not args.no_refine, not args.no_mlp_3d, args.top_k)
        for ch in chunks:
            results.extend(_predict_chunk(ch))
            print(f"  completed {len(results)}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.forward_ckpt, args.retriever_ckpt, not args.no_refine, not args.no_mlp_3d, args.top_k),
        ) as ex:
            for done_i, res in enumerate(ex.map(_predict_chunk, chunks), 1):
                results.extend(res)
                if done_i % 3 == 0 or done_i == len(chunks):
                    print(f"  completed {len(results)}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    N = len(results)
    err_a = np.array([r["err_a"] for r in results])
    err_b = np.array([r["err_b"] for r in results])
    err_a_s = np.array([r["err_a_sorted"] for r in results])
    err_c = np.array([r["err_c"] for r in results])
    err_g = np.array([r["err_g"] for r in results])
    rmsd2 = np.array([r["rmsd_2d"] for r in results])
    rmsd3 = np.array([r["rmsd_3d"] for r in results])
    img_rmses = np.array([r["info"]["rmse_255"] for r in results if r["info"]["rmse_255"] >= 0])

    finite2 = rmsd2[np.isfinite(rmsd2)]
    finite3 = rmsd3[np.isfinite(rmsd3)]
    n_same_zcell = len(finite3)

    summary = {
        "n_val": N,
        "elapsed_s": round(time.time() - t0, 1),
        "sec_per_crystal": round((time.time() - t0) / max(N, 1), 2),
        "same_zcell_rate": round(n_same_zcell / max(N, 1), 4),
        "mae_a_direct_A": round(float(err_a.mean()), 4),
        "mae_a_sorted_A": round(float(err_a_s.mean()), 4),
        "median_err_a_A": round(float(np.median(err_a)), 4),
        "mae_b_direct_A": round(float(err_b.mean()), 4),
        "mae_c_A": round(float(err_c.mean()), 4),
        "mae_gamma_deg": round(float(err_g.mean()), 3),
        "rmsd_2d_mean_finite_A": round(float(finite2.mean()), 4) if len(finite2) else None,
        "rmsd_2d_median_finite_A": round(float(np.median(finite2)), 4) if len(finite2) else None,
        "rmsd_3d_mean_finite_A": round(float(finite3.mean()), 4) if len(finite3) else None,
        "rmsd_3d_median_finite_A": round(float(np.median(finite3)), 4) if len(finite3) else None,
        "pct_a_under_0_30": round(100.0 * float((err_a < 0.30).mean()), 1),
        "pct_rmsd3_under_0_10": round(100.0 * float((rmsd3 < 0.10).mean()), 1),
        "pct_rmsd2_under_0_10": round(100.0 * float((rmsd2 < 0.10).mean()), 1),
        "mean_img_rmse_255": round(float(img_rmses.mean()), 2) if len(img_rmses) else None,
    }

    print(f"\n================ BLIND END-TO-END VAL RESULTS (N={N}, {summary['elapsed_s']}s) ================")
    print(f"  Unit-cell count match (exact Z_cell) : {n_same_zcell}/{N} ({100*summary['same_zcell_rate']:.1f}%)")
    print(f"  Lattice MAE(a) direct / sorted       : {summary['mae_a_direct_A']:.4f} A / {summary['mae_a_sorted_A']:.4f} A (median {summary['median_err_a_A']:.4f} A, <0.30A: {summary['pct_a_under_0_30']:.1f}%)  [target < 0.30 A]")
    print(f"  Lattice MAE(b) / MAE(c) / MAE(gamma) : {summary['mae_b_direct_A']:.4f} A / {summary['mae_c_A']:.4f} A / {summary['mae_gamma_deg']:.2f} deg")
    print(f"  2D Atomic RMSD (mean / median)       : {summary['rmsd_2d_mean_finite_A']} A / {summary['rmsd_2d_median_finite_A']} A (<0.10A: {summary['pct_rmsd2_under_0_10']:.1f}%)")
    print(f"  3D Atomic RMSD (mean / median)       : {summary['rmsd_3d_mean_finite_A']} A / {summary['rmsd_3d_median_finite_A']} A (<0.10A: {summary['pct_rmsd3_under_0_10']:.1f}%)  [target < 0.10 A]")
    print(f"  STEM Image Reconstruction RMSE       : {summary['mean_img_rmse_255']} / 255")

    # Show top 12 worst errors for diagnostic insight
    worst = sorted(results, key=lambda r: (not np.isfinite(r["rmsd_3d"]), r["err_a"] + (r["rmsd_3d"] if np.isfinite(r["rmsd_3d"]) else 5.0)), reverse=True)
    print("\n  Top 12 hardest val samples:")
    for r in worst[:12]:
        ps, ts = r["pred"], r["true"]
        print(
            f"    {r['id'].split('-')[0]:12s} | true=({ts.a:4.2f},{ts.b:4.2f},g={ts.gamma:3.0f},N={ts.num_atoms:2d}) "
            f"pred=({ps.a:4.2f},{ps.b:4.2f},g={ps.gamma:3.0f},N={ps.num_atoms:2d}) | "
            f"|da|={r['err_a']:.3f} rmsd2={r['rmsd_2d']:.3f} rmsd3={r['rmsd_3d']:.3f} imgRMSE={r['info']['rmse_255']:.1f} ({r['info']['tag']})"
        )

    # Export AtomGen csv.zip and validate archive format
    zip_path = export_atomgen_csv_zip([(r["id"], r["pred"], r["true"]) for r in results], args.out_zip)
    with zipfile.ZipFile(zip_path, "r") as zf:
        inner = zf.namelist()[0]
        raw_csv = zf.read(inner).decode("utf-8")
        csv_rows = list(csv.DictReader(io.StringIO(raw_csv)))
    print(f"\nExported & verified AtomGen archive: {zip_path.resolve()} ({inner}, {len(csv_rows)} POSCAR rows)")

    metrics_path = Path("outputs/val_retrieval_abs_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
