"""Align rigid 2D poses (rot, shift_x, shift_y, flip_x) strictly on the HF train split.

Filters out corrupted/blank noise-only train images (max < 150) and creates a
deterministic 90/10 internal train_fit / val_holdout split inside the train split.
NEVER touches the test split.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis_by_synthesis import align_pose
from src.crystal import parse_structure_text
from src.forward_model import HybridSTEMGenerator


_WORKER_MODEL: HybridSTEMGenerator | None = None


def _init_worker() -> None:
    global _WORKER_MODEL
    torch.set_num_threads(1)
    _WORKER_MODEL = HybridSTEMGenerator(use_unet=False)
    _WORKER_MODEL.eval()


def _align_chunk(items: List[Tuple[int, str, str, bytes]]) -> List[Dict]:
    """Align a chunk of (idx, sample_id, answer_text, img_bytes_256x256_uint8)."""
    assert _WORKER_MODEL is not None
    out: List[Dict] = []
    for idx, sample_id, answer_text, img_bytes in items:
        arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape(256, 256)
        max_val = int(arr.max())
        if max_val < 150:
            out.append({
                "train_idx": idx,
                "id": sample_id,
                "is_corrupted_dark": True,
                "max_pixel": max_val,
            })
            continue
        struct = parse_structure_text(answer_text, sample_id=sample_id)
        target = torch.from_numpy(arr.astype(np.float32) / 255.0)
        pose, metrics = align_pose(
            _WORKER_MODEL,
            target,
            struct,
            angle_step=15,
            coarse_size=64,
            refine_size=128,
            refine_steps=20,
            refine_rot=False,
            check_flip=True,
            flip_trigger_cc=0.88,
            top_k_refine=2,
            use_unet_for_score=False,
        )
        # If correlation is still below 0.88, also try continuous rotation refinement
        if metrics["pearson_r"] < 0.88:
            pose2, metrics2 = align_pose(
                _WORKER_MODEL,
                target,
                struct,
                angle_step=10,
                coarse_size=64,
                refine_size=128,
                refine_steps=30,
                refine_rot=True,
                check_flip=True,
                flip_trigger_cc=0.99,
                top_k_refine=2,
                use_unet_for_score=False,
            )
            if metrics2["mse"] < metrics["mse"]:
                pose, metrics = pose2, metrics2

        out.append({
            "train_idx": idx,
            "id": sample_id,
            "is_corrupted_dark": False,
            "max_pixel": max_val,
            "rot_deg": round(pose.rot_deg, 4),
            "shift_x": round(pose.shift_x, 5),
            "shift_y": round(pose.shift_y, 5),
            "flip_x": bool(pose.flip_x),
            "init_rmse_255": round(metrics["rmse_255"], 3),
            "init_pearson_r": round(metrics["pearson_r"], 5),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--out", type=str, default="data/train_aligned.json")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick debug")
    args = parser.parse_args()

    t0 = time.time()
    ds = load_from_disk(args.data_dir)
    train = ds["train"]
    n_total = len(train) if args.limit <= 0 else min(args.limit, len(train))
    print(f"Aligning {n_total} train samples using {args.workers} worker processes...")

    items = []
    for i in range(n_total):
        row = train[i]
        arr = np.asarray(row["image"], dtype=np.uint8)
        items.append((i, row["id"], row["answer"], arr.tobytes()))

    # Split into chunks for multiprocessing
    chunk_size = max(1, (len(items) + args.workers * 4 - 1) // (args.workers * 4))
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    results: List[Dict] = []
    if args.workers == 1:
        _init_worker()
        for ch in chunks:
            results.extend(_align_chunk(ch))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
            for done_i, res in enumerate(ex.map(_align_chunk, chunks), 1):
                results.extend(res)
                if done_i % 4 == 0 or done_i == len(chunks):
                    print(f"  completed {len(results)}/{n_total} ({time.time() - t0:.1f}s)", flush=True)

    results.sort(key=lambda d: d["train_idx"])
    clean = [r for r in results if not r["is_corrupted_dark"]]
    corrupted = [r for r in results if r["is_corrupted_dark"]]

    # Deterministic 90/10 internal split on clean train samples
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(clean))
    n_val = max(1, int(round(len(clean) * args.val_frac)))
    val_set = set(int(perm[i]) for i in range(n_val))
    for i, rec in enumerate(clean):
        rec["internal_split"] = "val" if i in val_set else "train_fit"

    corrs = np.array([r["init_pearson_r"] for r in clean])
    rmses = np.array([r["init_rmse_255"] for r in clean])
    flips = sum(1 for r in clean if r["flip_x"])

    print(f"\nDone in {time.time() - t0:.1f}s!")
    print(f"Clean train samples: {len(clean)} | Corrupted dark noise samples: {len(corrupted)}")
    print(f"Internal split: train_fit={len(clean) - n_val}, val={n_val}")
    print(f"Initial uncalibrated physics alignment:")
    print(f"  Pearson r: mean={corrs.mean():.4f}, median={np.median(corrs):.4f}, p5={np.percentile(corrs, 5):.4f}, p1={np.percentile(corrs, 1):.4f}, min={corrs.min():.4f}")
    print(f"  RMSE/255:  mean={rmses.mean():.2f}, median={np.median(rmses):.2f}, p95={np.percentile(rmses, 95):.2f}")
    print(f"  flip_x=True count: {flips}/{len(clean)}")
    low = sorted(clean, key=lambda r: r["init_pearson_r"])[:10]
    print("  Lowest 10 correlations:")
    for r in low:
        print(f"    idx={r['train_idx']:4d} {r['id']:34s} r={r['init_pearson_r']:.4f} rmse={r['init_rmse_255']:5.2f} rot={r['rot_deg']:.1f} flip={r['flip_x']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "meta": {
                    "source_split": "train",
                    "n_total": n_total,
                    "n_clean": len(clean),
                    "n_corrupted_dark": len(corrupted),
                    "val_frac": args.val_frac,
                    "seed": args.seed,
                },
                "records": results,
            },
            f,
            indent=2,
        )
    print(f"Saved aligned train poses to {out_path.resolve()}")


if __name__ == "__main__":
    main()
