"""Generate official JARVIS-Leaderboard AtomGen csv.zip on the 352 test STEM images.

Uses ONLY test['image'] and test['question'] as input — NEVER reads test['answer'] during prediction.
Train retriever with `--full-train` on all 3,142 clean train samples before running this script.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import CrystalStructure2D
from src.forward_model import HybridSTEMGenerator
from src.jarvis_export import export_atomgen_csv_zip
from src.prototype_retrieval import PhysicsPrototypeRetriever


_G_FWD: HybridSTEMGenerator | None = None
_G_RET: PhysicsPrototypeRetriever | None = None


def _init_worker(fwd_ckpt: str, ret_ckpt: str) -> None:
    global _G_FWD, _G_RET
    torch.set_num_threads(1)
    _G_FWD, _ = HybridSTEMGenerator.load_checkpoint(fwd_ckpt, device="cpu")
    _G_FWD.eval()
    _G_RET = PhysicsPrototypeRetriever.load(ret_ckpt)


def _predict_chunk(items: List[Tuple[int, str, str, bytes]]) -> List[Tuple[int, str, CrystalStructure2D]]:
    assert _G_FWD is not None and _G_RET is not None
    out = []
    for idx, sample_id, question, img_bytes in items:
        img_u8 = np.frombuffer(img_bytes, dtype=np.uint8).reshape(256, 256)
        pred_s, _, _ = _G_RET.predict(_G_FWD, img_u8, question, sample_id=sample_id, top_k_full=4, do_refine=True)
        out.append((idx, sample_id, pred_s))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--forward-ckpt", type=str, default="checkpoints/forward_stem_hybrid.pt")
    parser.add_argument("--retriever-ckpt", type=str, default="checkpoints/physics_retriever_full.pt")
    parser.add_argument("--out-zip", type=str, default="outputs/AI-AtomGen-stem-c2db-test-rmsd.csv.zip")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = parser.parse_args()

    t0 = time.time()
    test_ds = load_from_disk(args.data_dir)["test"]
    items = []
    for i in range(len(test_ds)):
        row = test_ds[i]
        arr = np.asarray(row["image"], dtype=np.uint8)
        items.append((i, row["id"], row["question"], arr.tobytes()))

    print(f"Generating blind test predictions for {len(items)} STEM images using {args.workers} workers...", flush=True)
    chunk_size = max(1, (len(items) + args.workers * 3 - 1) // (args.workers * 3))
    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]

    preds: List[Tuple[int, str, CrystalStructure2D]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.forward_ckpt, args.retriever_ckpt),
    ) as ex:
        for done_i, res in enumerate(ex.map(_predict_chunk, chunks), 1):
            preds.extend(res)
            if done_i % 3 == 0 or done_i == len(chunks):
                print(f"  completed {len(preds)}/{len(items)} ({time.time()-t0:.1f}s)", flush=True)

    preds.sort(key=lambda t: t[0])
    out_path = export_atomgen_csv_zip([(sid, s, None) for _, sid, s in preds], args.out_zip)
    print(f"Done in {time.time()-t0:.1f}s! Exported {len(preds)} test predictions to {out_path.resolve()}")


if __name__ == "__main__":
    main()
