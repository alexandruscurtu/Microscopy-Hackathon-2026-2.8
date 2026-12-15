"""Precompute pure-image lattice hints (src/lattice_fft.py) for every train and test image.

Uses only the images (no labels), so the hints are valid prompt inputs at test time.
Output: data/lattice_hints.json  ({"train": [...], "test": [...]} aligned with HF row order).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.vlm_data import compute_hints, internal_split, load_hf_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--out", default="data/lattice_hints.json")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} exists (use --force to recompute)")
        return
    hints = compute_hints(load_hf_dataset(args.data_dir), workers=args.workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(hints, f)

    train_fit, val, dark = internal_split(hints)
    print(f"internal split: train_fit={len(train_fit)} val={len(val)} dark={len(dark)}")
    for split in ("train", "test"):
        if split in hints:
            c = Counter(r["symmetry"] for r in hints[split])
            print(f"{split} symmetry hints: {dict(c)}")
    print(f"Saved {out.resolve()}")


if __name__ == "__main__":
    main()
