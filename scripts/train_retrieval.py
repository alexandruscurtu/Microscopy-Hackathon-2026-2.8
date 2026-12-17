"""Train the ultra-fast Physics Prototype Retriever + 3D (c, thickness) MLP strictly on HF train split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import parse_structure_text
from src.prototype_retrieval import PhysicsPrototypeRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--aligned-json", type=str, default="data/train_aligned.json")
    parser.add_argument("--out", type=str, default="checkpoints/physics_retriever.pt")
    parser.add_argument("--full-train", action="store_true", help="Train on all 3,142 clean HF train samples (for final test run)")
    parser.add_argument("--mlp-epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    ds = load_from_disk(args.data_dir)["train"]
    with open(args.aligned_json) as f:
        aligned = json.load(f)

    structs = []
    for rec in aligned["records"]:
        if rec.get("is_corrupted_dark", False):
            continue
        if (not args.full_train) and rec.get("internal_split") != "train_fit":
            continue
        row = ds[int(rec["train_idx"])]
        structs.append(parse_structure_text(row["answer"], sample_id=row["id"]))

    split_name = "ALL clean HF train" if args.full_train else "internal train_fit"
    print(f"Fitting PhysicsPrototypeRetriever on {len(structs)} crystals ({split_name})...")
    retriever = PhysicsPrototypeRetriever()
    stats = retriever.fit(structs, mlp_epochs=args.mlp_epochs, seed=args.seed)
    retriever.save(args.out)

    print(f"Trained & saved in {time.time() - t0:.2f}s -> {Path(args.out).resolve()}")
    print("Training summary:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
