"""Download the knc6/microscopygpt-c2db-stem dataset from Hugging Face to local disk."""

from pathlib import Path
from datasets import load_dataset


def main() -> None:
    out_dir = Path("data/hf_dataset")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    print("Loading knc6/microscopygpt-c2db-stem from Hugging Face...")
    ds = load_dataset("knc6/microscopygpt-c2db-stem")
    print("Splits:", {k: len(v) for k, v in ds.items()})
    for split_name, split_ds in ds.items():
        print(f"  {split_name}: {len(split_ds)} rows, columns={split_ds.column_names}")
    ds.save_to_disk(str(out_dir))
    print(f"Saved dataset to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
