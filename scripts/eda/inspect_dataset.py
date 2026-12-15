"""Inspect the local knc6/microscopygpt-c2db-stem dataset (strictly train split for analysis)."""

from pathlib import Path
import numpy as np
from datasets import load_from_disk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    ds = load_from_disk("data/hf_dataset")
    print("Splits:", {k: len(v) for k, v in ds.items()})
    for k, v in ds.items():
        print(f"  {k}: {len(v)} rows | features={v.features}")

    train = ds["train"]
    print("\n--- First 5 train examples (non-image columns) ---")
    img_cols = [c for c in train.column_names if "image" in c.lower()]
    non_img_cols = [c for c in train.column_names if c not in img_cols]
    for i in range(5):
        row = train[i]
        print(f"\n=== Train sample {i} ===")
        for c in non_img_cols:
            print(f"[{c}]: {repr(row[c])}")
        for c in img_cols:
            im = row[c]
            arr = np.array(im)
            print(f"[{c}]: type={type(im).__name__}, size={getattr(im, 'size', None)}, mode={getattr(im, 'mode', None)}, shape={arr.shape}, dtype={arr.dtype}, min={arr.min()}, max={arr.max()}, mean={arr.mean():.2f}, std={arr.std():.2f}")

    # Check image consistency across first 200 train samples
    print("\n--- Checking image stats across 200 train samples ---")
    shapes = set()
    modes = set()
    rgb_identical = 0
    rgb_total = 0
    mins, maxs, means, stds = [], [], [], []
    for i in range(min(200, len(train))):
        im = train[i][img_cols[0]]
        arr = np.array(im)
        shapes.add(arr.shape)
        modes.add(getattr(im, "mode", None))
        if arr.ndim == 3 and arr.shape[2] >= 3:
            rgb_total += 1
            if np.array_equal(arr[:, :, 0], arr[:, :, 1]) and np.array_equal(arr[:, :, 0], arr[:, :, 2]):
                rgb_identical += 1
        mins.append(int(arr.min()))
        maxs.append(int(arr.max()))
        means.append(float(arr.mean()))
        stds.append(float(arr.std()))

    print("Unique shapes:", shapes)
    print("Unique modes:", modes)
    if rgb_total > 0:
        print(f"RGB channels identical: {rgb_identical}/{rgb_total}")
    print(f"Min values: min={min(mins)}, max={max(mins)}, unique[:10]={sorted(set(mins))[:10]}")
    print(f"Max values: min={min(maxs)}, max={max(maxs)}, unique[:10]={sorted(set(maxs))[:10]}")
    print(f"Mean intensity: {np.mean(means):.2f} +/- {np.std(means):.2f}")
    print(f"Std intensity:  {np.mean(stds):.2f} +/- {np.std(stds):.2f}")

    # Save a visual grid of 12 train images
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for idx, ax in enumerate(axes.flat):
        row = train[idx]
        arr = np.array(row[img_cols[0]])
        if arr.ndim == 3:
            ax.imshow(arr[:, :, 0], cmap="gray")
        else:
            ax.imshow(arr, cmap="gray")
        title_col = non_img_cols[0] if non_img_cols else ""
        title_val = str(row[title_col])[:35].replace("\n", " ") if title_col else f"#{idx}"
        ax.set_title(f"#{idx}: {title_val}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    grid_path = out_dir / "train_samples_grid.png"
    plt.savefig(grid_path, dpi=150)
    print(f"\nSaved visual grid to {grid_path.resolve()}")


if __name__ == "__main__":
    main()
