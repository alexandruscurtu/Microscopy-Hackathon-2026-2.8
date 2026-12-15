"""Deep-dive into residuals, element weights, z-height effect, shift rule, and outliers (#8, #25)."""

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_physics import parse_answer, SYM_TO_Z
from discover_exact_physics import render_torch, fit_single_sample


def fit_per_atom_weights(target_np, parsed, fov=12.80, rot_deg=0.0, shx=0.0, shy=0.0, sigma=0.433):
    """Given fixed geometry, fit linear weight for each unique element (or each atom) + bias."""
    target = torch.tensor(target_np, dtype=torch.float32)
    a = torch.tensor(parsed["lengths"][0], dtype=torch.float32)
    b = torch.tensor(parsed["lengths"][1], dtype=torch.float32)
    gamma = torch.tensor(parsed["angles"][2], dtype=torch.float32)

    # Render each atom's basis image separately
    bases = []
    labels = []
    for k, (el, c) in enumerate(parsed["atoms"]):
        fxy = torch.tensor([c[:2]], dtype=torch.float32)
        z1 = torch.tensor([1.0], dtype=torch.float32)
        with torch.no_grad():
            im_k = render_torch(
                a, b, gamma, fxy, z1,
                torch.tensor(fov), torch.tensor(rot_deg),
                torch.tensor(shx), torch.tensor(shy),
                torch.tensor(sigma), torch.tensor(1.0),
                flip_y=True,
            ).numpy()
        bases.append(im_k.ravel())
        labels.append((el, SYM_TO_Z[el], c[0], c[1], c[2]))

    # Group by element
    uniq_els = sorted(set(el for el, _ in parsed["atoms"]))
    X_cols = []
    for el in uniq_els:
        col = np.zeros_like(bases[0])
        for b_im, (bel, *_) in zip(bases, labels):
            if bel == el:
                col += b_im
        X_cols.append(col)
    X_cols.append(np.ones_like(bases[0]))
    X = np.stack(X_cols, axis=1)
    coef, *_ = np.linalg.lstsq(X, target_np.ravel(), rcond=None)
    recon = (X @ coef).reshape(256, 256)
    rmse = float(np.sqrt(np.mean((recon - target_np) ** 2)))
    corr = float(np.corrcoef(recon.ravel(), target_np.ravel())[0, 1])
    return dict(zip(uniq_els, coef[:-1])), float(coef[-1]), recon, rmse, corr


def main():
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    # Inspect interesting samples: #0, #1, #4, #8, #12, #25
    inspect_ids = [0, 1, 4, 8, 12, 25]
    fig, axes = plt.subplots(len(inspect_ids), 4, figsize=(14, 3.2 * len(inspect_ids)))

    for row_i, idx in enumerate(inspect_ids):
        arr = np.array(train[idx]["image"], dtype=np.float64)
        p = parse_answer(train[idx]["answer"])
        r = fit_single_sample(arr, p)
        # Try ALL 24 rotations (step 15) and both flip_y=True/False for #8 and #25
        el_w, bias, recon, rmse_el, corr_el = fit_per_atom_weights(
            arr, p, fov=r["fov"], rot_deg=r["rot"], shx=r["shx"], shy=r["shy"], sigma=r["sigma"]
        )
        print(f"\n=== Sample #{idx} ({train[idx]['id']}) ===")
        print(f"  L={p['lengths']} ang={p['angles']}")
        print(f"  atoms={p['atoms']}")
        print(f"  fit: fov={r['fov']:.3f} rot={r['rot']:.2f} sh=({r['shx']:.3f},{r['shy']:.3f}) sig={r['sigma']:.3f} zpow={r['z_pow']:.2f} rmse={r['rmse']:.2f} corr={r['corr']:.4f}")
        print(f"  per-element weights: { {k: round(float(v), 2) for k, v in el_w.items()} } bias={bias:.2f} -> rmse={rmse_el:.2f} corr={corr_el:.4f}")
        # Check radial profile of residuals and power spectrum of residual
        resid = arr - recon
        dx_c = np.corrcoef(resid[:, :-1].ravel(), resid[:, 1:].ravel())[0, 1]
        dy_c = np.corrcoef(resid[:-1, :].ravel(), resid[1:, :].ravel())[0, 1]
        print(f"  residual: mean={resid.mean():.2f} std={resid.std():.2f} dx_corr={dx_c:.3f} dy_corr={dy_c:.3f}")

        # Plot Target, Recon, Residual, 1D slice
        axes[row_i, 0].imshow(arr, cmap="gray", vmin=0, vmax=255)
        axes[row_i, 0].set_title(f"#{idx} Target ({train[idx]['id'].split('-')[0]})", fontsize=9)
        axes[row_i, 1].imshow(recon, cmap="gray", vmin=0, vmax=255)
        axes[row_i, 1].set_title(f"El-fit RMSE={rmse_el:.2f} r={corr_el:.4f}", fontsize=9)
        vmax_r = max(30.0, float(np.percentile(np.abs(resid), 99)))
        axes[row_i, 2].imshow(resid, cmap="RdBu_r", vmin=-vmax_r, vmax=vmax_r)
        axes[row_i, 2].set_title(f"Residual (std={resid.std():.2f})", fontsize=9)
        # Find row of brightest pixel in target
        by, bx = np.unravel_index(np.argmax(recon), recon.shape)
        axes[row_i, 3].plot(arr[by, :], label="target", alpha=0.8, lw=1)
        axes[row_i, 3].plot(recon[by, :], label="gaussian", lw=1.2)
        axes[row_i, 3].set_title(f"Row y={by} profile", fontsize=9)
        axes[row_i, 3].legend(fontsize=7)
        for c in range(3):
            axes[row_i, c].axis("off")

    plt.tight_layout()
    out_path = Path("outputs/physics_residuals.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved diagnostic plot to {out_path.resolve()}")

    # Also test #25 with ALL angles step 5 deg and flip_y=False/True to see why #25 had rmse=22.69!
    print("\n=== Checking #25 closely (both chiralities/flips & angles) ===")
    arr25 = np.array(train[25]["image"], dtype=np.float64)
    p25 = parse_answer(train[25]["answer"])
    print("  #25 answer:", repr(train[25]["answer"]))
    # Check pixel intensity histogram of #25
    print("  #25 stats: min=", arr25.min(), "max=", arr25.max(), "mean=", arr25.mean(), "std=", arr25.std(),
          "pct=", np.percentile(arr25, [1, 5, 25, 50, 75, 95, 99]))


if __name__ == "__main__":
    main()
