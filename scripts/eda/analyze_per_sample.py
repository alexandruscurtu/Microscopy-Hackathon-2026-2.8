"""Analyze per-sample FoV, rotation, shift, sigma, and Z-contrast on first 30 clean train samples."""

import numpy as np
from datasets import load_from_disk
from analyze_physics import parse_answer, lattice_matrix_2d, SYM_TO_Z, phase_corr_shift, pearson_corr


def render_rot_gaussian(parsed, fov_A: float, rot_deg: float, sigma_A: float = 0.45,
                        z_pow: float = 1.7, flip_y: bool = True, swap_xy: bool = True,
                        img_size: int = 256) -> np.ndarray:
    a, b, _ = parsed["lengths"]
    _, _, gamma = parsed["angles"]
    L = lattice_matrix_2d(a, b, gamma)
    if swap_xy:
        L = L[:, ::-1]
    th = np.deg2rad(rot_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    L = L @ R.T

    coords_1d = (np.arange(img_size) + 0.5) / img_size * fov_A
    gx_1d = coords_1d
    gy_1d = coords_1d[::-1] if flip_y else coords_1d

    pad = 4.0 * sigma_A + fov_A * 0.25
    corners = np.array([
        [gx_1d.min() - pad, gy_1d.min() - pad],
        [gx_1d.max() + pad, gy_1d.min() - pad],
        [gx_1d.min() - pad, gy_1d.max() + pad],
        [gx_1d.max() + pad, gy_1d.max() + pad],
    ])
    frac_corners = corners @ np.linalg.inv(L)
    n_min = np.floor(frac_corners.min(axis=0)).astype(int) - 1
    n_max = np.ceil(frac_corners.max(axis=0)).astype(int) + 1

    N1, N2 = np.meshgrid(np.arange(n_min[0], n_max[0] + 1),
                         np.arange(n_min[1], n_max[1] + 1), indexing="ij")
    shifts = np.stack([N1.ravel(), N2.ravel()], axis=-1) @ L

    xmin, xmax = gx_1d.min() - 4 * sigma_A, gx_1d.max() + 4 * sigma_A
    ymin, ymax = gy_1d.min() - 4 * sigma_A, gy_1d.max() + 4 * sigma_A

    img = np.zeros((img_size, img_size), dtype=np.float64)
    inv_2s2 = 1.0 / (2.0 * sigma_A * sigma_A)
    for el, fcoord in parsed["atoms"]:
        w = float(SYM_TO_Z[el]) ** z_pow
        base = np.array(fcoord[:2]) @ L
        pts = shifts + base
        mask = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        for x0, y0 in pts[mask]:
            dx2 = (gx_1d - x0) ** 2
            dy2 = (gy_1d - y0) ** 2
            img += w * np.outer(np.exp(-dy2 * inv_2s2), np.exp(-dx2 * inv_2s2))
    return img


def main() -> None:
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    # First print full parsed info of samples 0..11
    print("=== Samples 0..11 details ===")
    for i in range(12):
        row = train[i]
        p = parse_answer(row["answer"])
        arr = np.array(row["image"], dtype=np.float64)
        atoms_str = ", ".join(f"{el}({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})" for el, c in p["atoms"])
        print(f"#{i:2d} {row['id']:34s} max={arr.max():3.0f} L={np.round(p['lengths'],2)} g={p['angles'][2]:.0f} | {atoms_str}")

    print("\n=== Per-sample search over FoV (7..20 A) and rotation (0, 30, 45, 60, 90, ..., 165) ===")
    for i in range(15):
        row = train[i]
        arr = np.array(row["image"], dtype=np.float64)
        if arr.max() < 150:
            print(f"#{i:2d} SKIP (dark max={arr.max():.0f})")
            continue
        p = parse_answer(row["answer"])
        best = (-1.0, None)
        # First check fixed rot=0 across wide FoV range
        best_r0 = (-1.0, None)
        for fov in np.linspace(7.0, 22.0, 61):  # 0.25 A step
            pred = render_rot_gaussian(p, fov, 0.0, flip_y=True, swap_xy=True)
            cc, sh = phase_corr_shift(arr, pred)
            if cc > best_r0[0]:
                best_r0 = (cc, (fov, 0.0, sh))
        # Also check flip_y=False/True, swap_xy=False/True and angles 0..180 step 15 at fov around best and 12.8
        for fov in sorted(set([round(best_r0[1][0], 2), 10.0, 11.0, 12.0, 12.5, 12.8, 13.0, 14.0, 15.0, 16.0])):
            for rot in range(0, 180, 15):
                pred = render_rot_gaussian(p, fov, float(rot), flip_y=True, swap_xy=True)
                cc, sh = phase_corr_shift(arr, pred)
                if cc > best[0]:
                    best = (cc, (fov, rot, sh, True, True))
        # Also test non-swapped (a along x) at best_r0 fov & 12.8 & 10.0
        for fov in [10.0, 12.5, 12.8, 15.0, round(best_r0[1][0], 2)]:
            for rot in [0, 30, 45, 60, 90, 120, 150]:
                pred = render_rot_gaussian(p, fov, float(rot), flip_y=True, swap_xy=False)
                cc, sh = phase_corr_shift(arr, pred)
                if cc > best[0]:
                    best = (cc, (fov, rot, sh, True, False))
        print(f"#{i:2d} a={p['lengths'][0]:.2f} b={p['lengths'][1]:.2f} g={p['angles'][2]:3.0f} | rot0: cc={best_r0[0]:.4f} fov={best_r0[1][0]:5.2f} sh={best_r0[1][2]} | best: cc={best[0]:.4f} fov={best[1][0]:5.2f} rot={best[1][1]:3d} sh={best[1][2]} swap={best[1][4]}")


if __name__ == "__main__":
    main()
