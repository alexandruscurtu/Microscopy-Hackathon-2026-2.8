"""Analyze crystal structure distributions and STEM imaging physics strictly on the train split."""

import re
from collections import Counter
from pathlib import Path
import numpy as np
from datasets import load_from_disk

# Periodic table atomic numbers
ELEMENTS = [
    "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",
]
SYM_TO_Z = {sym: z for z, sym in enumerate(ELEMENTS) if sym}


def parse_answer(text: str):
    """Parse MicroscopyGPT answer string into lattice, angles, atoms, miller index."""
    miller_match = re.search(r"The miller index is \(([^)]+)\)", text)
    miller = tuple(int(x) for x in miller_match.group(1).split()) if miller_match else None
    struct_part = text[:miller_match.start()] if miller_match else text
    struct_part = struct_part.strip().rstrip(".")
    lines = [ln.strip() for ln in struct_part.splitlines() if ln.strip()]
    if len(lines) < 3:
        return None
    lengths = [float(x) for x in lines[0].split()]
    angles = [float(x) for x in lines[1].split()]
    if len(lengths) != 3 or len(angles) != 3:
        return None
    atoms = []
    for ln in lines[2:]:
        parts = ln.split()
        if len(parts) != 4:
            return None
        el = parts[0]
        coords = [float(parts[1]), float(parts[2]), float(parts[3])]
        atoms.append((el, coords))
    return {
        "lengths": np.array(lengths, dtype=np.float64),
        "angles": np.array(angles, dtype=np.float64),
        "atoms": atoms,
        "miller": miller,
    }


def lattice_matrix_2d(a: float, b: float, gamma_deg: float) -> np.ndarray:
    """2x2 matrix whose rows are lattice vectors a_vec, b_vec in Angstroms."""
    g = np.deg2rad(gamma_deg)
    return np.array([
        [a, 0.0],
        [b * np.cos(g), b * np.sin(g)],
    ], dtype=np.float64)


def render_test_gaussian(parsed, fov_A: float, sigma_A: float, z_pow: float,
                         origin_mode: str, flip_y: bool, swap_xy: bool,
                         shift_A=(0.0, 0.0), img_size: int = 256) -> np.ndarray:
    """Render periodic 2D Gaussian Z-contrast image for hypothesis testing."""
    a, b, _ = parsed["lengths"]
    _, _, gamma = parsed["angles"]
    L = lattice_matrix_2d(a, b, gamma)  # rows: a_vec, b_vec
    if swap_xy:
        L = L[:, ::-1]

    # Pixel coordinates in Angstroms
    coords_1d = (np.arange(img_size) + 0.5) / img_size * fov_A
    if origin_mode == "center":
        coords_1d = coords_1d - fov_A / 2.0
    elif origin_mode == "zero":
        pass
    elif origin_mode == "zero_edge":
        coords_1d = np.linspace(0.0, fov_A, img_size, endpoint=False)

    gx, gy = np.meshgrid(coords_1d, coords_1d)
    if flip_y:
        gy = gy[::-1, :]

    # Determine supercell range needed to cover [min-3*sigma, max+3*sigma]
    pad = 4.0 * sigma_A + fov_A * 0.2
    corners = np.array([
        [gx.min() - pad, gy.min() - pad],
        [gx.max() + pad, gy.min() - pad],
        [gx.min() - pad, gy.max() + pad],
        [gx.max() + pad, gy.max() + pad],
    ])
    L_inv = np.linalg.inv(L)
    frac_corners = (corners - np.array(shift_A)) @ L_inv
    n_min = np.floor(frac_corners.min(axis=0)).astype(int) - 1
    n_max = np.ceil(frac_corners.max(axis=0)).astype(int) + 1

    # Gather all replicated atom positions inside padded box
    xs, ys, ws = [], [], []
    n1_range = np.arange(n_min[0], n_max[0] + 1)
    n2_range = np.arange(n_min[1], n_max[1] + 1)
    N1, N2 = np.meshgrid(n1_range, n2_range, indexing="ij")
    shifts = np.stack([N1.ravel(), N2.ravel()], axis=-1) @ L  # (M, 2)

    xmin, xmax = gx.min() - 4 * sigma_A, gx.max() + 4 * sigma_A
    ymin, ymax = gy.min() - 4 * sigma_A, gy.max() + 4 * sigma_A

    for el, fcoord in parsed["atoms"]:
        z_num = SYM_TO_Z[el]
        base = np.array(fcoord[:2]) @ L + np.array(shift_A)
        pts = shifts + base
        mask = (pts[:, 0] >= xmin) & (pts[:, 0] <= xmax) & (pts[:, 1] >= ymin) & (pts[:, 1] <= ymax)
        pts = pts[mask]
        if len(pts) > 0:
            xs.append(pts[:, 0])
            ys.append(pts[:, 1])
            ws.append(np.full(len(pts), float(z_num) ** z_pow))

    img = np.zeros((img_size, img_size), dtype=np.float64)
    if not xs:
        return img
    xs = np.concatenate(xs)
    ys = np.concatenate(ys)
    ws = np.concatenate(ws)

    inv_2s2 = 1.0 / (2.0 * sigma_A * sigma_A)
    # Vectorized over atoms (small count, ~20-100 atoms in 10-20A window)
    for x0, y0, w in zip(xs, ys, ws):
        dx2 = (gx[0, :] - x0) ** 2
        dy2 = (gy[:, 0] - y0) ** 2
        img += w * np.outer(np.exp(-dy2 * inv_2s2), np.exp(-dx2 * inv_2s2))
    return img


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = np.linalg.norm(a0) * np.linalg.norm(b0)
    return float(np.sum(a0 * b0) / denom) if denom > 1e-12 else 0.0


def phase_corr_shift(target: np.ndarray, pred: np.ndarray):
    """Return max normalized cross-correlation over all cyclic pixel shifts + (dy, dx)."""
    t = target - target.mean()
    p = pred - pred.mean()
    denom = np.linalg.norm(t) * np.linalg.norm(p)
    if denom < 1e-12:
        return 0.0, (0, 0)
    Ft = np.fft.rfft2(t)
    Fp = np.fft.rfft2(p)
    cc = np.fft.irfft2(Ft * np.conj(Fp), s=t.shape) / denom
    idx = np.unravel_index(np.argmax(cc), cc.shape)
    H, W = t.shape
    dy = idx[0] if idx[0] <= H // 2 else idx[0] - H
    dx = idx[1] if idx[1] <= W // 2 else idx[1] - W
    return float(cc[idx]), (int(dy), int(dx))


def main() -> None:
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]
    print(f"Analyzing {len(train)} train samples...")

    parsed_list = []
    parse_failures = 0
    millers = Counter()
    elements = Counter()
    natoms_list = []
    lengths_all = []
    angles_all = []
    img_maxes = []
    img_means = []
    img_stds = []
    id_suffixes = Counter()

    for i in range(len(train)):
        row = train[i]
        p = parse_answer(row["answer"])
        if p is None:
            parse_failures += 1
            parsed_list.append(None)
            continue
        parsed_list.append(p)
        millers[p["miller"]] += 1
        natoms_list.append(len(p["atoms"]))
        lengths_all.append(p["lengths"])
        angles_all.append(p["angles"])
        for el, _ in p["atoms"]:
            elements[el] += 1
        id_parts = row["id"].split("_")
        id_suffixes["_".join(id_parts[1:]) if len(id_parts) > 1 else "none"] += 1

        arr = np.array(row["image"], dtype=np.float64)
        img_maxes.append(arr.max())
        img_means.append(arr.mean())
        img_stds.append(arr.std())

    lengths_all = np.array(lengths_all)
    angles_all = np.array(angles_all)
    img_maxes = np.array(img_maxes)
    img_means = np.array(img_means)
    img_stds = np.array(img_stds)

    print(f"Parse failures: {parse_failures}/{len(train)}")
    print(f"Miller indices: {millers.most_common(10)}")
    print(f"ID suffixes: {id_suffixes.most_common(10)}")
    print(f"Unique elements ({len(elements)}): {sorted(elements.keys())}")
    print(f"Num atoms/cell: min={min(natoms_list)}, max={max(natoms_list)}, median={np.median(natoms_list):.1f}, p95={np.percentile(natoms_list, 95):.1f}")
    for j, name in enumerate(["a", "b", "c"]):
        v = lengths_all[:, j]
        print(f"  {name}: min={v.min():.3f}, p5={np.percentile(v,5):.3f}, med={np.median(v):.3f}, p95={np.percentile(v,95):.3f}, max={v.max():.3f}")
    for j, name in enumerate(["alpha", "beta", "gamma"]):
        v = angles_all[:, j]
        print(f"  {name}: min={v.min():.2f}, p5={np.percentile(v,5):.2f}, med={np.median(v):.2f}, p95={np.percentile(v,95):.2f}, max={v.max():.2f}")

    # Inspect dark / noisy images
    low_max_idx = np.where(img_maxes < 150)[0]
    print(f"\nImages with max < 150: {len(low_max_idx)}/{len(train)}")
    print(f"Images with max < 200: {int(np.sum(img_maxes < 200))}/{len(train)}")
    print(f"Images with max >= 230: {int(np.sum(img_maxes >= 230))}/{len(train)}")
    if len(low_max_idx) > 0:
        print("First 10 low-max samples:")
        for idx in low_max_idx[:10]:
            p = parsed_list[idx]
            print(f"  idx={idx} id={train[int(idx)]['id']} max={img_maxes[idx]:.1f} std={img_stds[idx]:.2f} L={np.round(p['lengths'],2)} ang={np.round(p['angles'],1)} natoms={len(p['atoms'])}")

    # Compare lengths of low-max vs normal images
    if len(low_max_idx) > 0:
        normal_mask = img_maxes >= 150
        print(f"  Low-max a range: [{lengths_all[~normal_mask, 0].min():.2f}, {lengths_all[~normal_mask, 0].max():.2f}], b range: [{lengths_all[~normal_mask, 1].min():.2f}, {lengths_all[~normal_mask, 1].max():.2f}], max(a,b) min={np.maximum(lengths_all[~normal_mask,0], lengths_all[~normal_mask,1]).min():.2f}")
        print(f"  Normal  a range: [{lengths_all[normal_mask, 0].min():.2f}, {lengths_all[normal_mask, 0].max():.2f}], b range: [{lengths_all[normal_mask, 1].min():.2f}, {lengths_all[normal_mask, 1].max():.2f}]")

    # ==========================================================
    # STEP 2: Discover exact Field-of-View, orientation & origin
    # ==========================================================
    print("\n--- Discovering Field of View (FoV), orientation, and origin ---")
    test_indices = [i for i in range(40) if img_maxes[i] >= 200][:15]
    # Coarse grid search over FoV and orientation on first 5 clean samples
    sample_imgs = [np.array(train[i]["image"], dtype=np.float64) for i in test_indices]
    sample_parsed = [parsed_list[i] for i in test_indices]

    best_cfg = None
    best_cc = -1.0
    for fov in np.linspace(8.0, 25.0, 35):  # step 0.5 A
        for flip_y in [False, True]:
            for swap_xy in [False, True]:
                ccs = []
                for im, p in zip(sample_imgs[:5], sample_parsed[:5]):
                    pred = render_test_gaussian(p, fov, sigma_A=0.45, z_pow=1.7,
                                                origin_mode="zero", flip_y=flip_y, swap_xy=swap_xy)
                    cc, _ = phase_corr_shift(im, pred)
                    ccs.append(cc)
                mean_cc = float(np.mean(ccs))
                if mean_cc > best_cc:
                    best_cc = mean_cc
                    best_cfg = (fov, flip_y, swap_xy)
    print(f"Coarse best (shift-invariant): fov={best_cfg[0]:.2f} A, flip_y={best_cfg[1]}, swap_xy={best_cfg[2]}, mean_cc={best_cc:.4f}")

    # Fine search around best FoV + sigma + origin_mode (NO shift vs WITH shift)
    fov0, flip_y0, swap_xy0 = best_cfg
    for fov in np.linspace(fov0 - 1.5, fov0 + 1.5, 61):
        ccs_shift = []
        ccs_zero = []
        ccs_center = []
        for im, p in zip(sample_imgs[:10], sample_parsed[:10]):
            pred0 = render_test_gaussian(p, fov, sigma_A=0.45, z_pow=1.7,
                                         origin_mode="zero", flip_y=flip_y0, swap_xy=swap_xy0)
            cc_s, _ = phase_corr_shift(im, pred0)
            ccs_shift.append(cc_s)
            ccs_zero.append(pearson_corr(im, pred0))
            predc = render_test_gaussian(p, fov, sigma_A=0.45, z_pow=1.7,
                                         origin_mode="center", flip_y=flip_y0, swap_xy=swap_xy0)
            ccs_center.append(pearson_corr(im, predc))
        if np.mean(ccs_shift) > best_cc - 0.01:
            print(f"  fov={fov:6.3f} A | shift_cc={np.mean(ccs_shift):.5f} | zero_cc={np.mean(ccs_zero):.5f} | center_cc={np.mean(ccs_center):.5f}")

    # Check exact shift per sample at the refined FoV
    best_fov = fov0
    best_s = -1.0
    for fov in np.linspace(fov0 - 1.5, fov0 + 1.5, 61):
        ccs_shift = [phase_corr_shift(im, render_test_gaussian(p, fov, 0.45, 1.7, "zero", flip_y0, swap_xy0))[0]
                     for im, p in zip(sample_imgs[:10], sample_parsed[:10])]
        m = float(np.mean(ccs_shift))
        if m > best_s:
            best_s = m
            best_fov = fov

    print(f"\nRefined best FoV={best_fov:.4f} A (shift-invariant cc={best_s:.5f})")
    print("Checking all 4 (flip_y, swap_xy) combos and per-sample shifts at best FoV:")
    for flip_y in [False, True]:
        for swap_xy in [False, True]:
            shifts = []
            ccs_s, ccs_0, ccs_c = [], [], []
            for idx, im, p in zip(test_indices, sample_imgs, sample_parsed):
                pred0 = render_test_gaussian(p, best_fov, 0.45, 1.7, "zero", flip_y, swap_xy)
                predc = render_test_gaussian(p, best_fov, 0.45, 1.7, "center", flip_y, swap_xy)
                cc_s, sh = phase_corr_shift(im, pred0)
                ccs_s.append(cc_s)
                ccs_0.append(pearson_corr(im, pred0))
                ccs_c.append(pearson_corr(im, predc))
                shifts.append((idx, sh, cc_s, pearson_corr(im, pred0), pearson_corr(im, predc)))
            print(f"  flip_y={str(flip_y):5s} swap_xy={str(swap_xy):5s} | shift_cc={np.mean(ccs_s):.4f} | zero_cc={np.mean(ccs_0):.4f} | center_cc={np.mean(ccs_c):.4f}")
            if flip_y == flip_y0 and swap_xy == swap_xy0:
                for idx, sh, cc_s, cc_0, cc_c in shifts[:10]:
                    p = parsed_list[idx]
                    print(f"    sample #{idx:2d} (L={p['lengths'][0]:.2f},{p['lengths'][1]:.2f} g={p['angles'][2]:.0f}): shift(dy,dx)={sh} shift_cc={cc_s:.4f} zero_cc={cc_0:.4f} center_cc={cc_c:.4f}")


if __name__ == "__main__":
    main()
