"""Probe exact contrast scaling (Z, stacking, z-depth), PSF radial profile, and shift/rot rules."""

import numpy as np
import torch
from datasets import load_from_disk
from analyze_physics import parse_answer, SYM_TO_Z
from discover_exact_physics import render_torch, fit_single_sample


def group_columns(atoms, tol=0.04):
    """Group atoms that share nearly identical (x, y) fractional coordinates."""
    cols = []
    for el, c in atoms:
        fx, fy, fz = c[0] % 1.0, c[1] % 1.0, c[2]
        placed = False
        for col in cols:
            dx = abs(fx - col["fx"])
            dx = min(dx, 1.0 - dx)
            dy = abs(fy - col["fy"])
            dy = min(dy, 1.0 - dy)
            if dx < tol and dy < tol:
                col["atoms"].append((el, SYM_TO_Z[el], fz))
                placed = True
                break
        if not placed:
            cols.append({"fx": fx, "fy": fy, "atoms": [(el, SYM_TO_Z[el], fz)]})
    return cols


def fit_per_column_weights(target_np, parsed, fov, rot_deg, shx, shy, sigma):
    """Fit one linear amplitude per unique (x,y) column + constant bias."""
    cols = group_columns(parsed["atoms"])
    a = torch.tensor(parsed["lengths"][0], dtype=torch.float32)
    b = torch.tensor(parsed["lengths"][1], dtype=torch.float32)
    gamma = torch.tensor(parsed["angles"][2], dtype=torch.float32)

    X_cols = []
    for col in cols:
        fxy = torch.tensor([[col["fx"], col["fy"]]], dtype=torch.float32)
        z1 = torch.tensor([1.0], dtype=torch.float32)
        with torch.no_grad():
            im = render_torch(
                a, b, gamma, fxy, z1,
                torch.tensor(fov), torch.tensor(rot_deg),
                torch.tensor(shx), torch.tensor(shy),
                torch.tensor(sigma), torch.tensor(1.0),
                flip_y=True,
            ).numpy()
        X_cols.append(im.ravel())
    X_cols.append(np.ones(256 * 256, dtype=np.float64))
    X = np.stack(X_cols, axis=1)
    coef, *_ = np.linalg.lstsq(X, target_np.ravel(), rcond=None)
    recon = (X @ coef).reshape(256, 256)
    rmse = float(np.sqrt(np.mean((recon - target_np) ** 2)))
    corr = float(np.corrcoef(recon.ravel(), target_np.ravel())[0, 1])
    return cols, coef[:-1], float(coef[-1]), recon, rmse, corr


def main():
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    print("=== Per-column amplitudes on interesting stacked & unstacked crystals ===")
    # Check samples with stacked atoms & single atoms
    ratios_same_el_double = []  # (double_amp / single_amp, el, Z, dz_A, c_A)
    single_pairs = []  # (Z1, Z2, amp1/amp2)
    radial_r = []
    radial_val = []

    for idx in [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 17, 18, 20, 22, 23, 25, 26, 28, 29, 31, 32, 33, 34, 35, 36, 37, 38, 39]:
        arr = np.array(train[idx]["image"], dtype=np.float64)
        if arr.max() < 150:
            continue
        p = parse_answer(train[idx]["answer"])
        r = fit_single_sample(arr, p)
        cols, amps, bias, recon, rmse, corr = fit_per_column_weights(
            arr, p, 12.80, r["rot"], r["shx"], r["shy"], r["sigma"]
        )
        max_amp = max(amps) if len(amps) > 0 else 1.0
        # Print details for stacked cases and first 15
        has_stack = any(len(c["atoms"]) > 1 for c in cols)
        if idx in [0, 1, 2, 4, 8, 9, 12, 25] or (has_stack and len(cols) <= 4):
            col_desc = []
            for c, amp in zip(cols, amps):
                alist = "+".join(f"{el}(z={fz:.2f})" for el, znum, fz in c["atoms"])
                col_desc.append(f"[{alist} -> {amp:6.1f} ({amp/max_amp:.3f})]")
            print(f"#{idx:2d} {train[idx]['id'].split('-')[0]:12s} c={p['lengths'][2]:5.2f} rmse={rmse:5.2f} r={corr:.4f} bias={bias:5.1f} | " + "  ".join(col_desc))

        # Check double vs single of SAME element
        singles_by_el = {}
        doubles_by_el = {}
        for c, amp in zip(cols, amps):
            if len(c["atoms"]) == 1:
                el, znum, fz = c["atoms"][0]
                singles_by_el.setdefault(el, []).append((amp, znum, fz))
            elif len(c["atoms"]) == 2 and c["atoms"][0][0] == c["atoms"][1][0]:
                el = c["atoms"][0][0]
                znum = c["atoms"][0][1]
                dz_A = abs(c["atoms"][0][2] - c["atoms"][1][2]) * p["lengths"][2]
                doubles_by_el.setdefault(el, []).append((amp, znum, dz_A))
        for el in singles_by_el:
            if el in doubles_by_el:
                s_amp = np.mean([x[0] for x in singles_by_el[el]])
                for d_amp, znum, dz_A in doubles_by_el[el]:
                    if s_amp > 20:
                        ratios_same_el_double.append((idx, el, znum, dz_A, d_amp / s_amp, s_amp, d_amp))

        # Check pairs of distinct single-atom columns
        s_cols = [(c["atoms"][0][1], amp, c["atoms"][0][0]) for c, amp in zip(cols, amps) if len(c["atoms"]) == 1 and amp > 15]
        for i1 in range(len(s_cols)):
            for i2 in range(i1 + 1, len(s_cols)):
                z1, a1, e1 = s_cols[i1]
                z2, a2, e2 = s_cols[i2]
                if z1 != z2:
                    if z1 < z2:
                        z1, z2, a1, a2, e1, e2 = z2, z1, a2, a1, e2, e1
                    p_eff = np.log(a1 / a2) / np.log(z1 / z2)
                    single_pairs.append((idx, e1, z1, e2, z2, a1 / a2, p_eff))

    print("\n=== Double vs Single column ratio (SAME element!) ===")
    for item in ratios_same_el_double:
        print(f"  #{item[0]:2d} {item[1]:2s} (Z={item[2]:2d}) dz={item[3]:.2f} A -> double/single = {item[4]:.3f} (single={item[5]:.1f}, double={item[6]:.1f})")

    print("\n=== Distinct Single-Atom Column Z-Contrast Exponent (log(A1/A2)/log(Z1/Z2)) ===")
    seen = set()
    p_effs = []
    for idx, e1, z1, e2, z2, ratio, p_eff in single_pairs:
        key = (idx, e1, e2)
        if key in seen:
            continue
        seen.add(key)
        p_effs.append(p_eff)
        print(f"  #{idx:2d} {e1:2s}(Z={z1:2d}) / {e2:2s}(Z={z2:2d}): amp_ratio={ratio:5.3f} -> Z^{p_eff:.2f}")
    if p_effs:
        print(f"  Median Z-exponent (single-atom cols): {np.median(p_effs):.3f}, mean={np.mean(p_effs):.3f}")

    # Also test 2-Gaussian / generalized Gaussian PSF fit on sample #4 (F2Ir2: virtually pure isolated Ir atoms!)
    print("\n=== Exact PSF Shape on Sample #4 (F2Ir2: isolated Ir atoms on 3.5A grid) ===")
    arr4 = np.array(train[4]["image"], dtype=np.float64)
    p4 = parse_answer(train[4]["answer"])
    r4 = fit_single_sample(arr4, p4)
    # Test generalized Gaussian exp(-(r/s)^beta) and 2-Gaussian mix
    a4 = torch.tensor(p4["lengths"][0], dtype=torch.float32)
    b4 = torch.tensor(p4["lengths"][1], dtype=torch.float32)
    g4 = torch.tensor(p4["angles"][2], dtype=torch.float32)
    # Only Ir atoms (F is negligible)
    ir_xy = torch.tensor([c[:2] for el, c in p4["atoms"] if el == "Ir"], dtype=torch.float32)
    fov_f = 12.80
    L = torch.tensor([[3.5, 0.0], [0.0, 3.5]], dtype=torch.float32)
    th = torch.deg2rad(torch.tensor(r4["rot"], dtype=torch.float32))
    R = torch.tensor([[torch.cos(th), -torch.sin(th)], [torch.sin(th), torch.cos(th)]])
    Lr = L @ R.T
    n1, n2 = torch.meshgrid(torch.arange(-5, 6, dtype=torch.float32), torch.arange(-5, 6, dtype=torch.float32), indexing="ij")
    shifts = torch.stack([n1.reshape(-1), n2.reshape(-1)], dim=-1) @ Lr
    pts = (shifts[:, None, :] + (ir_xy @ Lr)[None, :, :]).reshape(-1, 2) + torch.tensor([r4["shx"], r4["shy"]])
    gx = (torch.arange(256, dtype=torch.float32) + 0.5) / 256.0 * fov_f
    gy = gx.flip(0)
    # Compute distance to nearest Ir atom for every pixel
    XX, YY = torch.meshgrid(gx, gy, indexing="xy")
    d2 = (XX[:, :, None] - pts[None, None, :, 0]) ** 2 + (YY[:, :, None] - pts[None, None, :, 1]) ** 2
    r_min = torch.sqrt(d2.min(dim=-1).values).numpy()
    # Bin radial intensity profile
    bins = np.linspace(0.0, 1.4, 29)
    print("  r (A)   | mean_I  | std_I  | gauss(s=0.423)")
    for bi in range(len(bins) - 1):
        m = (r_min >= bins[bi]) & (r_min < bins[bi + 1])
        if m.sum() > 20:
            rm = 0.5 * (bins[bi] + bins[bi + 1])
            gval = 18.8 + 205.0 * np.exp(-rm ** 2 / (2 * 0.423 ** 2))
            print(f"  {rm:6.3f}  | {arr4[m].mean():7.2f} | {arr4[m].std():6.2f} | {gval:7.2f}")


if __name__ == "__main__":
    main()
