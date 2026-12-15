"""Inspect shift & rotation conventions and z-stacking across 100 clean train samples."""

import numpy as np
import torch
from datasets import load_from_disk
from analyze_physics import parse_answer, SYM_TO_Z
from discover_exact_physics import render_torch, fit_single_sample
from probe_contrast_physics import group_columns, fit_per_column_weights


def main():
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    print("=== Checking rotation & shift pattern across 60 clean samples ===")
    rot_hist = []
    fov_list = []
    shift_frac_list = []
    double_single_stats = []

    count = 0
    for idx in range(len(train)):
        arr = np.array(train[idx]["image"], dtype=np.float64)
        if arr.max() < 150:
            continue
        p = parse_answer(train[idx]["answer"])
        r = fit_single_sample(arr, p)
        rot_hist.append(round(r["rot"], 1))
        fov_list.append(r["fov"])

        # Express (shx, shy) in fractional coordinates of rotated lattice L_rot!
        a, b = p["lengths"][0], p["lengths"][1]
        g = np.deg2rad(p["angles"][2])
        L = np.array([[a, 0.0], [b * np.cos(g), b * np.sin(g)]])
        th = np.deg2rad(r["rot"])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        Lr = L @ R.T
        # Shift of image center (6.4, 6.4) relative to lattice origin
        center_frac = (np.array([6.4, 6.4]) - np.array([r["shx"], r["shy"]])) @ np.linalg.inv(Lr)
        origin_frac = (-np.array([r["shx"], r["shy"]])) @ np.linalg.inv(Lr)
        shift_frac_list.append((idx, p["lengths"][0], p["lengths"][1], p["angles"][2],
                                r["rot"], r["shx"], r["shy"],
                                origin_frac % 1.0, center_frac % 1.0, r["corr"], r["rmse"]))

        # Also check same-element double vs single columns
        cols, amps, bias, recon, rmse_c, corr_c = fit_per_column_weights(
            arr, p, 12.80, r["rot"], r["shx"], r["shy"], r["sigma"]
        )
        singles, doubles = {}, {}
        for c, amp in zip(cols, amps):
            if len(c["atoms"]) == 1:
                el, znum, fz = c["atoms"][0]
                singles.setdefault(el, []).append((amp, znum, fz))
            elif len(c["atoms"]) == 2 and c["atoms"][0][0] == c["atoms"][1][0]:
                el, znum, fz1 = c["atoms"][0]
                fz2 = c["atoms"][1][2]
                dz_A = abs(fz1 - fz2) * p["lengths"][2]
                doubles.setdefault(el, []).append((amp, znum, dz_A, fz1, fz2))
        for el in singles:
            if el in doubles:
                s_amp = np.mean([x[0] for x in singles[el]])
                for d_amp, znum, dz_A, fz1, fz2 in doubles[el]:
                    if s_amp > 20:
                        double_single_stats.append((idx, el, znum, dz_A, d_amp / s_amp, s_amp, d_amp, rmse_c, corr_c))

        count += 1
        if count >= 60:
            break

    print(f"FoV across 60 samples: mean={np.mean(fov_list):.4f}, std={np.std(fov_list):.4f}, med={np.median(fov_list):.4f}")
    # Print rotation distribution rounded to nearest 5 deg
    rot_rounded = [int(round(x / 5.0) * 5) % 180 for x in rot_hist]
    from collections import Counter
    print("Rotation angles (nearest 5 deg):", Counter(rot_rounded).most_common())

    print("\nFirst 20 samples: origin_frac & center_frac (mod 1):")
    for idx, a, b, gam, rot, shx, shy, ofr, cfr, corr, rmse in shift_frac_list[:20]:
        print(f"  #{idx:2d} a={a:4.2f} b={b:4.2f} g={gam:3.0f} rot={rot:6.2f} | sh=({shx:5.2f},{shy:5.2f}) | orig_f=({ofr[0]:.3f},{ofr[1]:.3f}) | ctr_f=({cfr[0]:.3f},{cfr[1]:.3f}) | r={corr:.4f}")

    # Check if any sample has non-crystallographic rotation
    non_std = [(idx, a, b, gam, rot, corr) for idx, a, b, gam, rot, shx, shy, ofr, cfr, corr, rmse in shift_frac_list
               if min(abs((rot % 15.0)), abs(15.0 - (rot % 15.0))) > 1.5]
    print(f"\nNon-multiple-of-15-deg rotations ({len(non_std)}/60):", non_std[:15])

    print(f"\nSame-element double vs single column ratios across 60 samples ({len(double_single_stats)}):")
    for item in double_single_stats:
        print(f"  #{item[0]:2d} {item[1]:2s}(Z={item[2]:2d}) dz={item[3]:.2f} A -> double/single={item[4]:.3f} (s={item[5]:.1f}, d={item[6]:.1f}) rmse={item[7]:.2f} r={item[8]:.4f}")


if __name__ == "__main__":
    main()
