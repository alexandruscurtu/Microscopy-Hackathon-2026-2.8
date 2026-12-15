"""Find all same-element double-vs-single columns and clean single-atom Z ratios across train split."""

import numpy as np
import torch
from datasets import load_from_disk
from analyze_physics import parse_answer, SYM_TO_Z
from discover_exact_physics import render_torch, fit_single_sample
from probe_contrast_physics import group_columns, fit_per_column_weights


def main():
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    # Find indices that have BOTH a single-atom column and a multi-atom column of the SAME element
    same_el_candidates = []
    # Also find simple 2-column or 3-column crystals with ONLY single-atom columns (to measure exact f(Z))
    clean_single_candidates = []
    # Also check how many samples have a stacked pair of 2 identical atoms vs 1 other atom
    tmd_like = []  # e.g. MX2 where M is 1 atom and X+X is 2 atoms stacked!

    for i in range(len(train)):
        p = parse_answer(train[i]["answer"])
        cols = group_columns(p["atoms"])
        singles = set()
        doubles = set()
        for c in cols:
            if len(c["atoms"]) == 1:
                singles.add(c["atoms"][0][0])
            elif len(c["atoms"]) == 2 and c["atoms"][0][0] == c["atoms"][1][0]:
                doubles.add(c["atoms"][0][0])
        if singles & doubles:
            same_el_candidates.append(i)
        if all(len(c["atoms"]) == 1 for c in cols) and len(set(c["atoms"][0][0] for c in cols)) == 2 and len(cols) <= 6:
            clean_single_candidates.append(i)
        if len(cols) == 2 and len(cols[0]["atoms"]) == 1 and len(cols[1]["atoms"]) == 2 and cols[1]["atoms"][0][0] == cols[1]["atoms"][1][0]:
            tmd_like.append(i)
        elif len(cols) == 2 and len(cols[1]["atoms"]) == 1 and len(cols[0]["atoms"]) == 2 and cols[0]["atoms"][0][0] == cols[0]["atoms"][1][0]:
            tmd_like.append(i)

    print(f"Found {len(same_el_candidates)} samples with same-element single & double columns")
    print(f"Found {len(clean_single_candidates)} clean binary single-atom-column samples")
    print(f"Found {len(tmd_like)} 2-column MX2-like (1 M vs stacked 2 X) samples")

    print("\n=== 1. Same-Element Double vs Single Column Ratios (up to 25 samples) ===")
    for idx in same_el_candidates[:25]:
        arr = np.array(train[idx]["image"], dtype=np.float64)
        if arr.max() < 150:
            continue
        p = parse_answer(train[idx]["answer"])
        r = fit_single_sample(arr, p)
        cols, amps, bias, recon, rmse, corr = fit_per_column_weights(
            arr, p, 12.80, r["rot"], r["shx"], r["shy"], r["sigma"]
        )
        singles_m, doubles_m = {}, {}
        for c, amp in zip(cols, amps):
            if len(c["atoms"]) == 1:
                el, znum, fz = c["atoms"][0]
                singles_m.setdefault(el, []).append((amp, znum, fz))
            elif len(c["atoms"]) == 2 and c["atoms"][0][0] == c["atoms"][1][0]:
                el, znum, fz1 = c["atoms"][0]
                fz2 = c["atoms"][1][2]
                dz_A = abs(fz1 - fz2) * p["lengths"][2]
                doubles_m.setdefault(el, []).append((amp, znum, dz_A, fz1, fz2))
        for el in singles_m:
            if el in doubles_m:
                s_amp = np.mean([x[0] for x in singles_m[el]])
                for d_amp, znum, dz_A, fz1, fz2 in doubles_m[el]:
                    if s_amp > 15:
                        print(f"  #{idx:4d} {train[idx]['id'].split('-')[0]:14s} {el:2s}(Z={znum:2d}) dz={dz_A:4.2f}A z=({fz1:.2f},{fz2:.2f}) | d/s={d_amp/s_amp:5.3f} (s={s_amp:5.1f}, d={d_amp:5.1f}) rmse={rmse:5.2f} r={corr:.4f}")

    print("\n=== 2. 2-Column MX2-like (1 M vs stacked 2 X) Ratios (first 25 samples) ===")
    for idx in tmd_like[:25]:
        arr = np.array(train[idx]["image"], dtype=np.float64)
        if arr.max() < 150:
            continue
        p = parse_answer(train[idx]["answer"])
        r = fit_single_sample(arr, p)
        cols, amps, bias, recon, rmse, corr = fit_per_column_weights(
            arr, p, 12.80, r["rot"], r["shx"], r["shy"], r["sigma"]
        )
        if len(cols[0]["atoms"]) == 1:
            c1, a1, c2, a2 = cols[0], amps[0], cols[1], amps[1]
        else:
            c1, a1, c2, a2 = cols[1], amps[1], cols[0], amps[0]
        el1, z1, fz0 = c1["atoms"][0]
        el2, z2, fz1 = c2["atoms"][0]
        fz2 = c2["atoms"][1][2]
        dz_A = abs(fz1 - fz2) * p["lengths"][2]
        ratio_obs = a2 / a1 if abs(a1) > 1 else np.nan
        # Compare against 1x (z2/z1)^p vs 2x (z2/z1)^p
        r1_17 = (z2 / z1) ** 1.7
        r1_20 = (z2 / z1) ** 2.0
        eff_mult_17 = ratio_obs / r1_17 if r1_17 > 1e-6 else np.nan
        eff_mult_20 = ratio_obs / r1_20 if r1_20 > 1e-6 else np.nan
        print(f"  #{idx:4d} {train[idx]['id'].split('-')[0]:10s} M={el1:2s}({z1:2d}) 2X={el2:2s}({z2:2d}) dz={dz_A:4.2f}A | obs(2X/M)={ratio_obs:5.3f} | mult@Z^1.7={eff_mult_17:4.2f} mult@Z^2={eff_mult_20:4.2f} | rmse={rmse:5.2f} r={corr:.4f}")


if __name__ == "__main__":
    main()
