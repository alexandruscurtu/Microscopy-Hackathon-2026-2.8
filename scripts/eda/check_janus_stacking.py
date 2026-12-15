"""Check exact coordinates & Z-ratio of #0, #10, #11, #18, #32, #33, #1754, #2350 + 50 clean binaries."""

import numpy as np
import torch
from datasets import load_from_disk
from analyze_physics import parse_answer, SYM_TO_Z
from discover_exact_physics import render_torch, fit_single_sample
from probe_contrast_physics import group_columns, fit_per_column_weights


def main():
    ds = load_from_disk("data/hf_dataset")
    train = ds["train"]

    print("=== Exact atoms & distances for stacked heteronuclear & Ni2Se6/Ru2Se6 ===")
    for idx in [0, 10, 11, 18, 32, 33, 147, 1103, 1754, 2350]:
        p = parse_answer(train[idx]["answer"])
        print(f"\n#{idx} {train[idx]['id']} L={p['lengths']} ang={p['angles']}")
        for el, c in p["atoms"]:
            print(f"  {el:2s} (Z={SYM_TO_Z[el]:2d}): frac=({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f})")

    # Also check ALL 3-element Janus TMDs like MoSSe (M + X + Y stacked) in train!
    print("\n=== Checking Janus MX1X2 (1 M column + 1 stacked X1+X2 column with X1 != X2) ===")
    janus_ids = []
    for i in range(len(train)):
        p = parse_answer(train[i]["answer"])
        cols = group_columns(p["atoms"], tol=0.01)
        if len(cols) == 2:
            lens = sorted([len(cols[0]["atoms"]), len(cols[1]["atoms"])])
            if lens == [1, 2]:
                c2 = cols[0] if len(cols[0]["atoms"]) == 2 else cols[1]
                if c2["atoms"][0][0] != c2["atoms"][1][0]:
                    janus_ids.append(i)
    print(f"Found {len(janus_ids)} exact Janus M + (X1+X2) samples (tol=0.01)")

    for idx in janus_ids[:20]:
        arr = np.array(train[idx]["image"], dtype=np.float64)
        if arr.max() < 150:
            continue
        p = parse_answer(train[idx]["answer"])
        r = fit_single_sample(arr, p)
        # Note: in hexagonal 2-column crystal (0,0) and (2/3, 1/3), check BOTH shift alignments!
        cols, amps, bias, recon, rmse, corr = fit_per_column_weights(
            arr, p, 12.80, r["rot"], r["shx"], r["shy"], r["sigma"]
        )
        c1, a1 = (cols[0], amps[0]) if len(cols[0]["atoms"]) == 1 else (cols[1], amps[1])
        c2, a2 = (cols[1], amps[1]) if len(cols[0]["atoms"]) == 1 else (cols[0], amps[0])
        m_el, zm, zm_f = c1["atoms"][0]
        x1_el, z1, z1_f = c2["atoms"][0]
        x2_el, z2, z2_f = c2["atoms"][1]
        # Make ratio always <= 1 or show both (a2/a1) and (a1/a2)
        ratio = a2 / a1 if abs(a1) > 1 else np.nan
        # Compare against: (z1^2+z2^2)/zm^2, max(z1,z2)^2/zm^2, z1^2/zm^2 (top z), z2^2/zm^2 (bottom z)
        z_top = z1 if z1_f > z2_f else z2
        z_bot = z2 if z1_f > z2_f else z1
        z_last = z2  # order in answer file
        print(
            f"  #{idx:4d} {train[idx]['id'].split('-')[0]:10s} M={m_el:2s}({zm:2d}) X1={x1_el:2s}({z1:2d},z={z1_f:.2f}) X2={x2_el:2s}({z2:2d},z={z2_f:.2f}) "
            f"| obs={ratio:5.3f} (inv={1/ratio:5.3f}) "
            f"| sumZ2={(z1**2+z2**2)/zm**2:5.3f} maxZ2={max(z1,z2)**2/zm**2:5.3f} topZ2={z_top**2/zm**2:5.3f} botZ2={z_bot**2/zm**2:5.3f} sumZ1.7={(z1**1.7+z2**1.7)/zm**1.7:5.3f}"
        )


if __name__ == "__main__":
    main()
