"""Benchmark pure image-based 2D lattice extraction (src/lattice_fft.py) on internal train_fit / val splits.

Strictly operates only on the Hugging Face train split (NEVER touches test).
Classifies each prediction into:
  - exact match: sorted (a_vis, b_vis) within 0.10 A of sorted (a_true, b_true)
  - centered/supercell match: true lattice is a known exact multiple/sublattice of visible basis
    (sqrt(2), sqrt(3), 2x, centered rectangular diagonal, or 2x1 supercell)
  - failure/other: genuine mismatch for diagnostic inspection
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import parse_structure_text
from src.lattice_fft import LatticeEstimate2D, extract_lattice_from_stem


def classify_match(est: LatticeEstimate2D, a_t: float, b_t: float, g_t: float) -> Dict:
    """Compare visible basis (a_vis, b_vis, gamma_vis) with ground truth (a_t, b_t, g_t)."""
    s_true = sorted([a_t, b_t])
    s_est = sorted([est.a_vis, est.b_vis])
    err_a = abs(s_est[0] - s_true[0])
    err_b = abs(s_est[1] - s_true[1])
    err_ab = 0.5 * (err_a + err_b)
    # Angle error (note: 60 deg and 120 deg are same hexagonal lattice; compare min(|g-gt|, |180-g-gt|))
    err_g = min(abs(est.gamma_vis - g_t), abs((180.0 - est.gamma_vis) - g_t))

    if not est.is_valid:
        cat = "invalid_dark"
    elif max(err_a, err_b) <= 0.10 and err_g <= 3.0:
        cat = "exact_match"
    elif max(err_a, err_b) <= 0.25 and err_g <= 5.0:
        cat = "near_match"
    else:
        # Check exact crystallographic supercell / centering relations!
        av, bv = s_est[0], s_est[1]
        at, bt = s_true[0], s_true[1]
        diag = float(np.hypot(av, bv))
        # Also check hexagonal/oblique diagonals |u +/- v|
        u = np.array(est.v1_A)
        v = np.array(est.v2_A)
        d_plus = float(np.linalg.norm(u + v))
        d_minus = float(np.linalg.norm(u - v))

        if abs(at - av * np.sqrt(2)) <= 0.15 and abs(bt - bv * np.sqrt(2)) <= 0.15:
            cat = "centered_sqrt2"
        elif abs(at - av * np.sqrt(3)) <= 0.15 and abs(bt - bv * np.sqrt(3)) <= 0.15:
            cat = "supercell_sqrt3"
        elif abs(at - 2 * av) <= 0.15 and abs(bt - 2 * bv) <= 0.15:
            cat = "supercell_2x2"
        elif (
            (abs(at - av) <= 0.15 and abs(bt - 2 * bv) <= 0.15)
            or (abs(at - bv) <= 0.15 and abs(bt - 2 * av) <= 0.15)
            or (abs(bt - av) <= 0.15 and abs(at - 2 * bv) <= 0.15)
            or (abs(bt - bv) <= 0.15 and abs(at - 2 * av) <= 0.15)
        ):
            cat = "supercell_2x1"
        elif (
            (abs(at - min(d_plus, d_minus)) <= 0.15 and abs(bt - max(d_plus, d_minus)) <= 0.15)
            or (abs(at - av) <= 0.15 and abs(bt - diag) <= 0.15)
            or (abs(at - bv) <= 0.15 and abs(bt - diag) <= 0.15)
            or (abs(at - diag) <= 0.15 and abs(bt - diag) <= 0.15)
        ):
            cat = "centered_diag"
        elif (
            (abs(at - av * 0.5) <= 0.15 and abs(bt - bv * 0.5) <= 0.15)
            or (abs(at - av / np.sqrt(2)) <= 0.15 and abs(bt - bv / np.sqrt(2)) <= 0.15)
        ):
            cat = "over_multiplied"
        else:
            # Check general integer superlattice: is true cell an integer linear combination of (u, v)?
            # Any true vector with length in { |n1*u + n2*v| : |n1|,|n2|<=3 }
            cand_lens = []
            for n1 in range(-3, 4):
                for n2 in range(-3, 4):
                    if n1 == 0 and n2 == 0:
                        continue
                    cand_lens.append(float(np.linalg.norm(n1 * u + n2 * v)))
            min_da = min(abs(at - L) for L in cand_lens) if cand_lens else 99.0
            min_db = min(abs(bt - L) for L in cand_lens) if cand_lens else 99.0
            if min_da <= 0.15 and min_db <= 0.15:
                cat = "other_superlattice"
            else:
                cat = "mismatch"

    return {
        "cat": cat,
        "err_a": err_a,
        "err_b": err_b,
        "err_ab": err_ab,
        "err_g": err_g,
    }


def run_split(ds_train, records: List[Dict], label: str, peak_tol: float = 0.075, show_failures: int = 12):
    t0 = time.time()
    cats = Counter()
    exact_err_a, exact_err_b, exact_err_g = [], [], []
    all_err_a = []
    failures = []
    out_hints = {}

    for rec in records:
        idx = int(rec["train_idx"])
        row = ds_train[idx]
        arr = np.asarray(row["image"], dtype=np.uint8)
        s = parse_structure_text(row["answer"], sample_id=row["id"])
        est = extract_lattice_from_stem(arr, peak_tol_below_top=peak_tol)
        res = classify_match(est, s.a, s.b, s.gamma)
        cats[res["cat"]] += 1
        all_err_a.append(res["err_a"])
        if res["cat"] == "exact_match":
            exact_err_a.append(res["err_a"])
            exact_err_b.append(res["err_b"])
            exact_err_g.append(res["err_g"])
        elif res["cat"] == "mismatch":
            failures.append((idx, row["id"], s, est, res))

        out_hints[row["id"]] = {
            "a_vis": round(est.a_vis, 3),
            "b_vis": round(est.b_vis, 3),
            "gamma_vis": round(est.gamma_vis, 2),
            "confidence": round(est.confidence, 3),
            "symmetry_hint": est.symmetry_hint,
            "is_valid": est.is_valid,
            "vlm_hint": est.format_vlm_hint(),
        }

    elapsed = time.time() - t0
    N = len(records)
    n_exact = cats["exact_match"]
    n_sub = (
        cats["centered_sqrt2"]
        + cats["supercell_sqrt3"]
        + cats["supercell_2x2"]
        + cats["supercell_2x1"]
        + cats["centered_diag"]
        + cats["other_superlattice"]
    )
    n_good = n_exact + cats["near_match"] + n_sub

    print(f"\n================ {label} (N={N}, {elapsed:.1f}s = {elapsed/max(N,1)*1000:.1f} ms/img) ================")
    for k, v in cats.most_common():
        print(f"  {k:20s}: {v:4d} ({100.0 * v / N:5.1f}%)")
    print(f"  --> Exact match (<=0.10A, <=3deg): {n_exact}/{N} ({100.0 * n_exact / N:.1f}%)")
    print(f"  --> Exact + known sublattice/supercell: {n_good}/{N} ({100.0 * n_good / N:.1f}%)")
    if exact_err_a:
        print(
            f"  --> Precision on exact matches: "
            f"MAE(a)={np.mean(exact_err_a):.4f} A (med {np.median(exact_err_a):.4f} A) | "
            f"MAE(b)={np.mean(exact_err_b):.4f} A | MAE(gamma)={np.mean(exact_err_g):.3f} deg"
        )
    print(f"  --> Overall raw |a_vis - a_true| median={np.median(all_err_a):.4f} A, mean={np.mean(all_err_a):.4f} A")

    if failures and show_failures > 0:
        print(f"\n  Sample mismatches ({min(show_failures, len(failures))}/{len(failures)}):")
        for idx, sid, s, est, res in failures[:show_failures]:
            print(
                f"    #{idx:4d} {sid.split('-')[0]:12s} | "
                f"true=({s.a:5.2f},{s.b:5.2f},g={s.gamma:5.1f}) | "
                f"est=({est.a_vis:5.2f},{est.b_vis:5.2f},g={est.gamma_vis:5.1f}) "
                f"conf={est.confidence:.2f} acf=({est.acf_v1:.2f},{est.acf_v2:.2f})"
            )
    return cats, out_hints


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--aligned-json", type=str, default="data/train_aligned.json")
    parser.add_argument("--split", choices=["train_fit", "val", "both"], default="train_fit")
    parser.add_argument("--peak-tol", type=float, default=0.075)
    parser.add_argument("--save-hints", type=str, default="")
    args = parser.parse_args()

    ds = load_from_disk(args.data_dir)
    train_ds = ds["train"]
    with open(args.aligned_json) as f:
        aligned = json.load(f)

    clean = [r for r in aligned["records"] if not r.get("is_corrupted_dark", False)]
    train_fit = [r for r in clean if r["internal_split"] == "train_fit"]
    val_split = [r for r in clean if r["internal_split"] == "val"]

    all_hints = {}
    if args.split in ("train_fit", "both"):
        _, h = run_split(train_ds, train_fit, "INTERNAL TRAIN_FIT", peak_tol=args.peak_tol)
        all_hints.update(h)
    if args.split in ("val", "both"):
        _, h = run_split(train_ds, val_split, "INTERNAL HELD-OUT VAL", peak_tol=args.peak_tol)
        all_hints.update(h)

    if args.save_hints:
        p = Path(args.save_hints)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(all_hints, f, indent=2)
        print(f"\nSaved {len(all_hints)} lattice hints to {p.resolve()}")


if __name__ == "__main__":
    main()
