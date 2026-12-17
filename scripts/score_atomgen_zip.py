"""Read-only JARVIS-Leaderboard AtomGen csv.zip evaluator against HF test ground truth.

Strictly evaluates an already-generated submission archive without modifying any model.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import (
    CrystalStructure2D,
    SYM_TO_Z,
    compute_2d_structure_rmsd,
    compute_3d_structure_rmsd,
    parse_structure_text,
)
from src.metrics_3d import HAS_PYMATGEN, pymatgen_structure_match


def parse_poscar_to_crystal(poscar_text: str, sample_id: str = "") -> CrystalStructure2D:
    poscar_text = poscar_text.replace("\\n", "\n")
    lines = [ln.strip() for ln in poscar_text.strip().splitlines() if ln.strip()]
    scale = float(lines[1])
    L = np.array([[float(x) for x in lines[i].split()] for i in (2, 3, 4)], dtype=np.float64) * scale
    a = float(np.linalg.norm(L[0]))
    b = float(np.linalg.norm(L[1]))
    c = float(np.linalg.norm(L[2]))

    def _ang(u: np.ndarray, v: np.ndarray) -> float:
        cos_v = float(np.clip(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12), -1.0, 1.0))
        return float(np.rad2deg(np.arccos(cos_v)))

    alpha = _ang(L[1], L[2])
    beta = _ang(L[0], L[2])
    gamma = _ang(L[0], L[1])

    species = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    # Line 7 is 'Direct' (or 'Cartesian')
    coord_start = 8 if lines[7][0].lower() in ("d", "c") else 7
    elements: List[str] = []
    for sp, cnt in zip(species, counts):
        elements.extend([sp] * cnt)
    coords = np.array(
        [[float(x) for x in lines[coord_start + i].split()[:3]] for i in range(len(elements))],
        dtype=np.float64,
    )
    return CrystalStructure2D(
        a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma,
        elements=elements,
        z_nums=np.array([SYM_TO_Z[e] for e in elements], dtype=np.int64),
        frac_coords=coords,
        miller=(0, 0, 1),
        sample_id=sample_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    ds = load_from_disk(args.data_dir)[args.split]
    gt_by_id: Dict[str, CrystalStructure2D] = {}
    dark_ids = set()
    for i in range(len(ds)):
        row = ds[i]
        gt_by_id[row["id"]] = parse_structure_text(row["answer"], sample_id=row["id"])
        if int(np.asarray(row["image"]).max()) < 150:
            dark_ids.add(row["id"])

    with zipfile.ZipFile(args.zip_path, "r") as zf:
        inner = zf.namelist()[0]
        raw_csv = zf.read(inner).decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(raw_csv)))

    assert len(rows) == len(gt_by_id), f"Expected {len(gt_by_id)} rows, got {len(rows)}"

    err_a, err_a_s, err_b, err_c, err_g = [], [], [], [], []
    rmsd2, rmsd3 = [], []
    pmg_matched, pmg_strict_matched = [], []
    pmg_rms_norm, pmg_rms_A = [], []
    per_sample = []

    for r in rows:
        sid = r["id"]
        true_s = gt_by_id[sid]
        pred_s = parse_poscar_to_crystal(r["prediction"], sample_id=sid)

        ea = abs(pred_s.a - true_s.a)
        eb = abs(pred_s.b - true_s.b)
        ea_s = abs(min(pred_s.a, pred_s.b) - min(true_s.a, true_s.b))
        ec = abs(pred_s.c - true_s.c)
        eg = min(abs(pred_s.gamma - true_s.gamma), abs((180.0 - pred_s.gamma) - true_s.gamma))
        r2 = compute_2d_structure_rmsd(pred_s, true_s)
        r3 = compute_3d_structure_rmsd(pred_s, true_s, allow_z_flip=True)

        if abs(true_s.a - true_s.b) > 0.05 and abs(pred_s.a - true_s.b) + abs(pred_s.b - true_s.a) < ea + eb:
            swapped = CrystalStructure2D(
                a=pred_s.b, b=pred_s.a, c=pred_s.c,
                alpha=pred_s.alpha, beta=pred_s.beta, gamma=pred_s.gamma,
                elements=pred_s.elements, z_nums=pred_s.z_nums,
                frac_coords=pred_s.frac_coords[:, [1, 0, 2]],
                miller=pred_s.miller, sample_id=sid,
            )
            r2 = min(r2, compute_2d_structure_rmsd(swapped, true_s))
            r3 = min(r3, compute_3d_structure_rmsd(swapped, true_s, allow_z_flip=True))

        if HAS_PYMATGEN:
            pmg_res = pymatgen_structure_match(pred_s, true_s, ltol=0.3, stol=0.5, angle_tol=10.0)
            pmg_strict = pymatgen_structure_match(pred_s, true_s, ltol=0.2, stol=0.3, angle_tol=5.0)
            pmg_matched.append(bool(pmg_res["matched"]))
            pmg_strict_matched.append(bool(pmg_strict["matched"]))
            if pmg_res["matched"] and pmg_res["rms_norm"] is not None:
                pmg_rms_norm.append(float(pmg_res["rms_norm"]))
                pmg_rms_A.append(float(pmg_res["rms_A"]))

        err_a.append(ea)
        err_a_s.append(ea_s)
        err_b.append(eb)
        err_c.append(ec)
        err_g.append(eg)
        rmsd2.append(r2)
        rmsd3.append(r3)
        per_sample.append((sid, ea, r2, r3, sid in dark_ids))

    err_a_arr = np.array(err_a)
    err_a_s_arr = np.array(err_a_s)
    err_b_arr = np.array(err_b)
    err_c_arr = np.array(err_c)
    err_g_arr = np.array(err_g)
    r2_arr = np.array(rmsd2)
    r3_arr = np.array(rmsd3)
    f2 = r2_arr[np.isfinite(r2_arr)]
    f3 = r3_arr[np.isfinite(r3_arr)]

    N = len(rows)
    summary = {
        "split": args.split,
        "n_total": N,
        "n_dark_corrupted_images": len(dark_ids),
        "valid_poscars": N,
        "same_zcell_count": int(len(f3)),
        "same_zcell_pct": round(100.0 * len(f3) / N, 2),
        "mae_a_direct_A": round(float(err_a_arr.mean()), 4),
        "mae_a_sorted_A": round(float(err_a_s_arr.mean()), 4),
        "median_err_a_A": round(float(np.median(err_a_arr)), 4),
        "pct_a_under_0_30": round(100.0 * float((err_a_arr < 0.30).mean()), 1),
        "mae_b_direct_A": round(float(err_b_arr.mean()), 4),
        "mae_c_A": round(float(err_c_arr.mean()), 4),
        "mae_gamma_deg": round(float(err_g_arr.mean()), 3),
        "rmsd_2d_mean_A": round(float(f2.mean()), 4),
        "rmsd_2d_median_A": round(float(np.median(f2)), 4),
        "pct_rmsd2_under_0_10": round(100.0 * float((r2_arr < 0.10).mean()), 1),
        "rmsd_3d_mean_A": round(float(f3.mean()), 4),
        "rmsd_3d_median_A": round(float(np.median(f3)), 4),
        "pct_rmsd3_under_0_10": round(100.0 * float((r3_arr < 0.10).mean()), 1),
    }

    if HAS_PYMATGEN:
        n_pmg = int(sum(pmg_matched))
        n_strict = int(sum(pmg_strict_matched))
        pmg_norm_arr = np.array(pmg_rms_norm, dtype=np.float64)
        pmg_A_arr = np.array(pmg_rms_A, dtype=np.float64)
        summary.update({
            "jarvis_pmg_match_count": n_pmg,
            "jarvis_pmg_match_pct": round(100.0 * n_pmg / N, 2),
            "jarvis_pmg_strict_match_pct": round(100.0 * n_strict / N, 2),
            "jarvis_pmg_rms_norm_mean": round(float(pmg_norm_arr.mean()), 4) if len(pmg_norm_arr) else None,
            "jarvis_pmg_rms_norm_median": round(float(np.median(pmg_norm_arr)), 4) if len(pmg_norm_arr) else None,
            "jarvis_pmg_rms_A_mean": round(float(pmg_A_arr.mean()), 4) if len(pmg_A_arr) else None,
            "jarvis_pmg_pct_under_0_10": round(100.0 * float((pmg_norm_arr < 0.10).sum()) / N, 1) if len(pmg_norm_arr) else 0.0,
        })

    print(f"\n================ OFFICIAL BLIND {args.split.upper()} SCORE (N={N}, dark={len(dark_ids)}) ================")
    print(f"  Valid POSCAR predictions         : {N}/{N} (100.0%)")
    print(f"  Exact Z_cell atom count match    : {summary['same_zcell_count']}/{N} ({summary['same_zcell_pct']:.1f}%)")
    print(f"  Lattice MAE(a) direct / sorted   : {summary['mae_a_direct_A']:.4f} A / {summary['mae_a_sorted_A']:.4f} A (median {summary['median_err_a_A']:.4f} A, <0.30A: {summary['pct_a_under_0_30']:.1f}%)  [target < 0.30 A]")
    print(f"  Lattice MAE(b) / MAE(c) / gamma  : {summary['mae_b_direct_A']:.4f} A / {summary['mae_c_A']:.4f} A / {summary['mae_gamma_deg']:.2f} deg")
    if HAS_PYMATGEN and summary.get("jarvis_pmg_rms_norm_mean") is not None:
        print(
            f"  JARVIS StructureMatcher (3D)     : rms_norm = {summary['jarvis_pmg_rms_norm_mean']:.4f} "
            f"(median {summary['jarvis_pmg_rms_norm_median']:.4f}, rms_A = {summary['jarvis_pmg_rms_A_mean']:.4f} A)  [target < 0.10]"
        )
        print(
            f"  JARVIS Match Rate (0.3/0.5/10)   : {summary['jarvis_pmg_match_count']}/{N} "
            f"({summary['jarvis_pmg_match_pct']:.1f}%, strict={summary['jarvis_pmg_strict_match_pct']:.1f}%, "
            f"rms_norm<0.10: {summary['jarvis_pmg_pct_under_0_10']:.1f}%)"
        )
    print(f"  2D Periodic RMSD (mean / median) : {summary['rmsd_2d_mean_A']:.4f} A / {summary['rmsd_2d_median_A']:.4f} A (<0.10A: {summary['pct_rmsd2_under_0_10']:.1f}%)  [target < 0.10 A]")
    print(f"  3D Periodic RMSD (mean / median) : {summary['rmsd_3d_mean_A']:.4f} A / {summary['rmsd_3d_median_A']:.4f} A (<0.10A: {summary['pct_rmsd3_under_0_10']:.1f}%)  [custom unnormalized]")

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved score summary to {p.resolve()}")


if __name__ == "__main__":
    main()
