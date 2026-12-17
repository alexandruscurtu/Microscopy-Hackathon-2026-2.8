"""Official JARVIS-compatible 3D evaluator & per-symmetry diagnostics.

Supports two evaluation modes:
  1. JSONL mode (`--predictions outputs/vlm_val/predictions.jsonl`):
     Evaluates `final`, `greedy`, and `oracle_best_of_candidates` against the ground-truth
     split (`val` or `train_fit`), computing MAE(a/b/c/gamma), 2D RMSD, 3D RMSD, POSCAR
     validity, pymatgen StructureMatcher metrics (if installed), per-symmetry breakdown,
     and top-N worst predictions.
  2. JARVIS `.csv.zip` mode (`--csv-zip outputs/vlm_test/AI-AtomGen-stem-c2db-test-rmsd.csv.zip`):
     Validates submission completeness, ID alignment, POSCAR parsing, and atomic overlap;
     if `--split val` (or CSV contains a `target` column), also scores all 3D metrics.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import SYM_TO_Z, CrystalStructure2D, parse_structure_text
from src.metrics_3d import (
    HAS_PYMATGEN,
    evaluate_pair_3d,
    summarize_3d_results,
    summarize_by_symmetry,
    validate_poscar_structure,
)
from src.vlm_data import load_hf_dataset
from src.vlm_infer import try_parse


def parse_poscar_to_crystal(poscar_text: str, sample_id: str = "") -> Optional[CrystalStructure2D]:
    """Parse a VASP POSCAR string back into a CrystalStructure2D."""
    try:
        poscar_text = poscar_text.replace("\\n", "\n")
        lines = [ln.strip() for ln in poscar_text.splitlines() if ln.strip()]
        if len(lines) < 8:
            return None
        scale = float(lines[1].split()[0])
        lat = np.array([[float(x) for x in lines[2 + i].split()[:3]] for i in range(3)], dtype=np.float64) * scale
        species = lines[5].split()
        counts = [int(x) for x in lines[6].split()]
        if len(species) != len(counts):
            return None

        idx = 7
        if lines[idx][0].lower() == "s":  # optional Selective dynamics
            idx += 1
        coord_mode = lines[idx][0].lower()
        idx += 1

        total_atoms = sum(counts)
        if len(lines) < idx + total_atoms:
            return None

        elements: List[str] = []
        z_list: List[int] = []
        for el, cnt in zip(species, counts):
            if el not in SYM_TO_Z:
                return None
            elements.extend([el] * cnt)
            z_list.extend([SYM_TO_Z[el]] * cnt)

        coords = np.array(
            [[float(x) for x in lines[idx + k].split()[:3]] for k in range(total_atoms)],
            dtype=np.float64,
        )
        if coord_mode.startswith("c") or coord_mode.startswith("k"):
            coords = coords @ np.linalg.inv(lat)

        a_vec, b_vec, c_vec = lat[0], lat[1], lat[2]
        a = float(np.linalg.norm(a_vec))
        b = float(np.linalg.norm(b_vec))
        c = float(np.linalg.norm(c_vec))

        def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
            denom = max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
            return float(np.rad2deg(np.arccos(np.clip(np.dot(u, v) / denom, -1.0, 1.0))))

        alpha = _angle_deg(b_vec, c_vec)
        beta = _angle_deg(a_vec, c_vec)
        gamma = _angle_deg(a_vec, b_vec)

        return CrystalStructure2D(
            a=a,
            b=b,
            c=c,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            elements=elements,
            z_nums=np.array(z_list, dtype=np.int64),
            frac_coords=coords % 1.0,
            sample_id=sample_id,
        )
    except Exception:
        return None


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return format(float(val), fmt)


def _print_summary_block(title: str, m: Dict[str, Any]) -> None:
    print(f"\n=== {title} (N={m['n']}) ===")
    print(
        f"  parse_rate={m['parse_rate']*100:5.1f}% | comp_match={m['comp_match_rate']*100:5.1f}% | "
        f"poscar_valid={m['poscar_valid_rate']*100:5.1f}% | no_overlap={m['no_overlap_rate']*100:5.1f}%"
    )
    print(
        f"  MAE(a)={_fmt_num(m['mae_a'])} A (target <0.30, <=0.30: {m['lattice_a_within_0.3A']*100:5.1f}%) | "
        f"MAE(b)={_fmt_num(m['mae_b'])} A | MAE(c)={_fmt_num(m['mae_c'])} A | MAE(gamma)={_fmt_num(m['mae_gamma'], '.2f')} deg"
    )
    print(
        f"  2D RMSD: mean={_fmt_num(m['rmsd_2d_mean'])} A, med={_fmt_num(m['rmsd_2d_median'])} A "
        f"(<0.10A: {m['rmsd_2d_below_0.1A']*100:5.1f}%)"
    )
    print(
        f"  3D RMSD: mean={_fmt_num(m['rmsd_3d_mean'])} A, med={_fmt_num(m['rmsd_3d_median'])} A "
        f"(<0.10A: {m['rmsd_3d_below_0.1A']*100:5.1f}%) | capped_3D={_fmt_num(m['score_capped_rmsd_3d'])} A"
    )
    if m.get("pymatgen_available"):
        print(
            f"  pymatgen StructureMatcher (0.3/0.5/10): match={m['pmg_match_rate']*100:5.1f}% | "
            f"rms_norm={_fmt_num(m['pmg_rms_norm_mean'])} (<0.1: {m['pmg_rms_norm_below_0.1']*100:5.1f}%) | "
            f"rms_A={_fmt_num(m['pmg_rms_A_mean'])} A | strict_match={m['pmg_strict_match_rate']*100:5.1f}%"
        )


def _print_symmetry_table(by_sym: Dict[str, Dict[str, Any]]) -> None:
    print("\n=== Breakdown by Crystal Symmetry ===")
    header = (
        f"  {'Symmetry':12s} | {'N':>4s} | {'Comp%':>6s} | {'MAE(a)':>8s} | "
        f"{'2D RMSD':>8s} | {'3D RMSD':>8s} | {'<0.1A(3D)':>9s} | {'PMG%':>6s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for sym, m in by_sym.items():
        pmg_str = f"{m['pmg_match_rate']*100:5.1f}%" if m.get("pymatgen_available") else "  n/a "
        print(
            f"  {sym:12s} | {m['n']:4d} | {m['comp_match_rate']*100:5.1f}% | "
            f"{_fmt_num(m['mae_a']):>8s} | {_fmt_num(m['rmsd_2d_mean']):>8s} | "
            f"{_fmt_num(m['rmsd_3d_mean']):>8s} | {m['rmsd_3d_below_0.1A']*100:8.1f}% | {pmg_str:>6s}"
        )


def _worst_sort_key(item: Dict[str, Any]) -> Tuple[int, float]:
    r3 = item["eval"].get("rmsd_3d")
    if r3 is None:
        return (1, 999.0 + float(item["eval"].get("err_a") or 0.0))
    return (0, float(r3))


def _print_worst(items: List[Dict[str, Any]], top_k: int) -> None:
    if top_k <= 0 or not items:
        return
    ranked = sorted(items, key=_worst_sort_key, reverse=True)[:top_k]
    print(f"\n=== Top-{len(ranked)} Worst 3D Errors ===")
    for rank_i, it in enumerate(ranked, 1):
        ev = it["eval"]
        p: Optional[CrystalStructure2D] = it["pred"]
        t: CrystalStructure2D = it["true"]
        a_str = f"{t.a:.2f}->{p.a:.2f}" if p else f"{t.a:.2f}->FAIL"
        c_str = f"{t.c:.2f}->{p.c:.2f}" if p else f"{t.c:.2f}->FAIL"
        g_str = f"{t.gamma:.1f}->{p.gamma:.1f}" if p else f"{t.gamma:.1f}->FAIL"
        print(
            f"  [{rank_i:2d}] {it['id'][:28]:28s} | {ev['symmetry']:11s} | src={it.get('source', 'n/a'):22s} | "
            f"a:{a_str:11s} c:{c_str:11s} g:{g_str:11s} | "
            f"2D={_fmt_num(ev['rmsd_2d'], '.3f')} 3D={_fmt_num(ev['rmsd_3d'], '.3f')}"
        )


def _plot_worst_grid(
    items: List[Dict[str, Any]],
    ds_train,
    ckpt_path: str,
    out_png: Path,
    n_show: int = 6,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from src.analysis_by_synthesis import align_pose
    from src.forward_model import HybridSTEMGenerator

    ranked = [it for it in sorted(items, key=_worst_sort_key, reverse=True) if it["pred"] is not None and it.get("idx") is not None]
    ranked = ranked[:n_show]
    if not ranked:
        print("No valid predictions with dataset indices to plot.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fwd, _ = HybridSTEMGenerator.load_checkpoint(ckpt_path, device=device)
    fwd.eval()

    fig, axes = plt.subplots(len(ranked), 3, figsize=(10.5, 3.2 * len(ranked)))
    if len(ranked) == 1:
        axes = axes[None, :]

    for row_i, it in enumerate(ranked):
        row = ds_train[int(it["idx"])]
        arr = np.asarray(row["image"], dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        target = torch.from_numpy(arr / 255.0).to(device)
        pred_s: CrystalStructure2D = it["pred"]
        pose, _ = align_pose(fwd, target, pred_s, use_unet_for_score=fwd.use_unet)
        with torch.no_grad():
            pred_im, _ = fwd.forward_from_structure(pred_s, pose=pose, img_size=256, device=device)
        t_np = arr
        p_np = pred_im.cpu().numpy() * 255.0
        ev = it["eval"]

        axes[row_i, 0].imshow(t_np, cmap="gray", vmin=0, vmax=255)
        axes[row_i, 0].set_title(f"Target {it['id'].split('-')[0]} ({ev['symmetry']})", fontsize=9)
        axes[row_i, 1].imshow(p_np, cmap="gray", vmin=0, vmax=255)
        axes[row_i, 1].set_title(
            f"Pred 2D={_fmt_num(ev['rmsd_2d'], '.3f')}A 3D={_fmt_num(ev['rmsd_3d'], '.3f')}A",
            fontsize=9,
        )
        axes[row_i, 2].imshow(t_np - p_np, cmap="RdBu_r", vmin=-40, vmax=40)
        axes[row_i, 2].set_title(f"Residual (|da|={_fmt_num(ev['err_a'], '.3f')}A)", fontsize=9)
        for c in range(3):
            axes[row_i, c].axis("off")

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved worst-errors visual grid to {out_png.resolve()}")


def evaluate_predictions_jsonl(args: argparse.Namespace) -> None:
    pred_path = Path(args.predictions)
    recs = [json.loads(ln) for ln in open(pred_path, encoding="utf-8") if ln.strip()]
    ds = load_hf_dataset(args.data_dir)
    train_ds = ds["train"]
    id_to_idx = {str(train_ds[i]["id"]): i for i in range(len(train_ds))}

    final_rows, greedy_rows, oracle_rows = [], [], []
    diag_items: List[Dict[str, Any]] = []

    for r in recs:
        idx = r.get("idx")
        if idx is None:
            idx = id_to_idx.get(str(r["id"]))
        if idx is None:
            raise KeyError(f"Could not locate ground-truth train sample for id={r.get('id')!r}")
        true_s = parse_structure_text(train_ds[int(idx)]["answer"], sample_id=str(train_ds[int(idx)]["id"]))
        pred_s = try_parse(r["prediction"], sample_id=str(r["id"]))
        ev_final = evaluate_pair_3d(pred_s, true_s, run_pymatgen=not args.no_pymatgen)
        final_rows.append(ev_final)
        diag_items.append({
            "id": str(r["id"]),
            "idx": int(idx),
            "source": r.get("source", "n/a"),
            "pred": pred_s,
            "true": true_s,
            "eval": ev_final,
        })

        if "greedy" in r:
            g_s = try_parse(r["greedy"], sample_id=str(r["id"]))
            greedy_rows.append(evaluate_pair_3d(g_s, true_s, run_pymatgen=not args.no_pymatgen))

            cand_texts = [r["greedy"]] + list(r.get("candidates", []))
            cand_evals = [evaluate_pair_3d(try_parse(t, str(r["id"])), true_s, run_pymatgen=False) for t in cand_texts]
            ok_3d = [c for c in cand_evals if c.get("rmsd_3d") is not None]
            ok_2d = [c for c in cand_evals if c.get("rmsd_2d") is not None]
            if ok_3d:
                oracle_rows.append(min(ok_3d, key=lambda c: float(c["rmsd_3d"])))
            elif ok_2d:
                oracle_rows.append(min(ok_2d, key=lambda c: float(c["rmsd_2d"])))
            else:
                oracle_rows.append(cand_evals[0])

    if not HAS_PYMATGEN and not args.no_pymatgen:
        print("[note] pymatgen not installed; skipping StructureMatcher (install with `pip install pymatgen`).")

    final_summary = summarize_3d_results(final_rows)
    by_sym = summarize_by_symmetry(final_rows)

    if greedy_rows:
        greedy_summary = summarize_3d_results(greedy_rows)
        _print_summary_block("GREEDY (Before Rerank/Refine)", greedy_summary)
    _print_summary_block("FINAL (After Rerank/Refine)", final_summary)
    if oracle_rows:
        oracle_summary = summarize_3d_results(oracle_rows)
        _print_summary_block("ORACLE Best of Candidates (3D RMSD)", oracle_summary)
    _print_symmetry_table(by_sym)
    _print_worst(diag_items, args.top_worst)

    report = {
        "input": str(pred_path),
        "final": final_summary,
        "by_symmetry": by_sym,
    }
    if greedy_rows:
        report["greedy"] = summarize_3d_results(greedy_rows)
    if oracle_rows:
        report["oracle_best_of_candidates"] = summarize_3d_results(oracle_rows)

    out_json = Path(args.out_json or (pred_path.parent / "eval_3d_diagnostics.json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved 3D diagnostics JSON to {out_json.resolve()}")

    if args.plot_worst and args.forward_checkpoint:
        _plot_worst_grid(
            diag_items, train_ds, args.forward_checkpoint, pred_path.parent / "worst_3d_errors.png"
        )


def evaluate_csv_zip(args: argparse.Namespace) -> None:
    zip_path = Path(args.csv_zip)
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError(f"No .csv entry found inside {zip_path}")
        raw_text = zf.read(csv_names[0]).decode("utf-8")

    reader = csv.DictReader(io.StringIO(raw_text))
    rows = list(reader)
    print(f"Loaded {len(rows)} rows from {zip_path.name} ({csv_names[0]}), columns={reader.fieldnames}")

    ds = load_hf_dataset(args.data_dir)
    ref_split = ds[args.split] if args.split in ds else None
    expected_ids = [str(ref_split[i]["id"]) for i in range(len(ref_split))] if ref_split is not None else []
    sub_ids = [str(r["id"]) for r in rows]

    n_parsed = 0
    n_poscar_valid = 0
    n_overlap = 0
    eval_rows: List[Dict[str, Any]] = []
    diag_items: List[Dict[str, Any]] = []

    ref_by_id = (
        {str(ref_split[i]["id"]): i for i in range(len(ref_split))}
        if ref_split is not None
        else {}
    )

    for r in rows:
        sid = str(r["id"])
        pred_s = parse_poscar_to_crystal(r["prediction"], sample_id=sid)
        if pred_s is not None:
            n_parsed += 1
            val = validate_poscar_structure(pred_s)
            if val["poscar_valid"]:
                n_poscar_valid += 1
            if val["has_atom_overlap"]:
                n_overlap += 1

        true_s: Optional[CrystalStructure2D] = None
        if r.get("target"):
            true_s = parse_poscar_to_crystal(r["target"], sample_id=sid)
        elif args.split != "test" and sid in ref_by_id and ref_split is not None:
            true_s = parse_structure_text(ref_split[ref_by_id[sid]]["answer"], sample_id=sid)

        if true_s is not None:
            ev = evaluate_pair_3d(pred_s, true_s, run_pymatgen=not args.no_pymatgen)
            eval_rows.append(ev)
            diag_items.append({
                "id": sid,
                "idx": ref_by_id.get(sid),
                "source": "csv_zip",
                "pred": pred_s,
                "true": true_s,
                "eval": ev,
            })

    id_match_ok = (len(sub_ids) == len(expected_ids) and set(sub_ids) == set(expected_ids)) if expected_ids else None
    dup_ids = len(sub_ids) - len(set(sub_ids))

    print("\n=== JARVIS .csv.zip Integrity Check ===")
    print(f"  rows={len(rows)} (expected_count={args.expected_count}) | duplicate_ids={dup_ids}")
    if id_match_ok is not None:
        print(f"  matches HF '{args.split}' split IDs: {id_match_ok} (split size={len(expected_ids)})")
    print(f"  POSCAR parsed={n_parsed}/{len(rows)} | valid={n_poscar_valid}/{len(rows)} | atom_overlaps(<0.5A)={n_overlap}")

    report: Dict[str, Any] = {
        "input": str(zip_path),
        "rows": len(rows),
        "duplicate_ids": dup_ids,
        "id_match_split": id_match_ok,
        "poscar_parsed": n_parsed,
        "poscar_valid": n_poscar_valid,
        "atom_overlaps": n_overlap,
    }

    if eval_rows:
        if not HAS_PYMATGEN and not args.no_pymatgen:
            print("[note] pymatgen not installed; skipping StructureMatcher (install with `pip install pymatgen`).")
        summary = summarize_3d_results(eval_rows)
        by_sym = summarize_by_symmetry(eval_rows)
        _print_summary_block("CSV.ZIP 3D EVALUATION", summary)
        _print_symmetry_table(by_sym)
        _print_worst(diag_items, args.top_worst)
        report["summary"] = summary
        report["by_symmetry"] = by_sym

    out_json = Path(args.out_json or (zip_path.parent / "csv_zip_diagnostics.json"))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved diagnostics JSON to {out_json.resolve()}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Official 3D JARVIS evaluator & per-symmetry diagnostics.")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--predictions", type=str, help="Path to predictions.jsonl from predict_vlm.py / ensemble_rerank.py")
    group.add_argument("--csv-zip", type=str, help="Path to JARVIS AtomGen .csv.zip submission")
    ap.add_argument("--data-dir", type=str, default="data/hf_dataset")
    ap.add_argument("--split", type=str, default="test", choices=["train", "test"])
    ap.add_argument("--expected-count", type=int, default=352)
    ap.add_argument("--top-worst", type=int, default=15)
    ap.add_argument("--no-pymatgen", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    ap.add_argument("--plot-worst", action="store_true")
    ap.add_argument("--forward-checkpoint", type=str, default="checkpoints/forward_stem_hybrid.pt")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.predictions:
        evaluate_predictions_jsonl(args)
    else:
        evaluate_csv_zip(args)


if __name__ == "__main__":
    main()
