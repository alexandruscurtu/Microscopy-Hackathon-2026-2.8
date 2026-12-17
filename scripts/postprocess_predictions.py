"""Apply train-only 3D post-processing (formula repair, supercell snap, z-GBR) to VLM predictions.

Strictly trains lookup + z-height regressor on `train_fit` (or `train_fit + val` ONLY when
`--split test --include-val` is passed). Never leaks validation or test answers.

Examples:
  # Evaluate post-processing on held-out val predictions (with before/after 3D comparison)
  python scripts/postprocess_predictions.py \
    --predictions result/vlm_qwen25vl-7b_hint/val_eval/predictions.jsonl \
    --split val --out-dir outputs/postprocess_7b_val

  # Post-process test predictions and export validated JARVIS .csv.zip
  python scripts/postprocess_predictions.py \
    --predictions outputs/vlm_test/predictions.jsonl \
    --split test --include-val --out-dir outputs/postprocess_7b_test
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.crystal import parse_structure_text
from src.jarvis_export import export_atomgen_csv_zip
from src.metrics_3d import (
    evaluate_pair_3d,
    summarize_3d_results,
    summarize_by_symmetry,
    validate_poscar_structure,
)
from src.postprocess_3d import (
    MAX_AREA_PER_ATOM,
    MIN_AREA_PER_ATOM,
    RetrievalFormulaRepair,
    ZHeightCorrector,
    snap_lattice_supercell,
)
from src.vlm_data import internal_split, load_hf_dataset, load_or_compute_hints
from src.vlm_infer import try_parse


def _fmt(val: Any, fmt: str = ".4f") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return format(float(val), fmt)


def _print_compare(label_a: str, a: Dict[str, Any], label_b: str, b: Dict[str, Any]) -> None:
    print(f"\n=== Comparison: {label_a}  -->  {label_b} (N={b['n']}) ===")
    rows = [
        ("comp_match_rate (%)", a["comp_match_rate"] * 100, b["comp_match_rate"] * 100, ".2f"),
        ("MAE(a) [target <0.30 A]", a["mae_a"], b["mae_a"], ".4f"),
        ("MAE(b) [A]", a["mae_b"], b["mae_b"], ".4f"),
        ("MAE(c) [A]", a["mae_c"], b["mae_c"], ".4f"),
        ("MAE(gamma) [deg]", a["mae_gamma"], b["mae_gamma"], ".3f"),
        ("a within 0.30 A (%)", a["lattice_a_within_0.3A"] * 100, b["lattice_a_within_0.3A"] * 100, ".2f"),
        ("3D periodic RMSD mean [A]", a["rmsd_3d_mean"], b["rmsd_3d_mean"], ".4f"),
        ("no_overlap_rate (%)", a["no_overlap_rate"] * 100, b["no_overlap_rate"] * 100, ".2f"),
    ]
    if a.get("pymatgen_available") and b.get("pymatgen_available"):
        rows.extend([
            ("pymatgen match_rate (%)", a["pmg_match_rate"] * 100, b["pmg_match_rate"] * 100, ".2f"),
            ("pymatgen strict_match (%)", a["pmg_strict_match_rate"] * 100, b["pmg_strict_match_rate"] * 100, ".2f"),
            ("pymatgen rms_norm [target <0.10]", a["pmg_rms_norm_mean"], b["pmg_rms_norm_mean"], ".4f"),
            ("pymatgen rms_A [A]", a["pmg_rms_A_mean"], b["pmg_rms_A_mean"], ".4f"),
            ("pymatgen rms_norm < 0.10 (%)", a["pmg_rms_norm_below_0.1"] * 100, b["pmg_rms_norm_below_0.1"] * 100, ".2f"),
        ])
    for name, va, vb, fmt in rows:
        delta = (vb - va) if (va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb)) else float("nan")
        d_str = f"{delta:+{fmt}}" if math.isfinite(delta) else "n/a"
        print(f"  {name:34s}: {_fmt(va, fmt):>8s}  -->  {_fmt(vb, fmt):>8s}  ({d_str})")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="3D post-processing (formula repair + lattice snap + z-GBR).")
    ap.add_argument("--predictions", required=True, help="Input predictions.jsonl")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--data-dir", default="data/hf_dataset")
    ap.add_argument("--hints", default="data/lattice_hints.json")
    ap.add_argument("--out-dir", default="outputs/postprocessed")
    ap.add_argument("--include-val", action="store_true", help="Fit lookup & z-model on train_fit+val (test only)")
    ap.add_argument("--no-repair", action="store_true", help="Disable formula-violating retrieval repair")
    ap.add_argument("--no-density-repair", action="store_true", help="Disable area_per_atom density repair")
    ap.add_argument("--min-area-per-atom", type=float, default=MIN_AREA_PER_ATOM)
    ap.add_argument("--max-area-per-atom", type=float, default=MAX_AREA_PER_ATOM)
    ap.add_argument("--snap", action="store_true", help="Enable supercell lattice snap (opt-in; helps smaller VLMs)")
    ap.add_argument("--no-z", action="store_true", help="Disable GBR z-height correction")
    ap.add_argument("--snap-tol", type=float, default=0.06, help="Max relative a/b error for supercell snap")
    ap.add_argument("--snap-ang-tol", type=float, default=4.0, help="Max gamma error (deg) for supercell snap")
    ap.add_argument("--snap-min-conf", type=float, default=0.55, help="Min lattice_fft confidence to snap")
    ap.add_argument("--z-blend", type=float, default=1.0, help="Blend weight for GBR z-height (1.0=replace)")
    ap.add_argument("--z-noise", type=float, default=0.3, help="Noise std (A) for z-GBR training")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="Workers if computing lattice_hints.json")
    ap.add_argument("--no-pymatgen", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.include_val and args.split == "val":
        raise SystemExit("--include-val with --split val would leak validation answers!")

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = load_hf_dataset(args.data_dir)
    hints = load_or_compute_hints(ds, args.hints, workers=args.workers)
    train_fit, val_idx, _ = internal_split(hints)
    fit_indices = train_fit + (val_idx if args.include_val else [])

    hf_train = ds["train"]
    fit_questions = [hf_train[i]["question"] for i in fit_indices]
    fit_answers = [hf_train[i]["answer"] for i in fit_indices]
    fit_hints = [hints["train"][i] for i in fit_indices]

    repairer = None
    if not args.no_repair:
        repairer = RetrievalFormulaRepair(fit_questions, fit_answers, fit_hints)
        print(f"Built formula-repair lookup table on {len(fit_indices)} train structures.")

    z_corr = None
    if not args.no_z:
        tz = time.time()
        z_corr = ZHeightCorrector.fit(fit_answers, noise=args.z_noise, copies=3, seed=args.seed)
        print(f"Trained HistGradientBoosting z-height corrector on {len(fit_indices)} structures in {time.time() - tz:.1f}s.")

    hf_split = "test" if args.split == "test" else "train"
    split_ds = ds[hf_split]
    split_hints = hints[hf_split]
    id_to_idx = {str(split_ds[i]["id"]): i for i in range(len(split_ds))}

    in_recs = [json.loads(ln) for ln in open(args.predictions, encoding="utf-8") if ln.strip()]
    out_recs: List[Dict[str, Any]] = []
    stats: Counter[str] = Counter()

    before_evals: List[Dict[str, Any]] = []
    after_evals: List[Dict[str, Any]] = []

    for r in in_recs:
        sid = str(r["id"])
        idx = int(r["idx"]) if r.get("idx") is not None else id_to_idx[sid]
        row = split_ds[idx]
        hint = split_hints[idx]

        pred_before = try_parse(r["prediction"], sample_id=sid)
        s = pred_before
        tags: List[str] = []

        if repairer is not None:
            s, did_rep, rep_mode = repairer.repair_if_needed(
                s,
                row["question"],
                hint,
                sample_id=sid,
                check_density=not args.no_density_repair,
                min_area_per_atom=args.min_area_per_atom,
                max_area_per_atom=args.max_area_per_atom,
            )
            if did_rep:
                stats[rep_mode] += 1
                tags.append(rep_mode)

        if args.snap and s is not None:
            s, did_snap = snap_lattice_supercell(
                s, hint, rel_tol=args.snap_tol, ang_tol=args.snap_ang_tol, min_conf=args.snap_min_conf
            )
            if did_snap:
                stats["lattice_snapped"] += 1
                tags.append("snap")

        if z_corr is not None and s is not None:
            s = z_corr.correct(s, blend=args.z_blend)
            stats["z_corrected"] += 1
            tags.append("z_gbr")

        new_rec = dict(r)
        if s is not None:
            new_rec["prediction"] = s.to_answer_text().strip()
        base_src = str(r.get("source", "vlm"))
        new_rec["source"] = f"{base_src}+{'+'.join(tags)}" if tags else base_src
        out_recs.append(new_rec)

        if args.split == "val":
            true_s = parse_structure_text(row["answer"], sample_id=sid)
            before_evals.append(evaluate_pair_3d(pred_before, true_s, run_pymatgen=not args.no_pymatgen))
            after_evals.append(evaluate_pair_3d(s, true_s, run_pymatgen=not args.no_pymatgen))

    out_jsonl = out_dir / "predictions.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in out_recs:
            f.write(json.dumps(rec) + "\n")
    print(f"Post-processed {len(out_recs)} predictions in {time.time() - t0:.1f}s | actions={dict(stats)}")
    print(f"Saved -> {out_jsonl.resolve()}")

    if args.split == "test":
        preds = []
        preds_with_target = []
        n_valid, n_overlap = 0, 0
        for rec in out_recs:
            sid = str(rec["id"])
            s = parse_structure_text(rec["prediction"], sid)
            v = validate_poscar_structure(s)
            if v["poscar_valid"]:
                n_valid += 1
            if v["has_atom_overlap"]:
                n_overlap += 1
            preds.append((sid, s, None))
            idx = rec.get("idx")
            if idx is None:
                idx = id_to_idx.get(sid)
            row = split_ds[int(idx)] if idx is not None else None
            t_s = parse_structure_text(row["answer"], sid) if (row is not None and row.get("answer")) else None
            preds_with_target.append((sid, s, t_s))
        zip_path = export_atomgen_csv_zip(preds, out_dir / "AI-AtomGen-stem-c2db-test-rmsd.csv.zip")
        print(f"JARVIS submission -> {zip_path.resolve()} (valid={n_valid}/{len(preds)}, overlaps={n_overlap})")
        if any(t is not None for _, _, t in preds_with_target):
            rmse_zip = export_atomgen_csv_zip(preds_with_target, out_dir / "AI-AtomGen-stem-c2db-test-rmse.csv.zip")
            print(f"JARVIS AtomGen (Cell-37 id,target,prediction) -> {rmse_zip.resolve()}")
        return

    before_sum = summarize_3d_results(before_evals)
    after_sum = summarize_3d_results(after_evals)
    by_sym_after = summarize_by_symmetry(after_evals)
    _print_compare("BEFORE postprocess", before_sum, "AFTER postprocess", after_sum)

    report = {
        "input": str(args.predictions),
        "config": vars(args),
        "actions": dict(stats),
        "before": before_sum,
        "after": after_sum,
        "after_by_symmetry": by_sym_after,
    }
    report_path = out_dir / "postprocess_3d_comparison.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved full before/after report -> {report_path.resolve()}")


if __name__ == "__main__":
    main()
