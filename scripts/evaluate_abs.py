"""Evaluate Analysis-by-Synthesis (Candidate Reranking + Differentiable Structure Refinement).

Runs strictly on the held-out internal validation split (inside HF train split, NEVER touches test).
Tests two hackathon-critical capabilities:
  1. Verification & Reranking: Selecting the best crystal structure among noisy/wrong candidates.
  2. Differentiable Test-Time Refinement: Pulling noisy initial predictions (MAE(a) ~ 0.35 A,
     RMSD ~ 0.15 A — failing targets) well below the hackathon targets (MAE(a) < 0.3 A, RMSD < 0.1 A).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from datasets import load_from_disk

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis_by_synthesis import align_pose, refine_structure, rerank_candidates
from src.crystal import CrystalStructure2D, compute_2d_structure_rmsd, parse_structure_text
from src.forward_model import HybridSTEMGenerator


def perturb_structure(
    struct: CrystalStructure2D,
    rng: np.random.Generator,
    lat_noise_A: float = 0.35,
    gamma_noise_deg: float = 2.5,
    coord_noise_A: float = 0.15,
) -> CrystalStructure2D:
    """Create a realistic noisy initial guess mimicking an imperfect inverse-model prediction."""
    s = copy.deepcopy(struct)
    # Perturb lattice lengths (keep symmetric if original a == b? Perturb independently for a harder test!)
    da = float(rng.uniform(-lat_noise_A, lat_noise_A))
    # Guarantee noticeable error >= 0.15 A on a
    if abs(da) < 0.15:
        da = 0.25 if da >= 0 else -0.25
    db = float(rng.uniform(-lat_noise_A, lat_noise_A))
    if abs(db) < 0.15:
        db = 0.25 if db >= 0 else -0.25
    s.a = float(np.clip(struct.a + da, 2.2, 11.5))
    s.b = float(np.clip(struct.b + db, 2.2, 11.5))
    s.gamma = float(np.clip(struct.gamma + rng.uniform(-gamma_noise_deg, gamma_noise_deg), 55.0, 130.0))

    # Perturb fractional coordinates corresponding to ~coord_noise_A Cartesian displacement
    L_inv = np.linalg.inv(struct.lattice_matrix_2d())
    cart_noise = rng.normal(0.0, coord_noise_A / np.sqrt(2.0), size=(struct.num_atoms, 2))
    frac_noise = cart_noise @ L_inv
    s.frac_coords = struct.frac_coords.copy()
    s.frac_coords[:, :2] = (struct.frac_coords[:, :2] + frac_noise) % 1.0
    return s


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/forward_stem_hybrid.pt")
    parser.add_argument("--data-dir", type=str, default="data/hf_dataset")
    parser.add_argument("--aligned-json", type=str, default="data/train_aligned.json")
    parser.add_argument("--n-rerank", type=int, default=20)
    parser.add_argument("--n-refine", type=int, default=16)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = HybridSTEMGenerator.load_checkpoint(args.checkpoint, device=device)
    model.eval()

    ds = load_from_disk(args.data_dir)
    train_ds = ds["train"]
    with open(args.aligned_json) as f:
        aligned = json.load(f)

    val_records = [
        r for r in aligned["records"]
        if (not r.get("is_corrupted_dark", False)) and r.get("internal_split") == "val"
    ]
    print(f"Loaded {len(val_records)} held-out validation samples (from HF train split).")

    rng = np.random.default_rng(args.seed)

    # ==============================================================
    # TEST 1: Candidate Verification & Reranking (Top-1 Accuracy)
    # ==============================================================
    print(f"\n=== Test 1: Candidate Verification & Reranking ({args.n_rerank} val samples, 5 candidates each) ===")
    t0 = time.time()
    top1_hits = 0
    margins = []
    for k in range(min(args.n_rerank, len(val_records))):
        rec = val_records[k]
        row = train_ds[int(rec["train_idx"])]
        true_s = parse_structure_text(row["answer"], sample_id=row["id"])
        target = torch.from_numpy(np.asarray(row["image"], dtype=np.float32) / 255.0).to(device)

        # Build 4 hard distractors
        d_lat = copy.deepcopy(true_s)
        d_lat.a = float(np.clip(true_s.a + rng.choice([-0.35, 0.35]), 2.2, 11.5))
        d_lat.b = float(np.clip(true_s.b + rng.choice([-0.35, 0.35]), 2.2, 11.5))

        d_coord = perturb_structure(true_s, rng, lat_noise_A=0.05, gamma_noise_deg=0.5, coord_noise_A=0.22)
        d_both = perturb_structure(true_s, rng, lat_noise_A=0.40, gamma_noise_deg=3.0, coord_noise_A=0.18)

        other_rec = val_records[(k + 17) % len(val_records)]
        other_row = train_ds[int(other_rec["train_idx"])]
        d_other = parse_structure_text(other_row["answer"], sample_id=other_row["id"])

        cands = [d_lat, d_coord, true_s, d_both, d_other]
        ranked = rerank_candidates(model, target, cands)
        hit = ranked[0].index == 2
        if hit:
            top1_hits += 1
        margin = ranked[1].score - ranked[0].score
        margins.append(margin)
        if k < 8 or not hit:
            print(
                f"  [{k:2d}] {row['id'].split('-')[0]:12s} | winner=idx {ranked[0].index} ({'TRUE' if hit else 'WRONG'}) "
                f"| best_rmse={ranked[0].metrics['rmse_255']:5.2f} vs 2nd_rmse={ranked[1].metrics['rmse_255']:5.2f}"
            )
    acc = top1_hits / max(min(args.n_rerank, len(val_records)), 1)
    print(f"Reranking Top-1 Accuracy: {top1_hits}/{min(args.n_rerank, len(val_records))} ({100*acc:.1f}%) in {time.time()-t0:.1f}s")

    # ==============================================================
    # TEST 2: Differentiable Analysis-by-Synthesis Refinement
    # ==============================================================
    print(f"\n=== Test 2: Differentiable Structure Refinement ({args.n_refine} val samples) ===")
    t0 = time.time()
    init_err_a, ref_err_a = [], []
    init_err_b, ref_err_b = [], []
    init_err_g, ref_err_g = [], []
    init_rmsds, ref_rmsds = [], []
    init_img_rmses, ref_img_rmses = [], []
    demo_rows = []

    for k in range(min(args.n_refine, len(val_records))):
        rec = val_records[k]
        row = train_ds[int(rec["train_idx"])]
        true_s = parse_structure_text(row["answer"], sample_id=row["id"])
        target = torch.from_numpy(np.asarray(row["image"], dtype=np.float32) / 255.0).to(device)

        noisy_s = perturb_structure(true_s, rng, lat_noise_A=0.40, gamma_noise_deg=2.5, coord_noise_A=0.16)
        init_pose, init_m = align_pose(model, target, noisy_s, use_unet_for_score=True)

        refined_s, ref_pose, ref_m = refine_structure(
            model, target, noisy_s,
            coarse_steps=80, fine_steps=50,
            refine_coords=True, refine_gamma=True,
            use_unet_in_fine=True,
        )

        ea0, ea1 = abs(noisy_s.a - true_s.a), abs(refined_s.a - true_s.a)
        eb0, eb1 = abs(noisy_s.b - true_s.b), abs(refined_s.b - true_s.b)
        eg0, eg1 = abs(noisy_s.gamma - true_s.gamma), abs(refined_s.gamma - true_s.gamma)
        r0 = compute_2d_structure_rmsd(noisy_s, true_s)
        r1 = compute_2d_structure_rmsd(refined_s, true_s)

        init_err_a.append(ea0); ref_err_a.append(ea1)
        init_err_b.append(eb0); ref_err_b.append(eb1)
        init_err_g.append(eg0); ref_err_g.append(eg1)
        init_rmsds.append(r0); ref_rmsds.append(r1)
        init_img_rmses.append(init_m["rmse_255"]); ref_img_rmses.append(ref_m["rmse_255"])

        print(
            f"  [{k:2d}] {row['id'].split('-')[0]:12s} | "
            f"|da|: {ea0:.3f}->{ea1:.3f}A | |db|: {eb0:.3f}->{eb1:.3f}A | "
            f"|dg|: {eg0:.2f}->{eg1:.2f}deg | RMSD: {r0:.3f}->{r1:.3f}A | "
            f"imgRMSE: {init_m['rmse_255']:5.2f}->{ref_m['rmse_255']:5.2f}"
        )

        if len(demo_rows) < 4:
            with torch.no_grad():
                im_init, _ = model.forward_from_structure(noisy_s, pose=init_pose, device=device)
                im_ref, _ = model.forward_from_structure(refined_s, pose=ref_pose, device=device)
            demo_rows.append((
                row["id"].split("-")[0],
                target.cpu().numpy() * 255.0,
                im_init.cpu().numpy() * 255.0,
                im_ref.cpu().numpy() * 255.0,
                ea0, ea1, r0, r1, init_m["rmse_255"], ref_m["rmse_255"],
            ))

    summary = {
        "reranking_top1_acc": acc,
        "reranking_n": min(args.n_rerank, len(val_records)),
        "refine_n": len(init_err_a),
        "mae_a_before_A": float(np.mean(init_err_a)),
        "mae_a_after_A": float(np.mean(ref_err_a)),
        "mae_b_before_A": float(np.mean(init_err_b)),
        "mae_b_after_A": float(np.mean(ref_err_b)),
        "mae_gamma_before_deg": float(np.mean(init_err_g)),
        "mae_gamma_after_deg": float(np.mean(ref_err_g)),
        "rmsd_before_A": float(np.mean(init_rmsds)),
        "rmsd_after_A": float(np.mean(ref_rmsds)),
        "rmsd_median_after_A": float(np.median(ref_rmsds)),
        "img_rmse_before": float(np.mean(init_img_rmses)),
        "img_rmse_after": float(np.mean(ref_img_rmses)),
    }
    print(f"\n================ ANALYSIS-BY-SYNTHESIS SUMMARY ({time.time()-t0:.1f}s) ================")
    print(f"  Candidate Reranking Top-1 : {100*acc:.1f}% ({top1_hits}/{summary['reranking_n']})")
    print(f"  Lattice MAE(a)            : {summary['mae_a_before_A']:.4f} A -> {summary['mae_a_after_A']:.4f} A  (target < 0.30 A)")
    print(f"  Lattice MAE(b)            : {summary['mae_b_before_A']:.4f} A -> {summary['mae_b_after_A']:.4f} A")
    print(f"  Lattice MAE(gamma)        : {summary['mae_gamma_before_deg']:.2f} deg -> {summary['mae_gamma_after_deg']:.2f} deg")
    print(f"  2D Atomic RMSD (mean/med) : {summary['rmsd_before_A']:.4f} A -> {summary['rmsd_after_A']:.4f} A / {summary['rmsd_median_after_A']:.4f} A  (target < 0.10 A)")
    print(f"  Image RMSE (/255)         : {summary['img_rmse_before']:.2f} -> {summary['img_rmse_after']:.2f}")

    out_json = Path("outputs/abs_eval_metrics.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    # Save visual refinement demo
    if demo_rows:
        fig, axes = plt.subplots(len(demo_rows), 4, figsize=(13, 3.2 * len(demo_rows)))
        if len(demo_rows) == 1:
            axes = axes[None, :]
        for i, (name, t_im, i_im, r_im, ea0, ea1, r0, r1, ir0, ir1) in enumerate(demo_rows):
            axes[i, 0].imshow(t_im, cmap="gray", vmin=0, vmax=255)
            axes[i, 0].set_title(f"Target STEM ({name})", fontsize=9)
            axes[i, 1].imshow(i_im, cmap="gray", vmin=0, vmax=255)
            axes[i, 1].set_title(f"Noisy Init: |da|={ea0:.2f}A RMSD={r0:.2f}A", fontsize=9)
            axes[i, 2].imshow(r_im, cmap="gray", vmin=0, vmax=255)
            axes[i, 2].set_title(f"After AbS: |da|={ea1:.3f}A RMSD={r1:.3f}A", fontsize=9)
            axes[i, 3].imshow(t_im - r_im, cmap="RdBu_r", vmin=-35, vmax=35)
            axes[i, 3].set_title(f"Residual (RMSE {ir0:.1f}->{ir1:.1f})", fontsize=9)
            for c in range(4):
                axes[i, c].axis("off")
        plt.tight_layout()
        demo_path = Path("outputs/abs_refinement_demo.png")
        plt.savefig(demo_path, dpi=150)
        plt.close(fig)
        print(f"Saved AbS refinement visual demo to {demo_path.resolve()}")


if __name__ == "__main__":
    main()
