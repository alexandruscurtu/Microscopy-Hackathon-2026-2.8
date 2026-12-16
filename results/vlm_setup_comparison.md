# Image→structure VLM: does an image-measured lattice in the prompt help?

**TL;DR:** Yes. Adding a, b, γ measured from the image to the prompt meets both
challenge targets on our validation split (MAE(a) 0.236 Å, RMSD 0.084). The plain
VLM meets only the RMSD target, and a no-ML lookup baseline meets only the MAE(a) target.

## Setups
| | Input → output |
|---|---|
| Baseline | No ML. Copy the training structure with the same formula (or stoichiometry pattern) and the closest image-measured lattice |
| Setup 1 | Qwen2-VL-2B + LoRA: image + question → answer text |
| Setup 2 | Same as setup 1, plus "measured a, b, γ" (autocorrelation, 0.05 Å/px) in the prompt |

**Training:** both setups use the same settings. Image size 280, 2 epochs, effective batch 8,
lr 2e-4, LoRA r=16, seed 0, trained on 2,828 images. About 1 h each on an RTX 3000 Ada (8 GB).

**Validation:** the same 314-image split as `scripts/align_train_poses.py` (seed 42, blank images removed).
The test set is not used.

## Results (validation, leaderboard metric)
| | Baseline | Setup 1 | Setup 2 | Target |
|---|---|---|---|---|
| MAE(a) Å | 0.299 | 0.441 | **0.236** | < 0.3 |
| a within 0.3 Å | 75% | 56% | **82%** | |
| MAE(γ) ° | 7.1 | 7.6 | **1.1** | |
| RMSD | 0.132 | 0.096 | **0.084** | < 0.1 |
| Match rate | 68% | 70% | **85%** | |
| Composition correct | 89% | 86% | **90%** | |

RMSD = `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist`, as in
jarvis_leaderboard. Unmatched structures are dropped, so read it with the match rate.

## Takeaways
- **The plain VLM gets the atom arrangement right but misreads the cell size.**
  Its median a error is 0.25 Å. The image-measured lattice is accurate to 0.03 Å
  when it shows the true cell.
- **In about 32% of images, the visible repeat is a sub-cell** (mostly ½ the area).
  Setup 2 learns when to scale it up. `src/lattice_fft.py`'s hint (centred / 2× candidates)
  could help further, and is the natural setup 3.
- **Next:** another seed to confirm, z from bond lengths or ML-potential relaxation,
  and a 7B model on the cluster.
