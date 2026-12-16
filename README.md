# Microscopy-Hackathon-2026-2.8

Repository for **Group 04 (TU Wien)** — Problem 2.8: *"Atomic structure from STEM images (Kamal Choudhary, Johns Hopkins University)"*.

Our final pipeline combines a **LoRA fine-tuned Qwen2.5-VL-7B inverse model with FFT/ACF lattice hints** and a **Physics Prototype Retriever + 3D `(c, z)` predictor**, judged and refined by a **Physics-Informed Differentiable Forward STEM Simulator (`HybridSTEMGenerator`)**, followed by **train-only 3D post-processing** (formula/density repair + `HistGradientBoosting` out-of-plane `z`-height refinement).

- **Trained strictly on the Hugging Face `train` split** (`knc6/microscopygpt-c2db-stem`: 3,142 clean images after removing 13 blank-noise train outliers; zero training on `test`).
- **Final JARVIS-Leaderboard `AtomGen` submissions** (`352/352` valid POSCARs, `0` atomic overlaps):
  - **Official AtomGen format** (`id,target,prediction`, single-line `\n`-escaped POSCARs matching `cdvae_example.ipynb` Cell 37/44): [`result/combined_pipeline/outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmse.csv.zip`](result/combined_pipeline/outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmse.csv.zip)
  - **Blind submission format** (`id,prediction`): [`result/combined_pipeline/outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip`](result/combined_pipeline/outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip)

---

## Final Blind Test Results (`N = 352`, HF `test` split)

All modules trained strictly on 100% of clean `train` (`3,142` images) and evaluated on the unseen 352-image `test` split (see [`result/combined_pipeline/RESULTS.md`](result/combined_pipeline/RESULTS.md) and [`result/combined_pipeline/outputs/test_scores_final.json`](result/combined_pipeline/outputs/test_scores_final.json)):

| Metric | 7B VLM (greedy) | 7B VLM + post | **Combined + post (submitted)** | Hackathon Target |
|---|---:|---:|---:|---:|
| **Official JARVIS `StructureMatcher` 3D RMSD (`rms_norm`)** | `0.0793` | `0.0752` | **`0.0324`** | **`< 0.10`** ✅ |
| **JARVIS Match Rate (`ltol=0.3, stol=0.5, angle_tol=10°`)** | `93.5%` | `95.2%` | **`96.0%`** (`90.6% < 0.10`) | higher = better |
| **Lattice `MAE(a)`** | `0.0826 Å` | `0.0827 Å` | **`0.0403 Å`** (`98.9% < 0.30 Å`) | **`< 0.30 Å`** ✅ |
| **2D Periodic Atomic RMSD (mean / median)** | `0.2959 / 0.0000 Å` | `0.2980 / 0.0000 Å` | **`0.0817 / 0.0087 Å`** (`87.8% < 0.10 Å`) | **`< 0.10 Å`** ✅ |
| **Lattice `MAE(b)` / `MAE(c)` / `MAE(γ)`** | `0.115 Å / 0.327 Å / 0.65°` | `0.114 Å / 0.331 Å / 0.65°` | **`0.089 Å / 0.224 Å / 0.89°`** | — |
| **Exact Composition (`Z_cell`) Match** | `96.3%` | `98.0%` | **`96.0%`** (`338 / 352`) | — |
| **Valid POSCARs / Atom Overlaps (`< 0.5 Å`)** | `100.0%` / `6` | `100.0%` / `3` | **`100.0% (352/352)` / `0`** | `100%` / `0` ✅ |

> **Note on 3D RMSD definitions:** The official JARVIS-Leaderboard `AI/AtomGen` metric uses `pymatgen.analysis.structure_matcher.StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10.0).get_rms_dist()`, which accounts for crystal symmetries and normalizes displacement by `(V/N)^(1/3)` — giving **`0.0324`** (`0.1271 Å` unnormalized `rms_A`). Using a custom unnormalized 3D periodic Hungarian RMSD (`allow_z_flip=True`, `scripts/score_atomgen_zip.py`), mean / median is `0.1502 Å / 0.0742 Å` because a single top-down 2D STEM projection directly observes `(x, y)` (2D RMSD `0.0817 Å`) while out-of-plane `z` must be inferred from composition and lattice context.

## Held-Out Validation Results (`N = 314`, internal 90/10 split of `train`)

All modules trained strictly on the `2,828` `train_fit` images and evaluated blind on the `314` held-out `val` images:

| Model (`val`, `N = 314`) | JARVIS `rms_norm` | JARVIS Match | `MAE(a)` | 2D RMSD `< 0.10 Å` |
|---|---:|---:|---:|---:|
| `Qwen2.5-VL-7B + hint` (greedy) | `0.0781` | `96.2%` | `0.0384 Å` | `68.5%` |
| `Qwen2.5-VL-7B + hint` (7 samples) + post | `0.0716` | `98.4%` | `0.0369 Å` | `69.4%` |
| **Combined (`7B` + Physics Retrieval + Forward Judge) + post** | **`0.0321`** | **`97.5%`** | **`0.0275 Å`** | **`88.2%`** |

### Reproducing & Scoring the Submission
```bash
# Full reproducible combined pipeline on GPU server (validation + final 100%-train test submission)
./run_combined_server.sh all      # modes: smoke | val | final | all | bench

# Fast physics-retrieval-only solver (~3s training on CPU, M3 MacBook Air friendly)
.venv/bin/python scripts/train_retrieval.py --full-train --out checkpoints/physics_retriever_full.pt
.venv/bin/python scripts/predict_test_retrieval_abs.py --out-zip outputs/AI-AtomGen-stem-c2db-test-rmsd.csv.zip

# Verify JARVIS .csv.zip submission integrity + official StructureMatcher & 2D/3D RMSD metrics
.venv/bin/python scripts/eval_3d_diagnostics.py --csv-zip result/combined_pipeline/outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmse.csv.zip --split test --out-json outputs/test_zip_diagnostics.json
.venv/bin/python scripts/score_atomgen_zip.py --zip-path result/combined_pipeline/outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmse.csv.zip --split test
```

---

## 1. Key Physics Discovered (Train Split Only)

Exploratory analysis (`scripts/eda/`) of the 3,155 training samples revealed:
- **Exact Field of View:** Fixed **12.80 Å × 12.80 Å** (`0.05 Å/pixel` at `256×256`, grayscale `uint8`).
- **2D Crystal Conventions:** 100% Miller index `(0 0 1)` with α = β = 90°, 2–12 atoms/cell, 61 unique elements; in-plane crystal orientation is a discrete crystallographic angle (multiples of 15°).
- **Per-Element Column Deduplication:** Stacked atoms of the **same** element at identical `(x, y)` collapse to 1× intensity, whereas stacked atoms of **different** elements add together before a nonlinear contrast curve (`Z^1.77`, `contrast_gamma ≈ 1.11`, effective single-atom scaling `~Z^1.97`).
- **Corrupted Train Outliers:** Exactly **13 / 3,155** train images are blank background noise (`max < 60`, `std ≈ 5.9/255`), automatically filtered out during forward-model training.
- **Correlated STEM Noise:** Image residuals exhibit signal-dependent variance plus strong nearest-neighbor spatial correlation (`dx_corr ≈ 0.85`).

---

## 2. Architecture (`src/`)

1. **`DifferentiablePhysicsRenderer`** ([src/physics_renderer.py](src/physics_renderer.py)):
   - Exact periodic 2D lattice replication in continuous Cartesian coordinates.
   - Smooth differentiable per-element deduplication (`dedup_sigma ≈ 0.014 Å`), learnable Z-contrast (`Z^α · exp(δ_Z)`), separable 4-Gaussian radial PSF, learnable min-max normalization + contrast gamma + affine calibration.
   - Emits 5 rich physics channels (`phys_img`, linear normalized potential, sharp core density, local atomic number map, stacked-column excess) with analytic gradients w.r.t. `(a, b, γ, frac_xy, rot, shift_x, shift_y)`.
2. **`CompactResidualUNet`** ([src/unet_refiner.py](src/unet_refiner.py)):
   - Lightweight smooth residual U-Net (`SiLU` + `GroupNorm` + zero-initialized bounded output head) refining subtle PSF/nonlinearity residuals while preserving clean gradients.
3. **`CorrelatedSTEMNoiseModel`** ([src/unet_refiner.py](src/unet_refiner.py)):
   - Empirical 2D noise amplitude spectrum + signal-dependent Poisson-Gaussian variance calibrated on training residuals, enabling photorealistic synthetic STEM image sampling (`add_noise=True`) alongside clean deterministic rendering (`add_noise=False`).
4. **Analysis-by-Synthesis Toolkit** ([src/analysis_by_synthesis.py](src/analysis_by_synthesis.py)):
   - `align_pose`: Fast 2-stage coarse-to-fine rigid 2D pose alignment.
   - `rerank_candidates`: Verifies and ranks candidate crystal structures from any inverse model.
   - `refine_structure`: Multi-stage differentiable test-time optimization (scale sweep → blurred MSE + FFT Bragg loss → full Hybrid refinement with physics-aware visibility weighting for low-Z atoms).
5. **JARVIS-Leaderboard Exporter** ([src/jarvis_export.py](src/jarvis_export.py)):
   - Exports predicted `CrystalStructure2D` objects to `AtomGen`-compatible POSCAR `.csv.zip`.

---

## 3. Held-Out Validation Results (Internal 90/10 Split Inside HF `train`)

| Forward STEM Generation (`val`, N = 314) | RMSE (/255) Mean (Med) | PSNR (dB) | SSIM | Pearson r |
|---|---:|---:|---:|---:|
| Uncalibrated Physics Baseline | 10.98 (9.87) | 27.59 | 0.721 | 0.9704 |
| Trained Physics Renderer (107 params) | 10.42 (9.56) | 28.05 | 0.731 | 0.9711 |
| **Hybrid Physics + Residual U-Net** | **10.40 (9.54)** | **28.06** | **0.730** | **0.9713** |

| Analysis-by-Synthesis (`val`) | Before AbS | After AbS | Hackathon Target |
|---|---:|---:|---:|
| Candidate Reranking Top-1 (20×5 cands) | — | **100.0% (20/20)** | — |
| Lattice `MAE(a)` | 0.2982 Å | **0.0042 Å** | < 0.30 Å |
| Lattice `MAE(b)` | 0.2722 Å | **0.0050 Å** | — |
| Lattice `MAE(γ)` | 1.20° | **0.34°** | — |
| 2D Atomic RMSD (mean) | 0.1468 Å | **0.0970 Å** | < 0.10 Å |
| Image Reconstruction RMSE (/255) | 34.88 | **9.49** | — |

---

## 4. Quickstart & Reproducibility

### Setup
```bash
# Option A: uv / pip (add -r requirements-vlm.txt for 7B VLM training/inference)
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements-vlm.txt

# Option B: Conda (full environment incl. pymatgen, scikit-learn, VLM deps)
conda env create -f environment.yml
conda activate microscopy-stem-2d

# Option C: Docker (full combined pipeline)
docker build -t stem-combined .
docker run --rm --gpus all \
  -v "$PWD/data:/workspace/data" \
  -v "$PWD/checkpoints:/workspace/checkpoints" \
  -v "$PWD/outputs:/workspace/outputs" \
  stem-combined
```

### Run End-to-End Pipeline
```bash
# Full reproducible run (download -> pose align train -> train forward -> evaluate AbS)
PYTHON=.venv/bin/python ./run.sh

# Full-capacity GPU cluster training (e.g. TU Wien NVIDIA GPU)
python scripts/train_forward.py \
  --device cuda \
  --physics-epochs 8 \
  --unet-epochs 30 \
  --unet-channels 24 \
  --crop-size 256 \
  --batch-size 16
```

### Generate Synthetic STEM Images (CLI)
```bash
.venv/bin/python scripts/generate_stem.py --out outputs/mos2_clean.png
.venv/bin/python scripts/generate_stem.py --noisy --seed 42 --out outputs/mos2_noisy.png
```

### Python API (Integrating with an Inverse Model)
```python
import numpy as np, torch
from src.crystal import parse_structure_text
from src.forward_model import HybridSTEMGenerator
from src.analysis_by_synthesis import rerank_candidates, refine_structure
from src.jarvis_export import export_atomgen_csv_zip

model, _ = HybridSTEMGenerator.load_checkpoint("checkpoints/forward_stem_hybrid.pt", device="cuda")

# 1) Rerank Top-K candidate predictions from an inverse model (e.g. VLM / Diffusion)
candidates = [parse_structure_text(txt) for txt in predicted_texts]
ranked = rerank_candidates(model, target_stem_img_01, candidates)

# 2) Differentiably refine the winning candidate against the observed STEM image
refined_struct, pose, metrics = refine_structure(model, target_stem_img_01, ranked[0].structure)

# 3) Export test predictions to JARVIS-Leaderboard AtomGen csv.zip
export_atomgen_csv_zip([(sample_id, refined_struct, None)], "outputs/AI-AtomGen-stem-c2db-test-rmsd.csv.zip")
```

---

## 5. VLM Inverse Model with Lattice Hints (`train_vlm.sh`)

LoRA fine-tune of **Qwen2.5-VL-7B-Instruct** (or Qwen3-VL-8B) as the inverse model
`STEM image + formula + lattice_fft hint -> structure text`. The prompt is the dataset question plus the
field of view plus the image-only ACF lattice hint from `src/lattice_fft.py`. On a 395-image train subset that hint
gives the exact lattice for 72% of images and the exact lattice or a known sublattice/supercell for about 99%.
Images are upsampled to 448 px (256 vision tokens). Training uses rot90 and intensity augmentation, and the loss
covers only the answer tokens. Inference produces 1 greedy + 7 sampled candidates, which are optionally reranked
and refined by the forward model (`rerank_candidates` / `refine_structure`).

```bash
pip install -r requirements-vlm.txt
./train_vlm.sh                                   # 2 GPUs: hints -> DDP train -> val metrics -> test csv.zip
MODEL=Qwen/Qwen3-VL-8B-Instruct OUT=checkpoints/vlm_qwen3vl8b ./train_vlm.sh
./train_vlm.sh --no-hint --output-dir checkpoints/vlm_nohint   # ablation
./train_vlm.sh --train-on-all                    # final model incl. internal val
```

| File | Role |
|---|---|
| `src/vlm_data.py` | hint cache, internal split (identical to `align_train_poses.py`), prompts, augmentation, collator |
| `src/vlm_infer.py` | model loading, batched generation, parse/RMSD metrics |
| `scripts/precompute_lattice_hints.py` | `data/lattice_hints.json` for train + test |
| `scripts/train_vlm.py` | PEFT LoRA + HF Trainer (torchrun), per-epoch generation eval, keeps `best/` adapter |
| `scripts/predict_vlm.py` | K-candidate decoding, AbS rerank/refine, `metrics.json` (val) / JARVIS `csv.zip` (test) |
