# Microscopy-Hackathon-2026-2.8 (`feat/physics-retrieval-abs`)

Repository for **Group 04 (TU Wien)** — Problem 2.8: *"Atomic structure from STEM images (Kamal Choudhary, Johns Hopkins University)"*.

This branch adds an **ultra-fast, M3-MacBook-Air-friendly blind inverse solver** (`PhysicsPrototypeRetriever` + tiny 25k-param 3D `(c, z)` MLP) on top of our **Physics-Informed Differentiable Forward STEM Generative Model** (`HybridSTEMGenerator`) and **2D ACF/FFT Lattice Extractor** (`src/lattice_fft.py`).

- **Zero external data, zero pretrained weights** (trained strictly on the HF `train` split).
- **Trains in ~3 seconds** locally on an M3 MacBook Air CPU.
- Produces complete, verified **JARVIS-Leaderboard `AtomGen` POSCAR `.csv.zip`** submissions end-to-end.

---

## Blind End-to-End Held-Out Validation Results (`N = 314`, internal `val` split)

| Metric (100% blind: `image` + `question` only) | `feat/physics-retrieval-abs` | Hackathon Target |
|---|---:|---:|
| Exact Unit-Cell Atom Count (`Z_cell`) Match | **98.7% (310 / 314)** | — |
| Lattice `MAE(a)` (mean / median) | **0.0188 Å / 0.0043 Å** (`99.7% < 0.30 Å`) | **< 0.30 Å** |
| Lattice `MAE(b)` / `MAE(c)` / `MAE(γ)` | **0.0433 Å / 0.1906 Å / 0.48°** | — |
| 2D Periodic Atomic RMSD (mean / median) | **0.0772 Å / 0.0097 Å** (`87.9% < 0.10 Å`) | **< 0.10 Å** |
| 3D Periodic Atomic RMSD (mean / median) | **0.1563 Å / 0.0692 Å** (`65.6% < 0.10 Å`) | **< 0.10 Å** |
| STEM Image Reconstruction RMSE | **9.70 / 255** | — |
| Retriever Training Time (M3 CPU) | **3.0 s** | — |
| Blind Inference Time (M3 CPU, 7 workers) | **0.60 s / crystal** (314 in 3m 08s) | — |

### Run Locally on M3 MacBook Air
```bash
# 1) Train deduplicated prototype library (200 prototypes) + 3D (c, z) MLP (~3s on CPU)
.venv/bin/python scripts/train_retrieval.py

# 2) Run 100% blind end-to-end evaluation on all 314 held-out val crystals + export AtomGen csv.zip
.venv/bin/python scripts/eval_retrieval_abs.py --top-k 4

# 3) (Final submission only) Train on all 3,142 clean HF train samples & predict the 352 test images
.venv/bin/python scripts/train_retrieval.py --full-train --out checkpoints/physics_retriever_full.pt
.venv/bin/python scripts/predict_test_retrieval_abs.py --out-zip outputs/AI-AtomGen-stem-c2db-test-rmsd.csv.zip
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
# Option A: uv / pip
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt

# Option B: Conda
conda env create -f environment.yml
conda activate microscopy-stem-forward

# Option C: Docker
docker build -t stem-forward .
docker run --rm -v "$PWD/data:/workspace/data" -v "$PWD/checkpoints:/workspace/checkpoints" -v "$PWD/outputs:/workspace/outputs" stem-forward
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
