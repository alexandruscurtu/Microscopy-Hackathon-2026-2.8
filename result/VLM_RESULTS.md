# VLM inverse model: validation results

Task: STEM image + chemical formula (+ optional FFT lattice hint) -> full 2D crystal structure text.
Val = internal held-out split of the HF **train** split (314 images; same split as the forward-model /
AbS results). The HF test split was not used. All numbers: greedy decoding, one answer per image,
no analysis-by-synthesis reranking.

Pipeline: (1) `src/lattice_fft.py` computes an image-only lattice hint (FFT autocorrelation, no learning);
(2) a Qwen2.5-VL model + LoRA (r=32, all linear layers incl. the vision tower) receives image +
formula question + field of view + hint and writes the whole structure itself.

| Run | Model | Epochs | MAE(a) | MAE(gamma) | composition correct | 2D RMSD < 0.1 A | 2D RMSD mean* | capped score |
|---|---|---|---|---|---|---|---|---|
| retrieval baseline (no learning) | - | - | 0.087 A | 0.60 deg | 95.9% | 58.3% | 0.371 | 0.345 |
| `vlm_qwen25vl-3b_nohint` | Qwen2.5-VL-3B-Instruct | 3 | 0.321 A | 3.04 deg | 90.1% | 58.3% | 0.348 | 0.373 |
| `vlm_qwen25vl-3b_hint` | Qwen2.5-VL-3B-Instruct | 3 | 0.078 A | 0.37 deg | 92.4% | 65.3% | 0.263 | 0.296 |
| **`vlm_qwen25vl-7b_hint`** | **Qwen2.5-VL-7B-Instruct** | 4 | **0.038 A** | 0.37 deg | **96.5%** | **68.2%** | 0.268 | **0.270** |
| target | | | < 0.3 A | | | | < 0.1 A | |

\* mean over composition-matched samples. Capped score = mean of min(RMSD, 1 A), failures count as 1 A (lower is better).
2D RMSD = periodic in-plane atomic RMSD with optimal origin shift (`src/crystal.py:compute_2d_structure_rmsd`).

Findings
- The FFT hint is what makes the lattice accurate: without it MAE(a) = 0.32 A (misses the target); with it
  0.08 A (3B) / 0.04 A (7B). It also adds about 7 points of RMSD < 0.1 A.
- 7B > 3B by about 3 points at twice the training cost; both with hint beat the retrieval baseline.
- RMSD is bimodal (about 0 A when the structure type is right, about 0.9 A when it is wrong), so the mean target
  (< 0.1 A) is still missed; the next gains are in candidate selection (multi-sample + formula filter,
  AbS physics reranking), not longer training.

Training setup: 2x RTX 3090, bf16, gradient checkpointing, global batch 16, lr 1e-4 cosine, rot90 + intensity
augmentation; 7B: ~2 h, 3B: ~50 min. Per-run files: `run_config.json`, `gen_eval.jsonl` (per-epoch val subset),
`val_eval/metrics.json`, `val_eval/predictions.jsonl`.
