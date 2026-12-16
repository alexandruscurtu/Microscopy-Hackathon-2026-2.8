# Combined pipeline: 7B VLM + physics retrieval (analysis-by-synthesis) + post-processing

Branch `combined-vlm-physics` = `vlm-lattice-hint` (7B VLM with FFT lattice hint, 3D post-processing)
merged with `feat/physics-retrieval-abs` (prototype retriever + physics forward model judge).
The 7B's answers join the retriever's candidate pool; the physics forward model renders every
candidate, the best image match wins and is refined, then post-processing runs.

Run on the server with `run_combined_server.sh` (modes: smoke | val | final | all | bench).

## Validation (internal 90/10 split, 314 images; all modules trained on the 2,828 train_fit images)

| | 2D RMSD < 0.1 A | capped 2D | MAE(a) |
|---|---|---|---|
| 7B + hint (greedy) | 68.5% | 0.261 | 0.039 A |
| physics retrieval only | 87.9% | 0.086 | 0.018 A |
| combined | 88.2% | 0.089 | 0.028 A |

## Test (HF test split, 352 images; everything trained on 100% of train: 3,142 clean images)

| Metric | 7B (greedy) | 7B + post | Combined + post (submitted) |
|---|---|---|---|
| MAE a | 0.083 A | 0.083 A | 0.040 A |
| MAE b | 0.115 A | 0.115 A | 0.089 A |
| MAE c | 0.327 A | 0.331 A | 0.224 A |
| MAE gamma | 0.65 deg | 0.65 deg | 0.89 deg |
| 2D RMSD mean (comp-matched) | 0.296 A | 0.298 A | 0.082 A |
| 2D RMSD < 0.1 A | 64.8% | 65.3% | 87.8% |
| 2D capped mean (all images, fail = 1 A) | 0.299 A | 0.288 A | 0.108 A |
| 3D RMSD mean (comp-matched) | 0.429 A | 0.414 A | 0.186 A |
| 3D RMSD < 0.1 A | 34.4% | 42.1% | 59.7% |
| 3D capped mean | 0.397 A | 0.371 A | 0.187 A |
| composition correct | 96.3% | 98.0% | 96.0% |
| JARVIS StructureMatcher match | 93.5% | 95.2% | 96.0% |
| JARVIS rms_norm (mean over matched) | 0.079 | 0.075 | 0.032 |

Physics judge winners on test: retrieval 326, VLM 26. Combined right where the 7B is wrong: 94
images; the reverse: 14 (oracle of the two: 91.8%).

Submission: `outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip`.
Scores: `outputs/test_scores_final.json` (from `scripts/score_test.py`). Logs: `logs/`.
