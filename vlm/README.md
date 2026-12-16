# VLM experiments: setup 1 vs setup 2

- **Setup 1:** image + question → structure text
- **Setup 2:** image + question + a, b, γ measured from the image → structure text

Everything else is identical: model (Qwen2-VL-2B, LoRA), epochs, learning rate, seed, and the 90/10 split (the same as the forward-model repo: 2,828 fit / 314 val, 13 blank images removed).

## Steps (PowerShell, run inside this folder)

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python prepare_data.py --data-dir ..\data --out prepared              # ~1-2 min, CPU

python baseline.py --split val --out runs\baseline\pred_val.jsonl    # no-ML reference
python evaluate.py --pred runs\baseline\pred_val.jsonl

python train_vlm.py --setup 1 --out runs\setup1 --limit 50 --epochs 1   # 2-min smoke test first
python train_vlm.py --setup 1 --out runs\setup1
python train_vlm.py --setup 2 --out runs\setup2

python predict.py --adapter runs\setup1\best --split val --out runs\setup1\pred_val.jsonl
python predict.py --adapter runs\setup2\best --split val --out runs\setup2\pred_val.jsonl
python evaluate.py --pred runs\setup1\pred_val.jsonl
python evaluate.py --pred runs\setup2\pred_val.jsonl
```

For the submission, take the better setup and run `predict.py --split test`. Then run `export_submission.py --pred <pred_test.jsonl> --fallback runs\baseline\pred_test.jsonl`. Before that, create the baseline's test predictions with `baseline.py --split test --out runs\baseline\pred_test.jsonl`.

## Files
| File | Purpose |
|---|---|
| `lattice.py` | measures a, b, γ from an image (autocorrelation, 0.05 Å/px) |
| `prepare_data.py` | images + `fit/val/test.jsonl` with both prompts |
| `train_vlm.py` | LoRA fine-tuning, `--setup 1` or `2` |
| `predict.py` | generation (resumable) |
| `evaluate.py` | leaderboard metric (pymatgen StructureMatcher) + MAE(a) |
| `baseline.py` | nearest-neighbour lookup in the fit split, no ML |
| `export_submission.py` | JARVIS AtomGen `csv.zip` files |

## Notes
- **Lattice extractor:** when the image shows the true cell (68% of train), the median error is about 0.02–0.03 Å. In the rest, the projected pattern repeats on a sub-cell (24% at ½ the area, a few at ⅓ or ¼), and setup 2's model has to learn that multiplier. The prompt says so.
- **The official RMSD** is `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist`. It is normalised by (V/N)^⅓, and the leaderboard **drops** structures that don't match. Always read `rmsd` together with `match_rate`.
- **Baseline on val:** MAE(a) 0.299, RMSD 0.132 at 68% match rate. Both setups should beat this.
- **Memory:** for 8 GB VRAM the default is Qwen2-VL-2B in bf16. For a larger model, use `--model Qwen/Qwen2.5-VL-3B-Instruct --load-4bit` (needs `bitsandbytes`). If you run out of memory, lower `--image-size` to 336.
- **Not yet run on a GPU:** the training and prediction scripts haven't been run on a GPU. The smoke test above catches setup problems in about 2 minutes.
- **File names:** the submission file names are placeholders (`--name`). Check them with the organizers.

## Faster training and resuming (updated train_vlm.py)
- **Batching:** 4 images per forward pass × 2 accumulation steps, so the effective batch is still 8. If you run out of GPU memory, use `--batch-size 2 --grad-accum 4`. If memory allows, `--no-grad-ckpt` is faster.
- **Resuming:** a checkpoint is saved every 100 updates, at each epoch end, and when you press **Ctrl+C**. Rerun the exact same command to continue. Add `--fresh` to start over.
- **Settings:** keep the same settings for setup 1 and setup 2, e.g. `--image-size 280 --epochs 2`.

## Repairing predictions that break the formula (checks.py, repair.py)
Every question gives the chemical formula, so a prediction with the wrong elements or the
wrong element ratio is certainly wrong. `repair.py` handles these in two steps:
- **A. Resample:** generate 8 sampled answers, and keep the most likely one that passes the checks.
- **B. Fall back:** if none passes, use the baseline lookup.

```
python repair.py --adapter runs\setup2_fast\best --pred runs\setup2_fast\pred_val.jsonl --fallback runs\baseline\pred_val.jsonl --split val --out runs\setup2_fast\pred_val_repaired.jsonl
python evaluate.py --pred runs\setup2_fast\pred_val_repaired.jsonl
```
Use `--no-resample` to run only step B, on the CPU without the GPU.

## Post-processing (postprocess.py), run after repair.py
- **Lattice snap:** if the predicted cell is within 10% of a small supercell (1×–4× area) of the measured cell, use that supercell's exact a, b, γ.
- **z correction:** a gradient-boosting model trained on the fit split re-estimates each atom's height above or below the layer centre. It uses the model's own guess plus element and in-plane-neighbour features.

```
python postprocess.py --pred runs\setup2_fast\pred_val_repaired.jsonl --split val --out runs\setup2_fast\pred_val_post.jsonl
python evaluate.py --pred runs\setup2_fast\pred_val_post.jsonl
```
Needs scikit-learn (`pip install scikit-learn`). Validation: MAE(a) 0.211 → 0.186, RMSD 0.085 → 0.076, match rate 90%.

## Full test chain
```
python predict.py --adapter runs\setup2_fast\best --split test --out runs\setup2_fast\pred_test.jsonl
python baseline.py --split test --out runs\baseline\pred_test.jsonl
python repair.py --pred runs\setup2_fast\pred_test.jsonl --fallback runs\baseline\pred_test.jsonl --split test --out runs\setup2_fast\pred_test_repaired.jsonl --no-resample
python postprocess.py --pred runs\setup2_fast\pred_test_repaired.jsonl --split test --out runs\setup2_fast\pred_test_post.jsonl
python export_submission.py --pred runs\setup2_fast\pred_test_post.jsonl --fallback runs\baseline\pred_test.jsonl
```

## Final model on the whole train split (--include-val)
Once all settings are fixed, retrain with the val split included: 3,142 images instead of 2,828. Val scores are then no longer meaningful. The test set is never trained on.
```
python train_vlm.py --setup 2 --out runs\final --image-size 280 --epochs 2 --include-val
python predict.py --adapter runs\final\best --split test --out runs\final\pred_test.jsonl
python baseline.py --split test --include-val --out runs\baseline_all\pred_test.jsonl
python repair.py --pred runs\final\pred_test.jsonl --fallback runs\baseline_all\pred_test.jsonl --split test --out runs\final\pred_test_repaired.jsonl --no-resample
python postprocess.py --pred runs\final\pred_test_repaired.jsonl --split test --include-val --out runs\final\pred_test_post.jsonl
python evaluate.py --pred runs\final\pred_test_post.jsonl --split test
```
