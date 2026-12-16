#!/usr/bin/env bash
# Final submission: Qwen2.5-VL-7B + LoRA + lattice_fft hint, retrained on ALL clean HF train images
# (train_fit + val = 3,142), then HF test prediction, then train-only 3D post-processing
# (formula repair + z-height GBR, ported from vlm-setup2) and JARVIS AtomGen export.
#
# Same hyperparameters as the validated run result/vlm_qwen25vl-7b_hint (val: MAE(a) 0.038 A,
# 2D RMSD<0.1 68.2%, pymatgen rms 0.078 -> 0.073 after post-processing).
#
#   ./final_7b_submission.sh                 # GPUs 0,1
#   GPUS=2,3 ./final_7b_submission.sh
#   SKIP_TRAIN=1 ./final_7b_submission.sh    # reuse $OUT/final, only predict + post-process
#   SKIP_TRAIN=1 ADAPTER=~/stem_vlm_server/checkpoints/Qwen2.5-VL-7B-Instruct_1215_1933/best \
#     PRED_DIR=outputs/existing_7b_test POST_DIR=outputs/existing_7b_test_post ./final_7b_submission.sh
#                                            # no retraining: the already-validated adapter
#
# Needs scikit-learn for the post-processing:  pip install scikit-learn
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python}"
GPUS="${GPUS:-0,1}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
OUT="${OUT:-checkpoints/vlm_qwen25vl7b_hint_final}"
NUM_SAMPLES="${NUM_SAMPLES:-7}"      # sampled candidates; greedy is kept unless it breaks the formula
PRED_DIR="${PRED_DIR:-outputs/final_7b_test}"
POST_DIR="${POST_DIR:-outputs/final_7b_test_post}"
ADAPTER="${ADAPTER:-$OUT/final}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

IFS=',' read -r -a GPU_LIST <<< "$GPUS"
NGPU=${#GPU_LIST[@]}
GA=$(( 16 / NGPU )); [ "$GA" -lt 1 ] && GA=1   # global batch 16 = 1 per GPU x NGPU x GA (as validated)

"$PY" -c "import sklearn" 2>/dev/null || { echo "scikit-learn missing: pip install scikit-learn"; exit 1; }
[ -d data/hf_dataset ] || "$PY" scripts/download_data.py
[ -f data/lattice_hints.json ] || "$PY" scripts/precompute_lattice_hints.py

if [ -z "${SKIP_TRAIN:-}" ]; then
  echo "=== [1/3] training $MODEL on train_fit + val (gpus=$GPUS, grad_accum=$GA) -> $OUT ==="
  mkdir -p "$OUT"
  # --eval-every 0: val is now training data, so 'best' selection would be meaningless.
  # The adapter after the fixed 4 epochs is saved to $OUT/final.
  CUDA_VISIBLE_DEVICES="$GPUS" "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
    scripts/train_vlm.py --model "$MODEL" --output-dir "$OUT" --train-on-all --eval-every 0 \
    --epochs "${EPOCHS:-4}" --lr 1e-4 --image-size 448 --per-device-batch-size 1 --grad-accum "$GA" \
    --lora-r 32 --lora-alpha 64 --seed 42 2>&1 | tee "$OUT/train.log"
fi
[ -d "$ADAPTER" ] || { echo "no adapter at $ADAPTER"; exit 1; }

echo "=== [2/3] predicting HF test with $ADAPTER -> $PRED_DIR ==="
mkdir -p "$PRED_DIR"
rm -f "$PRED_DIR"/predictions.shard*.jsonl
PIDS=()
for i in "${!GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$i]}" "$PY" scripts/predict_vlm.py --adapter "$ADAPTER" --split test \
    --num-samples "$NUM_SAMPLES" --batch-size "${VLM_BATCH:-4}" --shard "$i/$NGPU" --out-dir "$PRED_DIR" \
    > "$PRED_DIR/shard$i.log" 2>&1 &
  PIDS+=($!)
done
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { echo "test shard $i failed, see $PRED_DIR/shard$i.log:"; tail -20 "$PRED_DIR/shard$i.log"
                          kill "${PIDS[@]}" 2>/dev/null || true; exit 1; }
done
"$PY" scripts/predict_vlm.py --adapter "$ADAPTER" --split test --out-dir "$PRED_DIR" --merge-shards
N=$(wc -l < "$PRED_DIR/predictions.jsonl"); [ "$N" -ge 352 ] || { echo "only $N/352 test predictions"; exit 1; }

echo "=== [3/3] post-processing (formula repair + z-height GBR, fit on train_fit + val) -> $POST_DIR ==="
"$PY" scripts/postprocess_predictions.py --predictions "$PRED_DIR/predictions.jsonl" \
  --split test --include-val --out-dir "$POST_DIR"

echo "Done. Submission: $POST_DIR/AI-AtomGen-stem-c2db-test-rmsd.csv.zip"
