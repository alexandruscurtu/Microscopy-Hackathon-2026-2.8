#!/usr/bin/env bash
# VLM inverse model (STEM image + formula + lattice_fft hint -> structure) on 2x RTX 3090.
#   ./train_vlm.sh                      # train + val eval + test submission
#   MODEL=Qwen/Qwen3-VL-8B-Instruct OUT=checkpoints/vlm_qwen3vl8b ./train_vlm.sh
#   ./train_vlm.sh --epochs 8 --lr 2e-4 # extra args go to scripts/train_vlm.py
set -euo pipefail

PYTHON="${PYTHON:-python}"
NGPU="${NGPU:-2}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
OUT="${OUT:-checkpoints/vlm_qwen25vl7b_lora}"
FWD_CKPT="${FWD_CKPT:-checkpoints/forward_stem_hybrid.pt}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [ ! -d "data/hf_dataset" ]; then
  echo "[1/4] Downloading dataset..."
  "$PYTHON" scripts/download_data.py
fi

echo "[2/4] Precomputing image-only lattice hints (src/lattice_fft.py)..."
"$PYTHON" scripts/precompute_lattice_hints.py

echo "[3/4] LoRA fine-tuning $MODEL on $NGPU GPU(s) -> $OUT"
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPU" scripts/train_vlm.py \
  --model "$MODEL" --output-dir "$OUT" "$@"

echo "[4/4] Inference (8 candidates each; AbS rerank+refine if $FWD_CKPT exists)"
ABS_ARGS=()
if [ -f "$FWD_CKPT" ]; then ABS_ARGS=(--forward-checkpoint "$FWD_CKPT" --refine); fi
for SPLIT in val test; do
  rm -f "outputs/vlm_${SPLIT}"/predictions.shard*.jsonl
  for i in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$i "$PYTHON" scripts/predict_vlm.py --adapter "$OUT/best" --split "$SPLIT" \
      --num-samples 7 --shard "$i/$NGPU" --out-dir "outputs/vlm_${SPLIT}" ${ABS_ARGS[@]+"${ABS_ARGS[@]}"} &
  done
  wait
  "$PYTHON" scripts/predict_vlm.py --adapter "$OUT/best" --split "$SPLIT" --out-dir "outputs/vlm_${SPLIT}" --merge-shards
done
echo "Done. Val metrics: outputs/vlm_val/metrics.json | Submission: outputs/vlm_test/AI-AtomGen-stem-c2db-test-rmsd.csv.zip"
