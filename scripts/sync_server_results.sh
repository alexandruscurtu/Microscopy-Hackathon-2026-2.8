#!/usr/bin/env bash
# Pull the small result files (metrics, per-epoch evals, predictions, configs) of the server VLM runs into
# result/. Model weights (LoRA adapters, trainer checkpoints, tensorboard runs) are left on the server.
#   ./scripts/sync_server_results.sh            (run from the repo root of this branch)
set -euo pipefail
cd "$(dirname "$0")/.."
SRV="${SRV:-haynababa@idefix.isis.tuwien.ac.at}"

pull() {  # <remote run dir> <local name>
  mkdir -p "result/$2"
  rsync -avzm \
    --exclude 'best/' --exclude 'final/' --exclude 'checkpoint-*/' --exclude 'runs/' \
    --exclude 'predictions.shard*' \
    --include '*/' --include '*.json' --include '*.jsonl' --include '*.txt' --exclude '*' \
    "$SRV:$1/" "result/$2/"
}

pull stem_vlm_server/checkpoints/Qwen2.5-VL-7B-Instruct_1215_1933 vlm_qwen25vl-7b_hint
pull server_qwen25vl-3b_lora/checkpoints/3b_hint                  vlm_qwen25vl-3b_hint
pull server_qwen25vl-3b_lora/checkpoints/3b_nohint                vlm_qwen25vl-3b_nohint
du -sh result/vlm_* && find result/vlm_* -type f | sort
