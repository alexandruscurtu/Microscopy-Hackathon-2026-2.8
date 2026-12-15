#!/usr/bin/env bash
set -euo pipefail

# Reproducible end-to-end training & Analysis-by-Synthesis verification script
# Strictly trains only on the Hugging Face train split (3,155 samples).

PYTHON="${PYTHON:-python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"

if [ ! -d "data/hf_dataset" ]; then
  echo "[1/4] Downloading knc6/microscopygpt-c2db-stem..."
  "$PYTHON" scripts/download_data.py
fi

if [ ! -f "data/train_aligned.json" ]; then
  echo "[2/4] Aligning rigid 2D poses strictly on the train split..."
  "$PYTHON" scripts/align_train_poses.py
fi

echo "[3/4] Training Hybrid Forward STEM Generative Model (Physics Renderer + Residual U-Net + Noise Model)..."
"$PYTHON" scripts/train_forward.py --device auto

echo "[4/4] Evaluating Analysis-by-Synthesis (Candidate Reranking + Differentiable Refinement)..."
"$PYTHON" scripts/evaluate_abs.py

echo "Done! Artifacts saved in checkpoints/ and outputs/."
