#!/usr/bin/env bash
# Combined pipeline on the GPU server: 7B VLM + physics prototype retrieval, judged by the forward model.
#
#   ./run_combined_server.sh smoke   # ~10 min: every step on a few images, catches setup problems
#   ./run_combined_server.sh val     # ~1 h:   models on the 90% split, scores 7B / retrieval / combined on 314 val images
#   ./run_combined_server.sh final   # ~3.5 h: all models on 100% of train, predicts the 352 test images, writes csv.zip
#   ./run_combined_server.sh all     # val, then final
#
# Env: PYTHON (python with torch/transformers/peft), GPUS (default 0,1), WORKERS (CPU processes),
#      VAL_ADAPTER (existing 7B adapter dir: val predictions with 7 samples instead of the committed greedy file)
# Every step skips work whose output already exists, so a rerun continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-all}"
PY="${PYTHON:-python}"
GPUS="${GPUS:-0,1}"
FIRST_GPU="${GPUS%%,*}"
NCPU=$(nproc 2>/dev/null || echo 8)
WORKERS="${WORKERS:-$(( NCPU > 26 ? 24 : (NCPU > 4 ? NCPU - 2 : 2) ))}"
CPU=(env CUDA_VISIBLE_DEVICES=)   # CPU-only steps never see a GPU (many workers would each open a CUDA context)
VAL_ADAPTER="${VAL_ADAPTER:-}"
VLM_VAL_GREEDY=result/vlm_qwen25vl-7b_hint/val_eval/predictions.jsonl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mpl_$USER}"
mkdir -p logs outputs checkpoints

log() { echo; echo "=== [$(date +%H:%M:%S)] $*"; }
run() { local name=$1; shift; log "$name"; "$@" 2>&1 | tee "logs/$name.log"; }

setup() {
  log "setup: python packages, dataset, lattice hints, aligned poses (workers=$WORKERS)"
  if ! "$PY" -c "import skimage, sklearn, matplotlib, scipy, datasets, tqdm, pymatgen" 2>/dev/null; then
    if command -v uv >/dev/null 2>&1; then uv pip install --python "$PY" scikit-image scikit-learn matplotlib scipy tqdm pymatgen
    else "$PY" -m pip install scikit-image scikit-learn matplotlib scipy tqdm pymatgen; fi
  fi
  "$PY" -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| gpus', torch.cuda.device_count())"
  [ -d data/hf_dataset ] || run download "$PY" scripts/download_data.py
  [ -f data/lattice_hints.json ] || run hints "${CPU[@]}" "$PY" scripts/precompute_lattice_hints.py --workers "$WORKERS"
  [ -f data/train_aligned.json ] || run align "${CPU[@]}" "$PY" scripts/align_train_poses.py --workers "$WORKERS"
}

forward() {  # $1 = checkpoint, rest = extra args
  local ck=$1; shift
  [ -f "$ck" ] || run "forward_$(basename "$ck" .pt)" env CUDA_VISIBLE_DEVICES="$FIRST_GPU" \
    "$PY" scripts/train_forward.py --device auto --checkpoint "$ck" "$@"
}

retriever() {  # $1 = checkpoint, rest = extra args
  local ck=$1; shift
  [ -f "$ck" ] || run "retriever_$(basename "$ck" .pt)" "${CPU[@]}" "$PY" scripts/train_retrieval.py --out "$ck" "$@"
}

nlines() { [ -f "$1" ] && wc -l < "$1" || echo 0; }

vlm_val_samples() {  # 7B val predictions with 7 samples, from an existing adapter
  local out=outputs/vlm7b_val
  [ "$(nlines "$out/predictions.jsonl")" -ge 314 ] && return 0
  log "7B val predictions with 7 samples ($VAL_ADAPTER)"
  IFS=',' read -r -a G <<< "$GPUS"; mkdir -p "$out"; rm -f "$out"/predictions*.jsonl
  local pids=()
  for i in "${!G[@]}"; do
    CUDA_VISIBLE_DEVICES="${G[$i]}" "$PY" scripts/predict_vlm.py --adapter "$VAL_ADAPTER" --split val \
      --num-samples 7 --batch-size "${VLM_BATCH:-4}" --shard "$i/${#G[@]}" --out-dir "$out" \
      > "logs/vlm7b_val_shard$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "7B val shard $i failed, see logs/vlm7b_val_shard$i.log:"; tail -20 "logs/vlm7b_val_shard$i.log"
                            kill "${pids[@]}" 2>/dev/null || true; exit 1; }
  done
  "$PY" scripts/predict_vlm.py --adapter "$VAL_ADAPTER" --split val --out-dir "$out" --merge-shards 2>&1 | tee logs/vlm7b_val.log
  [ "$(nlines "$out/predictions.jsonl")" -ge 314 ] || { echo "7B val predictions incomplete"; exit 1; }
}

smoke() {
  setup
  forward checkpoints/smoke_forward.pt --physics-epochs 1 --unet-epochs 1
  retriever checkpoints/smoke_retriever.pt --mlp-epochs 5
  local ck=(--forward-ckpt checkpoints/smoke_forward.pt --retriever-ckpt checkpoints/smoke_retriever.pt)
  run smoke_hybrid_val "${CPU[@]}" "$PY" scripts/predict_hybrid.py --split val --limit 6 --workers 2 "${ck[@]}" \
    --vlm-predictions "$VLM_VAL_GREEDY" --out-dir outputs/smoke_hybrid_val
  run smoke_hybrid_test "${CPU[@]}" "$PY" scripts/predict_hybrid.py --split test --limit 4 --workers 2 "${ck[@]}" \
    --no-vlm --out-dir outputs/smoke_hybrid_test
  run smoke_post "${CPU[@]}" "$PY" scripts/postprocess_predictions.py --split val \
    --predictions outputs/smoke_hybrid_val/predictions.jsonl --out-dir outputs/smoke_hybrid_val_post
  if [ -n "$VAL_ADAPTER" ]; then
    run smoke_vlm env CUDA_VISIBLE_DEVICES="$FIRST_GPU" "$PY" scripts/predict_vlm.py --adapter "$VAL_ADAPTER" \
      --split val --limit 4 --num-samples 2 --out-dir outputs/smoke_vlm
  fi
  rm -f checkpoints/smoke_*.pt
  log "smoke test passed. Next: ./run_combined_server.sh val"
}

val() {
  setup
  forward checkpoints/forward_stem_hybrid.pt
  retriever checkpoints/physics_retriever.pt
  local vlm_val=$VLM_VAL_GREEDY
  if [ -n "$VAL_ADAPTER" ]; then vlm_val_samples; vlm_val=outputs/vlm7b_val/predictions.jsonl; fi

  [ -f outputs/retrieval_val/metrics.json ] || run retrieval_val "${CPU[@]}" "$PY" scripts/predict_hybrid.py --split val \
    --no-vlm --workers "$WORKERS" --out-dir outputs/retrieval_val
  [ -f outputs/hybrid_val/metrics.json ] || run hybrid_val "${CPU[@]}" "$PY" scripts/predict_hybrid.py --split val \
    --vlm-predictions "$vlm_val" --workers "$WORKERS" --out-dir outputs/hybrid_val
  # Alexandru's own evaluation script (his metric also accepts an a/b-swapped cell)
  [ -f logs/retrieval_claim.log ] || run retrieval_claim "${CPU[@]}" "$PY" scripts/eval_retrieval_abs.py --workers "$WORKERS" --top-k 5
  # post-processing on both 7B-only and combined, same settings
  run post_vlm7b_val "${CPU[@]}" "$PY" scripts/postprocess_predictions.py --split val --predictions "$vlm_val" --out-dir outputs/vlm7b_val_post
  run post_hybrid_val "${CPU[@]}" "$PY" scripts/postprocess_predictions.py --split val --predictions outputs/hybrid_val/predictions.jsonl --out-dir outputs/hybrid_val_post

  log "VALIDATION SUMMARY (314 val images; 2D RMSD < 0.1 A, higher is better; score = capped mean RMSD, lower is better)"
  "$PY" - <<'EOF'
import json
for name, p in [("retrieval only", "outputs/retrieval_val/metrics.json"), ("combined", "outputs/hybrid_val/metrics.json")]:
    m = json.load(open(p))
    for k in (["vlm_greedy"] if "vlm_greedy" in m else []) + ["final"]:
        r = m[k]; label = "7B greedy" if k == "vlm_greedy" else name
        print(f"  {label:15s} rmsd<0.1={r['rmsd_below_0.1A']:.3f}  score={r['score_capped_rmsd']:.4f}  mae_a={r['mae_a']:.4f}  comp={r['comp_match_rate']:.3f}")
    print(f"  {'':15s} winner source: {m.get('winner_source')}")
EOF
  for f in post_vlm7b_val post_hybrid_val; do
    echo "  -- $f (leaderboard metric, before -> after post-processing)"
    grep -E "pymatgen (match_rate|rms_norm \[)" "logs/$f.log" | sed 's/^/    /' || true
  done
  echo "  -- Alexandru's script:"; { grep -E "2D Atomic RMSD|Lattice" logs/retrieval_claim.log | sed 's/^/    /'; } || true
}

final() {
  setup
  forward checkpoints/forward_stem_hybrid_full.pt --train-on-all
  retriever checkpoints/physics_retriever_full.pt --full-train
  # Retrieval-only submission first (best on val, no 7B needed): ready ~15 min into the final stage.
  [ -f outputs/retrieval_test/predictions.jsonl ] || run retrieval_test "${CPU[@]}" "$PY" scripts/predict_hybrid.py \
    --split test --no-vlm --workers "$WORKERS" \
    --forward-ckpt checkpoints/forward_stem_hybrid_full.pt --retriever-ckpt checkpoints/physics_retriever_full.pt \
    --out-dir outputs/retrieval_test
  [ -f outputs/retrieval_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip ] || run post_retrieval_test "${CPU[@]}" \
    "$PY" scripts/postprocess_predictions.py --split test --include-val \
    --predictions outputs/retrieval_test/predictions.jsonl --out-dir outputs/retrieval_test_post
  log "retrieval-only submission ready: outputs/retrieval_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip"
  if [ "$(nlines outputs/final_7b_test/predictions.jsonl)" -lt 352 ]; then
    log "7B on 100% of train + test predictions (calls final_7b_submission.sh)"
    if [ -d checkpoints/vlm_qwen25vl7b_hint_final/final ]; then export SKIP_TRAIN=1; fi
    PYTHON="$PY" GPUS="$GPUS" ./final_7b_submission.sh 2>&1 | tee logs/final_7b.log
  fi
  [ -f outputs/hybrid_test/predictions.jsonl ] || run hybrid_test "${CPU[@]}" "$PY" scripts/predict_hybrid.py --split test \
    --vlm-predictions outputs/final_7b_test/predictions.jsonl --workers "$WORKERS" \
    --forward-ckpt checkpoints/forward_stem_hybrid_full.pt --retriever-ckpt checkpoints/physics_retriever_full.pt \
    --out-dir outputs/hybrid_test
  run post_hybrid_test "${CPU[@]}" "$PY" scripts/postprocess_predictions.py --split test --include-val \
    --predictions outputs/hybrid_test/predictions.jsonl --out-dir outputs/hybrid_test_post
  log "DONE"
  echo "  retrieval-only submission: outputs/retrieval_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip"
  echo "  combined submission: outputs/hybrid_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip"
  echo "  7B-only submission:  outputs/final_7b_test_post/AI-AtomGen-stem-c2db-test-rmsd.csv.zip"
}

# ---------------------------------------------------------------------------------------------
# bench: every configuration on the TEST split, all modules trained once on 100% of train.
# Modules (each trained once, reused by every configuration):
#   FFT lattice hint (no training) | 7B VLM LoRA (GPU, ~1.25 h) | forward model + retriever
#   (physics, minutes) | post-processing (fits in seconds). Configurations only recombine them (CPU).
# ---------------------------------------------------------------------------------------------
bench() {
  if pgrep -u "$USER" -f "scripts/(train|predict)_vlm.py" >/dev/null; then
    echo "A 7B job is still running (pgrep -af _vlm.py). Wait for it to finish, then rerun bench."; exit 1
  fi
  setup
  forward checkpoints/forward_stem_hybrid_full.pt --train-on-all
  retriever checkpoints/physics_retriever_full.pt --full-train
  local V7=outputs/final_7b_test/predictions.jsonl
  if [ "$(nlines $V7)" -lt 352 ]; then
    log "7B on 100% of train + test predictions (calls final_7b_submission.sh)"
    if [ -d checkpoints/vlm_qwen25vl7b_hint_final/final ]; then export SKIP_TRAIN=1; fi
    PYTHON="$PY" GPUS="$GPUS" ./final_7b_submission.sh 2>&1 | tee logs/final_7b.log
    unset SKIP_TRAIN
  fi
  [ "$(nlines $V7)" -ge 352 ] || { echo "7B test predictions incomplete: $V7"; exit 1; }
  local runs=() V3=outputs/final_3b_test/predictions.jsonl
  if [ -n "${BENCH_3B:-}" ] && [ "$(nlines $V3)" -lt 352 ]; then
    log "optional: 3B + hint on 100% of train (3 epochs, as the validated 3B run)"
    local skip3=; [ -d checkpoints/vlm_qwen25vl3b_hint_final/final ] && skip3=1
    SKIP_TRAIN=$skip3 PYTHON="$PY" GPUS="$GPUS" MODEL=Qwen/Qwen2.5-VL-3B-Instruct EPOCHS=3 \
      OUT=checkpoints/vlm_qwen25vl3b_hint_final PRED_DIR=outputs/final_3b_test POST_DIR=outputs/final_3b_test_post \
      ./final_7b_submission.sh 2>&1 | tee logs/final_3b.log
  fi

  B=outputs/bench
  mkdir -p "$B"
  [ -f $B/lookup/predictions.jsonl ] || run bench_lookup "${CPU[@]}" "$PY" scripts/baseline_lookup.py --out-dir $B/lookup
  runs+=("lookup_fft_baseline=$B/lookup/predictions.jsonl")

  # vlm: name, predictions file  ->  raw (greedy + sample selection) and post-processed
  bench_vlm() {
    local name=$1 preds=$2
    runs+=("${name}_greedy=$preds#greedy" "$name=$preds")
    bench_post "$name" "$preds"
  }
  bench_post() {
    local name=$1 preds=$2
    [ -f $B/${name}_post/predictions.jsonl ] || run bench_${name}_post "${CPU[@]}" "$PY" scripts/postprocess_predictions.py \
      --split test --include-val --predictions "$preds" --out-dir $B/${name}_post
    runs+=("${name}+post=$B/${name}_post/predictions.jsonl")
  }
  # physics: name, predict_hybrid options
  bench_phys() {
    local name=$1; shift
    [ -f $B/$name/predictions.jsonl ] || run bench_$name "${CPU[@]}" "$PY" scripts/predict_hybrid.py --split test \
      --workers "$WORKERS" --forward-ckpt checkpoints/forward_stem_hybrid_full.pt \
      --retriever-ckpt checkpoints/physics_retriever_full.pt --out-dir $B/$name "$@"
    runs+=("$name=$B/$name/predictions.jsonl")
  }

  bench_vlm vlm7b $V7
  bench_phys physics_norefine --no-vlm --no-refine
  bench_phys physics --no-vlm;                                   bench_post physics $B/physics/predictions.jsonl
  bench_phys judge_vlm7b --no-retrieval --vlm-predictions $V7;  bench_post judge_vlm7b $B/judge_vlm7b/predictions.jsonl
  bench_phys combined7b --vlm-predictions $V7;                  bench_post combined7b $B/combined7b/predictions.jsonl
  if [ "$(nlines $V3)" -ge 352 ]; then
    bench_vlm vlm3b $V3
    bench_phys combined3b --vlm-predictions $V3;                bench_post combined3b $B/combined3b/predictions.jsonl
  fi
  # Already-trained adapters tested on test as they are (no retraining), e.g. the 90% 7B:
  #   EXTRA_VLMS="vlm7b_90pct=$HOME/stem_vlm_server/checkpoints/Qwen2.5-VL-7B-Instruct_1215_1933/best"
  for spec in ${EXTRA_VLMS:-}; do
    local name=${spec%%=*} adapter=${spec#*=} P=$B/${spec%%=*}_raw
    if [ "$(nlines $P/predictions.jsonl)" -lt 352 ]; then
      log "test predictions for $name ($adapter, no training)"
      SKIP_TRAIN=1 ADAPTER="$adapter" PRED_DIR=$P POST_DIR=$P/post PYTHON="$PY" GPUS="$GPUS" \
        ./final_7b_submission.sh 2>&1 | tee logs/bench_${name}_predict.log
    fi
    [ "$(nlines $P/predictions.jsonl)" -ge 352 ] || { echo "test predictions incomplete for $name"; exit 1; }
    bench_vlm "$name" $P/predictions.jsonl
    bench_phys "combined_$name" --vlm-predictions $P/predictions.jsonl
    bench_post "combined_$name" $B/combined_$name/predictions.jsonl
  done

  run bench_score "${CPU[@]}" "$PY" scripts/score_test.py --out $B/test_scores.json "${runs[@]}"
  log "BENCH DONE: table above and in logs/bench_score.log; per-sample scores in $B/test_scores.json"
}

case "$MODE" in
  smoke) smoke ;;
  val) val ;;
  final) final ;;
  all) val; final ;;
  bench) bench ;;
  *) echo "usage: $0 smoke|val|final|all|bench"; exit 1 ;;
esac
