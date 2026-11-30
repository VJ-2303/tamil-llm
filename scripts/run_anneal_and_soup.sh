#!/usr/bin/env bash
# Stage-2 3-seed WSD cooldown annealing (seeds 101, 202, 303) + FP32 souping + eval
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

MODE="${1:-all}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
ANNEAL_STEPS="${ANNEAL_STEPS:-938}"
MICRO_BS="${MICRO_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
PEAK_LR="${PEAK_LR:-1.5e-3}"
LOG_EVERY="${LOG_EVERY:-1}"
EVAL_EVERY="${EVAL_EVERY:-500}"
SAVE_EVERY="${SAVE_EVERY:-300}"
COOL_EVERY_MINS="${COOL_EVERY_MINS:-30}"
COOL_DURATION_SECS="${COOL_DURATION_SECS:-60}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PLATEAU_CKPT="${PLATEAU_CKPT:-checkpoints/pretrain/step_05314}"
ANNEAL_BIN="${ANNEAL_BIN:-data/shards/anneal_001.bin}"
VAL_BIN="${VAL_BIN:-data/shards/val_001.bin}"
VAL_GLOB="${VAL_GLOB:-data/07_final_dataset/val_holdout/*.jsonl.zst}"
ANNEAL_DIR="${ANNEAL_DIR:-checkpoints/anneal}"
SOUP_DIR="${SOUP_DIR:-checkpoints/tamil_201m_souped}"
HF_TOK_DIR="${HF_TOK_DIR:-tokenizer/hf_tamil_${VOCAB_SIZE}}"
TOK_PREFIX="${TOK_PREFIX:-tokenizer/tamil_${VOCAB_SIZE}}"
LOG_DIR="${LOG_DIR:-logs}"
ANNEAL_LOG="${ANNEAL_LOG:-$LOG_DIR/anneal.log}"
ANNEAL_PID="${ANNEAL_PID:-$LOG_DIR/anneal.pid}"
SEEDS=(101 202 303)

mkdir -p "$LOG_DIR"

CHILD_PID=""
STOP_REQUESTED=0
forward_signal() {
  STOP_REQUESTED=1
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -INT "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" || true
  fi
  exit 0
}
trap forward_signal INT TERM

run_anneal() {
  if [[ ! -d "$PLATEAU_CKPT" ]]; then
    echo "Error: plateau checkpoint not found at $PLATEAU_CKPT" >&2
    exit 1
  fi
  if [[ ! -f "$ANNEAL_BIN" ]]; then
    echo "Error: annealing shard not found at $ANNEAL_BIN (run: make anneal-shard)" >&2
    exit 1
  fi

  for s in "${SEEDS[@]}"; do
    [[ "$STOP_REQUESTED" == "1" ]] && exit 0
    local out_dir="$ANNEAL_DIR/seed_${s}"
    mkdir -p "$out_dir"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] === Annealing seed=$s from $PLATEAU_CKPT on $ANNEAL_BIN (${ANNEAL_STEPS} steps) ==="
    python -m src.train_pretrain \
      --phase anneal \
      --init-from "$PLATEAU_CKPT" \
      --auto-resume \
      --train-bin "$ANNEAL_BIN" \
      --val-bin "$VAL_BIN" \
      --save-dir "$out_dir" \
      --vocab-size "$VOCAB_SIZE" \
      --total-steps "$ANNEAL_STEPS" \
      --peak-lr "$PEAK_LR" \
      --micro-bs "$MICRO_BS" \
      --grad-accum "$GRAD_ACCUM" \
      --log-every "$LOG_EVERY" \
      --eval-every "$EVAL_EVERY" \
      --save-every "$SAVE_EVERY" \
      --keep-last-opt 1 \
      --cool-every-mins "$COOL_EVERY_MINS" \
      --cool-duration-secs "$COOL_DURATION_SECS" \
      --num-workers "$NUM_WORKERS" \
      --seed "$s" &
    CHILD_PID=$!
    wait "$CHILD_PID"
    CHILD_PID=""
  done
}

run_soup() {
  local last_step
  printf -v last_step "step_%05d" "$((ANNEAL_STEPS - 1))"
  python -m src.soup_checkpoints \
    --ckpts \
      "$ANNEAL_DIR/seed_101/$last_step" \
      "$ANNEAL_DIR/seed_202/$last_step" \
      "$ANNEAL_DIR/seed_303/$last_step" \
    --out-dir "$SOUP_DIR" \
    --tokenizer-dir "$HF_TOK_DIR"
}

run_eval() {
  python -m src.evaluate \
    --ckpt "$SOUP_DIR" \
    --sp-model "${TOK_PREFIX}.model" \
    --hf-tokenizer "$HF_TOK_DIR" \
    --val-glob "$VAL_GLOB"
}

if [[ "${BG:-0}" == "1" ]]; then
  if [[ -f "$ANNEAL_PID" ]] && kill -0 "$(cat "$ANNEAL_PID")" 2>/dev/null; then
    echo "Annealing is already running (PID $(cat "$ANNEAL_PID")). Use 'make anneal-stop' or 'make anneal-log'."
    exit 0
  fi
  BG=0 nohup "$0" "$MODE" >> "$ANNEAL_LOG" 2>&1 &
  echo $! > "$ANNEAL_PID"
  echo "3-seed annealing started in background (PID $(cat "$ANNEAL_PID")). Log: $ANNEAL_LOG"
  echo "Monitor with: make anneal-log   | Stop cleanly with: make anneal-stop"
  exit 0
fi

case "$MODE" in
  anneal-only) run_anneal ;;
  soup-only)   run_soup ;;
  all)         run_anneal && run_soup && run_eval ;;
  *) echo "Usage: $0 [all|anneal-only|soup-only]" >&2; exit 1 ;;
esac
