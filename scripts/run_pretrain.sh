#!/usr/bin/env bash
# Reusable Stage-1 WSD pretraining launcher (auto-resumes, logs cleanly, 30m thermal pauses)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

VOCAB_SIZE="${VOCAB_SIZE:-16384}"
SEQ_LEN="${SEQ_LEN:-2048}"
MICRO_BS="${MICRO_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
PEAK_LR="${PEAK_LR:-1.5e-3}"
TOTAL_STEPS="${TOTAL_STEPS:-6253}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
STABLE_RATIO="${STABLE_RATIO:-0.85}"
LOG_EVERY="${LOG_EVERY:-1}"
EVAL_EVERY="${EVAL_EVERY:-250}"
SAVE_EVERY="${SAVE_EVERY:-1000}"
KEEP_LAST_OPT="${KEEP_LAST_OPT:-3}"
COOL_EVERY_MINS="${COOL_EVERY_MINS:-30}"
COOL_DURATION_SECS="${COOL_DURATION_SECS:-60}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEED="${SEED:-42}"
TRAIN_BIN="${TRAIN_BIN:-data/shards/train_*.bin}"
VAL_BIN="${VAL_BIN:-data/shards/val_001.bin}"
SAVE_DIR="${SAVE_DIR:-checkpoints/pretrain}"
LOG_DIR="${LOG_DIR:-logs}"
LOG_FILE="${LOG_FILE:-$LOG_DIR/pretrain.log}"
PID_FILE="${PID_FILE:-$LOG_DIR/train.pid}"

mkdir -p "$SAVE_DIR" "$LOG_DIR"

ARGS=(
  --train-bin "$TRAIN_BIN"
  --val-bin "$VAL_BIN"
  --save-dir "$SAVE_DIR"
  --vocab-size "$VOCAB_SIZE"
  --seq-len "$SEQ_LEN"
  --total-steps "$TOTAL_STEPS"
  --warmup-steps "$WARMUP_STEPS"
  --stable-ratio "$STABLE_RATIO"
  --peak-lr "$PEAK_LR"
  --micro-bs "$MICRO_BS"
  --grad-accum "$GRAD_ACCUM"
  --log-every "$LOG_EVERY"
  --eval-every "$EVAL_EVERY"
  --save-every "$SAVE_EVERY"
  --keep-last-opt "$KEEP_LAST_OPT"
  --cool-every-mins "$COOL_EVERY_MINS"
  --cool-duration-secs "$COOL_DURATION_SECS"
  --num-workers "$NUM_WORKERS"
  --seed "$SEED"
)

if [[ -n "${RESUME_FROM:-}" && "${RESUME_FROM}" != "none" ]]; then
  ARGS+=(--resume-from "$RESUME_FROM")
elif [[ "${RESUME_FROM:-auto}" != "none" ]]; then
  ARGS+=(--auto-resume)
fi

if [[ "${BG:-0}" == "1" ]]; then
  if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "Training is already running (PID $(cat "$PID_FILE")). Use 'make train-stop' or 'make train-log'."
    exit 0
  fi
  nohup python -m src.train_pretrain "${ARGS[@]}" "$@" >> "$LOG_FILE" 2>&1 &
  echo $! > "$PID_FILE"
  echo "Training started in background (PID $(cat "$PID_FILE")). Log: $LOG_FILE"
  echo "Monitor with: make train-log   | Stop cleanly with: make train-stop"
else
  python -m src.train_pretrain "${ARGS[@]}" "$@" 2>&1 | tee -i -a "$LOG_FILE"
fi
