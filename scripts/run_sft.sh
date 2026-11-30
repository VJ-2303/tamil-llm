#!/usr/bin/env bash
# End-to-end Tamil-201M SFT workflow wrapper (mine -> synthesize/curate -> train -> eval)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

SFT_DIR="${SFT_DIR:-data/sft}"
SOUP_DIR="${SOUP_DIR:-checkpoints/tamil_201m_souped}"
HF_TOK_DIR="${HF_TOK_DIR:-tokenizer/hf_tamil_16384}"
SFT_CKPT="${SFT_CKPT:-checkpoints/tamil_201m_sft}"
ANNEAL_BIN="${ANNEAL_BIN:-data/shards/anneal_001.bin}"
TRAIN_GLOB="${TRAIN_GLOB:-data/07_final_dataset/train/*.jsonl.zst}"
VAL_GLOB="${VAL_GLOB:-data/07_final_dataset/val_holdout/*.jsonl.zst}"
LOG_DIR="${LOG_DIR:-logs}"
mkdir -p "$SFT_DIR" "$LOG_DIR"

{
  echo "[run_sft] $(date '+%F %T') Mining human Tamil dialogues..."
  python -m src.sft.mine_dialogues \
    --shards "$TRAIN_GLOB" \
    --out "$SFT_DIR/01_mined.jsonl"

  POOL_INPUT="$SFT_DIR/01_mined.jsonl"
  if [[ -f "$SFT_DIR/02_synthesized.jsonl" ]]; then
    cat "$SFT_DIR/01_mined.jsonl" "$SFT_DIR/02_synthesized.jsonl" > "$SFT_DIR/01_plus_02_pool.jsonl"
    POOL_INPUT="$SFT_DIR/01_plus_02_pool.jsonl"
  fi

  echo "[run_sft] $(date '+%F %T') Curating pool ($POOL_INPUT) with IFD + DEITA..."
  python -m src.sft.curate_sft \
    --input "$POOL_INPUT" \
    --output "$SFT_DIR/03_curated.jsonl" \
    --base-ckpt "$SOUP_DIR" \
    --tok-dir "$HF_TOK_DIR" \
    --val-glob "$VAL_GLOB"

  echo "[run_sft] $(date '+%F %T') Training assistant-masked SFT with replay..."
  python -m src.sft.train_sft \
    --base-ckpt "$SOUP_DIR" \
    --tok-dir "$HF_TOK_DIR" \
    --sft-jsonl "$SFT_DIR/03_curated.jsonl" \
    --replay-bin "$ANNEAL_BIN" \
    --replay-shards "$TRAIN_GLOB" \
    --save-dir "$SFT_CKPT"

  echo "[run_sft] $(date '+%F %T') Running SFT purity & slop audit..."
  python -m src.sft.eval_sft --ckpt "$SFT_CKPT/epoch_2"
} 2>&1 | tee -i -a "$LOG_DIR/sft.log"
