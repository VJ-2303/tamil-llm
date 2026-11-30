#!/usr/bin/env bash
# Train tokenizer (if missing or FORCE_TOK=1) and build initial train + val uint16 shards
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

VOCAB_SIZE="${VOCAB_SIZE:-16384}"
TRAIN_GLOB="${TRAIN_GLOB:-data/07_final_dataset/train/*.jsonl.zst}"
VAL_GLOB="${VAL_GLOB:-data/07_final_dataset/val_holdout/*.jsonl.zst}"
TOK_PREFIX="${TOK_PREFIX:-tokenizer/tamil_${VOCAB_SIZE}}"
HF_TOK_DIR="${HF_TOK_DIR:-tokenizer/hf_tamil_${VOCAB_SIZE}}"
SHARD_DIR="${SHARD_DIR:-data/shards}"

if [[ "${FORCE_TOK:-0}" == "1" || ! -f "${TOK_PREFIX}.model" ]]; then
  python -m src.train_tokenizer \
    --input-glob "$TRAIN_GLOB" \
    --out-prefix "$TOK_PREFIX" \
    --hf-out-dir "$HF_TOK_DIR" \
    --vocab-size "$VOCAB_SIZE"
else
  echo "Using existing tokenizer: ${TOK_PREFIX}.model (set FORCE_TOK=1 to retrain)"
fi

mkdir -p "$SHARD_DIR"
python -m src.dataset --input-glob "$TRAIN_GLOB" --sp-model "${TOK_PREFIX}.model" --out-bin "$SHARD_DIR/train_001.bin"
python -m src.dataset --input-glob "$VAL_GLOB" --sp-model "${TOK_PREFIX}.model" --out-bin "$SHARD_DIR/val_001.bin"
