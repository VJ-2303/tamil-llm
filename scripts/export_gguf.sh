#!/usr/bin/env bash
# Purity audit + native llama.cpp GGUF (F16 + Q8_0) export
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

CKPT_DIR="${1:-checkpoints/tamil_201m_souped}"
HF_TOK_DIR="${2:-tokenizer/hf_tamil_16384}"
EXPORT_DIR="${3:-exports}"
LLAMA_CPP_DIR="${4:-llama.cpp}"

mkdir -p "$EXPORT_DIR"

python -m src.evaluate \
  --ckpt "$CKPT_DIR" \
  --hf-tokenizer "$HF_TOK_DIR" \
  --skip-bpb \
  --purity-samples 32

python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$CKPT_DIR" \
  --outfile "$EXPORT_DIR/tamil-201m-base-f16.gguf" \
  --outtype f16

"$LLAMA_CPP_DIR/build/bin/llama-quantize" \
  "$EXPORT_DIR/tamil-201m-base-f16.gguf" \
  "$EXPORT_DIR/tamil-201m-base-q8_0.gguf" \
  Q8_0
