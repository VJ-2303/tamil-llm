# Tamil-201M

Pretraining pipeline for a 201.38M-parameter (`201,377,280`) Tamil-only base language model (`Qwen3ForCausalLM`) trained from scratch on classical, literary, grammatical, and commentary Tamil texts using a single 16 GB NVIDIA RTX 2000 Ada GPU under WSL2 (Ubuntu 24.04).

## Architecture

- **Model:** `Qwen3ForCausalLM` (30 layers, `hidden_size=768`, `intermediate_size=2048` SwiGLU, 12 Q / 4 KV GQA heads, `head_dim=64`, per-head QK-RMSNorm, `rope_theta=10000.0`, `max_position_embeddings=2048`, tied embeddings)
- **Tokenizer:** 16,384-token SentencePiece Unigram trained on NFC Tamil (`U+0B80–U+0BFF`), `character_coverage=1.0`, `byte_fallback=False`, preserved `\n` line breaks, zero Latin tokens
- **Precision & Kernels:** `bfloat16`, PyTorch SDPA, Liger-Kernel fused RMSNorm / RoPE / SwiGLU / `FusedLinearCrossEntropyLoss` + Z-loss (`1e-4`)
- **Optimization:** Dual optimizer (`torch.optim.Muon` on 2D hidden matrices + fused `AdamW` on embeddings and 1D norms), Warmup-Stable-Decay (WSD) schedule, `262,144` tokens/step (`micro_bs=4`, `grad_accum=32`, `seq_len=2048`)
- **Stage 2:** 3-seed WSD cooldown (`101`, `202`, `303`) on a curated high-purity shard followed by uniform FP32 checkpoint averaging (`soup_checkpoints.py`)

## Repository Layout

```text
.
├── Makefile                    # Entrypoints for setup, sharding, training, annealing, eval, GGUF export
├── requirements.txt            # Core Python dependencies (PyTorch cu128 installed separately)
├── docs/
│   ├── tamil_201m_model_training_spec.md
│   └── tamil_201m_plan.html
├── scripts/
│   ├── env.sh                  # Activates .venv-tamil201m and sets WSL2-safe env vars
│   ├── prepare_data.sh         # Trains tokenizer and builds train/val uint16 shards
│   ├── run_pretrain.sh         # Stage-1 WSD launcher with auto-resume and logging
│   ├── run_anneal_and_soup.sh  # 3-seed WSD cooldown, FP32 souping, and final evaluation
│   ├── run_sft.sh              # Stage-3 end-to-end SFT pipeline (mine, curate, train, eval)
│   └── export_gguf.sh          # Purity audit and llama.cpp F16 / Q8_0 export
└── src/
    ├── config.py               # ModelSpec, reserved token IDs, Tamil script regex, blocklist
    ├── utils.py                # Logging, zstd JSONL streaming, Tamil purity & anachronism checks
    ├── model.py                # Qwen3ForCausalLM builder and Liger-Kernel patching
    ├── train_tokenizer.py      # SentencePiece Unigram training and HF Unigram export
    ├── dataset.py              # uint16 binary sharding and multi-shard PackedUint16Dataset
    ├── build_anneal_shard.py   # Filters web/stub sources and upsamples core Tamil for Stage 2
    ├── optim.py                # Muon + fused AdamW builder and WSD LR schedule
    ├── checkpointing.py        # Atomic safetensors + optimizer state save/resume
    ├── train_pretrain.py       # Pretraining / annealing loop (OOM backoff, SIGINT save, cooling pause)
    ├── soup_checkpoints.py     # Uniform FP32 weight averaging across 3 seeds
    ├── evaluate.py             # Stratified held-out PPL/BPB and U+0B80-U+0BFF purity audit
    ├── check_env.py            # CUDA, Triton/Liger, Muon, and shard verification
    └── sft/
        ├── chat_format.py      # <|rsv0|>/<|rsv1|>/<|rsv2|> ChatML formatting, masking, purity
        ├── mine_dialogues.py   # Multi-shard literary dialogue miner (drama/novel/folklore)
        ├── synthesize_dialogues.py # Closed-world persona dialogue generator
        ├── curate_sft.py       # Purity filter, val decontamination, IFD & stratified DEITA
        ├── train_sft.py        # Assistant-masked SFT with replay buffer and Liger FLCE
        ├── train_dpo.py        # Length-normalized FP32 DPO polish with frozen ref copy
        └── eval_sft.py         # Tamil script purity / slop audit and interactive CLI chat
```

Directories generated locally at runtime (`data/`, `tokenizer/`, `checkpoints/`, `logs/`, `exports/`) are excluded via `.gitignore`.

## Setup (WSL2 Ubuntu 24.04)

```bash
python3 -m venv .venv-tamil201m
source .venv-tamil201m/bin/activate
pip install --upgrade pip
pip install "torch>=2.9.0" --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Note for WSL2 users: do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on WDDM GPU drivers (`cuMemCreate` raises `CUDA driver error: unknown error`).

Place `.jsonl.zst` shards under `data/07_final_dataset/train/` and `data/07_final_dataset/val_holdout/`, then verify the environment:

```bash
make check-env
```

## Usage

```bash
# 1. Train Tamil-only 16k Unigram tokenizer and build uint16 shards
make tokenizer
make shard

# 2. Stage-1 WSD pretraining (auto-resumes, logs to logs/pretrain.log, 1m cooling pause per 30m)
make train-bg
make train-log      # follow logs
make train-stop     # finishes current step, saves checkpoint, and exits cleanly

# 3. Stage-2 high-purity 3-seed annealing, FP32 souping, and evaluation
make anneal-shard
make anneal-bg
make anneal-log

# 4. Evaluate or export to GGUF (requires llama.cpp built locally)
make eval
make export-gguf

# 5. Stage-3 SFT (runs on souped checkpoint using trained <|rsv0|>/<|rsv1|>/<|rsv2|> tokens)
make sft-mine
make sft-curate
make sft-train
make sft-eval
make sft-chat
```

Common overrides: `VOCAB_SIZE=16384`, `MICRO_BS=4`, `GRAD_ACCUM=32`, `TOTAL_STEPS=6253`, `ANNEAL_STEPS=600`, `COOL_EVERY_MINS=30`, `COOL_DURATION_SECS=60`.

## Stage-1 Results (4 Epochs / 1.64B Tokens)

- **Corpus:** `1,048,967` train docs (`409,848,186` Tamil-16k tokens, `unk=0`), `811` held-out validation docs (`2,911,849` tokens, `unk=0`).
- **Stage-1 Run (`step_00000`–`step_06252`):** `~10,500–11,500 tok/s`, `8.38 GB` peak VRAM, zero errors.
- **Held-Out Evaluation (`checkpoints/pretrain/step_06252`):**

| Genre | Docs | Tokens | Perplexity | BPB |
| :--- | ---: | ---: | ---: | ---: |
| `urai_commentary` | 29 | 97,197 | 8.00 | 0.3590 |
| `prose_novel` | 50 | 331,561 | 13.64 | 0.3876 |
| `folklore_proverb` | 8 | 924,956 | 14.56 | 0.4468 |
| `prose_essay` | 24 | 240,319 | 21.65 | 0.3963 |
| `classical_verse` | 263 | 253,833 | 30.08 | 0.4687 |
| `grammar` | 418 | 178,335 | 30.76 | 0.6560 |
| `arts_medicine` | 6 | 643,314 | 49.97 | 0.6723 |
| `drama_play` | 6 | 175,505 | 64.34 | 0.7470 |
| `epigraphy` | 7 | 66,018 | 101.08 | 1.3280 |
| **Overall** | **811** | **2,911,038** | **24.50** | **0.5192** |

- **Script Purity Audit:** Passed (`100.00%` `U+0B80–U+0BFF` + allowed punctuation, zero anachronism hits).
