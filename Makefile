# Tamil-201M Core Cultural Foundation LLM — WSL2 Workflow Makefile
SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

# Configurable parameters (override on CLI, e.g.: make anneal-bg ANNEAL_STEPS=600)
VENV               ?= .venv-tamil201m
PYTHON             := $(VENV)/bin/python
VOCAB_SIZE         ?= 16384
SEQ_LEN            ?= 2048
MICRO_BS           ?= 4
GRAD_ACCUM         ?= 32
PEAK_LR            ?= 1.5e-3
TOTAL_STEPS        ?= 6253
WARMUP_STEPS       ?= 1000
STABLE_RATIO       ?= 0.85
ANNEAL_STEPS       ?= 938
LOG_EVERY          ?= 1
EVAL_EVERY         ?= 250
SAVE_EVERY         ?= 1000
KEEP_LAST_OPT      ?= 3
COOL_EVERY_MINS    ?= 30
COOL_DURATION_SECS ?= 60
NUM_WORKERS        ?= 4
SEED               ?= 42

TRAIN_GLOB         ?= data/07_final_dataset/train/*.jsonl.zst
VAL_GLOB           ?= data/07_final_dataset/val_holdout/*.jsonl.zst
TOK_PREFIX         ?= tokenizer/tamil_$(VOCAB_SIZE)
HF_TOK_DIR         ?= tokenizer/hf_tamil_$(VOCAB_SIZE)
SHARD_DIR          ?= data/shards
TRAIN_BIN          ?= $(SHARD_DIR)/train_*.bin
ANNEAL_BIN         ?= $(SHARD_DIR)/anneal_001.bin
VAL_BIN            ?= $(SHARD_DIR)/val_001.bin
SAVE_DIR           ?= checkpoints/pretrain
PLATEAU            ?= $(SAVE_DIR)/step_05314
ANNEAL_DIR         ?= checkpoints/anneal
SOUP_DIR           ?= checkpoints/tamil_201m_souped
EXPORT_DIR         ?= exports
LOG_DIR            ?= logs
LOG_FILE           ?= $(LOG_DIR)/pretrain.log
PID_FILE           ?= $(LOG_DIR)/train.pid
ANNEAL_LOG         ?= $(LOG_DIR)/anneal.log
ANNEAL_PID         ?= $(LOG_DIR)/anneal.pid
LLAMA_CPP          ?= llama.cpp

export TOKENIZERS_PARALLELISM := false
export CUDA_VISIBLE_DEVICES := 0
export PYTHONUNBUFFERED := 1
export HF_HUB_DISABLE_PROGRESS_BARS := 1

.PHONY: help check-env tokenizer shard add-shard anneal-shard train pretrain train-bg train-stop train-log train-status resume anneal anneal-bg anneal-stop anneal-log anneal-status soup eval export-gguf smoke-test

help:
	@echo "Tamil-201M Makefile Targets (run inside ~/tamil-llm in WSL2):"
	@echo "  make check-env                          Verify GPU, Triton/Liger, Muon & corpus"
	@echo "  make tokenizer [VOCAB_SIZE=16384]       Train & verify SentencePiece Unigram + HF tokenizer"
	@echo "  make shard                              Pretokenize train & val .jsonl.zst -> uint16 .bin"
	@echo "  make add-shard SHARDS=... OUT=...       Add incremental .bin shard with locked tokenizer"
	@echo "  make anneal-shard                       Build curated high-purity Stage-2 annealing shard"
	@echo "  make train / make train-bg              Start or auto-resume Stage 1 (fg / bg)"
	@echo "  make train-stop / train-log / train-status"
	@echo "  make anneal / make anneal-bg            Run 3-seed WSD anneal + soup + eval (fg / bg)"
	@echo "  make anneal-stop / anneal-log / anneal-status"
	@echo "  make soup                               Uniformly soup 3 annealed checkpoints in FP32"
	@echo "  make eval [CKPT=...]                    Run stratified PPL/BPB + U+0B80-U+0BFF purity audit"
	@echo "  make export-gguf [CKPT=...]             Run purity audit + export F16 & Q8_0 GGUF"
	@echo "  make smoke-test                         Run quick end-to-end verification in /tmp/tamil_smoke"

check-env:
	$(PYTHON) -m src.check_env

tokenizer:
	$(PYTHON) -m src.train_tokenizer \
		--input-glob "$(TRAIN_GLOB)" \
		--out-prefix "$(TOK_PREFIX)" \
		--hf-out-dir "$(HF_TOK_DIR)" \
		--vocab-size $(VOCAB_SIZE)

shard:
	mkdir -p $(SHARD_DIR)
	$(PYTHON) -m src.dataset \
		--input-glob "$(TRAIN_GLOB)" \
		--sp-model "$(TOK_PREFIX).model" \
		--out-bin "$(SHARD_DIR)/train_001.bin"
	$(PYTHON) -m src.dataset \
		--input-glob "$(VAL_GLOB)" \
		--sp-model "$(TOK_PREFIX).model" \
		--out-bin "$(VAL_BIN)"

add-shard:
	@test -n "$(SHARDS)" || (echo "Usage: make add-shard SHARDS='data/new/*.jsonl.zst' OUT='data/shards/train_002.bin'" && exit 1)
	@test -n "$(OUT)" || (echo "Usage: make add-shard SHARDS='data/new/*.jsonl.zst' OUT='data/shards/train_002.bin'" && exit 1)
	$(PYTHON) -m src.dataset --input-glob "$(SHARDS)" --sp-model "$(TOK_PREFIX).model" --out-bin "$(OUT)"

anneal-shard:
	mkdir -p $(SHARD_DIR)
	$(PYTHON) -m src.build_anneal_shard \
		--input-glob "$(TRAIN_GLOB)" \
		--sp-model "$(TOK_PREFIX).model" \
		--out-bin "$(ANNEAL_BIN)" \
		--seed $(SEED)

train:
	VOCAB_SIZE=$(VOCAB_SIZE) SEQ_LEN=$(SEQ_LEN) MICRO_BS=$(MICRO_BS) GRAD_ACCUM=$(GRAD_ACCUM) \
	PEAK_LR=$(PEAK_LR) TOTAL_STEPS=$(TOTAL_STEPS) WARMUP_STEPS=$(WARMUP_STEPS) STABLE_RATIO=$(STABLE_RATIO) \
	LOG_EVERY=$(LOG_EVERY) EVAL_EVERY=$(EVAL_EVERY) SAVE_EVERY=$(SAVE_EVERY) KEEP_LAST_OPT=$(KEEP_LAST_OPT) \
	COOL_EVERY_MINS=$(COOL_EVERY_MINS) COOL_DURATION_SECS=$(COOL_DURATION_SECS) \
	NUM_WORKERS=$(NUM_WORKERS) SEED=$(SEED) TRAIN_BIN="$(TRAIN_BIN)" VAL_BIN="$(VAL_BIN)" \
	SAVE_DIR="$(SAVE_DIR)" LOG_DIR="$(LOG_DIR)" LOG_FILE="$(LOG_FILE)" PID_FILE="$(PID_FILE)" \
	./scripts/run_pretrain.sh

pretrain: train

train-bg:
	BG=1 $(MAKE) train

train-stop:
	@if [[ ! -f "$(PID_FILE)" ]]; then \
		echo "No PID file found at $(PID_FILE)."; \
	elif kill -0 "$$(cat "$(PID_FILE)")" 2>/dev/null; then \
		PID=$$(cat "$(PID_FILE)"); \
		echo "Sending SIGINT to training PID $$PID (waiting for checkpoint save)..."; \
		kill -INT "$$PID"; \
		while kill -0 "$$PID" 2>/dev/null; do sleep 1; done; \
		rm -f "$(PID_FILE)"; \
		echo "Training stopped cleanly. Latest checkpoint: $$(cat $(SAVE_DIR)/latest.txt 2>/dev/null || echo none)"; \
	else \
		echo "Process $$(cat "$(PID_FILE)") is not running; removing stale PID file."; \
		rm -f "$(PID_FILE)"; \
	fi

train-log:
	@touch "$(LOG_FILE)"
	tail -n 50 -f "$(LOG_FILE)"

train-status:
	@if [[ -f "$(PID_FILE)" ]] && kill -0 "$$(cat "$(PID_FILE)")" 2>/dev/null; then \
		echo "Status: RUNNING (PID $$(cat "$(PID_FILE)"))"; \
	else \
		echo "Status: STOPPED"; \
	fi
	@echo "Latest checkpoint: $$(cat $(SAVE_DIR)/latest.txt 2>/dev/null || echo none)"
	@if [[ -f "$(LOG_FILE)" ]]; then echo "--- Last 10 log lines ---"; tail -n 10 "$(LOG_FILE)"; fi

resume:
	@test -n "$(CKPT)" || (echo "Usage: make resume CKPT=checkpoints/pretrain/step_02000" && exit 1)
	RESUME_FROM="$(CKPT)" $(MAKE) train

anneal:
	PLATEAU_CKPT="$(PLATEAU)" VOCAB_SIZE=$(VOCAB_SIZE) ANNEAL_STEPS=$(ANNEAL_STEPS) \
	MICRO_BS=$(MICRO_BS) GRAD_ACCUM=$(GRAD_ACCUM) PEAK_LR=$(PEAK_LR) LOG_EVERY=$(LOG_EVERY) \
	EVAL_EVERY=500 SAVE_EVERY=300 COOL_EVERY_MINS=$(COOL_EVERY_MINS) COOL_DURATION_SECS=$(COOL_DURATION_SECS) \
	NUM_WORKERS=$(NUM_WORKERS) ANNEAL_BIN="$(ANNEAL_BIN)" VAL_BIN="$(VAL_BIN)" VAL_GLOB="$(VAL_GLOB)" \
	ANNEAL_DIR="$(ANNEAL_DIR)" SOUP_DIR="$(SOUP_DIR)" HF_TOK_DIR="$(HF_TOK_DIR)" TOK_PREFIX="$(TOK_PREFIX)" \
	LOG_DIR="$(LOG_DIR)" ANNEAL_LOG="$(ANNEAL_LOG)" ANNEAL_PID="$(ANNEAL_PID)" \
	./scripts/run_anneal_and_soup.sh all 2>&1 | tee -i -a "$(ANNEAL_LOG)"

anneal-bg:
	BG=1 PLATEAU_CKPT="$(PLATEAU)" VOCAB_SIZE=$(VOCAB_SIZE) ANNEAL_STEPS=$(ANNEAL_STEPS) \
	MICRO_BS=$(MICRO_BS) GRAD_ACCUM=$(GRAD_ACCUM) PEAK_LR=$(PEAK_LR) LOG_EVERY=$(LOG_EVERY) \
	EVAL_EVERY=500 SAVE_EVERY=300 COOL_EVERY_MINS=$(COOL_EVERY_MINS) COOL_DURATION_SECS=$(COOL_DURATION_SECS) \
	NUM_WORKERS=$(NUM_WORKERS) ANNEAL_BIN="$(ANNEAL_BIN)" VAL_BIN="$(VAL_BIN)" VAL_GLOB="$(VAL_GLOB)" \
	ANNEAL_DIR="$(ANNEAL_DIR)" SOUP_DIR="$(SOUP_DIR)" HF_TOK_DIR="$(HF_TOK_DIR)" TOK_PREFIX="$(TOK_PREFIX)" \
	LOG_DIR="$(LOG_DIR)" ANNEAL_LOG="$(ANNEAL_LOG)" ANNEAL_PID="$(ANNEAL_PID)" \
	./scripts/run_anneal_and_soup.sh all

anneal-stop:
	@if [[ ! -f "$(ANNEAL_PID)" ]]; then \
		echo "No PID file found at $(ANNEAL_PID)."; \
	elif kill -0 "$$(cat "$(ANNEAL_PID)")" 2>/dev/null; then \
		PID=$$(cat "$(ANNEAL_PID)"); \
		echo "Sending SIGINT to annealing PID $$PID (waiting for checkpoint save)..."; \
		kill -INT "$$PID"; \
		while kill -0 "$$PID" 2>/dev/null; do sleep 1; done; \
		rm -f "$(ANNEAL_PID)"; \
		echo "Annealing stopped cleanly."; \
	else \
		echo "Process $$(cat "$(ANNEAL_PID)") is not running; removing stale PID file."; \
		rm -f "$(ANNEAL_PID)"; \
	fi

anneal-log:
	@touch "$(ANNEAL_LOG)"
	tail -n 50 -f "$(ANNEAL_LOG)"

anneal-status:
	@if [[ -f "$(ANNEAL_PID)" ]] && kill -0 "$$(cat "$(ANNEAL_PID)")" 2>/dev/null; then \
		echo "Status: RUNNING (PID $$(cat "$(ANNEAL_PID)"))"; \
	else \
		echo "Status: STOPPED"; \
	fi
	@for s in 101 202 303; do \
		echo "Seed $$s latest: $$(cat $(ANNEAL_DIR)/seed_$$s/latest.txt 2>/dev/null || echo none)"; \
	done
	@if [[ -f "$(ANNEAL_LOG)" ]]; then echo "--- Last 10 log lines ---"; tail -n 10 "$(ANNEAL_LOG)"; fi

soup:
	VOCAB_SIZE=$(VOCAB_SIZE) ANNEAL_STEPS=$(ANNEAL_STEPS) ANNEAL_DIR="$(ANNEAL_DIR)" \
	SOUP_DIR="$(SOUP_DIR)" HF_TOK_DIR="$(HF_TOK_DIR)" \
	./scripts/run_anneal_and_soup.sh soup-only

eval:
	$(PYTHON) -m src.evaluate \
		--ckpt "$(or $(CKPT),$(SOUP_DIR))" \
		--sp-model "$(TOK_PREFIX).model" \
		--hf-tokenizer "$(HF_TOK_DIR)" \
		--val-glob "$(VAL_GLOB)"

export-gguf:
	./scripts/export_gguf.sh "$(or $(CKPT),$(SOUP_DIR))" "$(HF_TOK_DIR)" "$(EXPORT_DIR)" "$(LLAMA_CPP)"

smoke-test:
	@set -e; \
	rm -rf /tmp/tamil_smoke && mkdir -p /tmp/tamil_smoke; \
	$(PYTHON) -m src.train_tokenizer --input-glob "$(TRAIN_GLOB)" --out-prefix /tmp/tamil_smoke/tok --hf-out-dir /tmp/tamil_smoke/hf_tok --vocab-size $(VOCAB_SIZE); \
	$(PYTHON) -m src.dataset --input-glob "data/07_final_dataset/train/train-001.jsonl.zst" --sp-model /tmp/tamil_smoke/tok.model --out-bin /tmp/tamil_smoke/train1.bin; \
	$(PYTHON) -m src.dataset --input-glob "$(VAL_GLOB)" --sp-model /tmp/tamil_smoke/tok.model --out-bin /tmp/tamil_smoke/val.bin; \
	$(PYTHON) -m src.train_pretrain --train-bin "/tmp/tamil_smoke/train*.bin" --val-bin /tmp/tamil_smoke/val.bin --save-dir /tmp/tamil_smoke/ckpt --vocab-size $(VOCAB_SIZE) --total-steps 2 --warmup-steps 1 --micro-bs $(MICRO_BS) --grad-accum 2 --log-every 1 --eval-every 1 --save-every 1 --cool-every-mins 0 --num-workers 2; \
	$(PYTHON) -m src.train_pretrain --train-bin "/tmp/tamil_smoke/train*.bin" --save-dir /tmp/tamil_smoke/ckpt --vocab-size $(VOCAB_SIZE) --auto-resume --total-steps 3 --warmup-steps 1 --micro-bs $(MICRO_BS) --grad-accum 2 --log-every 1 --eval-every 0 --save-every 1 --cool-every-mins 0 --num-workers 2; \
	$(PYTHON) -m src.soup_checkpoints --ckpts /tmp/tamil_smoke/ckpt/step_00002 /tmp/tamil_smoke/ckpt/step_00002 /tmp/tamil_smoke/ckpt/step_00002 --out-dir /tmp/tamil_smoke/souped --tokenizer-dir /tmp/tamil_smoke/hf_tok; \
	$(PYTHON) -m src.evaluate --ckpt /tmp/tamil_smoke/souped --sp-model /tmp/tamil_smoke/tok.model --hf-tokenizer /tmp/tamil_smoke/souped --purity-samples 4; \
	rm -rf /tmp/tamil_smoke; \
	echo "SMOKE TEST PASSED"
