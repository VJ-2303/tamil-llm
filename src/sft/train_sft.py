"""Full-parameter assistant-masked SFT trainer with 5-10% pretraining replay mixing."""

import argparse
import json
import math
import os
from pathlib import Path
import random
import signal
from typing import Optional

from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from src.model import build_tamil_201m
from src.sft.chat_format import encode_chat_with_assistant_mask, save_sft_tokenizer
from src.utils import iter_jsonl_zst, log_line as _log


def _sample_replay_from_bin(bin_path: str, n_replay: int, max_len: int, rng: random.Random) -> list[tuple[list[int], list[int]]]:
    """Uniformly sample 512..1536-token pretraining spans from an existing uint16 .bin shard."""
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n_tok = len(mm)
    samples: list[tuple[list[int], list[int]]] = []
    if n_tok < 64:
        return samples
    for _ in range(n_replay):
        span_len = min(max_len, rng.randint(512, 1536), n_tok)
        start = rng.randint(0, n_tok - span_len)
        ids = mm[start : start + span_len].astype(np.int64).tolist()
        samples.append((ids, list(ids)))
    return samples


def _sample_replay_from_zst(shard_glob: str, n_replay: int, tok, max_len: int, rng: random.Random) -> list[tuple[list[int], list[int]]]:
    """Reservoir-sample raw pretraining texts evenly across all .jsonl.zst shards."""
    reservoir: list[str] = []
    seen = 0
    for rec in iter_jsonl_zst(shard_glob):
        txt = rec["text"]
        seen += 1
        if len(reservoir) < n_replay:
            reservoir.append(txt)
        else:
            j = rng.randint(0, seen - 1)
            if j < n_replay:
                reservoir[j] = txt
    eos_id = tok.eos_token_id
    out: list[tuple[list[int], list[int]]] = []
    for txt in reservoir:
        ids = tok.encode(txt, add_special_tokens=False)[: max_len - 1] + [eos_id]
        out.append((ids, list(ids)))
    return out


class ReplayMixedSFTDataset(Dataset):
    """Combines curated multi-turn Tamil SFT dialogues with 5%-10% pretraining replay."""

    def __init__(
        self,
        sft_jsonl: Path,
        tok,
        replay_bin: Optional[str] = None,
        replay_shard_glob: str = "data/07_final_dataset/train/*.jsonl.zst",
        replay_ratio: float = 0.075,
        max_len: int = 2048,
        seed: int = 42,
    ):
        self.samples: list[tuple[list[int], list[int]]] = []
        with sft_jsonl.open("r", encoding="utf-8") as fin:
            for line in fin:
                rec = json.loads(line)
                ids, lbls = encode_chat_with_assistant_mask(rec["messages"], tok, max_len)
                if any(x != -100 for x in lbls):
                    self.samples.append((ids, lbls))

        n_replay = int(len(self.samples) * replay_ratio)
        rng = random.Random(seed)
        if n_replay > 0:
            if replay_bin and os.path.isfile(replay_bin):
                self.samples.extend(_sample_replay_from_bin(replay_bin, n_replay, max_len, rng))
            elif replay_shard_glob:
                self.samples.extend(_sample_replay_from_zst(replay_shard_glob, n_replay, tok, max_len, rng))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    """Pad batch dynamically to multiple of 8 for Tensor Core efficiency."""
    def collate(batch: list[tuple[list[int], list[int]]]):
        max_l = max(len(x[0]) for x in batch)
        max_l = ((max_l + 7) // 8) * 8
        xs, ys, masks = [], [], []
        for ids, lbls in batch:
            pad_n = max_l - len(ids)
            xs.append(ids + [pad_id] * pad_n)
            ys.append(lbls + [-100] * pad_n)
            masks.append([1] * len(ids) + [0] * pad_n)
        return (
            torch.tensor(xs, dtype=torch.long),
            torch.tensor(ys, dtype=torch.long),
            torch.tensor(masks, dtype=torch.long),
        )
    return collate


def cosine_lr(step: int, warmup: int, total: int, peak_lr: float) -> float:
    """Linear warmup followed by cosine decay to 0."""
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * prog))


def train_sft(args: argparse.Namespace) -> None:
    """Run full-parameter Tamil SFT with assistant-only masking and pretraining replay."""
    hf_logging.disable_progress_bar()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(args.save_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tok_dir)
    model = build_tamil_201m(device="cuda", use_liger=True, ckpt_dir=args.base_ckpt)

    ds = ReplayMixedSFTDataset(
        args.sft_jsonl,
        tok,
        replay_bin=args.replay_bin,
        replay_shard_glob=args.replay_shards,
        replay_ratio=args.replay_ratio,
        max_len=args.max_len,
        seed=args.seed,
    )
    loader = DataLoader(
        ds,
        batch_size=args.micro_bs,
        shuffle=True,
        collate_fn=make_collate_fn(tok.pad_token_id),
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if p.requires_grad:
            (decay if p.ndim >= 2 else no_decay).append(p)

    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )
    flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)

    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.05))
    global_step = 0

    stop_requested = False

    def _on_signal(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True
        _log("Interrupt received: finishing current SFT step and saving checkpoint...")

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    _log(f"Starting SFT | samples={len(ds):,} | epochs={args.epochs} | steps={total_steps} | lr={args.peak_lr:.2e}")
    model.train()

    for epoch in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for b_idx, (x, y, attn_mask) in enumerate(loader):
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            attn_mask = attn_mask.cuda(non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(input_ids=x[:, :-1], attention_mask=attn_mask[:, :-1]).last_hidden_state
                loss = flce(model.lm_head.weight, h.reshape(-1, h.size(-1)), y[:, 1:].reshape(-1))
                loss = loss / args.grad_accum
            loss.backward()
            accum_loss += float(loss.detach().item())

            if (b_idx + 1) % args.grad_accum == 0:
                lr = cosine_lr(global_step, warmup_steps, total_steps, args.peak_lr)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 10 == 0 or global_step == total_steps:
                    _log(f"epoch={epoch + 1}/{args.epochs} | step={global_step}/{total_steps} | lr={lr:.2e} | loss={accum_loss:.4f}")
                accum_loss = 0.0
                if stop_requested:
                    inter_dir = Path(args.save_dir) / "interrupted"
                    inter_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(inter_dir, safe_serialization=True)
                    save_sft_tokenizer(tok, args.tok_dir, str(inter_dir))
                    _log(f"Saved interrupted SFT checkpoint -> {inter_dir}")
                    return

        ep_dir = Path(args.save_dir) / f"epoch_{epoch + 1}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(ep_dir, safe_serialization=True)
        save_sft_tokenizer(tok, args.tok_dir, str(ep_dir))
        _log(f"Saved SFT checkpoint -> {ep_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-parameter assistant-masked SFT for Tamil-201M.")
    ap.add_argument("--base-ckpt", default="checkpoints/tamil_201m_souped")
    ap.add_argument("--tok-dir", default="tokenizer/hf_tamil_16384")
    ap.add_argument("--sft-jsonl", type=Path, required=True)
    ap.add_argument("--replay-bin", default="data/shards/anneal_001.bin")
    ap.add_argument("--replay-shards", default="data/07_final_dataset/train/*.jsonl.zst")
    ap.add_argument("--save-dir", default="checkpoints/tamil_201m_sft")
    ap.add_argument("--replay-ratio", type=float, default=0.075)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--peak-lr", type=float, default=1.5e-4)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    train_sft(ap.parse_args())


if __name__ == "__main__":
    main()
