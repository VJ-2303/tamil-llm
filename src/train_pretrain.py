"""Fault-tolerant WSD pretraining and annealing loop for Tamil-201M."""

import argparse
from datetime import datetime
import gc
import math
import os
import signal
import time
from typing import Optional

from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
import torch
from torch.utils.data import DataLoader
from transformers.utils import logging as hf_logging

from src.checkpointing import find_latest_checkpoint, load_training_state, save_checkpoint
from src.dataset import PackedUint16Dataset
from src.model import build_tamil_201m
from src.optim import build_dual_optimizers, wsd_lr


def _log(msg: str) -> None:
    """Print an immediately flushed, ISO-timestamped log line."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        print(f"[{ts}] {msg}", flush=True)
    except BrokenPipeError:
        pass


def _worker_init_ignore_sigint(_worker_id: int) -> None:
    """Ensure DataLoader workers let the main process handle Ctrl+C / SIGINT cleanly."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _build_train_loader(
    ds: PackedUint16Dataset,
    micro_bs: int,
    seed: int,
    start_step: int,
    num_workers: int,
) -> DataLoader:
    """Construct an optimized DataLoader with persistent workers when num_workers > 0."""
    gen = torch.Generator().manual_seed(seed + start_step)
    kwargs: dict = {
        "batch_size": micro_bs,
        "shuffle": True,
        "generator": gen,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": True,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
        kwargs["worker_init_fn"] = _worker_init_ignore_sigint
    return DataLoader(ds, **kwargs)


@torch.no_grad()
def evaluate_packed_loss(
    model: torch.nn.Module,
    val_loader: DataLoader,
    max_batches: int = 32,
) -> float:
    """Compute average validation cross-entropy loss over up to max_batches."""
    model.eval()
    eval_ce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, lse_square_scale=0.0)
    total_loss = 0.0
    count = 0
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        input_ids = batch["input_ids"].cuda(non_blocking=True)
        labels = batch["labels"].cuda(non_blocking=True)
        pos_ids = batch["position_ids"].cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.model(input_ids=input_ids, position_ids=pos_ids).last_hidden_state
            loss = eval_ce(model.lm_head.weight, hidden.view(-1, hidden.size(-1)), labels.view(-1))
        total_loss += float(loss.item())
        count += 1
    model.train()
    return total_loss / max(1, count)


def train(
    train_bin: str,
    save_dir: str,
    val_bin: Optional[str] = None,
    vocab_size: int = 16384,
    seq_len: int = 2048,
    eos_id: int = 2,
    total_steps: int = 11444,
    warmup_steps: int = 2000,
    stable_ratio: float = 0.85,
    decay_type: str = "1-sqrt",
    peak_lr: float = 1.5e-3,
    weight_decay: float = 0.1,
    micro_bs: int = 8,
    grad_accum: int = 16,
    z_loss_scale: float = 1e-4,
    num_workers: int = 4,
    log_every: int = 100,
    eval_every: int = 500,
    save_every: int = 2000,
    keep_last_opt: int = 3,
    cool_every_mins: float = 30.0,
    cool_duration_secs: float = 60.0,
    seed: int = 42,
    phase: str = "pretrain",
    init_from: Optional[str] = None,
    resume_from: Optional[str] = None,
    auto_resume: bool = False,
    save_optimizer: bool = True,
    use_liger: bool = True,
) -> None:
    """Run WSD pretraining or annealing with atomic checkpoints, OOM backoff, and cooling pauses."""
    if init_from and resume_from:
        raise ValueError("Specify at most one of init_from or resume_from.")

    hf_logging.disable_progress_bar()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(save_dir, exist_ok=True)

    if auto_resume and not resume_from:
        found = find_latest_checkpoint(save_dir)
        if found is not None:
            resume_from = found
            init_from = None
            _log(f"Auto-resume detected latest checkpoint: {resume_from}")
        elif init_from is not None:
            _log(f"No existing checkpoint in {save_dir}; initializing weights from {init_from}")
        else:
            _log(f"No existing checkpoint in {save_dir}; starting fresh training.")

    model = build_tamil_201m(
        device="cuda",
        vocab_size=vocab_size,
        use_liger=use_liger,
        ckpt_dir=resume_from or init_from,
    )
    opt_muon, opt_adam = build_dual_optimizers(model, peak_lr=peak_lr, wd=weight_decay)

    start_step, tokens_seen = (0, 0)
    if resume_from is not None:
        start_step, tokens_seen = load_training_state(resume_from, opt_muon, opt_adam)
        _log(f"Resumed from {resume_from} -> next step={start_step}, tokens_seen={tokens_seen:,}")

    if start_step >= total_steps:
        _log(f"Training already reached target steps ({start_step} >= {total_steps}). Nothing to do.")
        return

    flce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, lse_square_scale=z_loss_scale)

    ds = PackedUint16Dataset(train_bin, seq_len=seq_len, eos_id=eos_id)
    loader = _build_train_loader(ds, micro_bs, seed, start_step, num_workers)

    val_loader = None
    if val_bin is not None:
        val_ds = PackedUint16Dataset(val_bin, seq_len=seq_len, eos_id=eos_id)
        val_loader = DataLoader(
            val_ds,
            batch_size=min(micro_bs, 4),
            shuffle=False,
            num_workers=min(2, num_workers),
            pin_memory=True,
            drop_last=False,
        )

    stable_end = 0 if phase == "anneal" else int(total_steps * stable_ratio)
    if phase == "anneal":
        warmup_steps = 0
    protected_steps = {stable_end - 1} if (phase == "pretrain" and stable_end > 0) else set()

    # Graceful stop handling on SIGINT (Ctrl+C) / SIGTERM
    main_pid = os.getpid()
    stop_state = {"requested": False, "count": 0}

    def _handle_signal(signum: int, _frame) -> None:
        if os.getpid() != main_pid:
            return
        stop_state["count"] += 1
        stop_state["requested"] = True
        if stop_state["count"] == 1:
            _log(f"Signal {signum} received: will finish current step, save checkpoint, and exit cleanly.")
        else:
            _log("Second interrupt received: forcing immediate exit.")
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    tokens_per_step = micro_bs * grad_accum * seq_len
    _log(
        f"Starting phase={phase} | samples={len(ds):,} | steps={start_step}..{total_steps - 1} "
        f"| micro_bs={micro_bs} x grad_accum={grad_accum} ({tokens_per_step:,} tok/step) "
        f"| cool={cool_duration_secs:.0f}s every {cool_every_mins:.1f}m"
    )

    data_iter = iter(loader)
    model.train()
    t0 = time.perf_counter()
    window_tokens = 0
    last_cool_time = time.monotonic()
    cool_every_secs = cool_every_mins * 60.0
    consecutive_nan = 0

    for step in range(start_step, total_steps):
        lr = wsd_lr(step, warmup_steps, stable_end, total_steps, peak_lr, decay_type=decay_type)
        for opt in (opt_muon, opt_adam):
            for pg in opt.param_groups:
                pg["lr"] = lr

        # Execute one optimizer step with automatic CUDA OOM micro-batch backoff
        while True:
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            accum_loss = 0.0
            try:
                for _ in range(grad_accum):
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        data_iter = iter(loader)
                        batch = next(data_iter)

                    input_ids = batch["input_ids"].cuda(non_blocking=True)
                    labels = batch["labels"].cuda(non_blocking=True)
                    pos_ids = batch["position_ids"].cuda(non_blocking=True)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        hidden = model.model(input_ids=input_ids, position_ids=pos_ids).last_hidden_state
                        loss = flce(
                            model.lm_head.weight,
                            hidden.view(-1, hidden.size(-1)),
                            labels.view(-1),
                        )
                        loss = loss / grad_accum

                    loss.backward()
                    accum_loss += float(loss.detach().item())
                break
            except torch.cuda.OutOfMemoryError:
                opt_muon.zero_grad(set_to_none=True)
                opt_adam.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                if micro_bs <= 1:
                    _log("ERROR: CUDA OOM even at micro_bs=1; aborting cleanly.")
                    raise
                micro_bs = max(1, micro_bs // 2)
                grad_accum *= 2
                _log(
                    f"WARN: CUDA OOM caught -> backing off to micro_bs={micro_bs}, "
                    f"grad_accum={grad_accum} (preserving {tokens_per_step:,} tok/step)"
                )
                loader = _build_train_loader(ds, micro_bs, seed, step, num_workers)
                data_iter = iter(loader)

        if not math.isfinite(accum_loss):
            consecutive_nan += 1
            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)
            _log(f"WARN: non-finite loss ({accum_loss}) at step={step:05d}; skipped optimizer step ({consecutive_nan}/5).")
            if consecutive_nan >= 5:
                raise RuntimeError("Aborting after 5 consecutive non-finite loss steps.")
            continue

        consecutive_nan = 0
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()
        tokens_seen += tokens_per_step
        window_tokens += tokens_per_step

        if step % log_every == 0 or step == total_steps - 1 or stop_state["requested"]:
            dt = max(1e-6, time.perf_counter() - t0)
            tok_s = window_tokens / dt
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
            _log(
                f"step={step:05d}/{total_steps - 1:05d} | lr={lr:.2e} | loss={accum_loss:.4f} | "
                f"tokens={tokens_seen:,} | tok/s={tok_s:,.0f} | peak_vram={vram_gb:.2f}GB"
            )
            t0 = time.perf_counter()
            window_tokens = 0

        if val_loader is not None and eval_every > 0 and ((step > 0 and step % eval_every == 0) or step == total_steps - 1):
            try:
                val_loss = evaluate_packed_loss(model, val_loader)
                _log(f"eval step={step:05d} | val_loss={val_loss:.4f} | val_ppl={math.exp(min(20.0, val_loss)):.2f}")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                _log(f"WARN: eval OOM at step={step:05d}; cleared cache and continuing training.")

        is_plateau_end = phase == "pretrain" and stable_end > 0 and step == stable_end - 1
        is_periodic = save_every > 0 and step > 0 and step % save_every == 0
        is_final = step == total_steps - 1
        cool_due = (
            cool_every_secs > 0
            and cool_duration_secs > 0
            and not is_final
            and not stop_state["requested"]
            and (time.monotonic() - last_cool_time) >= cool_every_secs
        )

        saved_this_step = False
        if is_plateau_end or is_periodic or is_final or stop_state["requested"] or cool_due:
            ckpt = save_checkpoint(
                save_dir,
                step,
                model,
                opt_muon,
                opt_adam,
                tokens_seen,
                save_optimizer=save_optimizer,
                keep_last_opt=keep_last_opt,
                protected_steps=protected_steps,
            )
            saved_this_step = True
            _log(f"Saved checkpoint: {ckpt}")

        if stop_state["requested"]:
            _log(f"Graceful stop complete at step={step:05d} (saved={saved_this_step}).")
            return

        if cool_due:
            torch.cuda.synchronize()
            _log(f"Thermal cooldown pause: sleeping {cool_duration_secs:.0f}s to reduce system heat...")
            end_sleep = time.monotonic() + cool_duration_secs
            while time.monotonic() < end_sleep and not stop_state["requested"]:
                time.sleep(min(1.0, max(0.0, end_sleep - time.monotonic())))
            if stop_state["requested"]:
                _log(f"Graceful stop during cooldown pause at step={step:05d}.")
                return
            last_cool_time = time.monotonic()
            t0 = time.perf_counter()
            window_tokens = 0
            _log("Thermal cooldown complete; resuming training.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tamil-201M with WSD + Muon + AdamW.")
    parser.add_argument("--train-bin", required=True, help="Path or glob to uint16 .bin shard(s).")
    parser.add_argument("--val-bin", default=None, help="Optional validation uint16 .bin shard.")
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--eos-id", type=int, default=2)
    parser.add_argument("--total-steps", type=int, default=11444)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--stable-ratio", type=float, default=0.85)
    parser.add_argument("--decay-type", choices=["1-sqrt", "linear"], default="1-sqrt")
    parser.add_argument("--peak-lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--micro-bs", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--z-loss-scale", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=2000)
    parser.add_argument("--keep-last-opt", type=int, default=3)
    parser.add_argument("--cool-every-mins", type=float, default=30.0)
    parser.add_argument("--cool-duration-secs", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase", choices=["pretrain", "anneal"], default="pretrain")
    parser.add_argument("--init-from", default=None, help="Load model weights only (Stage 2 annealing).")
    parser.add_argument("--resume-from", default=None, help="Resume model + optimizer + step.")
    parser.add_argument("--auto-resume", action="store_true", help="Resume from latest.txt in save-dir if present.")
    parser.add_argument("--no-save-optimizer", action="store_true")
    args = parser.parse_args()

    train(
        train_bin=args.train_bin,
        save_dir=args.save_dir,
        val_bin=args.val_bin,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        eos_id=args.eos_id,
        total_steps=args.total_steps,
        warmup_steps=args.warmup_steps,
        stable_ratio=args.stable_ratio,
        decay_type=args.decay_type,
        peak_lr=args.peak_lr,
        weight_decay=args.weight_decay,
        micro_bs=args.micro_bs,
        grad_accum=args.grad_accum,
        z_loss_scale=args.z_loss_scale,
        num_workers=args.num_workers,
        log_every=args.log_every,
        eval_every=args.eval_every,
        save_every=args.save_every,
        keep_last_opt=args.keep_last_opt,
        cool_every_mins=args.cool_every_mins,
        cool_duration_secs=args.cool_duration_secs,
        seed=args.seed,
        phase=args.phase,
        init_from=args.init_from,
        resume_from=args.resume_from,
        auto_resume=args.auto_resume,
        save_optimizer=not args.no_save_optimizer,
    )


if __name__ == "__main__":
    main()
