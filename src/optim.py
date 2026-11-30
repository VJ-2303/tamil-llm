"""Dual Muon + Fused AdamW optimizer builder and WSD learning-rate schedule."""

import math
import torch


def build_dual_optimizers(
    model: torch.nn.Module, peak_lr: float = 1.5e-3, wd: float = 0.1
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    """Split parameters into 2D hidden matrices (Muon) and embeddings/1D norms (AdamW)."""
    muon_params, adam_decay, adam_no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name:
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay.append(p)
        else:
            adam_no_decay.append(p)

    opt_muon = torch.optim.Muon(
        muon_params,
        lr=peak_lr,
        momentum=0.95,
        weight_decay=wd,
        adjust_lr_fn="match_rms_adamw",
    )
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_decay, "weight_decay": wd},
            {"params": adam_no_decay, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )
    return opt_muon, opt_adam


def wsd_lr(
    step: int,
    warmup: int,
    stable_end: int,
    total: int,
    peak_lr: float,
    decay_type: str = "1-sqrt",
) -> float:
    """Compute Warmup-Stable-Decay learning rate for a given optimizer step."""
    if warmup > 0 and step < warmup:
        return peak_lr * (step + 1) / warmup
    if step < stable_end:
        return peak_lr

    decay_steps = max(1, total - stable_end)
    progress = min(1.0, (step - stable_end + 1) / decay_steps)
    if decay_type == "linear":
        return peak_lr * (1.0 - progress)
    if decay_type == "1-sqrt":
        return peak_lr * (1.0 - math.sqrt(progress))
    raise ValueError(f"Unsupported decay_type: {decay_type!r}")
