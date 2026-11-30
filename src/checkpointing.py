"""Atomic checkpoint save, resume, and latest-pointer management for Tamil-201M."""

import glob
import os
import shutil
from typing import Optional

import torch


LATEST_FILE = "latest.txt"


def save_checkpoint(
    save_dir: str,
    step: int,
    model: torch.nn.Module,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
    tokens_seen: int,
    save_optimizer: bool = True,
    keep_last_opt: int = 3,
    protected_steps: Optional[set[int]] = None,
) -> str:
    """Atomically save HF safetensors weights and optional optimizer/RNG state."""
    os.makedirs(save_dir, exist_ok=True)
    final_path = os.path.join(save_dir, f"step_{step:05d}")
    tmp_path = os.path.join(save_dir, f".tmp_step_{step:05d}")

    if os.path.exists(tmp_path):
        shutil.rmtree(tmp_path)
    os.makedirs(tmp_path, exist_ok=True)

    try:
        model.save_pretrained(tmp_path, safe_serialization=True)
        if save_optimizer:
            state = {
                "step": step,
                "tokens_seen": tokens_seen,
                "opt_muon": opt_muon.state_dict(),
                "opt_adam": opt_adam.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            }
            torch.save(state, os.path.join(tmp_path, "trainer_state.pt"))

        if os.path.exists(final_path):
            backup_path = os.path.join(save_dir, f".bak_step_{step:05d}")
            if os.path.exists(backup_path):
                shutil.rmtree(backup_path)
            os.replace(final_path, backup_path)
            os.replace(tmp_path, final_path)
            shutil.rmtree(backup_path)
        else:
            os.replace(tmp_path, final_path)
    except Exception:
        if os.path.exists(tmp_path):
            shutil.rmtree(tmp_path, ignore_errors=True)
        raise

    # Atomically update latest.txt pointer so auto-resume always finds the newest valid checkpoint
    latest_tmp = os.path.join(save_dir, f".{LATEST_FILE}.tmp")
    latest_final = os.path.join(save_dir, LATEST_FILE)
    with open(latest_tmp, "w", encoding="utf-8") as fh:
        fh.write(f"step_{step:05d}\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(latest_tmp, latest_final)

    if save_optimizer and keep_last_opt > 0:
        _prune_old_optimizer_states(save_dir, keep_last_opt, protected_steps or set())

    return final_path


def _prune_old_optimizer_states(
    save_dir: str, keep_last_opt: int, protected_steps: set[int]
) -> None:
    """Remove trainer_state.pt from older checkpoints while preserving weights and protected steps."""
    ckpt_dirs = sorted(glob.glob(os.path.join(save_dir, "step_*")))
    opt_ckpts: list[tuple[int, str]] = []
    for d in ckpt_dirs:
        base = os.path.basename(d)
        state_file = os.path.join(d, "trainer_state.pt")
        if not os.path.isfile(state_file):
            continue
        try:
            ckpt_step = int(base.split("_")[1])
        except (IndexError, ValueError):
            continue
        opt_ckpts.append((ckpt_step, state_file))

    if len(opt_ckpts) <= keep_last_opt:
        return

    for ckpt_step, state_file in opt_ckpts[:-keep_last_opt]:
        if ckpt_step not in protected_steps:
            try:
                os.remove(state_file)
            except OSError:
                pass


def find_latest_checkpoint(save_dir: str) -> Optional[str]:
    """Return path to the latest valid checkpoint directory in save_dir, if any."""
    latest_file = os.path.join(save_dir, LATEST_FILE)
    if os.path.isfile(latest_file):
        with open(latest_file, "r", encoding="utf-8") as fh:
            rel = fh.read().strip()
        candidate = os.path.join(save_dir, rel)
        if os.path.isfile(os.path.join(candidate, "model.safetensors")):
            return candidate

    candidates = sorted(glob.glob(os.path.join(save_dir, "step_*")), reverse=True)
    for d in candidates:
        if os.path.isfile(os.path.join(d, "model.safetensors")):
            return d
    return None


def load_training_state(
    resume_from: str,
    opt_muon: torch.optim.Optimizer,
    opt_adam: torch.optim.Optimizer,
) -> tuple[int, int]:
    """Restore optimizer and RNG state from a saved checkpoint directory."""
    state_path = os.path.join(resume_from, "trainer_state.pt")
    if not os.path.exists(state_path):
        print(f"Warning: {state_path} not found; resuming model weights only from step 0.")
        return 0, 0

    state = torch.load(state_path, map_location="cpu", weights_only=False)
    opt_muon.load_state_dict(state["opt_muon"])
    opt_adam.load_state_dict(state["opt_adam"])
    start_step = int(state["step"]) + 1
    tokens_seen = int(state.get("tokens_seen", 0))
    if "torch_rng" in state:
        torch.set_rng_state(state["torch_rng"])
    if "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return start_step, tokens_seen
