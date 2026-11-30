"""Environment, GPU, Triton/Liger, and corpus sanity verification."""

import glob
from importlib.metadata import version

import numpy as np
import safetensors
import sentencepiece
import torch
import transformers
import triton
import zstandard

from src.config import ModelSpec


def main() -> None:
    """Verify CUDA, BF16, Muon, Liger-Kernel, and corpus availability."""
    print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} bf16={torch.cuda.is_bf16_supported()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    print(f"device={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
    print(
        f"triton={triton.__version__} transformers={transformers.__version__} "
        f"liger-kernel={version('liger-kernel')} sentencepiece={version('sentencepiece')} "
        f"safetensors={safetensors.__version__} zstd={zstandard.__version__} numpy={np.__version__}"
    )
    if not hasattr(torch.optim, "Muon"):
        raise RuntimeError("torch.optim.Muon is missing (requires PyTorch >= 2.9).")

    spec = ModelSpec()
    print(f"Muon=True | Locked 16k Qwen3 param count={spec.expected_param_count():,}")

    train_shards = sorted(glob.glob("data/07_final_dataset/train/*.jsonl.zst"))
    val_shards = sorted(glob.glob("data/07_final_dataset/val_holdout/*.jsonl.zst"))
    print(f"Corpus shards: train={len(train_shards)} val={len(val_shards)}")


if __name__ == "__main__":
    main()
