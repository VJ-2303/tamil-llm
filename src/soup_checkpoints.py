"""Uniform FP32 weight souping across 3 annealed WSD checkpoints."""

import argparse
import os
import shutil
from typing import Optional

from safetensors.torch import load_file, save_file
import torch
from transformers import Qwen3Config


def soup_three_seeds(
    ckpt_dirs: list[str], out_dir: str, tokenizer_dir: Optional[str] = None
) -> None:
    """Average 3 annealed checkpoints in FP32 and write bfloat16 safetensors + config."""
    if len(ckpt_dirs) != 3:
        raise ValueError(f"Expected exactly 3 annealed seed directories, got {len(ckpt_dirs)}.")

    os.makedirs(out_dir, exist_ok=True)
    states = [load_file(os.path.join(d, "model.safetensors")) for d in ckpt_dirs]

    souped: dict[str, torch.Tensor] = {}
    for k in states[0].keys():
        avg_fp32 = sum(s[k].to(torch.float32) for s in states) / len(states)
        souped[k] = avg_fp32.to(torch.bfloat16)

    save_file(souped, os.path.join(out_dir, "model.safetensors"))
    Qwen3Config.from_pretrained(ckpt_dirs[0]).save_pretrained(out_dir)

    if tokenizer_dir is not None:
        for fname in os.listdir(tokenizer_dir):
            src_file = os.path.join(tokenizer_dir, fname)
            if os.path.isfile(src_file):
                shutil.copy2(src_file, os.path.join(out_dir, fname))

    print(f"Saved 3-seed souped base foundation model to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Uniformly soup 3 annealed checkpoints.")
    parser.add_argument("--ckpts", nargs=3, required=True, help="Three annealed checkpoint directories.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tokenizer-dir", default=None, help="Optional HF tokenizer dir to copy alongside weights.")
    args = parser.parse_args()
    soup_three_seeds(args.ckpts, args.out_dir, tokenizer_dir=args.tokenizer_dir)


if __name__ == "__main__":
    main()
