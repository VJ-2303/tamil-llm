"""Qwen3ForCausalLM instantiation and Liger-Kernel patching for Tamil-201M."""

import logging
from typing import Optional
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.config import ModelSpec


def apply_liger_patch() -> None:
    """Apply Liger Triton fused kernels for Qwen3 before model instantiation."""
    logging.getLogger("liger_kernel.backends.registry").setLevel(logging.ERROR)
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3

    apply_liger_kernel_to_qwen3(
        rope=True,
        rms_norm=True,
        swiglu=True,
        cross_entropy=False,
        fused_linear_cross_entropy=True,
    )


def build_tamil_201m(
    device: str = "cuda",
    vocab_size: int = 16384,
    use_liger: bool = True,
    attn_implementation: str = "sdpa",
    ckpt_dir: Optional[str] = None,
) -> Qwen3ForCausalLM:
    """Instantiate a fresh or checkpointed Tamil-201M Qwen3ForCausalLM on target device."""
    if use_liger:
        apply_liger_patch()

    if ckpt_dir is not None:
        model = Qwen3ForCausalLM.from_pretrained(
            ckpt_dir,
            torch_dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
        )
        model.config.use_cache = False
        model.to(device=device, dtype=torch.bfloat16)
        return model

    spec = ModelSpec(vocab_size=vocab_size)
    config = Qwen3Config(
        vocab_size=spec.vocab_size,
        hidden_size=spec.hidden_size,
        intermediate_size=spec.intermediate_size,
        num_hidden_layers=spec.num_hidden_layers,
        num_attention_heads=spec.num_attention_heads,
        num_key_value_heads=spec.num_key_value_heads,
        head_dim=spec.head_dim,
        max_position_embeddings=spec.max_position_embeddings,
        rms_norm_eps=spec.rms_norm_eps,
        rope_theta=spec.rope_theta,
        tie_word_embeddings=spec.tie_word_embeddings,
        attention_bias=spec.attention_bias,
        attention_dropout=spec.attention_dropout,
        initializer_range=spec.initializer_range,
        bos_token_id=spec.bos_token_id,
        eos_token_id=spec.eos_token_id,
        pad_token_id=spec.pad_token_id,
        use_cache=spec.use_cache,
    )
    config._attn_implementation = attn_implementation

    model = Qwen3ForCausalLM(config)
    model.to(device=device, dtype=torch.bfloat16)

    total_params = sum(p.numel() for p in model.parameters())
    expected = spec.expected_param_count()
    assert total_params == expected, f"Unexpected param count: {total_params} != {expected}"
    return model
