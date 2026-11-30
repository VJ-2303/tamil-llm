"""Optional 1-epoch length-normalized DPO polish for Tamil-201M SFT checkpoints."""

import argparse
import copy
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Qwen3ForCausalLM
from transformers.utils import logging as hf_logging

from src.sft.chat_format import encode_chat_pair, save_sft_tokenizer


def sequence_mean_logprob(
    model: Qwen3ForCausalLM, input_ids: torch.Tensor, resp_mask: torch.Tensor
) -> torch.Tensor:
    """Compute length-normalized log-probability strictly over assistant response tokens in FP32."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=input_ids[:, :-1]).logits.float()
    log_probs = F.log_softmax(logits, dim=-1)
    target = input_ids[:, 1:].unsqueeze(-1)
    token_lp = log_probs.gather(-1, target).squeeze(-1)
    shifted_mask = resp_mask[:, 1:].float()
    return (token_lp * shifted_mask).sum(dim=-1) / shifted_mask.sum(dim=-1).clamp(min=1.0)


class DPOPairDataset(Dataset):
    """Loads preference pairs formatted with <|rsv0|>/<|rsv1|>/<|rsv2|> turn tags."""

    def __init__(self, jsonl_path: Path, tok, max_len: int = 1024):
        self.items: list[tuple[list[int], list[int], list[int], list[int]]] = []
        with jsonl_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                rec = json.loads(line)
                c_ids, c_mask = encode_chat_pair(rec["prompt"], rec["chosen"], tok, max_len)
                r_ids, r_mask = encode_chat_pair(rec["prompt"], rec["rejected"], tok, max_len)
                if sum(c_mask) > 1 and sum(r_mask) > 1:
                    self.items.append((c_ids, c_mask, r_ids, r_mask))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def train_dpo(args: argparse.Namespace) -> None:
    """Run 1-epoch length-normalized DPO with a frozen reference copy."""
    hf_logging.disable_progress_bar()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.sft_ckpt)

    policy = Qwen3ForCausalLM.from_pretrained(
        args.sft_ckpt, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    policy.config.use_cache = False

    ref = copy.deepcopy(policy).eval()
    for p in ref.parameters():
        p.requires_grad = False

    ds = DPOPairDataset(args.pairs_jsonl, tok, max_len=args.max_len)
    if len(ds) == 0:
        raise ValueError(f"No valid DPO preference pairs found in {args.pairs_jsonl}")

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    total_steps = max(1, len(ds) // args.grad_accum)

    policy.train()
    opt.zero_grad(set_to_none=True)
    step = 0
    accum_loss = 0.0

    for idx in range(len(ds)):
        c_ids, c_mask, r_ids, r_mask = ds[idx]
        c_x = torch.tensor([c_ids], dtype=torch.long, device="cuda")
        c_m = torch.tensor([c_mask], dtype=torch.long, device="cuda")
        r_x = torch.tensor([r_ids], dtype=torch.long, device="cuda")
        r_m = torch.tensor([r_mask], dtype=torch.long, device="cuda")

        pi_c = sequence_mean_logprob(policy, c_x, c_m)
        pi_r = sequence_mean_logprob(policy, r_x, r_m)
        with torch.no_grad():
            ref_c = sequence_mean_logprob(ref, c_x, c_m)
            ref_r = sequence_mean_logprob(ref, r_x, r_m)

        margin = args.beta * ((pi_c - ref_c) - (pi_r - ref_r))
        loss = -F.logsigmoid(margin).mean() / args.grad_accum
        loss.backward()
        accum_loss += float(loss.detach().item())

        if (idx + 1) % args.grad_accum == 0:
            lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total_steps:
                print(f"dpo_step={step}/{total_steps} | lr={lr:.2e} | loss={accum_loss:.4f}", flush=True)
            accum_loss = 0.0

    policy.save_pretrained(args.save_dir, safe_serialization=True)
    save_sft_tokenizer(tok, args.sft_ckpt, args.save_dir)
    print(f"Saved DPO-polished checkpoint -> {args.save_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="1-epoch length-normalized DPO polish for Tamil-201M.")
    ap.add_argument("--sft-ckpt", default="checkpoints/tamil_201m_sft/epoch_2")
    ap.add_argument("--pairs-jsonl", type=Path, required=True)
    ap.add_argument("--save-dir", default="checkpoints/tamil_201m_dpo")
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    train_dpo(ap.parse_args())


if __name__ == "__main__":
    main()
