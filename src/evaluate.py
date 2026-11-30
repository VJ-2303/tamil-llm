"""Stratified held-out perplexity/BPB evaluation and U+0B80-U+0BFF purity audit."""

import argparse
from collections import defaultdict
import glob
import io
import json
import math

import sentencepiece as spm
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM
import zstandard as zstd

from src.config import ANACHRONISM_BLOCKLIST, TAMIL_ALLOWED_RE


DEFAULT_PROMPTS: tuple[str, ...] = (
    "அறத்துப்பால் ",
    "சோழ நாட்டின் ",
    "குறிஞ்சித் திணையில் ",
    "தொல்காப்பியம் கூறுவது ",
)


@torch.no_grad()
def evaluate_stratified_bpb(
    ckpt_dir: str,
    sp_model_path: str,
    val_glob: str,
    max_seq_len: int = 2048,
) -> dict[str, dict[str, float]]:
    """Compute held-out cross-entropy loss, perplexity, and bits-per-byte per genre."""
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    eos_id = sp.eos_id()
    model = Qwen3ForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16).cuda().eval()

    stats: dict[str, dict[str, float]] = defaultdict(lambda: {"nll_nats": 0.0, "tokens": 0, "bytes": 0, "docs": 0})
    paths = sorted(glob.glob(val_glob))
    if not paths:
        raise FileNotFoundError(f"No validation shards matched: {val_glob}")

    for path in paths:
        with open(path, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                rec = json.loads(line)
                text = rec["text"]
                genre = rec.get("genre", "unknown")
                ids = sp.encode(text, out_type=int)
                if len(ids) < 2:
                    continue

                # Score sliding non-overlapping windows up to max_seq_len
                total_nats = 0.0
                scored_toks = 0
                for start in range(0, len(ids) - 1, max_seq_len - 1):
                    chunk = ids[start : start + max_seq_len]
                    if start + max_seq_len >= len(ids) and chunk[-1] != eos_id:
                        chunk = chunk + [eos_id]
                    if len(chunk) < 2:
                        continue
                    inp = torch.tensor(chunk[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
                    tgt = torch.tensor(chunk[1:], dtype=torch.long, device="cuda")
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(input_ids=inp).logits.squeeze(0).float()
                    loss_sum = F.cross_entropy(logits, tgt, reduction="sum")
                    total_nats += float(loss_sum.item())
                    scored_toks += tgt.numel()

                stats[genre]["nll_nats"] += total_nats
                stats[genre]["tokens"] += scored_toks
                stats[genre]["bytes"] += len(text.encode("utf-8"))
                stats[genre]["docs"] += 1

    results: dict[str, dict[str, float]] = {}
    overall_nats = sum(v["nll_nats"] for v in stats.values())
    overall_toks = sum(v["tokens"] for v in stats.values())
    overall_bytes = sum(v["bytes"] for v in stats.values())

    for genre, v in sorted(stats.items()):
        avg_nll = v["nll_nats"] / max(1, v["tokens"])
        bpb = v["nll_nats"] / (max(1, v["bytes"]) * math.log(2.0))
        results[genre] = {
            "docs": v["docs"],
            "tokens": v["tokens"],
            "ppl": math.exp(min(20.0, avg_nll)),
            "bpb": bpb,
        }

    overall_nll = overall_nats / max(1, overall_toks)
    results["__overall__"] = {
        "docs": sum(v["docs"] for v in stats.values()),
        "tokens": overall_toks,
        "ppl": math.exp(min(20.0, overall_nll)),
        "bpb": overall_nats / (max(1, overall_bytes) * math.log(2.0)),
    }
    return results


@torch.no_grad()
def verify_script_purity(
    ckpt_dir: str,
    hf_tokenizer_dir: str,
    num_samples: int = 16,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> None:
    """Assert 100% U+0B80-U+0BFF + allowed punctuation output and zero anachronisms."""
    tok = AutoTokenizer.from_pretrained(hf_tokenizer_dir)
    model = Qwen3ForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16).cuda().eval()

    for i in range(num_samples):
        prompt = DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)]
        ids = tok(prompt, return_tensors="pt").input_ids.cuda()
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        text = tok.decode(out[0], skip_special_tokens=True)
        if not TAMIL_ALLOWED_RE.match(text):
            raise AssertionError(f"Foreign script purity violation in sample {i}: {text!r}")
        for term in ANACHRONISM_BLOCKLIST:
            if term in text:
                raise AssertionError(f"Anachronism hit ({term}) in sample {i}: {text!r}")

    print(f"PURITY AUDIT PASSED ({num_samples} samples): 100.00% U+0B80-U+0BFF Tamil output.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate held-out BPB/PPL and Tamil script purity.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--sp-model", default="tokenizer/tamil_16k.model")
    parser.add_argument("--hf-tokenizer", default="tokenizer/hf_tamil_16k")
    parser.add_argument("--val-glob", default="data/07_final_dataset/val_holdout/*.jsonl.zst")
    parser.add_argument("--purity-samples", type=int, default=16)
    parser.add_argument("--skip-bpb", action="store_true")
    parser.add_argument("--skip-purity", action="store_true")
    args = parser.parse_args()

    if not args.skip_bpb:
        metrics = evaluate_stratified_bpb(args.ckpt, args.sp_model, args.val_glob)
        for genre, m in metrics.items():
            print(f"[{genre}] docs={m['docs']} tokens={m['tokens']:,} ppl={m['ppl']:.2f} bpb={m['bpb']:.4f}")

    if not args.skip_purity:
        verify_script_purity(args.ckpt, args.hf_tokenizer, num_samples=args.purity_samples)


if __name__ == "__main__":
    main()
