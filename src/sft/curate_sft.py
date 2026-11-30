"""SFT curation pipeline: G1-G4 purity, val 13-gram decontamination, base-model IFD, and stratified DEITA."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from src.sft.chat_format import validate_dialogue_turns
from src.utils import iter_jsonl_zst

BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•]|\d+[\.\)])\s+", re.M)


def extract_13grams(text: str) -> set[str]:
    """Extract space-delimited 13-grams for holdout decontamination."""
    words = text.split()
    return {" ".join(words[i : i + 13]) for i in range(max(0, len(words) - 12))}


def load_val_13grams(val_glob: str) -> set[str]:
    """Load 13-grams from held-out validation shards."""
    grams: set[str] = set()
    for rec in iter_jsonl_zst(val_glob):
        grams.update(extract_13grams(rec["text"]))
    return grams


def passes_purity_and_antislop(
    messages: list[dict[str, str]], val_grams: set[str]
) -> tuple[bool, bool]:
    """Validate script purity, zero val 13-gram leaks, length bounds, and bullet density."""
    if not validate_dialogue_turns(messages):
        return False, False
    asst_texts: list[str] = []
    for m in messages:
        txt = unicodedata.normalize("NFC", str(m.get("content", "")).strip())
        if val_grams and (extract_13grams(txt) & val_grams):
            return False, False
        if m.get("role") == "assistant":
            asst_texts.append(txt)

    if not asst_texts:
        return False, False
    full_asst = "\n".join(asst_texts)
    if not (15 <= len(full_asst.split()) <= 450):
        return False, False
    return True, (len(BULLET_LINE_RE.findall(full_asst)) >= 3)


@torch.inference_mode()
def compute_sequence_ppl(model: Qwen3ForCausalLM, input_ids: torch.Tensor, loss_start: int) -> float:
    """Compute perplexity over tokens [loss_start:] inside input_ids."""
    labels = input_ids.clone()
    labels[:, :loss_start] = -100
    if (labels != -100).sum().item() < 2:
        return float("inf")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(input_ids=input_ids, labels=labels).loss
    return float(math.exp(min(20.0, float(loss.item()))))


@torch.inference_mode()
def score_ifd_and_embed(
    model: Qwen3ForCausalLM,
    tok,
    messages: list[dict[str, str]],
    device: str = "cuda",
) -> tuple[float, np.ndarray]:
    """Score IFD = PPL(A | Q) / PPL(A) and extract L2-normalized mean hidden embedding."""
    user_ctx = "\n".join(m["content"] for m in messages[:-1] if m["role"] in ("system", "user"))
    asst_ans = messages[-1]["content"]

    a_ids = tok.encode(asst_ans, add_special_tokens=False)[:512]
    q_ids = tok.encode(user_ctx + "\n", add_special_tokens=False)[:1024]
    qa_ids = (q_ids + a_ids)[-2048:]
    loss_start = max(1, len(qa_ids) - len(a_ids))

    a_t = torch.tensor([a_ids], dtype=torch.long, device=device)
    qa_t = torch.tensor([qa_ids], dtype=torch.long, device=device)

    ppl_a = compute_sequence_ppl(model, a_t, loss_start=1)
    ppl_a_given_q = compute_sequence_ppl(model, qa_t, loss_start=loss_start)
    ifd = ppl_a_given_q / max(1e-6, ppl_a)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = model.model(input_ids=qa_t).last_hidden_state.float().mean(dim=1).squeeze(0)
    vec = h.cpu().numpy()
    vec /= max(1e-8, float(np.linalg.norm(vec)))
    return ifd, vec


def length_bucket(messages: list[dict[str, str]]) -> str:
    """Classify total assistant response length into Smol-SmolTalk short/medium/long buckets."""
    w = sum(len(m["content"].split()) for m in messages if m["role"] == "assistant")
    if w <= 80:
        return "short"
    if w <= 220:
        return "medium"
    return "long"


def curate_sft_pool(
    in_jsonl: Path,
    out_jsonl: Path,
    base_ckpt: str,
    tok_dir: str,
    val_glob: str,
    target_size: int = 20_000,
    tau_cosine: float = 0.88,
    max_bullet_ratio: float = 0.15,
) -> dict:
    """Filter, IFD-score, genre-stratify, and DEITA-deduplicate raw SFT dialogues."""
    val_grams = load_val_13grams(val_glob) if val_glob else set()
    tok = AutoTokenizer.from_pretrained(tok_dir)
    model = Qwen3ForCausalLM.from_pretrained(
        base_ckpt, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()

    scored_by_genre: dict[str, list[tuple[float, bool, np.ndarray, dict]]] = defaultdict(list)
    rejected_purity = 0
    rejected_ifd = 0

    with in_jsonl.open("r", encoding="utf-8") as fin:
        for line in fin:
            rec = json.loads(line)
            ok, is_bullet = passes_purity_and_antislop(rec["messages"], val_grams)
            if not ok:
                rejected_purity += 1
                continue
            ifd, emb = score_ifd_and_embed(model, tok, rec["messages"])
            if not (0.15 <= ifd <= 1.0):
                rejected_ifd += 1
                continue
            rec["ifd_score"] = round(ifd, 4)
            rec["length_bucket"] = length_bucket(rec["messages"])
            scored_by_genre[rec.get("genre", "general")].append((ifd, is_bullet, emb, rec))

    selected: list[dict] = []
    selected_ids: set[str] = set()
    per_genre_quota = max(1, target_size // max(1, len(scored_by_genre)))
    bullet_count = 0
    max_bullets = int(target_size * max_bullet_ratio)

    # Pass 1: stratified quota per genre; Pass 2: top up remaining budget across genres if needed
    for cap_per_genre in (per_genre_quota, target_size):
        if len(selected) >= target_size:
            break
        for items in scored_by_genre.values():
            items.sort(key=lambda x: x[0], reverse=True)
            kept_vecs: list[np.ndarray] = [
                emb for _, _, emb, r in items if r.get("id") in selected_ids
            ]
            kept_here = len(kept_vecs)
            for _, is_bullet, emb, rec in items:
                if len(selected) >= target_size or kept_here >= cap_per_genre:
                    break
                rid = rec.get("id", json.dumps(rec["messages"], ensure_ascii=False))
                if rid in selected_ids:
                    continue
                if is_bullet and bullet_count >= max_bullets:
                    continue
                if kept_vecs and float(np.dot(np.stack(kept_vecs), emb).max()) >= tau_cosine:
                    continue
                kept_vecs.append(emb)
                selected.append(rec)
                selected_ids.add(rid)
                kept_here += 1
                if is_bullet:
                    bullet_count += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in selected:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "selected": len(selected),
        "rejected_purity": rejected_purity,
        "rejected_ifd": rejected_ifd,
        "bullet_ratio": round(bullet_count / max(1, len(selected)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Curate SFT dialogues via purity, IFD, and stratified DEITA.")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", "--out", dest="output", type=Path, default=Path("data/sft/03_curated.jsonl"))
    ap.add_argument("--base-ckpt", default="checkpoints/tamil_201m_souped")
    ap.add_argument("--tok-dir", default="tokenizer/hf_tamil_16384")
    ap.add_argument("--val-glob", default="data/07_final_dataset/val_holdout/*.jsonl.zst")
    ap.add_argument("--target-size", type=int, default=20_000)
    args = ap.parse_args()
    stats = curate_sft_pool(
        args.input, args.output, args.base_ckpt, args.tok_dir, args.val_glob, args.target_size
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
