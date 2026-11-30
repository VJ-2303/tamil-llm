"""Deterministic zero-contamination Tamil multi-turn dialogue miner from train shards."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Iterator
import unicodedata

from src.utils import has_anachronism, is_pure_tamil, iter_jsonl_zst

STAGE_DIR_RE = re.compile(r"[\(\[].*?[\)\]]")
SPEAKER_LINE_RE = re.compile(r"^([\u0B80-\u0BFF\s\.]{2,32}?)\s*[:—\-]\s*(.+)$")
QUOTED_TURN_RE = re.compile(r'["“]([^"”]{12,450})["”]')
TARGET_GENRES = {"drama_play", "prose_novel", "folklore_proverb"}


def clean_utterance(raw: str) -> str:
    """Strip stage directions and normalize whitespace to NFC."""
    s = STAGE_DIR_RE.sub("", raw)
    s = re.sub(r"[ \t]{2,}", " ", s).strip(" \t\n\"'“”")
    return unicodedata.normalize("NFC", s)


def _slice_turns(
    turns: list[tuple[str, str]], min_turns: int, max_turns: int
) -> Iterator[list[dict[str, str]]]:
    for i in range(0, len(turns) - min_turns + 1, max_turns):
        window = turns[i : i + max_turns]
        if len(window) % 2 == 1:
            window = window[:-1]
        if len(window) < min_turns:
            continue
        yield [
            {"role": "user" if idx % 2 == 0 else "assistant", "content": utt}
            for idx, (_, utt) in enumerate(window)
        ]


def mine_drama_turns(text: str, min_turns: int = 2, max_turns: int = 6) -> Iterator[list[dict[str, str]]]:
    """Extract contiguous multi-speaker dialogue windows from Tamil stage plays."""
    turns: list[tuple[str, str]] = []
    for line in text.splitlines():
        m = SPEAKER_LINE_RE.match(line.strip())
        if not m:
            if len(turns) >= min_turns:
                yield from _slice_turns(turns, min_turns, max_turns)
            turns = []
            continue
        speaker = clean_utterance(m.group(1))
        utterance = clean_utterance(m.group(2))
        if len(utterance.split()) < 3 or not is_pure_tamil(utterance) or has_anachronism(utterance):
            continue
        if turns and turns[-1][0] == speaker:
            turns[-1] = (speaker, f"{turns[-1][1]} {utterance}")
        else:
            turns.append((speaker, utterance))

    if len(turns) >= min_turns:
        yield from _slice_turns(turns, min_turns, max_turns)


def mine_novel_quotes(text: str, min_turns: int = 2, max_turns: int = 4) -> Iterator[list[dict[str, str]]]:
    """Extract consecutive quoted exchanges from Tamil novels and folk stories."""
    for para_block in text.split("\n\n"):
        quotes = [clean_utterance(q) for q in QUOTED_TURN_RE.findall(para_block)]
        quotes = [
            q for q in quotes
            if 4 <= len(q.split()) <= 120 and is_pure_tamil(q) and not has_anachronism(q)
        ]
        if len(quotes) < min_turns:
            continue
        window = quotes[:max_turns]
        if len(window) % 2 == 1:
            window = window[:-1]
        if len(window) >= min_turns:
            yield [
                {"role": "user" if idx % 2 == 0 else "assistant", "content": q}
                for idx, q in enumerate(window)
            ]


def run_miner(
    shard_glob: str,
    out_jsonl: Path,
    max_dialogues: int = 10_000,
    max_per_doc: int = 12,
    seed: int = 42,
) -> dict[str, int]:
    """Mine balanced multi-turn dialogues across all train shards."""
    rng = random.Random(seed)
    seen_hashes: set[str] = set()
    by_genre: dict[str, list[dict]] = {g: [] for g in TARGET_GENRES}
    per_genre_cap = max(1, max_dialogues // len(TARGET_GENRES))

    for rec in iter_jsonl_zst(shard_glob, shuffle_files=True, seed=seed):
        if all(len(v) >= per_genre_cap for v in by_genre.values()):
            break
        genre = rec.get("genre", "")
        if genre not in TARGET_GENRES or len(by_genre[genre]) >= per_genre_cap:
            continue

        extractor = mine_drama_turns if genre == "drama_play" else mine_novel_quotes
        doc_taken = 0
        for msgs in extractor(rec["text"]):
            key = hashlib.sha256(
                json.dumps(msgs, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            if key in seen_hashes:
                continue
            seen_hashes.add(key)
            by_genre[genre].append({
                "id": f"mined_{genre}_{key[:12]}",
                "source_doc_id": rec.get("doc_id", ""),
                "genre": genre,
                "register": "folk_story" if genre == "folklore_proverb" else "natural_warm",
                "messages": msgs,
            })
            doc_taken += 1
            if doc_taken >= max_per_doc or len(by_genre[genre]) >= per_genre_cap:
                break

    records = [r for items in by_genre.values() for r in items][:max_dialogues]
    rng.shuffle(records)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fout:
        for rec in records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {"total_mined": len(records), **{g: len(v) for g, v in by_genre.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine human Tamil dialogues from drama/novel/folklore shards.")
    ap.add_argument("--shards", default="data/07_final_dataset/train/*.jsonl.zst")
    ap.add_argument("--out", type=Path, default=Path("data/sft/01_mined.jsonl"))
    ap.add_argument("--max-dialogues", type=int, default=10_000)
    ap.add_argument("--max-per-doc", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    stats = run_miner(args.shards, args.out, args.max_dialogues, args.max_per_doc, args.seed)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
