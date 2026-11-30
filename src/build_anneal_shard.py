"""Build a shuffled, high-purity uint16 Stage-2 annealing shard from core Tamil archives."""

import argparse
import glob
import io
import json
import os
import random

import numpy as np
import sentencepiece as spm
import zstandard as zstd


EXCLUDED_SOURCES: frozenset[str] = frozenset({
    "ai4bharat_sangraha_tam",
    "tamil_wikipedia",
    "wiktionary",
    "tva_terminology",
    "neechalkaran_lddttam",
})

UPSAMPLED_SOURCES: frozenset[str] = frozenset({
    "bundle_iclm",
    "source_locked",
    "tirukkural_critical",
    "sangam_tamil",
    "sentamizh_corpus",
    "tva",
    "thevaaram_org",
})

UPSAMPLED_GENRES: frozenset[str] = frozenset({
    "urai_commentary",
    "grammar",
    "classical_verse",
})


def doc_repeat_weight(source: str, genre: str) -> int:
    """Return Stage-2 sampling weight: 0=exclude, 2=upsample core knowledge, 1=keep."""
    if source in EXCLUDED_SOURCES:
        return 0
    if source in UPSAMPLED_SOURCES or genre in UPSAMPLED_GENRES:
        return 2
    return 1


def build_anneal_shard(
    input_glob: str,
    sp_model_path: str,
    out_bin: str,
    seed: int = 42,
) -> int:
    """Filter, upsample core Tamil sources, shuffle documents, and write uint16 .bin shard."""
    paths = sorted(glob.glob(input_glob))
    if not paths:
        raise FileNotFoundError(f"No files matched glob: {input_glob}")

    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    if sp.get_piece_size() > 65535:
        raise ValueError(f"Vocab size {sp.get_piece_size()} exceeds uint16 range.")

    eos_id = sp.eos_id()
    unk_id = sp.unk_id()

    encoded_docs: list[bytes] = []
    weights: list[int] = []
    kept_docs = 0
    skipped_docs = 0
    upsampled_docs = 0
    unk_tokens = 0

    for path in paths:
        with open(path, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8"):
                obj = json.loads(line)
                w = doc_repeat_weight(obj.get("source", ""), obj.get("genre", ""))
                if w == 0:
                    skipped_docs += 1
                    continue
                ids = sp.encode(obj["text"], out_type=int)
                if not ids:
                    skipped_docs += 1
                    continue
                unk_tokens += ids.count(unk_id)
                ids.append(eos_id)
                encoded_docs.append(np.asarray(ids, dtype=np.uint16).tobytes())
                weights.append(w)
                kept_docs += 1
                if w > 1:
                    upsampled_docs += 1

    # Build shuffled index list respecting repeat weights so genres mix evenly per 2048 window
    indices: list[int] = []
    for idx, w in enumerate(weights):
        indices.extend([idx] * w)
    rng = random.Random(seed)
    rng.shuffle(indices)

    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    total_tokens = 0
    with open(out_bin, "wb") as fout:
        for idx in indices:
            raw = encoded_docs[idx]
            fout.write(raw)
            total_tokens += len(raw) // 2

    print(
        f"Anneal shard ready: {out_bin} | kept={kept_docs:,} (upsampled_2x={upsampled_docs:,}, "
        f"excluded={skipped_docs:,}) | total_entries={len(indices):,} | "
        f"tokens={total_tokens:,} (unk={unk_tokens:,})"
    )
    return total_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description="Build curated high-purity Stage-2 annealing shard.")
    parser.add_argument("--input-glob", default="data/07_final_dataset/train/*.jsonl.zst")
    parser.add_argument("--sp-model", default="tokenizer/tamil_16384.model")
    parser.add_argument("--out-bin", default="data/shards/anneal_001.bin")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_anneal_shard(args.input_glob, args.sp_model, args.out_bin, seed=args.seed)


if __name__ == "__main__":
    main()
