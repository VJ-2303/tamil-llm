"""Train and verify a 100% Tamil-only SentencePiece Unigram tokenizer."""

import argparse
import glob
import io
import json
import os
import re
import shutil
import tempfile

import sentencepiece as spm
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
import zstandard as zstd
from transformers import PreTrainedTokenizerFast

from src.config import RESERVED_SPECIAL_TOKENS


def dump_jsonl_zst_to_txt(jsonl_zst_glob: str, out_txt: str) -> tuple[int, str]:
    """Extract UTF-8 'text' fields from .jsonl.zst shards and collect all observed characters."""
    paths = sorted(glob.glob(jsonl_zst_glob))
    if not paths:
        raise FileNotFoundError(f"No files matched glob: {jsonl_zst_glob}")

    records = 0
    seen_chars: set[str] = set()
    with open(out_txt, "w", encoding="utf-8") as fout:
        for path in paths:
            dctx = zstd.ZstdDecompressor()
            with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8"):
                    text = json.loads(line)["text"]
                    if text:
                        seen_chars.update(text)
                        fout.write(text)
                        if not text.endswith("\n"):
                            fout.write("\n")
                        records += 1
    required = "".join(sorted(c for c in seen_chars if c not in ("\n", "\r", "\t", " ")))
    return records, required


def verify_zero_foreign_script(sp_model_path: str) -> int:
    """Assert zero Latin characters exist anywhere in the learned vocabulary."""
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    special = set(RESERVED_SPECIAL_TOKENS)
    latin_re = re.compile(r"[A-Za-z]")
    for i in range(sp.get_piece_size()):
        piece = sp.id_to_piece(i)
        if piece not in special and latin_re.search(piece):
            raise ValueError(f"Foreign character leaked into vocab ID {i}: {piece!r}")
    return sp.get_piece_size()


def train_tamil_tokenizer(
    input_glob: str,
    out_prefix: str = "tokenizer/tamil_16k",
    hf_out_dir: str = "tokenizer/hf_tamil_16k",
    vocab_size: int = 16384,
    num_threads: int = 16,
    input_sentence_size: int = 5_000_000,
) -> None:
    """Train SentencePiece Unigram tokenizer, verify script purity, and export HF format."""
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    os.makedirs(hf_out_dir, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", prefix="sp_corpus_", delete=False, encoding="utf-8"
    ) as tmp:
        tmp_path = tmp.name

    try:
        records, required_chars = dump_jsonl_zst_to_txt(input_glob, tmp_path)
        print(f"Extracted {records:,} records ({len(required_chars)} required chars) from {input_glob}.")

        spm.SentencePieceTrainer.train(
            input=tmp_path,
            model_prefix=out_prefix,
            model_type="unigram",
            vocab_size=vocab_size,
            character_coverage=1.0,
            required_chars=required_chars,
            byte_fallback=False,
            normalization_rule_name="identity",
            remove_extra_whitespaces=False,
            split_digits=True,
            max_sentence_length=16384,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=3,
            user_defined_symbols=["<|rsv0|>", "<|rsv1|>", "<|rsv2|>", "\n"],
            input_sentence_size=input_sentence_size,
            shuffle_input_sentence=True,
            num_threads=num_threads,
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    model_file = f"{out_prefix}.model"
    piece_count = verify_zero_foreign_script(model_file)

    # Build HF Unigram tokenizer directly from SentencePiece scores (transformers v5 LlamaTokenizerFast defaults to BPE)
    sp = spm.SentencePieceProcessor(model_file=model_file)
    vocab = [(sp.id_to_piece(i), float(sp.get_score(i))) for i in range(piece_count)]
    tok = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=False)
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always", split=False)

    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=["<|rsv0|>", "<|rsv1|>", "<|rsv2|>"],
        clean_up_tokenization_spaces=False,
    )
    probe = "அறத்துப்பால் \nசோழ நாட்டின் "
    assert sp.encode(probe, out_type=int) == hf_tok.encode(probe, add_special_tokens=False), (
        "HF Unigram tokenizer parity check failed against SentencePieceProcessor."
    )
    hf_tok.save_pretrained(hf_out_dir)
    shutil.copy2(model_file, os.path.join(hf_out_dir, "tokenizer.model"))
    print(f"Verified 100% Tamil-only Unigram tokenizer saved ({piece_count} pieces -> {hf_out_dir}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tamil SentencePiece Unigram tokenizer.")
    parser.add_argument("--input-glob", default="data/07_final_dataset/train/*.jsonl.zst")
    parser.add_argument("--out-prefix", default="tokenizer/tamil_16k")
    parser.add_argument("--hf-out-dir", default="tokenizer/hf_tamil_16k")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--num-threads", type=int, default=16)
    args = parser.parse_args()
    train_tamil_tokenizer(
        input_glob=args.input_glob,
        out_prefix=args.out_prefix,
        hf_out_dir=args.hf_out_dir,
        vocab_size=args.vocab_size,
        num_threads=args.num_threads,
    )


if __name__ == "__main__":
    main()
