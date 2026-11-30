"""Memory-mapped uint16 sharding and intra-document packed dataset."""

import argparse
from bisect import bisect_right
import glob
import io
import json
import os
from typing import Sequence

import numpy as np
import sentencepiece as spm
import torch
from torch.utils.data import Dataset
import zstandard as zstd


def build_uint16_shard(
    jsonl_zst_glob: str,
    sp_model_path: str,
    out_bin: str,
    flush_tokens: int = 2_000_000,
) -> int:
    """Pretokenize .jsonl.zst shards into a flat np.uint16 binary file."""
    paths = sorted(glob.glob(jsonl_zst_glob))
    if not paths:
        raise FileNotFoundError(f"No files matched glob: {jsonl_zst_glob}")

    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    if sp.get_piece_size() > 65535:
        raise ValueError(f"Vocab size {sp.get_piece_size()} exceeds uint16 range.")

    eos_id = sp.eos_id()
    unk_id = sp.unk_id()
    os.makedirs(os.path.dirname(out_bin) or ".", exist_ok=True)
    buf: list[int] = []
    total_tokens = 0
    unk_tokens = 0

    with open(out_bin, "wb") as fout:
        for path in paths:
            dctx = zstd.ZstdDecompressor()
            with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8"):
                    text = json.loads(line)["text"]
                    ids = sp.encode(text, out_type=int)
                    unk_tokens += ids.count(unk_id)
                    ids.append(eos_id)
                    buf.extend(ids)
                    total_tokens += len(ids)
                    if len(buf) >= flush_tokens:
                        np.asarray(buf, dtype=np.uint16).tofile(fout)
                        buf.clear()
        if buf:
            np.asarray(buf, dtype=np.uint16).tofile(fout)

    print(f"Wrote {total_tokens:,} uint16 tokens (unk={unk_tokens:,}) to {out_bin} ({len(paths)} input files).")
    return total_tokens


def compute_intra_doc_positions(input_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Reset position_ids to 0 immediately after every eos_id token."""
    seq_len = input_ids.numel()
    eos_mask = input_ids == eos_id
    if not eos_mask.any():
        return torch.arange(seq_len, dtype=torch.long)

    # First token after each EOS starts a new segment whose base index is (eos_idx + 1).
    idx = torch.arange(seq_len, dtype=torch.long)
    reset_starts = torch.zeros(seq_len, dtype=torch.long)
    eos_positions = torch.nonzero(eos_mask, as_tuple=False).squeeze(-1)
    next_positions = eos_positions + 1
    next_positions = next_positions[next_positions < seq_len]
    if next_positions.numel() > 0:
        reset_starts[next_positions] = next_positions
    segment_base = torch.cummax(reset_starts, dim=0).values
    return idx - segment_base


class PackedUint16Dataset(Dataset):
    """Multi-shard memmapped uint16 dataset with EOS boundary masking and position reset."""

    def __init__(self, bin_paths: str | Sequence[str], seq_len: int = 2048, eos_id: int = 2):
        if isinstance(bin_paths, str):
            matched = sorted(glob.glob(bin_paths)) if any(c in bin_paths for c in "*?[]") else [bin_paths]
        else:
            matched = sorted(bin_paths)

        if not matched:
            raise FileNotFoundError(f"No .bin shards found for: {bin_paths}")

        self.seq_len = seq_len
        self.eos_id = eos_id
        self.shards: list[np.memmap] = []
        self.cum_samples: list[int] = []
        total = 0

        for path in matched:
            mm = np.memmap(path, dtype=np.uint16, mode="r")
            n_samples = (len(mm) - 1) // seq_len
            if n_samples > 0:
                self.shards.append(mm)
                total += n_samples
                self.cum_samples.append(total)

        if total == 0:
            raise ValueError(f"Shards contain fewer than seq_len+1 ({seq_len + 1}) tokens.")
        self.num_samples = total

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        shard_idx = bisect_right(self.cum_samples, idx)
        prev_total = 0 if shard_idx == 0 else self.cum_samples[shard_idx - 1]
        local_idx = idx - prev_total

        start = local_idx * self.seq_len
        chunk = self.shards[shard_idx][start : start + self.seq_len + 1].astype(np.int64)
        input_ids = torch.from_numpy(chunk[:-1].copy())
        labels = torch.from_numpy(chunk[1:].copy())

        pos_ids = compute_intra_doc_positions(input_ids, self.eos_id)
        # Mask loss on cross-document boundary transitions (predicting doc2[0] from </s>).
        labels[input_ids == self.eos_id] = -100
        return {"input_ids": input_ids, "labels": labels, "position_ids": pos_ids}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretokenize .jsonl.zst shards to uint16 .bin.")
    parser.add_argument("--input-glob", required=True)
    parser.add_argument("--sp-model", default="tokenizer/tamil_16k.model")
    parser.add_argument("--out-bin", required=True)
    args = parser.parse_args()
    build_uint16_shard(args.input_glob, args.sp_model, args.out_bin)


if __name__ == "__main__":
    main()
