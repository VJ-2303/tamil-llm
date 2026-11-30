"""Shared runtime helpers: logging, zstd JSONL streaming, and Tamil purity checks."""

from datetime import datetime
import glob
import io
import json
import random
from typing import Iterator
import unicodedata

import zstandard as zstd

from src.config import ANACHRONISM_BLOCKLIST, TAMIL_ALLOWED_RE


def log_line(msg: str) -> None:
    """Print a timestamped log line safely even if stdout pipe closes."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        print(f"[{ts}] {msg}", flush=True)
    except BrokenPipeError:
        pass


def is_pure_tamil(text: str) -> bool:
    """Return True if text is non-empty NFC Tamil (U+0B80-U+0BFF + allowed punctuation/whitespace)."""
    if not text or text != unicodedata.normalize("NFC", text):
        return False
    if not any("\u0B80" <= ch <= "\u0BFF" for ch in text):
        return False
    return bool(TAMIL_ALLOWED_RE.match(text))


def find_anachronism(text: str) -> str | None:
    """Return the first blocklisted modern/foreign term found in text, or None."""
    for term in ANACHRONISM_BLOCKLIST:
        if term in text:
            return term
    return None


def has_anachronism(text: str) -> bool:
    """Return True if text contains any term from the corpus anachronism blocklist."""
    return find_anachronism(text) is not None


def iter_jsonl_zst(
    glob_pattern: str, shuffle_files: bool = False, seed: int = 42
) -> Iterator[dict]:
    """Stream JSON records across all matching .jsonl.zst shards."""
    paths = sorted(glob.glob(glob_pattern))
    if not paths:
        raise FileNotFoundError(f"No files matched glob: {glob_pattern}")
    if shuffle_files:
        random.Random(seed).shuffle(paths)

    dctx = zstd.ZstdDecompressor()
    for path in paths:
        with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8"):
                yield json.loads(line)
