"""Shared chat formatting (<|rsv0|>/<|rsv1|>/<|rsv2|>), purity checks, and tokenizer export."""

import os
import shutil
import unicodedata

from src.utils import has_anachronism, is_pure_tamil

ROLE_TOKENS: dict[str, str] = {
    "system": "<|rsv0|>",
    "user": "<|rsv1|>",
    "assistant": "<|rsv2|>",
}

SLOP_PHRASES: tuple[str, ...] = (
    "நிச்சயமாக!",
    "இது ஒரு சிறந்த கேள்வி",
    "கீழே கொடுக்கப்பட்டுள்ளது",
    "இதோ உங்களுக்கான பதில்",
    "ஒரு செயற்கை நுண்ணறிவாக",
)

# Produces bit-for-bit identical token IDs to encode_chat_with_assistant_mask
TAMIL_CHAT_TEMPLATE: str = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}<|rsv0|>{{ message['content'] | trim }}</s>"
    "{% elif message['role'] == 'user' %}<|rsv1|>{{ message['content'] | trim }}</s>"
    "{% elif message['role'] == 'assistant' %}<|rsv2|>{{ message['content'] | trim }}</s>"
    "{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|rsv2|>{% endif %}"
)


def has_slop(text: str) -> bool:
    """Return True if assistant reply contains translated AI-slop templates."""
    return any(phrase in text for phrase in SLOP_PHRASES)


def validate_dialogue_turns(
    messages: list[dict[str, str]], require_alternating: bool = False
) -> bool:
    """Validate script purity, zero anachronisms, and zero AI slop across chat turns."""
    if not messages:
        return False
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if require_alternating and role != ("user" if idx % 2 == 0 else "assistant"):
            return False
        txt = unicodedata.normalize("NFC", str(msg.get("content", "")).strip())
        if not is_pure_tamil(txt) or has_anachronism(txt):
            return False
        if role == "assistant" and has_slop(txt):
            return False
    return True


def attach_chat_template(tok) -> None:
    """Ensure tokenizer has the Tamil <|rsv0|>/<|rsv1|>/<|rsv2|> Jinja chat template."""
    tok.chat_template = TAMIL_CHAT_TEMPLATE


def save_sft_tokenizer(tok, src_tok_dir: str, out_dir: str) -> None:
    """Save HF tokenizer with chat_template and copy SentencePiece tokenizer.model for GGUF."""
    attach_chat_template(tok)
    tok.save_pretrained(out_dir)
    sp_model = os.path.join(src_tok_dir, "tokenizer.model")
    if os.path.isfile(sp_model):
        shutil.copy2(sp_model, os.path.join(out_dir, "tokenizer.model"))


def _role_ids(tok) -> tuple[int, int, int, int]:
    """Resolve and validate <|rsv0|>/<|rsv1|>/<|rsv2|> and </s> IDs from tokenizer."""
    sys_id = tok.convert_tokens_to_ids(ROLE_TOKENS["system"])
    usr_id = tok.convert_tokens_to_ids(ROLE_TOKENS["user"])
    ast_id = tok.convert_tokens_to_ids(ROLE_TOKENS["assistant"])
    if any(x is None or x == tok.unk_token_id for x in (sys_id, usr_id, ast_id)):
        raise ValueError("Tokenizer is missing reserved role tokens <|rsv0|>, <|rsv1|>, <|rsv2|>.")
    return sys_id, usr_id, ast_id, tok.eos_token_id


def encode_chat_with_assistant_mask(
    messages: list[dict[str, str]],
    tok,
    max_len: int = 2048,
) -> tuple[list[int], list[int]]:
    """Encode multi-turn dialogue with -100 masking on system/user spans and <|rsv2|> header."""
    sys_id, usr_id, ast_id, eos_id = _role_ids(tok)
    role_map = {"system": sys_id, "user": usr_id}

    input_ids: list[int] = []
    labels: list[int] = []
    for msg in messages:
        role = msg["role"]
        content_ids = tok.encode(msg["content"].strip(), add_special_tokens=False)
        if role in role_map:
            span = [role_map[role]] + content_ids + [eos_id]
            input_ids.extend(span)
            labels.extend([-100] * len(span))
        elif role == "assistant":
            input_ids.append(ast_id)
            labels.append(-100)
            span = content_ids + [eos_id]
            input_ids.extend(span)
            labels.extend(span)

    return input_ids[:max_len], labels[:max_len]


def encode_chat_pair(
    prompt_msgs: list[dict[str, str]],
    response: str,
    tok,
    max_len: int = 1024,
) -> tuple[list[int], list[int]]:
    """Encode a DPO prompt + response pair with a binary mask (1 strictly on response + </s>)."""
    sys_id, usr_id, ast_id, eos_id = _role_ids(tok)

    ids: list[int] = []
    for m in prompt_msgs:
        tag = sys_id if m["role"] == "system" else usr_id
        ids.extend([tag] + tok.encode(m["content"].strip(), add_special_tokens=False) + [eos_id])
    ids.append(ast_id)
    prompt_len = len(ids)
    resp_ids = tok.encode(response.strip(), add_special_tokens=False) + [eos_id]
    full = (ids + resp_ids)[:max_len]
    mask = [0] * min(prompt_len, len(full)) + [1] * max(0, len(full) - prompt_len)
    return full, mask
