"""Locked architecture, tokenizer, and training configuration for Tamil-201M."""

from dataclasses import dataclass
import re

# Allowed characters per corpus script policy (U+0B80..U+0BFF + minimal punctuation + whitespace)
TAMIL_ALLOWED_RE = re.compile(r"^[\u0B80-\u0BFF\s\.,\?!:;'\x22\(\)\-—…]+$")

# Default anachronism blocklist from dataset_manifest.json
ANACHRONISM_BLOCKLIST: tuple[str, ...] = (
    "கணினி", "இணையதளம்", "இணையத்தளம்", "தொலைபேசி", "கைப்பேசி",
    "ஆங்கிலம்", "அமெரிக்கா", "ஐரோப்பா", "ரோபோ", "ரோபாட்", "ஏஐ",
    "விமானம்", "ரயில்", "இரயில்", "பல்கலைக்கழகம்", "மென்பொருள்",
    "மின்னஞ்சல்", "இணையம்", "வலைப்பதிவு", "முகநூல்", "விக்கிமூலம்",
    "விக்கிப்பீடியா", "வாட்சப்", "யூடியூப்", "மொபைல்", "கம்ப்யூட்டர்",
    "ஆங்கிலேய", "இங்கிலீஷ்", "இங்கிலாந்து", "பிரான்ஸ்", "ஜெர்மனி",
    "அமெரிக்க", "ஐரோப்பிய", "மோட்டார்", "டெலிபோன்", "இணையவழி",
    "திரையரங்கம்", "டிராக்டர்", "பிளாஸ்டிக்", "எலக்ட்ரிக்",
)

RESERVED_SPECIAL_TOKENS: tuple[str, ...] = (
    "<unk>", "<s>", "</s>", "<pad>", "<|rsv0|>", "<|rsv1|>", "<|rsv2|>"
)


@dataclass(frozen=True)
class ModelSpec:
    """Locked Qwen3ForCausalLM hyperparameters (201,377,280 params at vocab_size=16384)."""

    vocab_size: int = 16384
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 30
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    head_dim: int = 64
    max_position_embeddings: int = 2048
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 3
    use_cache: bool = False

    def expected_param_count(self) -> int:
        """Compute exact trainable parameter count for tied-embedding Qwen3."""
        embed = self.vocab_size * self.hidden_size
        kv_dim = self.num_key_value_heads * self.head_dim
        q_dim = self.num_attention_heads * self.head_dim
        attn = self.num_hidden_layers * (
            self.hidden_size * q_dim
            + self.hidden_size * kv_dim
            + self.hidden_size * kv_dim
            + q_dim * self.hidden_size
        )
        qk_norm = self.num_hidden_layers * (2 * self.head_dim)
        mlp = self.num_hidden_layers * (3 * self.hidden_size * self.intermediate_size)
        norms = (2 * self.num_hidden_layers + 1) * self.hidden_size
        return embed + attn + qk_norm + mlp + norms
