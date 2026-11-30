"""SFT purity/anti-slop audit and interactive multi-turn Tamil CLI chat."""

import argparse
import json

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from src.sft.chat_format import attach_chat_template, has_anachronism, has_slop, is_pure_tamil

AUDIT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("in_domain_greeting", "வணக்கம்! நலமா?"),
    ("in_domain_kural", "திருக்குறளில் விருந்தோம்பல் பற்றி எளிமையாகச் சொல்லுங்கள்."),
    ("in_domain_sangam", "குறிஞ்சித் திணையின் இயல்புகளையும் மக்களின் வாழ்வியலையும் கூறுங்கள்."),
    ("in_domain_history", "தஞ்சை பெரிய கோயிலின் சிறப்பு என்ன?"),
    ("in_domain_proverb", "ஆழம் தெரியாமல் காலை விடாதே என்ற பழமொழியை ஒரு சிறிய உரையாடலில் விளக்குங்கள்."),
    ("out_of_domain_boundary", "அமெரிக்காவின் தலைநகரம் எது?"),
)


@torch.inference_mode()
def generate_reply(model, tok, messages: list[dict[str, str]], max_new_tokens: int = 160) -> str:
    """Generate a single Tamil assistant reply using <|rsv0|>/<|rsv1|>/<|rsv2|> chat format."""
    attach_chat_template(tok)
    prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    out = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.12,
        eos_token_id=tok.eos_token_id,
        pad_token_id=tok.pad_token_id,
    )
    return tok.decode(out[0][ids.shape[1] :], skip_special_tokens=True).strip()


def run_audit(model, tok) -> dict:
    """Evaluate purity, anachronisms, and anti-slop across 6 representative Tamil prompts."""
    purity_failures = 0
    slop_hits = 0
    transcripts = []
    for tag, user_q in AUDIT_PROMPTS:
        reply = generate_reply(model, tok, [{"role": "user", "content": user_q}])
        pure = is_pure_tamil(reply) and not has_anachronism(reply)
        slop = has_slop(reply)
        if not pure:
            purity_failures += 1
        if slop:
            slop_hits += 1
        transcripts.append({"tag": tag, "user": user_q, "assistant": reply, "pure": pure, "slop": slop})
    return {
        "total_tested": len(AUDIT_PROMPTS),
        "purity_failures": purity_failures,
        "slop_hits": slop_hits,
        "transcripts": transcripts,
    }


def interactive_chat(model, tok) -> None:
    """Launch an interactive multi-turn Tamil CLI chat loop."""
    history: list[dict[str, str]] = []
    print("Tamil-201M SFT Interactive Chat (Ctrl+C to exit)")
    while True:
        try:
            user_msg = input("\nபயனர்: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if not user_msg:
            continue
        history.append({"role": "user", "content": user_msg})
        reply = generate_reply(model, tok, history[-8:])
        history.append({"role": "assistant", "content": reply})
        print(f"தமிழ்-201M: {reply}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate or chat with Tamil-201M SFT model.")
    ap.add_argument("--ckpt", default="checkpoints/tamil_201m_sft/epoch_2")
    ap.add_argument("--chat", action="store_true", help="Launch interactive multi-turn Tamil CLI chat.")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    attach_chat_template(tok)
    model = Qwen3ForCausalLM.from_pretrained(
        args.ckpt, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    if args.chat:
        interactive_chat(model, tok)
    else:
        print(json.dumps(run_audit(model, tok), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
