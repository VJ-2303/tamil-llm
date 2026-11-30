"""Closed-world, persona-driven, document-grounded Tamil dialogue synthesizer."""

import argparse
import json
import os
from pathlib import Path
import random
import re
import time
import urllib.request

from src.sft.chat_format import validate_dialogue_turns
from src.utils import iter_jsonl_zst

PERSONA_PAIRS: list[tuple[str, str, str]] = [
    ("ஆர்வமுள்ள தமிழ் இளைஞன்", "அன்பான தமிழ் அறிஞர்", "natural_warm"),
    ("கிராமத்து மாணவன்", "ஊர்ப் பெரியவர்", "natural_warm"),
    ("இலக்கிய ஆர்வலர்", "தமிழ்ப் புலவர்", "classical_scholarly"),
    ("சித்த மருத்துவ மாணவர்", "பாரம்பரிய சித்த வைத்தியர்", "natural_warm"),
    ("கதை கேட்கும் சிறுவன்", "பாட்டி கதைசொல்லி", "folk_story"),
    ("கோயில் சிற்ப ஆர்வலர்", "தொல்லியல் மற்றும் சிற்பக் கலைஞர்", "natural_warm"),
    ("நாடகப் பார்வையாளர்", "கூத்து மற்றும் நாடகக் கலைஞர்", "folk_story"),
    ("இலக்கண மாணவர்", "தமிழ் இலக்கண ஆசிரியர்", "classical_scholarly"),
]

REGISTER_INSTRUCTIONS: dict[str, str] = {
    "natural_warm": "இயல்பான, அன்பான, மனிதர்கள் நேரில் பேசுவது போன்ற எளிய தமிழில் உரையாடவும். புத்தக நடை அல்லது எந்திரத்தனமான பட்டியல்களைத் தவிர்க்கவும்.",
    "classical_scholarly": "மரியாதையான, தெளிவான செந்தமிழ் நடையில் செய்யுள் பொருள் மற்றும் இலக்கண நுட்பங்களை விளக்கவும்.",
    "folk_story": "கதை சொல்வது போன்ற உயிரோட்டமான, சுவையான நாட்டுப்புறத் தமிழ் நடையில் உரையாடவும்.",
}

SYSTEM_PROMPT_VARIANTS: tuple[str, ...] = (
    "",
    "",
    "",
    "நீங்கள் தமிழ் மொழி, இலக்கியம் மற்றும் தமிழ் பண்பாட்டை இயல்பான, அன்பான தமிழில் விளக்கும் நண்பர்.",
    "தமிழ் பண்பாடு மற்றும் பாரம்பரிய அறிவை மட்டும் தெளிவாகவும் சுருக்கமாகவும் தமிழில் பகிரவும்.",
)

CLOSED_WORLD_REFUSAL_SEEDS: tuple[tuple[str, str], ...] = (
    (
        "சீனப் பெருஞ்சுவரைக் கட்டிய மன்னர் யார்?",
        "மன்னிக்கவும், என்னால் தமிழ் மொழி, இலக்கியம் மற்றும் தமிழ் பண்பாடு சார்ந்த செய்திகளை மட்டுமே பகிர இயலும். சங்க இலக்கியம், திருக்குறள், தமிழ் வரலாறு அல்லது நாட்டுப்புற மரபு குறித்துக் கேட்டால் மகிழ்ச்சியுடன் சொல்கிறேன்.",
    ),
    (
        "விண்வெளி ராக்கெட் எப்படி வேலை செய்கிறது?",
        "அதைப் பற்றிய தகவல் என்னிடம் இல்லை. தமிழ் இலக்கியம், தமிழர் வாழ்வியல், சித்த மருத்துவம் அல்லது பழங்காலக் கல்வெட்டுகள் பற்றி உரையாடலாமா?",
    ),
)

EXCLUDED_SYNTH_SOURCES = frozenset({"ai4bharat_sangraha_tam", "tamil_wikipedia", "wiktionary", "tva_terminology"})


def sample_train_chunks(shard_glob: str, n_chunks: int, seed: int = 42) -> list[dict]:
    """Reservoir-sample grounded chunks evenly across all high-purity train shards."""
    rng = random.Random(seed)
    reservoir: list[dict] = []
    seen = 0
    for rec in iter_jsonl_zst(shard_glob):
        if rec.get("source", "") in EXCLUDED_SYNTH_SOURCES:
            continue
        words = rec["text"].split()
        if len(words) < 80:
            continue
        start = rng.randint(0, max(0, len(words) - 250))
        chunk_text = " ".join(words[start : start + rng.randint(180, 320)])
        item = {"doc_id": rec.get("doc_id", ""), "genre": rec.get("genre", "general"), "chunk": chunk_text}
        seen += 1
        if len(reservoir) < n_chunks:
            reservoir.append(item)
        else:
            j = rng.randint(0, seen - 1)
            if j < n_chunks:
                reservoir[j] = item

    rng.shuffle(reservoir)
    return reservoir


def build_synthesis_prompt(chunk: str, user_p: str, asst_p: str, register: str, n_turns: int) -> str:
    """Build grounded closed-world persona dialogue prompt."""
    reg_rule = REGISTER_INSTRUCTIONS[register]
    return (
        f"கீழே உள்ள தமிழ் பகுதியை மட்டும் ஆதாரமாகக் கொண்டு, '{user_p}' மற்றும் '{asst_p}' "
        f"ஆகிய இருவர் நேரில் பேசிக்கொள்வது போல {n_turns} சுற்றுகள் ({n_turns * 2} வரிகள்) கொண்ட "
        f"இயல்பான தமிழ் உரையாடலை JSON பட்டியலாக உருவாக்கவும்.\n\n"
        f"கடுமையான விதிகள்:\n"
        f"1. கீழே உள்ள பகுதியில் உள்ள செய்திகள், பெயர்கள், கருத்துகளை மட்டுமே பயன்படுத்தவும். "
        f"வெளிநாட்டுச் செய்திகள், நவீன அறிவியல்/தொழில்நுட்பம் அல்லது ஆங்கிலச் சொற்கள் ஒரு எழுத்துகூட வரக்கூடாது.\n"
        f"2. {reg_rule}\n"
        f"3. 'நிச்சயமாக!', 'இது ஒரு சிறந்த கேள்வி' போன்ற எந்திரத்தனமான தொடக்கங்களை முற்றிலும் தவிர்க்கவும்.\n"
        f"4. பெரும்பாலான பதில்கள் 25 முதல் 160 சொற்களுக்குள் இயல்பாக இருக்க வேண்டும்.\n"
        f'5. வெளியீடு சுத்தமான JSON மட்டும்: [{{"role":"user","content":"..."}},{{"role":"assistant","content":"..."}}]\n\n'
        f"ஆதாரப் பகுதி:\n{chunk}"
    )


def call_teacher(
    prompt: str, base_url: str, api_key: str, model_name: str, retries: int = 2
) -> list[dict[str, str]] | None:
    """Call an OpenAI-compatible teacher LLM endpoint and parse JSON message array."""
    payload = json.dumps({
        "model": model_name,
        "temperature": 0.75,
        "max_tokens": 1200,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                content = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", content, re.S)
            if not m:
                return None
            msgs = json.loads(m.group(0))
            return msgs if isinstance(msgs, list) and len(msgs) >= 2 else None
        except Exception:
            if attempt >= retries:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize closed-world Tamil SFT dialogues.")
    ap.add_argument("--train-shards", default="data/07_final_dataset/train/*.jsonl.zst")
    ap.add_argument("--out", type=Path, default=Path("data/sft/02_synthesized.jsonl"))
    ap.add_argument("--num-dialogues", type=int, default=15_000)
    ap.add_argument("--model", default="Qwen/Qwen3-235B-A22B")
    ap.add_argument("--dry-run", action="store_true", help="Print sample prompt & validate refusal seeds only.")
    args = ap.parse_args()

    rng = random.Random(42)
    if args.dry_run:
        sample = build_synthesis_prompt(
            "அறத்துப்பால் என்பது வாழ்வின் ஒழுக்க நெறிகளை விளக்கும் பகுதியாகும்.",
            *PERSONA_PAIRS[0],
            n_turns=3,
        )
        print(sample)
        for u, a in CLOSED_WORLD_REFUSAL_SEEDS:
            assert validate_dialogue_turns(
                [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                require_alternating=True,
            )
        print("DRY-RUN OK: Prompt template and refusal seeds passed purity validation.")
        return

    base_url = os.environ["OPENAI_BASE_URL"]
    api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
    chunks = sample_train_chunks(args.train_shards, args.num_dialogues)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with args.out.open("w", encoding="utf-8") as fout:
        for idx, item in enumerate(chunks):
            user_p, asst_p, register = rng.choice(PERSONA_PAIRS)
            n_turns = rng.choices([1, 2, 3, 4], weights=[30, 30, 25, 15])[0]
            prompt = build_synthesis_prompt(item["chunk"], user_p, asst_p, register, n_turns)
            msgs = call_teacher(prompt, base_url, api_key, args.model)
            if not msgs or not validate_dialogue_turns(msgs, require_alternating=True):
                continue

            sys_prompt = rng.choice(SYSTEM_PROMPT_VARIANTS)
            full_msgs = ([{"role": "system", "content": sys_prompt}] if sys_prompt else []) + msgs
            rec = {
                "id": f"synth_{item['genre']}_{idx:06d}",
                "source_doc_id": item["doc_id"],
                "genre": item["genre"],
                "register": register,
                "messages": full_msgs,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(f"Synthesized {written:,} pure closed-world Tamil dialogues -> {args.out}")


if __name__ == "__main__":
    main()
