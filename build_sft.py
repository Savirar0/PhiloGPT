"""
Mixes your philosophy dialogues (upsampled) with general chat data so the model stays a decent conversationalist.
Output: data/sft.jsonl
Run: pip install -q datasets tiktoken && python build_sft.py
"""
import json, os, random, tiktoken
from datasets import load_dataset

random.seed(0)
enc = tiktoken.get_encoding("gpt2")
N_GENERAL, PHILO_REPEAT, MAX_TOK = 25_000, 3, 480

philo = [json.loads(l) for l in open("data/philo_chat.jsonl")] if os.path.exists("data/philo_chat.jsonl") else []   # optional: skip gen_sft.py for a purist run
print("philosophy dialogues:", len(philo))

# Small, clean chat dataset designed for small models. If the name 404s, search the HF hub for "smol-smoltalk" or "ultrachat_200k".
ds = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", streaming=True)
general = []
for ex in ds:
    msgs = [m for m in ex["messages"] if m["role"] in ("user", "assistant")]
    if not msgs or msgs[0]["role"] != "user":
        continue
    if sum(len(enc.encode_ordinary(m["content"])) for m in msgs) > MAX_TOK:    # keep short convs only (our context is 512)
        continue
    general.append({"messages": msgs})
    if len(general) >= N_GENERAL: break

rows = general + philo * PHILO_REPEAT
random.shuffle(rows)
with open("data/sft.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(f"wrote {len(rows)} rows ({len(general)} general + {len(philo)}x{PHILO_REPEAT} philosophy)")
