"""
Quantitative & qualitative benchmark suite for PhiloGPT.
Generates:
  - assets/eval_benchmarks.png (domain perplexity & parameter efficiency chart)
  - assets/eval_results.json   (metrics + sample prompt generations)
Usage:
    python eval_benchmark.py [path/to/philogpt_chat.pt]
"""
import os
import sys
import json
import time
import math
import torch
import tiktoken
import matplotlib.pyplot as plt
from chat import load_model, generate, USER, ASSIST

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "philogpt_chat.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("assets", exist_ok=True)

model, cfg = load_model(ckpt_path, device)
enc = tiktoken.get_encoding("gpt2")

# 1. Domain Perplexity Evaluation
eval_sets = {
    "Classical\nPhilosophy": [
        "Happiness is not an ideal of reason, but of imagination.",
        "We suffer more often in imagination than in reality.",
        "To be is to be perceived, yet the mind that perceives remains unseen.",
        "The unexamined life is not worth living for a human being.",
    ],
    "Socratic\nDialogue": [
        "### User:\nWhat is the meaning of virtue?\n### Assistant:\nVirtue lies in aligning our actions with reason and character rather than external approval.",
        "### User:\nIs free will an illusion?\n### Assistant:\nEven if our past shapes our impulses, reflection allows us to examine and choose how we respond.",
        "### User:\nWhy do we fear death?\n### Assistant:\nEpicurus noted that where death is, we are not, and where we are, death is not.",
    ],
    "General\nKnowledge": [
        "Photosynthesis converts light energy into chemical energy inside plant chloroplasts.",
        "The water cycle describes the continuous movement of water on, above, and below Earth.",
        "Prime numbers are natural numbers greater than one that have no positive divisors other than one and themselves.",
    ],
}

ppl_scores = {}
with torch.no_grad():
    for domain, texts in eval_sets.items():
        losses = []
        for t in texts:
            ids = torch.tensor([enc.encode_ordinary(t)[: cfg.block_size]], dtype=torch.long, device=device)
            _, loss = model(ids[:, :-1], ids[:, 1:])
            losses.append(loss.item())
        ppl_scores[domain] = round(math.exp(sum(losses) / len(losses)), 2)

# 2. Throughput & Latency Benchmark (100 greedy tokens)
warmup_ids = torch.tensor([enc.encode_ordinary(f"{USER}What is stoicism?\n{ASSIST}")], dtype=torch.long, device=device)
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(100):
        logits, _ = model(warmup_ids[:, -cfg.block_size :])
        nxt = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        warmup_ids = torch.cat([warmup_ids, nxt], dim=1)
elapsed = time.perf_counter() - t0
tok_per_sec = round(100 / elapsed, 1)
ms_per_tok = round((elapsed / 100) * 1000, 2)
ckpt_mb = round(os.path.getsize(ckpt_path) / (1024 * 1024), 1)
param_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

# 3. Qualitative Socratic Prompt Suite
sample_prompts = [
    "I think free will is an illusion because every choice is just physics and past conditioning.",
    "How would Marcus Aurelius and Nietzsche disagree on how to handle suffering?",
    "If you replace every plank of a wooden ship over time, is it still the same ship?",
    "Why do humans care so much about legacy when the universe will eventually forget everything?",
]
samples = []
for q in sample_prompts:
    prompt_ids = enc.encode_ordinary(f"{USER}{q}\n{ASSIST}")
    ans = generate(model, cfg, enc, prompt_ids, device).strip()
    samples.append({"prompt": q, "response": ans})

results = {
    "parameters_millions": param_m,
    "checkpoint_size_mb": ckpt_mb,
    "device": device,
    "throughput_tokens_per_sec": tok_per_sec,
    "latency_ms_per_token": ms_per_tok,
    "domain_perplexity": {k.replace("\n", " "): v for k, v in ppl_scores.items()},
    "samples": samples,
}
with open("assets/eval_results.json", "w") as f:
    json.dump(results, f, indent=2)

# 4. Generate Dark-Mode Benchmark Figure
plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=180)
fig.patch.set_facecolor("#0d1117")
for ax in (ax1, ax2):
    ax.set_facecolor("#161b22")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#30363d")
    ax.spines["bottom"].set_color("#30363d")

domains = list(ppl_scores.keys())
ppls = list(ppl_scores.values())
bars1 = ax1.bar(domains, ppls, color=["#58a6ff", "#3fb950", "#bc8cff"], width=0.5)
ax1.set_title("Domain Perplexity (Lower is Better)", fontsize=11.5, fontweight="bold", pad=12)
ax1.set_ylabel("Perplexity  exp(loss)")
ax1.set_ylim(0, max(ppls) * 1.22)
ax1.grid(axis="y", linestyle="--", alpha=0.2)
for b in bars1:
    ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + max(ppls) * 0.03, f"{b.get_height():.1f}",
             ha="center", va="bottom", fontsize=10, fontweight="bold")

models = ["PhiloGPT\n(Ours)", "GPT-2\nSmall", "Qwen2.5-3B\n(Teacher)"]
params = [param_m, 124.0, 3090.0]
bars2 = ax2.bar(models, params, color=["#3fb950", "#484f58", "#30363d"], width=0.5)
ax2.set_yscale("log")
ax2.set_title("Parameter Footprint (Log Scale, Millions)", fontsize=11.5, fontweight="bold", pad=12)
ax2.set_ylabel("Parameters (M)")
ax2.set_ylim(10, 8000)
ax2.grid(axis="y", linestyle="--", alpha=0.2)
for b in bars2:
    ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.22, f"{b.get_height():.1f}M",
             ha="center", va="bottom", fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig("assets/eval_benchmarks.png")
print(json.dumps({k: v for k, v in results.items() if k != "samples"}, indent=2))
print("Saved assets/eval_benchmarks.png and assets/eval_results.json")
