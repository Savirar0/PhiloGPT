"""
Generates ~N two-turn philosophy conversations with an open instruct model (runs on a Kaggle T4).
Output: data/philo_chat.jsonl   ({"messages":[{role,content},...]} per line)
Run:  pip install -q transformers accelerate && python gen_sft.py
Swap MODEL for Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0, faster, shallower) if you need a permissive license.
"""
import os, json, random, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL = os.environ.get("GEN_MODEL", "Qwen/Qwen2.5-3B-Instruct")
N = int(os.environ.get("N_DIALOGUES", 3000))
BS = 32
random.seed(0)

TOPICS = """free will and determinism|the meaning of life|absurdism and Camus|Stoic acceptance of fate|the examined life|justice in Plato's Republic
virtue ethics and eudaimonia|utilitarianism and its critics|Kant's categorical imperative|the trolley problem|moral relativism|existentialism and freedom
Nietzsche's will to power|eternal recurrence|the death of God|Schopenhauer's pessimism|death and how to face it|personal identity and the self
the mind-body problem|Descartes' cogito|skepticism and certainty|Hume on causation|Plato's cave|the problem of evil|faith and reason|Spinoza's God
the social contract|liberty and its limits|power and politics in Machiavelli|friendship in Aristotle|love and desire in the Symposium|happiness and pleasure
Buddhist non-self and Western philosophy|Daoism and wu wei|Confucian ethics|authenticity|bad faith and self-deception|loneliness and solitude
ambition and success|regret and moral luck|forgiveness|the ethics of lying|technology and meaning|whether AI can think|the nature of time|beauty and art
suffering and resilience|work and purpose|nihilism and how to live with it|the good life vs the pleasant life|courage|wisdom vs knowledge|why be moral at all""".replace("\n", "|").split("|")
ASKERS = ["a curious teenager", "a stressed college student", "a skeptical engineer", "someone going through a hard time",
          "a casual reader of philosophy", "a debate student", "a retired teacher", "a friend chatting late at night"]
STYLES = ["a short, casual question", "a personal question mentioning their own situation", "a challenging 'but isn't that wrong?' question",
          "a request to compare two thinkers", "a 'explain it simply' request", "a question that quotes a famous line and asks what it means"]

GUIDE = ("You are PhiloGPT, a warm, sharp conversational philosophy guide. Talk naturally, like a thoughtful friend who has read a lot. "
         "Explain ideas clearly, name real thinkers only when you are confident about what they argued, present more than one view, "
         "sometimes end with one probing question. Never invent quotes. 120-220 words, no bullet lists, no headings.")

tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="cuda").eval()


@torch.no_grad()
def run(convs, max_new, temp=0.8):
    outs = []
    for i in range(0, len(convs), BS):
        texts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs[i:i + BS]]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temp, top_p=0.9, repetition_penalty=1.05)
        outs += [tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True).strip() for o in g]
        print(f"{len(outs)}/{len(convs)}", flush=True)
    return outs


def ok(t):
    return len(t) > 200 and not t.endswith((",", " and", " the")) and t[-1] in ".?!\"'"


# 1) user questions
specs = [(random.choice(TOPICS), random.choice(ASKERS), random.choice(STYLES)) for _ in range(N)]
qprompts = [[{"role": "user", "content": f"Write ONLY a message that {a} might send to a philosophy chatbot about '{t}'. It should be {s}. "
              "1-3 sentences, no quotes around it, no preamble."}] for t, a, s in specs]
qs = [q.strip().strip('"') for q in run(qprompts, 90, 0.95)]

# 2) first answers
a1 = run([[{"role": "system", "content": GUIDE}, {"role": "user", "content": q}] for q in qs], 330)

# 3) follow-up user message, 4) second answers
fprompts = [[{"role": "user", "content": f"A user asked a philosophy chatbot: \"{q}\"\nIt answered: \"{a}\"\n\nWrite ONLY the user's natural "
              "follow-up message (a pushback, a personal reaction, or a deeper question). 1-2 sentences, no preamble."}] for q, a in zip(qs, a1)]
fs = [f.strip().strip('"') for f in run(fprompts, 70, 0.95)]
a2 = run([[{"role": "system", "content": GUIDE}, {"role": "user", "content": q}, {"role": "assistant", "content": a},
           {"role": "user", "content": f}] for q, a, f in zip(qs, a1, fs)], 330)

kept = 0
with open("data/philo_chat.jsonl", "w") as f:
    for q, a, fu, b in zip(qs, a1, fs, a2):
        if all(ok(x) for x in (a, b)) and len(q) > 15 and len(fu) > 10:
            f.write(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a},
                                             {"role": "user", "content": fu}, {"role": "assistant", "content": b}]}) + "\n")
            kept += 1
print(f"kept {kept}/{N}")
