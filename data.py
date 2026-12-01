"""
Builds:
  data/philo.bin        tokens of public-domain philosophy books (Project Gutenberg)
  data/general.bin      tokens of general educational web text (FineWeb-Edu sample)
  data/philo_texts/*.txt  raw cleaned books (used later to ground synthetic dialogues)
Run on Kaggle with Internet ON:   pip install -q tiktoken datasets && python data.py
"""
import os, re, time, requests
import numpy as np, tiktoken

GENERAL_TOKENS = int(os.environ.get("GENERAL_TOKENS", 200_000_000))   # lower this for a faster first run
os.makedirs("data/philo_texts", exist_ok=True)
enc = tiktoken.get_encoding("gpt2"); EOT = enc.eot_token

# Project Gutenberg IDs. A few may be wrong/unavailable: failures are skipped, so just add more IDs.
BOOKS = {
    1497: "Plato-Republic", 1656: "Plato-Apology", 1600: "Plato-Symposium", 1658: "Plato-Phaedo", 1643: "Plato-Meno",
    1636: "Plato-Phaedrus", 1672: "Plato-Gorgias", 1726: "Plato-Theaetetus", 1572: "Plato-Timaeus", 1750: "Plato-Laws",
    8438: "Aristotle-Ethics", 6762: "Aristotle-Politics", 1974: "Aristotle-Poetics",
    2680: "Aurelius-Meditations", 45109: "Epictetus-Enchiridion", 10661: "Epictetus-Discourses",
    4280: "Kant-Pure-Reason", 5682: "Kant-Practical-Reason", 5683: "Kant-Metaphysic-of-Morals",
    4363: "Nietzsche-Beyond-Good-Evil", 1998: "Nietzsche-Zarathustra", 52319: "Nietzsche-Genealogy",
    52263: "Nietzsche-Twilight", 19322: "Nietzsche-Antichrist", 38145: "Nietzsche-Human-All-Too-Human",
    38427: "Schopenhauer-World-as-Will", 10732: "Schopenhauer-Wisdom-of-Life",
    9662: "Hume-Enquiry", 4705: "Hume-Treatise", 59: "Descartes-Discourse", 23306: "Descartes-Meditations",
    3207: "Hobbes-Leviathan", 3800: "Spinoza-Ethics", 18269: "Pascal-Pensees", 10615: "Locke-Essay",
    4723: "Berkeley-Principles", 34901: "Mill-On-Liberty", 11224: "Mill-Utilitarianism",
    46333: "Rousseau-Social-Contract", 1232: "Machiavelli-Prince", 5827: "Russell-Problems-of-Philosophy",
    5116: "James-Pragmatism", 4320: "James-Varieties-Religious-Experience", 26659: "Emerson-Essays",
    3600: "Montaigne-Essays", 17147: "Cicero-Duties", 205: "Thoreau-Walden",
}


def fetch(book_id):
    for url in (f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
                f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and len(r.text) > 20_000:
                return r.text
        except requests.RequestException:
            pass
    return None


def clean(t):
    a = re.search(r"\*\*\* ?START OF.*?\*\*\*", t); b = re.search(r"\*\*\* ?END OF", t)
    if a: t = t[a.end():]
    if b: t = t[: b.start()] if not a else t[: max(0, b.start() - a.end())]
    t = t.replace("\r\n", "\n")
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)      # unwrap hard-wrapped lines, keep paragraph breaks
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", t)).strip()


# ---- 1) philosophy ----
ids, ok = [], 0
for bid, name in BOOKS.items():
    raw = fetch(bid)
    if raw is None:
        print("skip", bid, name); continue
    txt = clean(raw); ok += 1
    open(f"data/philo_texts/{name.replace('?', '')}.txt", "w").write(txt)
    ids += enc.encode_ordinary(txt) + [EOT]
    time.sleep(0.5)                              # be polite to Gutenberg
np.array(ids, dtype=np.uint16).tofile("data/philo.bin")
print(f"philosophy: {ok}/{len(BOOKS)} books, {len(ids) / 1e6:.1f}M tokens")

# ---- 2) general text (keeps the model fluent; philosophy alone is far too little data) ----
from datasets import load_dataset
ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
chunks, n, buf = [], 0, []
for ex in ds:
    buf.append(ex["text"])
    if len(buf) == 512:
        for t in enc.encode_ordinary_batch(buf, num_threads=4):
            t.append(EOT); chunks.append(np.array(t, dtype=np.uint16)); n += len(t)
        buf = []
        print(f"\rgeneral: {n / 1e6:.0f}M tokens", end="", flush=True)
        if n >= GENERAL_TOKENS: break
np.concatenate(chunks).tofile("data/general.bin")
print("\ndone")
