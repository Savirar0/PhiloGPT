"""
PhiloGPT: a ~51M-param GPT trained from scratch (pretrain -> SFT).
Usage (Kaggle, GPU T4):
    python train.py pretrain      # needs data/general.bin + data/philo.bin  (from data.py)
    python train.py sft           # needs data/sft.jsonl                     (from build_sft.py)
Both modes auto-resume from the checkpoint in OUT_DIR if it exists.
"""
import os, sys, math, json, time, random
from dataclasses import dataclass
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

OUT_DIR = os.environ.get("OUT_DIR", "/kaggle/working" if os.path.isdir("/kaggle/working") else "out")
DATA_DIR = os.environ.get("DATA_DIR", "data")
os.makedirs(OUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------- model ---------------------------------
@dataclass
class Config:
    vocab_size: int = 50304      # GPT-2 BPE (50257) padded to a multiple of 64
    block_size: int = 512
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.0


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.n_embd), nn.LayerNorm(c.n_embd)
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)
        self.fc = nn.Linear(c.n_embd, 4 * c.n_embd, bias=False)
        self.out = nn.Linear(4 * c.n_embd, c.n_embd, bias=False)
        self.nh, self.drop = c.n_head, c.dropout

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.nh, C // self.nh).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.drop if self.training else 0.0)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, C))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.wte = nn.Embedding(c.vocab_size, c.n_embd)
        self.wpe = nn.Embedding(c.block_size, c.n_embd)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.wte.weight          # weight tying
        self.apply(self._init)
        for n, p in self.named_parameters():        # GPT-2 style scaled init on residual projections
            if n.endswith("proj.weight") or n.endswith("out.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte(idx) + self.wpe(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=200, temperature=0.8, top_k=50, stop_id=None):
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.c.block_size:])
            logits = logits[:, -1, :].float() / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], 1)
            if stop_id is not None and nxt.item() == stop_id:
                break
        return idx


def lr_at(step, max_steps, max_lr, warmup):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    p = (step - warmup) / max(1, max_steps - warmup)
    return max_lr * 0.1 + 0.9 * max_lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))   # cosine to 10%


def make_opt(model, lr):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nodecay = [p for p in model.parameters() if p.dim() < 2]
    kw = dict(fused=True) if device == "cuda" else {}
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), **kw)


def save(path, model, opt, step, cfg):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg.__dict__}, path + ".tmp")
    os.replace(path + ".tmp", path)


# --------------------------- pretraining ------------------------------
def pretrain():
    P_PHILO = float(os.environ.get("P_PHILO", 0.25))   # fraction of each batch drawn from philosophy text
    MICRO_BS, ACCUM = int(os.environ.get("MICRO_BS", 16)), int(os.environ.get("ACCUM", 8))
    MAX_STEPS, MAX_LR, WARMUP = int(os.environ.get("MAX_STEPS", 5000)), 6e-4, 200
    cfg = Config()
    gen = np.memmap(f"{DATA_DIR}/general.bin", dtype=np.uint16, mode="r")
    phi = np.memmap(f"{DATA_DIR}/philo.bin", dtype=np.uint16, mode="r")
    split = lambda a: (a[: int(len(a) * 0.98)], a[int(len(a) * 0.98):])      # train / val
    (gen_tr, gen_va), (phi_tr, phi_va) = split(gen), split(phi)

    def batch(src_g, src_p, bs):
        xs, ys = [], []
        for _ in range(bs):
            s = src_p if random.random() < P_PHILO else src_g
            i = random.randint(0, len(s) - cfg.block_size - 2)
            chunk = torch.from_numpy(s[i: i + cfg.block_size + 1].astype(np.int64))
            xs.append(chunk[:-1]); ys.append(chunk[1:])
        return torch.stack(xs).to(device), torch.stack(ys).to(device)

    model = GPT(cfg).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M | device {device}")
    opt = make_opt(model, MAX_LR)
    ck, step = f"{OUT_DIR}/pretrain.pt", 0
    if os.path.exists(ck):
        s = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); step = s["step"]
        print("resumed at step", step)
    cmodel = torch.compile(model) if (device == "cuda" and os.environ.get("COMPILE", "1") == "1") else model
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    log = open(f"{OUT_DIR}/loss_log.csv", "a")

    @torch.no_grad()
    def evaluate():
        model.eval(); out = {}
        for name, (a, b) in {"general": (gen_va, gen_va), "philo": (phi_va, phi_va)}.items():
            ls = []
            for _ in range(20):
                x, y = batch(a, b, MICRO_BS) if name == "general" else batch(phi_va, phi_va, MICRO_BS)
                with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda")):
                    ls.append(model(x, y)[1].item())
            out[name] = sum(ls) / len(ls)
        model.train(); return out

    t0 = time.time(); model.train()
    while step < MAX_STEPS:
        for g in opt.param_groups: g["lr"] = lr_at(step, MAX_STEPS, MAX_LR, WARMUP)
        for _ in range(ACCUM):
            x, y = batch(gen_tr, phi_tr, MICRO_BS)
            with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda")):
                loss = cmodel(x, y)[1] / ACCUM
            scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            tps = MICRO_BS * ACCUM * cfg.block_size * 20 / (time.time() - t0); t0 = time.time()
            print(f"step {step}/{MAX_STEPS} loss {loss.item() * ACCUM:.3f} lr {opt.param_groups[0]['lr']:.2e} {tps / 1e3:.1f}k tok/s", flush=True)
        if step % 250 == 0 or step == MAX_STEPS:
            v = evaluate(); print("VAL", v, flush=True)
            log.write(f"{step},{v['general']:.4f},{v['philo']:.4f}\n"); log.flush()
            save(ck, model, opt, step, cfg)


# -------------------------------- SFT ---------------------------------
USER, ASSIST = "### User:\n", "### Assistant:\n"


def encode_chat(enc, messages, max_len):
    """tokens + labels; loss only on assistant replies (and the end-of-text token)."""
    ids, labels = [], []
    for m in messages:
        if m["role"] == "user":
            t = enc.encode_ordinary(USER + m["content"].strip() + "\n"); ids += t; labels += [-100] * len(t)
            t = enc.encode_ordinary(ASSIST); ids += t; labels += [-100] * len(t)
        elif m["role"] == "assistant":
            t = enc.encode_ordinary(m["content"].strip()) + [enc.eot_token]; ids += t; labels += t
    return ids[:max_len], labels[:max_len]


def sft():
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    EPOCHS, BS, LR = int(os.environ.get("EPOCHS", 3)), 16, float(os.environ.get("SFT_LR", 1e-4))
    s = torch.load(f"{OUT_DIR}/pretrain.pt", map_location=device, weights_only=False)
    cfg = Config(**s["cfg"]); model = GPT(cfg).to(device); model.load_state_dict(s["model"])
    rows = [json.loads(l) for l in open(f"{DATA_DIR}/sft.jsonl")]
    data = [encode_chat(enc, r["messages"], cfg.block_size) for r in rows]
    data = [d for d in data if any(l != -100 for l in d[1])]
    print(f"{len(data)} SFT examples")
    opt = make_opt(model, LR); scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    total = EPOCHS * (len(data) // BS); step = 0; model.train()
    for ep in range(EPOCHS):
        random.shuffle(data)
        for i in range(0, len(data) - BS + 1, BS):
            b = data[i: i + BS]; L = max(len(x[0]) for x in b)
            x = torch.tensor([d[0] + [0] * (L - len(d[0])) for d in b], device=device)
            y = torch.tensor([d[1] + [-100] * (L - len(d[1])) for d in b], device=device)
            for g in opt.param_groups: g["lr"] = lr_at(step, total, LR, 50)
            with torch.autocast(device, dtype=torch.float16, enabled=(device == "cuda")):
                loss = model(x[:, :-1], y[:, 1:])[1]
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
            if step % 50 == 0: print(f"ep {ep} step {step}/{total} loss {loss.item():.3f}", flush=True)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__}, f"{OUT_DIR}/philogpt_chat.pt")
    print("saved philogpt_chat.pt")


if __name__ == "__main__":
    {"pretrain": pretrain, "sft": sft}[sys.argv[1]]()
