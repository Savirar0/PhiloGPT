"""
Interactive CLI chat client for PhiloGPT.
Usage:
    python chat.py [path/to/philogpt_chat.pt]
"""
import sys
import torch
import tiktoken
import torch.nn.functional as F
from train import GPT, Config

USER, ASSIST = "### User:\n", "### Assistant:\n"


def load_model(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["cfg"]) if isinstance(ckpt, dict) and "cfg" in ckpt else Config()
    raw_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    state = {k.replace("_orig_mod.", ""): v for k, v in raw_state.items()}

    model = GPT(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg


@torch.no_grad()
def generate(
    model: GPT,
    cfg: Config,
    enc,
    prompt_ids: list[int],
    device: str,
    max_new_tokens: int = 160,
    temperature: float = 0.75,
    top_k: int = 40,
    rep_penalty: float = 1.18,
) -> str:
    eot = enc.eot_token
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        ctx = ids[:, -cfg.block_size :]
        logits, _ = model(ctx)
        logits = logits[:, -1, :].float() / max(temperature, 1e-5)

        # Penalize recent tokens to prevent self-reinforcing repetition loops
        if rep_penalty != 1.0:
            for token_id in set(ctx[0, -120:].tolist()):
                if logits[0, token_id] > 0:
                    logits[0, token_id] /= rep_penalty
                else:
                    logits[0, token_id] *= rep_penalty

        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("Inf")

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        if next_id.item() == eot:
            break
        ids = torch.cat([ids, next_id], dim=1)

    return enc.decode(ids[0, len(prompt_ids) :].tolist())


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "philogpt_chat.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, cfg = load_model(ckpt_path, device)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    print(f"PhiloGPT loaded from {ckpt_path} on {device}. Type /reset to clear memory, Ctrl+C to quit.\n")
    history: list[int] = []
    max_history_tokens = cfg.block_size - 152  # Reserve ~152 tokens for generation within 512 context

    while True:
        try:
            user = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user:
            continue
        if user == "/reset":
            history = []
            print("(memory cleared)\n")
            continue

        turn = enc.encode_ordinary(USER + user + "\n" + ASSIST)
        if len(history) + len(turn) > max_history_tokens:
            keep = max(0, max_history_tokens - len(turn))
            history = history[-keep:] if keep > 0 else []

        prompt = history + turn
        reply = generate(model, cfg, enc, prompt, device).strip()
        print(f"bot> {reply}\n")
        history = prompt + enc.encode_ordinary(reply) + [eot]


if __name__ == "__main__":
    main()
