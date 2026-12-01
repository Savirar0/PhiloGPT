"""
Chat with PhiloGPT locally (CPU or your GTX 1050):
    pip install torch tiktoken
    python chat.py philogpt_chat.pt
"""
import sys, torch, tiktoken
from train import GPT, Config, USER, ASSIST   # reuses the model definition

path = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].endswith(".pt") else "philogpt_chat.pt"
dev = "cuda" if torch.cuda.is_available() else "cpu"
enc = tiktoken.get_encoding("gpt2")
s = torch.load(path, map_location=dev)
model = GPT(Config(**s["cfg"])).to(dev); model.load_state_dict(s["model"]); model.eval()

history = ""
print("PhiloGPT ready. Ctrl+C to quit.\n")
while True:
    try: u = input("you> ")
    except (KeyboardInterrupt, EOFError): break
    history += USER + u.strip() + "\n" + ASSIST
    ids = enc.encode_ordinary(history)[-380:]                        # leave room inside the 512 context
    out = model.generate(torch.tensor([ids], device=dev), max_new=130, temperature=0.7, top_k=40, stop_id=enc.eot_token)
    reply = enc.decode([t for t in out[0, len(ids):].tolist() if t != enc.eot_token]).strip()
    print("bot>", reply, "\n")
    history += reply + "\n"
