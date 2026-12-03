import streamlit as st
import torch
import tiktoken
from huggingface_hub import hf_hub_download
from chat import load_model, generate, USER, ASSIST

st.set_page_config(page_title="PhiloGPT (51.2M)", page_icon="🏛️", layout="centered")

@st.cache_resource
def init_model():
    ckpt_path = hf_hub_download(repo_id="Savirar/PhiloGPT", filename="philogpt_chat.pt")
    model, cfg = load_model(ckpt_path, "cpu")
    enc = tiktoken.get_encoding("gpt2")
    return model, cfg, enc

model, cfg, enc = init_model()

# --- Sidebar Controls & Info ---
with st.sidebar:
    st.title("🏛️ PhiloGPT")
    st.caption("51.2M-parameter decoder-only GPT trained from scratch in PyTorch and SFT-distilled on Socratic dialogues.")
    st.markdown(
        "- **Weights:** [`Savirar/PhiloGPT`](https://huggingface.co/Savirar/PhiloGPT)\n"
        "- **Code:** [`Savirar0/PhiloGPT`](https://github.com/Savirar0/PhiloGPT)\n"
        "- **Context Window:** 512 tokens"
    )
    st.divider()
    temperature = st.slider("Temperature", 0.3, 1.2, 0.75, 0.05)
    rep_penalty = st.slider("Repetition Penalty", 1.0, 1.4, 1.18, 0.02)
    max_tokens = st.slider("Max New Tokens", 64, 240, 160, 16)
    if st.button("🗑️ Reset Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.history = []
        st.rerun()

st.title("🏛️ PhiloGPT")
st.caption("Ask an ethical, existential, or classical philosophy question.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "history" not in st.session_state:
    st.session_state.history = []

def run_turn(user_text: str):
    st.session_state.messages.append({"role": "user", "content": user_text})
    turn = enc.encode_ordinary(USER + user_text + "\n" + ASSIST)
    max_hist = cfg.block_size - max_tokens
    if len(st.session_state.history) + len(turn) > max_hist:
        keep = max(0, max_hist - len(turn))
        st.session_state.history = st.session_state.history[-keep:] if keep > 0 else []

    prompt = st.session_state.history + turn
    reply = generate(
        model, cfg, enc, prompt, "cpu",
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_k=40,
        rep_penalty=rep_penalty,
    ).strip()

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.history = prompt + enc.encode_ordinary(reply) + [enc.eot_token]

# Starter prompt pills when chat is empty
if not st.session_state.messages:
    starters = [
        "Do we have free will, or are all our actions determined?",
        "How would Marcus Aurelius and Nietzsche disagree on suffering?",
        "Is time real, or just a human construct to measure change?",
    ]
    cols = st.columns(len(starters))
    for col, q in zip(cols, starters):
        if col.button(q, use_container_width=True):
            run_turn(q)
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Pose a philosophical question..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Reflecting..."):
            run_turn(prompt)
        st.markdown(st.session_state.messages[-1]["content"])
