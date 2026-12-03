# PhiloGPT

A **51.2M-parameter decoder-only GPT** trained from scratch in PyTorch, specialized for philosophical discussion and Socratic dialogue.

# 🏛️ PhiloGPT (51.2M)

[![Live App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://philogpt.streamlit.app)
[![Hugging Face Weights](https://img.shields.io/badge/🤗%20Hugging%20Face-Savirar%2FPhiloGPT-yellow)](https://huggingface.co/Savirar/PhiloGPT)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **51.2M-parameter decoder-only GPT** built and trained from scratch in PyTorch on **205.7M tokens** (FineWeb-Edu + 47 classical philosophy works), followed by **Supervised Fine-Tuning (SFT)** on **33,964 examples** including synthetic Socratic dialogues distilled from `Qwen2.5-3B-Instruct`.

## Architecture
- **Parameters:** 51.2M (8 layers, 8 attention heads, 512 embedding dim, 512 context window)
- **Tokenizer:** GPT-2 BPE (`tiktoken`, vocab size 50,304)
- **Training:** Pretrained from random weights on 25% classical philosophy + 75% FineWeb-Edu (`FP16` mixed precision, `torch.compile`), followed by Supervised Fine-Tuning (SFT) on synthetic Socratic dialogues distilled from `Qwen2.5-3B-Instruct`.

## Repository Files

| File | Purpose |
| :--- | :--- |
| `data.py` | Downloads and tokenizes 47 public-domain philosophy books (5.7M tokens) and 200M tokens of FineWeb-Edu into binary `.bin` shards. |
| `train.py` | Defines the 51.2M-param GPT model and runs both `pretrain` (next-token prediction) and `sft` (assistant-masked fine-tuning). |
| `gen_sft.py` | Generates ~3,000 multi-turn Socratic philosophy dialogues using `Qwen2.5-3B-Instruct` for post-training distillation. |
| `build_sft.py` | Upsamples the philosophy dialogues and mixes them with `smol-smoltalk` general chat data into `data/sft.jsonl`. |
| `chat.py` | Lightweight interactive CLI script for running local inference with `philogpt_chat.pt` on CPU or low-VRAM GPUs. |

## Quickstart
```bash
pip install torch tiktoken datasets transformers accelerate
python data.py
python train.py pretrain
python gen_sft.py
python build_sft.py
python train.py sft
python chat.py philogpt_chat.pt
