#!/usr/bin/env python3
"""Chat with a checkpoint in the terminal. Author: Daniel Vázquez."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import torch
from lmfs.config import ModelConfig
from lmfs.model import LanguageModel
from lmfs.sft import format_chat
from lmfs.tokenizer import BPETokenizer
from lmfs.train import load_checkpoint

root = os.path.join(os.path.dirname(__file__), "..")
tok = BPETokenizer.load(os.path.join(root, "checkpoints/tokenizer.json"))
ckpt = torch.load(os.path.join(root, "checkpoints/last.pt"), map_location="cpu", weights_only=False)
model = LanguageModel(ModelConfig(**ckpt["model_config"])); load_checkpoint(os.path.join(root, "checkpoints/last.pt"), model)
print("Chat ready. Ctrl-C to exit.")
while True:
    user = input("you> ")
    prompt = format_chat("You are a helpful assistant.", user, "")
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
    out = model.generate(ids, max_new_tokens=80, temperature=0.7)
    print("model>", tok.decode(out[0].tolist()[len(ids[0]):]).split("<|endoftext|>")[0])
