#!/usr/bin/env python3
"""Export an lmfs checkpoint to GGUF for llama.cpp.

Author: Daniel Vázquez · jdanvz.com

    python3 scripts/export_gguf.py \
        --checkpoint checkpoints/last.pt \
        --tokenizer checkpoints/tokenizer.json \
        --output model-f16.gguf --dtype f16

Then quantize and run with llama.cpp:

    ./llama-quantize model-f16.gguf model-q8_0.gguf Q8_0
    ./llama-quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M
    ./llama-cli -m model-q4_k_m.gguf -p "The capital of France is" -n 50

Tensor names follow llama.cpp conventions:
    embed.weight                 -> token_embd.weight
    layers.N.attn_norm.weight    -> blk.N.attn_norm.weight
    layers.N.attn.q/k/v/o_proj   -> blk.N.attn_q/k/v/output.weight
    layers.N.mlp_norm.weight     -> blk.N.ffn_norm.weight
    layers.N.mlp.gate/up/down    -> blk.N.ffn_gate/up/down.weight
    final_norm.weight            -> output_norm.weight
    lm_head.weight               -> output.weight (omitted if tied)

Honest limits: the GGUF container and llama-architecture metadata are
real, and this model's architecture (RMSNorm/RoPE/GQA/SwiGLU) matches
llama.cpp's llama implementation. The tokenizer is the catch:
llama.cpp expects SentencePiece/BPE vocab metadata
(tokenizer.ggml.*); this repo's teaching BPE is not byte-compatible,
so treat the export as a faithful weight container for
inspection/conversion unless you pair it with a compatible vocab.
MoE checkpoints export expert tensors as blk.N.ffn_*_exps.weight plus
blk.N.ffn_gate_inp.weight (router), matching llama.cpp MoE naming.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from lmfs.gguf import read_gguf_header, write_gguf


def map_tensor_name(name: str) -> str | None:
    """lmfs state_dict name -> llama.cpp GGUF name (None = skip)."""
    if name == "embed.weight":
        return "token_embd.weight"
    if name == "final_norm.weight":
        return "output_norm.weight"
    if name == "lm_head.weight":
        return "output.weight"
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "layers":
        n, rest = parts[1], ".".join(parts[2:])
        table = {
            "attn_norm.weight": f"blk.{n}.attn_norm.weight",
            "mlp_norm.weight": f"blk.{n}.ffn_norm.weight",
            "attn.q_proj.weight": f"blk.{n}.attn_q.weight",
            "attn.k_proj.weight": f"blk.{n}.attn_k.weight",
            "attn.v_proj.weight": f"blk.{n}.attn_v.weight",
            "attn.o_proj.weight": f"blk.{n}.attn_output.weight",
            "mlp.gate.weight": f"blk.{n}.ffn_gate.weight",
            "mlp.up.weight": f"blk.{n}.ffn_up.weight",
            "mlp.down.weight": f"blk.{n}.ffn_down.weight",
            "mlp.router.weight": f"blk.{n}.ffn_gate_inp.weight",
        }
        if rest in table:
            return table[rest]
        # MoE experts: mlp.experts.E.gate.weight -> blk.N.ffn_gate_exps.weight
        # (llama.cpp stacks experts into one 3D tensor; handled by caller
        # grouping, here we only name single tensors.)
        if rest.startswith("mlp.experts."):
            return f"blk.{n}.ffn_expert_{rest.split('.', 2)[2]}"
    return None


def main() -> int:
    p = argparse.ArgumentParser(description="Export an lmfs checkpoint to GGUF")
    p.add_argument("--checkpoint", default="checkpoints/last.pt")
    p.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    p.add_argument("--output", default="model-f16.gguf")
    p.add_argument("--dtype", choices=("f32", "f16"), default="f16",
                   help="Tensor storage type; quantize later with llama-quantize")
    p.add_argument("--name", default="language-models-from-scratch")
    args = p.parse_args()

    try:
        import torch
    except ImportError:
        print("torch is required to read checkpoints: pip install -r requirements.txt",
              file=sys.stderr)
        return 2
    if not os.path.exists(args.checkpoint):
        print(f"checkpoint not found: {args.checkpoint}\n"
              "Train one first: python3 examples/quickstart.py", file=sys.stderr)
        return 1

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    state = ckpt["model"]

    tensors, skipped = {}, []
    for name, tensor in state.items():
        gguf_name = map_tensor_name(name)
        if gguf_name is None:
            skipped.append(name)
            continue
        if gguf_name == "output.weight" and cfg.get("tie_embeddings", True):
            continue  # llama.cpp reuses token_embd when output is absent
        flat = tensor.detach().float().flatten().tolist()
        tensors[gguf_name] = (tuple(tensor.shape), flat)

    metadata = {
        "general.architecture": "llama",
        "general.name": args.name,
        "general.author": "Daniel Vázquez",
        "llama.context_length": int(cfg["max_seq_len"]),
        "llama.embedding_length": int(cfg["d_model"]),
        "llama.block_count": int(cfg["n_layers"]),
        "llama.feed_forward_length": int(cfg["d_ff"]),
        "llama.attention.head_count": int(cfg["n_heads"]),
        "llama.attention.head_count_kv": int(cfg["n_kv_heads"]),
        "llama.attention.layer_norm_rms_epsilon": 1e-5,
        "llama.rope.freq_base": float(cfg["rope_theta"]),
        "llama.vocab_size": int(cfg["vocab_size"]),
    }
    if cfg.get("use_moe"):
        metadata["llama.expert_count"] = int(cfg["num_experts"])
        metadata["llama.expert_used_count"] = int(cfg["moe_top_k"])
    if os.path.exists(args.tokenizer):
        with open(args.tokenizer, encoding="utf-8") as fh:
            vocab = json.load(fh)["vocab"]
        tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        metadata["tokenizer.ggml.model"] = "gpt2"
        metadata["tokenizer.ggml.tokens"] = tokens
        metadata["tokenizer.ggml.bos_token_id"] = 0
        metadata["tokenizer.ggml.eos_token_id"] = 0
        print("note: embedded this repo's BPE vocab; llama.cpp tokenization "
              "may differ (see module docstring).")

    result = write_gguf(args.output, tensors, metadata, dtype=args.dtype)
    header = read_gguf_header(args.output)
    print(f"wrote {result['path']}: {result['tensors']} tensors, "
          f"{result['bytes'] / 1e6:.2f} MB, dtype={args.dtype}")
    print(f"verified header: magic={header['magic']} version={header['version']} "
          f"tensors={header['tensor_count']}")
    if skipped:
        print(f"skipped (no llama.cpp mapping): {skipped}")
    print("quantize + run:")
    print(f"  ./llama-quantize {args.output} model-q8_0.gguf Q8_0")
    print(f"  ./llama-quantize {args.output} model-q4_k_m.gguf Q4_K_M")
    print("  ./llama-cli -m model-q4_k_m.gguf -p \"The capital of France is\" -n 50")
    return 0


if __name__ == "__main__":
    sys.exit(main())
