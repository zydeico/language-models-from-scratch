#!/usr/bin/env python3
"""LLM training entry point + dry-run cost estimator (default: dry run).

Real 7B/70B training needs a GPU cluster and a distributed launcher
(torchrun + FSDP/ZeRO, tensor/pipeline parallelism); see docs/07-llm-guide.md.
This script refuses to silently pretend otherwise: without --launch it
prints the exact FLOPs, GPU-days and dollar estimate first.
"""
import argparse, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from lmfs.config import PRESETS, estimate_training, chinchilla_tokens

def main():
    p = argparse.ArgumentParser(); p.add_argument("--preset", default="llm-70b", choices=list(PRESETS))
    p.add_argument("--tokens", type=float, default=15e12); p.add_argument("--gpus", type=int, default=512)
    p.add_argument("--mfu", type=float, default=0.45); p.add_argument("--price", type=float, default=2.50)
    p.add_argument("--launch", action="store_true", help="actually launch (requires torchrun cluster)")
    a = p.parse_args()
    nominal = {"llm-7b": 7e9, "llm-70b": 70e9}.get(a.preset, PRESETS[a.preset].num_params())
    est = estimate_training(nominal, a.tokens, n_gpus=a.gpus, mfu=a.mfu, price_per_gpu_hour=a.price)
    print(f"preset={a.preset} nominal_params={nominal/1e9:.0f}B tokens={a.tokens:.2e} "
          f"chinchilla_tokens={chinchilla_tokens(nominal):.2e}")
    print(f"FLOPs C=6ND = {est['flops']:.3e} | {est['days']:.0f} days on {a.gpus} GPUs "
          f"at {a.mfu:.0%} MFU | {est['gpu_hours']:,.0f} GPU-hours | ${est['cost_usd']/1e6:.1f}M")
    if not a.launch:
        print("Dry run only. Re-run under torchrun with --launch on a GPU cluster; see docs/07-llm-guide.md.")
    else:
        raise SystemExit("Cluster launch is environment-specific: use torchrun + FSDP as documented in docs/07-llm-guide.md.")
if __name__ == "__main__": main()
