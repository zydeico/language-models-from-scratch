"""Model and training configuration.

Intuition: a config is the recipe card. The same kitchen (code) bakes a
cupcake (tiny CPU model), a cake (350M SLM), or a wedding cake (70B LLM)
by changing numbers, not by rewriting the recipe.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import json, math

@dataclass
class ModelConfig:
    vocab_size: int = 49152
    d_model: int = 1024
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4          # grouped-query attention (GQA)
    d_ff: int | None = None      # defaults to ~8/3 * d_model (SwiGLU)
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    # Mixture-of-Experts (docs/13-moe.md); dense MLP when use_moe=False
    use_moe: bool = False
    num_experts: int = 8
    moe_top_k: int = 2
    moe_capacity_factor: float = 1.25
    moe_aux_loss_coef: float = 0.01
    # YaRN long-context RoPE scaling (docs/14-flash-attention-yarn.md)
    yarn_scale: float = 1.0
    yarn_original_max_seq_len: int | None = None  # defaults to max_seq_len

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must divide by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "heads must group evenly into kv heads"
        assert 1 <= self.moe_top_k <= self.num_experts
        if self.yarn_original_max_seq_len is None:
            self.yarn_original_max_seq_len = self.max_seq_len
        if self.d_ff is None:
            # SwiGLU has 3 matrices; 8/3*d keeps parameter count ~ a 4d GELU MLP.
            self.d_ff = int(round(8 * self.d_model / 3 / 64) * 64)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def num_params(self) -> int:
        """Exact parameter count of the architecture in model.py."""
        d, L, V = self.d_model, self.n_layers, self.vocab_size
        kv = self.n_kv_heads * self.head_dim
        attn = d * d + 2 * d * kv + d * d          # q, k, v, o
        mlp = 3 * d * self.d_ff                    # gate, up, down (SwiGLU)
        if self.use_moe:                           # E experts + router
            mlp = self.num_experts * mlp + d * self.num_experts
        norms = 2 * d                              # two RMSNorm weights
        per_layer = attn + mlp + norms
        embed = V * d
        head = 0 if self.tie_embeddings else V * d
        return embed + L * per_layer + d + head    # + final norm

    def active_params(self) -> int:
        """Parameters touched per token (MoE: top-k experts, not all E)."""
        if not self.use_moe:
            return self.num_params()
        d, L = self.d_model, self.n_layers
        expert = 3 * d * self.d_ff
        idle = L * (self.num_experts - self.moe_top_k) * expert
        return self.num_params() - idle

    def weight_bytes(self, bits: int = 16) -> float:
        return self.num_params() * bits / 8

    def kv_cache_bytes_per_token(self, bits: int = 16) -> int:
        # 2 (K and V) * layers * kv_heads * head_dim * bytes
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * (bits // 8)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

@dataclass
class TrainConfig:
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    max_steps: int = 1000
    batch_size: int = 8
    seq_len: int = 512
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple = (0.9, 0.95)
    seed: int = 42
    log_every: int = 10
    checkpoint_dir: str = "checkpoints"

# --- Presets: one recipe, three sizes -------------------------------------
TINY = ModelConfig(vocab_size=512, d_model=128, n_layers=4, n_heads=4,
                   n_kv_heads=2, max_seq_len=256)          # CPU smoke test
SLM_350M = ModelConfig(vocab_size=49152, d_model=1024, n_layers=24,
                       n_heads=16, n_kv_heads=4, max_seq_len=4096)
LLM_7B = ModelConfig(vocab_size=49152, d_model=4096, n_layers=32,
                     n_heads=32, n_kv_heads=8, max_seq_len=8192)
LLM_70B = ModelConfig(vocab_size=49152, d_model=8192, n_layers=80,
                      n_heads=64, n_kv_heads=8, max_seq_len=8192)
PRESETS = {"tiny": TINY, "slm-350m": SLM_350M, "llm-7b": LLM_7B, "llm-70b": LLM_70B}

def training_flops(num_params: float, num_tokens: float) -> float:
    """C ~ 6ND: ~2N FLOPs/token forward, ~4N backward (Kaplan/Hoffmann)."""
    return 6.0 * num_params * num_tokens

def chinchilla_tokens(num_params: float) -> float:
    """Compute-optimal tokens ~ 20 per parameter (Hoffmann et al. 2022)."""
    return 20.0 * num_params

def estimate_training(num_params: float, num_tokens: float, n_gpus: int = 512,
                      gpu_tflops: float = 1000.0, mfu: float = 0.45,
                      price_per_gpu_hour: float = 2.50) -> dict:
    """Worked example: 70B on 15T tokens, 512 H100, 45% MFU -> ~317 days, ~$9.7M."""
    flops = training_flops(num_params, num_tokens)
    effective = n_gpus * gpu_tflops * 1e12 * mfu      # useful FLOPs / second
    seconds = flops / effective
    gpu_hours = n_gpus * seconds / 3600
    return {"flops": flops, "days": seconds / 86400, "gpu_hours": gpu_hours,
            "cost_usd": gpu_hours * price_per_gpu_hour}

def initial_loss(vocab_size: int) -> float:
    """A random model guesses uniformly: loss = ln(V). ln(49152) ~ 10.8."""
    return math.log(vocab_size)
