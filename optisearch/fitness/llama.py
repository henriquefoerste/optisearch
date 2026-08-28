"""A small Llama-style (RMSNorm + RoPE + SwiGLU, no biases) decoder-only
transformer, used by `fitness/tasks.py::llama_pretrain_task`.

This is NOT a reproduction of any specific published architecture table --
Wen et al.'s "Fantastic Pretraining Optimizers and Where to Find Them"
papers (the motivation for adding this task; see `llama_pretrain_task`'s
docstring) describe their 130M-parameter runs only by token budget, not by
layer count/width/head count, and train on a data mixture (DCLM-baseline +
StarCoder + ProofPile2, plus FineWeb-Edu "for some runs") this project has
no offline-reproducible access to. The defaults below are this project's own
reasonable choice of dimensions landing close to 130M total parameters
(computed exactly by `count_params`, not assumed), documented honestly as
that rather than as a replication.
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """`x / rms(x) * weight`, no bias, no mean-subtraction -- the
    normalization Llama uses in place of LayerNorm (cheaper: one reduction
    instead of two, and no bias/mean terms to learn)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotary position embedding cos/sin caches, shape `(max_seq_len,
    head_dim // 2)` each. `head_dim` must be even -- RoPE rotates pairs of
    dimensions."""
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate `x`'s last dim (shape `(..., T, head_dim)`) by the cached
    angles for its first `T` positions. Splits the last dim into two halves
    (`x1`, `x2`) and treats `(x1, x2)` as `head_dim // 2` complex pairs --
    the standard "rotate half" formulation, equivalent to interleaved pairing
    up to a fixed permutation of dimensions that doesn't matter since the
    weights that produced `x` are learned freely."""
    t = x.shape[-2]
    cos_t = cos[:t].to(x.dtype)  # (T, head_dim // 2)
    sin_t = sin[:t].to(x.dtype)
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    # Broadcast (T, D/2) against (..., T, D/2)
    rotated = torch.cat([x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t], dim=-1)
    return rotated


class LlamaAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, rope_theta: float = 10000.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        cos, sin = precompute_rope(self.head_dim, max_seq_len, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv_proj(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # each (b, n_heads, t, head_dim)
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).reshape(b, t, c))


class SwiGLU(nn.Module):
    """Llama's gated MLP: `down(silu(gate(x)) * up(x))`, no biases anywhere.
    `ffn_dim` is a free hyperparameter here (not auto-derived from `d_model`
    by the usual `8/3 * d_model` rule) so `count_params`/`llama_pretrain_task`
    can hit a specific target parameter count exactly rather than only
    approximately."""

    def __init__(self, d_model: int, ffn_dim: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, max_seq_len: int, rope_theta: float = 10000.0):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = LlamaAttention(d_model, n_heads, max_seq_len, rope_theta)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, ffn_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.mlp(self.mlp_norm(x))
        return x


class LlamaModel(nn.Module):
    """Returns logits for EVERY sequence position, shape `(B, T,
    vocab_size)` -- unlike `fitness/tasks.py`'s `_TinyTransformerLM` (which
    only returns the final position, to fit the plain-classification
    `(N,C)`/`(N,)` loss contract `fitness/evaluator.py` used to hardcode).
    Real next-token pretraining needs a loss term at every position, which is
    why `llama_pretrain_task` gives its `ProxyTask` an explicit
    `loss_fn`/`metric_fn` that flattens `(B,T,V)` to `(B*T,V)` instead of
    reusing the evaluator's default.

    The output embedding is tied to the input embedding (`lm_head.weight is
    tok_emb.weight`) -- standard for models this small, and it matters a lot
    here specifically: at `vocab_size=50304`, an UNtied output projection
    would roughly double the embedding-parameter share of the whole model's
    budget, which would have to come out of the transformer body (fewer
    layers/narrower) to keep hitting the same total parameter count.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        ffn_dim: int,
        max_seq_len: int,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            LlamaBlock(d_model, n_heads, ffn_dim, max_seq_len, rope_theta) for _ in range(n_layers)
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for block in self.blocks:
            h = block(h)
        return self.lm_head(self.norm_f(h))


def count_params(model: nn.Module) -> int:
    """Exact parameter count, accounting for weight tying (`lm_head.weight
    is tok_emb.weight` means `model.parameters()` already only yields it
    once -- `nn.Module.parameters()` de-duplicates by identity)."""
    return sum(p.numel() for p in model.parameters())


def chinchilla_optimal_tokens(param_count: int, tokens_per_param: float = 20.0) -> int:
    """Hoffmann et al. 2022's compute-optimal rule of thumb (~20 tokens per
    parameter), the reference point both Wen et al. papers scale their token
    budgets off of ("1-8x the Chinchilla optimum")."""
    return round(param_count * tokens_per_param)
