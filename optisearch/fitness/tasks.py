"""Tier-1 proxy tasks: cheap enough that training+evaluating one candidate
takes on the order of seconds to well under a minute.

`mnist_mlp_task`/`cifar_cnn_task` use real torchvision datasets (downloaded
on first use) and are what `cli.py` / `experiments/configs/*.yaml` drive a
real search with. `synthetic_classification_task` needs no download and
trivial compute; it exists purely so the automated test suite
(`test_fitness_eval_smoke.py`, `test_evolution_loop_smoke.py`) can exercise
the full evaluator/loop pipeline hermetically and fast -- it is not a
proxy task in the "predicts real-task performance" sense, just a fixture.

Every task fixes its data subset with a seed (not re-sampled per candidate)
so all candidates in a search are compared on the same slice; only model
init / batch shuffling vary across the `seeds` an evaluator is given.
"""

from __future__ import annotations

import dataclasses
import urllib.request
from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset


@dataclasses.dataclass
class ProxyTask:
    name: str
    train_loader: DataLoader
    val_loader: DataLoader
    model_fn: Callable[[], nn.Module]
    target_val_loss: float  # used for the "time to target loss" metric


def synthetic_classification_task(
    num_train: int = 256,
    num_val: int = 128,
    num_features: int = 20,
    num_classes: int = 4,
    batch_size: int = 32,
    seed: int = 0,
) -> ProxyTask:
    gen = torch.Generator().manual_seed(seed)
    centers = torch.randn(num_classes, num_features, generator=gen) * 3.0

    def make_split(n: int) -> TensorDataset:
        labels = torch.randint(0, num_classes, (n,), generator=gen)
        noise = torch.randn(n, num_features, generator=gen)
        return TensorDataset(centers[labels] + noise, labels)

    def model_fn() -> nn.Module:
        return nn.Sequential(nn.Linear(num_features, 32), nn.ReLU(), nn.Linear(32, num_classes))

    return ProxyTask(
        name="synthetic",
        train_loader=DataLoader(make_split(num_train), batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(make_split(num_val), batch_size=batch_size, shuffle=False),
        model_fn=model_fn,
        target_val_loss=0.5,
    )


def _mlp(in_features: int, num_classes: int) -> nn.Module:
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(in_features, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, num_classes),
    )


def _fixed_subset_loaders(dataset, subset_size, val_size, batch_size, seed):
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(dataset), generator=gen)
    train_idx = perm[:subset_size]
    val_idx = perm[subset_size : subset_size + val_size]
    return (
        DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True),
        DataLoader(Subset(dataset, val_idx), batch_size=batch_size, shuffle=False),
    )


def mnist_mlp_task(
    data_dir: str = "./data",
    subset_size: int = 6000,
    val_size: int = 1000,
    batch_size: int = 128,
    seed: int = 0,
) -> ProxyTask:
    from torchvision import datasets, transforms

    full_train = datasets.MNIST(data_dir, train=True, download=True, transform=transforms.ToTensor())
    train_loader, val_loader = _fixed_subset_loaders(full_train, subset_size, val_size, batch_size, seed)
    return ProxyTask(
        name="mnist_mlp",
        train_loader=train_loader,
        val_loader=val_loader,
        model_fn=lambda: _mlp(28 * 28, 10),
        target_val_loss=0.3,
    )


class _SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(64 * 8 * 8, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))


def cifar_cnn_task(
    data_dir: str = "./data",
    subset_size: int = 6000,
    val_size: int = 1000,
    batch_size: int = 128,
    seed: int = 0,
) -> ProxyTask:
    from torchvision import datasets, transforms

    full_train = datasets.CIFAR10(data_dir, train=True, download=True, transform=transforms.ToTensor())
    train_loader, val_loader = _fixed_subset_loaders(full_train, subset_size, val_size, batch_size, seed)
    return ProxyTask(
        name="cifar_cnn",
        train_loader=train_loader,
        val_loader=val_loader,
        model_fn=_SmallCNN,
        target_val_loss=1.5,
    )


class _CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).reshape(b, t, c))


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_mlp: bool, mlp_ratio: int = 4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _CausalSelfAttention(d_model, n_heads)
        self.use_mlp = use_mlp
        if use_mlp:
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = nn.Sequential(
                nn.Linear(d_model, mlp_ratio * d_model),
                nn.GELU(),
                nn.Linear(mlp_ratio * d_model, d_model),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        if self.use_mlp:
            x = x + self.mlp(self.ln2(x))
        return x


class _TinyTransformerLM(nn.Module):
    """A minimal pre-LN GPT-style stack, shared by `char_lm_task` and
    `induction_head_task`. Only returns logits for the FINAL sequence
    position (shape `(B, vocab_size)`) rather than one prediction per
    position -- deliberately, so it fits `fitness/evaluator.py`'s existing
    `(N, C)` logits / `(N,)` target `CrossEntropyLoss` contract (built for
    plain classification) with zero changes there, at the cost of training
    signal density (one loss term per sequence instead of `seq_len`)."""

    def __init__(
        self,
        vocab_size: int,
        context_len: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        use_mlp: bool = True,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context_len, d_model)
        self.blocks = nn.ModuleList(
            _TransformerBlock(d_model, n_heads, use_mlp=use_mlp) for _ in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape
        pos = torch.arange(t, device=x.device)
        h = self.tok_emb(x) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln_f(h)[:, -1, :])


_TINYSHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def _load_or_download_corpus(data_dir: str, url: str) -> str:
    path = Path(data_dir) / "tinyshakespeare.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path.read_text(encoding="utf-8")


def char_lm_task(
    data_dir: str = "./data",
    context_len: int = 64,
    subset_size: int = 20000,
    val_size: int = 3000,
    batch_size: int = 64,
    d_model: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    seed: int = 0,
    corpus_url: str = _TINYSHAKESPEARE_URL,
) -> ProxyTask:
    """Char-level next-token prediction on a downloaded text corpus (default:
    the ~1MB tiny-Shakespeare corpus from Karpathy's char-rnn -- the same
    "nanoGPT speedrun"-style benchmark used to develop optimizers like Muon).
    Each example is a fixed `context_len`-character window predicting the
    single next character (see `_TinyTransformerLM`), so `target_val_loss`
    is a plain cross-entropy in nats; divide by `math.log(2)` for bits/char
    if you want the more standard LM unit. The default target (1.5 nats,
    ~2.16 bits/char) is a rough starting point for this corpus/context size
    at a few epochs -- tune per config once you've observed real runs, same
    as `mnist_mlp_task`/`cifar_cnn_task`'s targets.
    """
    text = _load_or_download_corpus(data_dir, corpus_url)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)

    # Split the corpus into two disjoint CHARACTER ranges first, THEN draw
    # windows independently within each -- not a random per-window split
    # over the full corpus. Adjacent windows overlap in up to
    # `context_len - 1` characters, so a random per-window split routinely
    # puts near-duplicate windows (e.g. offset by one character) on
    # opposite sides of train/val: the model has effectively already seen
    # almost the entire content of many "held-out" val windows during
    # training, which is real leakage, not just harmless correlation.
    # Restricting train windows to start entirely within [0, split) and val
    # windows to start entirely within [split, total) guarantees zero
    # character overlap between any train window and any val window.
    total_chars = len(ids)
    split = total_chars - val_size - context_len
    train_windows = split - context_len  # valid train starts: [0, train_windows)
    val_windows = total_chars - context_len - split  # valid val starts: [split, split + val_windows)
    if split <= 0 or train_windows < subset_size or val_windows < val_size:
        raise ValueError(
            f"corpus too short ({total_chars} chars) for context_len={context_len} and "
            f"subset_size+val_size={subset_size + val_size} with a leakage-free contiguous split"
        )
    gen = torch.Generator().manual_seed(seed)
    train_idx = torch.randperm(train_windows, generator=gen)[:subset_size]
    val_idx = split + torch.randperm(val_windows, generator=gen)[:val_size]

    def make_dataset(idx: torch.Tensor) -> TensorDataset:
        xs = torch.stack([ids[i : i + context_len] for i in idx.tolist()])
        ys = ids[idx + context_len]
        return TensorDataset(xs, ys)

    vocab_size = len(chars)
    return ProxyTask(
        name="char_lm",
        train_loader=DataLoader(make_dataset(train_idx), batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(make_dataset(val_idx), batch_size=batch_size, shuffle=False),
        model_fn=lambda: _TinyTransformerLM(
            vocab_size, context_len, d_model, n_layers, n_heads, use_mlp=True
        ),
        target_val_loss=1.5,
    )


def induction_head_task(
    vocab_size: int = 32,
    seq_len: int = 16,
    num_train: int = 2000,
    num_val: int = 400,
    batch_size: int = 64,
    d_model: int = 64,
    n_layers: int = 2,
    n_heads: int = 4,
    seed: int = 0,
) -> ProxyTask:
    """Associative-recall / induction-heads synthetic task (Olsson et al.
    2022; the "associative recall" synthetic used to probe attention in
    H3/Hyena/Mamba-style papers). Each sequence is `num_pairs = (seq_len-1)//2`
    random (key, value) token pairs followed by one earlier key repeated as
    the final token; the target is the value that followed that key's FIRST
    occurrence, e.g. `k0 v0 k1 v1 k2 v2 k1 -> v1`. Solving this needs an
    induction-head-like circuit ("find where I've seen this token before,
    copy what came right after it") rather than raw pattern memorization --
    something MNIST/CIFAR's dense classifiers never require -- so it isolates
    how well an evolved optimizer trains attention specifically, at trivial,
    no-download cost. `use_mlp=False`: attention-only, per the request this
    be a "small attention-only transformer" rather than a full GPT block.
    """
    if seq_len < 3:
        raise ValueError("seq_len must be >= 3 (need at least one key/value pair)")
    num_pairs = (seq_len - 1) // 2
    if vocab_size < num_pairs:
        raise ValueError(f"vocab_size ({vocab_size}) must be >= num_pairs ({num_pairs})")
    gen = torch.Generator().manual_seed(seed)

    def make_split(n: int) -> TensorDataset:
        xs = torch.zeros(n, seq_len, dtype=torch.long)
        ys = torch.zeros(n, dtype=torch.long)
        for i in range(n):
            keys = torch.randperm(vocab_size, generator=gen)[:num_pairs]
            values = torch.randint(0, vocab_size, (num_pairs,), generator=gen)
            query_idx = int(torch.randint(0, num_pairs, (1,), generator=gen).item())
            xs[i, : 2 * num_pairs : 2] = keys
            xs[i, 1 : 2 * num_pairs : 2] = values
            xs[i, -1] = keys[query_idx]
            ys[i] = values[query_idx]
        return TensorDataset(xs, ys)

    return ProxyTask(
        name="induction_head",
        train_loader=DataLoader(make_split(num_train), batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(make_split(num_val), batch_size=batch_size, shuffle=False),
        model_fn=lambda: _TinyTransformerLM(
            vocab_size, seq_len, d_model, n_layers, n_heads, use_mlp=False
        ),
        target_val_loss=1.0,
    )


TASK_FACTORIES = {
    "mnist_mlp": mnist_mlp_task,
    "cifar_cnn": cifar_cnn_task,
    "synthetic": synthetic_classification_task,
    "char_lm": char_lm_task,
    "induction_head": induction_head_task,
}
"""Task-type name -> factory, the single source of truth `cli.py` and
`fitness/parallel.py` both resolve a YAML config's `task.type` against (a
`ProxyTask` itself isn't picklable -- several factories close over a lambda
`model_fn` -- so parallel workers rebuild their own task locally from this
same registry instead of receiving a constructed `ProxyTask`)."""
