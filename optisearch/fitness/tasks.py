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
import glob
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from optisearch.fitness.llama import LlamaModel, chinchilla_optimal_tokens, count_params


def _classification_correct(logits: torch.Tensor, y: torch.Tensor) -> tuple[int, int]:
    """Default `ProxyTask.accuracy_fn`: plain per-example top-1 accuracy
    over `(N, C)` logits / `(N,)` class ids -- exactly what every task below
    `llama_pretrain_task` uses. Returns `(num_correct, num_examples)` rather
    than a ready-made ratio so `evaluator.py::_val_metrics` can accumulate
    correctly across batches of different sizes (the last batch in a
    DataLoader is often smaller than the rest)."""
    correct = int((logits.argmax(dim=1) == y).sum().item())
    return correct, y.size(0)


@dataclasses.dataclass
class ProxyTask:
    name: str
    train_loader: DataLoader
    val_loader: DataLoader
    model_fn: Callable[[], nn.Module]
    target_val_loss: float  # used for the "time to target loss" metric
    # Both default to plain per-example classification over (N,C) logits /
    # (N,) class ids -- reproducing `evaluator.py`'s ORIGINAL hardcoded
    # behavior exactly, so every task defined above `llama_pretrain_task`
    # below is completely unaffected by these fields existing at all.
    # `llama_pretrain_task` is the only task that overrides them, to get a
    # per-TOKEN loss/accuracy over (B,T,V) logits / (B,T) target ids instead
    # of per-example accuracy over a single final prediction.
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = dataclasses.field(
        default_factory=nn.CrossEntropyLoss
    )
    accuracy_fn: Callable[[torch.Tensor, torch.Tensor], tuple[int, int]] = _classification_correct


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


class _CifarBasicBlock(nn.Module):
    """He et al. 2016 basic residual block (3x3 -> BN -> ReLU -> 3x3 -> BN,
    plus a 1x1-conv shortcut only when the block changes shape/stride)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class _CifarResNet(nn.Module):
    """He et al. 2016 Sec 4.2's CIFAR-specific ResNet, NOT
    `torchvision.models.resnet18` -- the torchvision/ImageNet variant opens
    with a 7x7 stride-2 conv plus a stride-2 maxpool, which throws away 16x
    of a 32x32 CIFAR image's resolution before a single residual block sees
    it (it's tuned for 224x224 input). This one uses the paper's own 3x3
    stride-1 stem instead (`self.stem`) and three stages of `n` basic blocks
    each, downsampling only at the start of stages 2 and 3.

    `depth = 6n + 2` (one stem conv + `3 * n` blocks * 2 convs each + one FC)
    is the paper's own parameterization -- `n=3` is ResNet-20 (~0.27M params
    at `base_channels=16`), this task's default: small enough that several
    copies fit comfortably alongside each other in one GPU's memory, which is
    the whole point of this task existing (see `cifar100_resnet_task`'s
    docstring) -- `n=5`/`n=9` give the paper's ResNet-32/ResNet-56 if a
    config wants a bigger model instead.
    """

    def __init__(self, num_classes: int = 100, n: int = 3, base_channels: int = 16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        )
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.stage1 = self._make_stage(base_channels, c1, n, stride=1)
        self.stage2 = self._make_stage(c1, c2, n, stride=2)
        self.stage3 = self._make_stage(c2, c3, n, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c3, num_classes)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, num_blocks: int, stride: int) -> nn.Sequential:
        blocks = [_CifarBasicBlock(in_channels, out_channels, stride)]
        blocks += [_CifarBasicBlock(out_channels, out_channels, 1) for _ in range(num_blocks - 1)]
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.fc(self.pool(x).flatten(1))


# torchvision's own CIFAR-100 channel statistics (train-set mean/std),
# standard practice for this dataset -- `cifar_cnn_task` skips normalization
# entirely (its tiny `_SmallCNN` has no BatchNorm to interact badly with
# unnormalized input); this task's ResNet is BatchNorm-heavy throughout, so
# starting from roughly zero-centered, unit-variance input matters more here.
_CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
_CIFAR100_STD = (0.2673, 0.2564, 0.2762)


def cifar100_resnet_task(
    data_dir: str = "./data",
    subset_size: int = 8000,
    val_size: int = 1000,
    batch_size: int = 128,
    resnet_n: int = 3,  # depth = 6n + 2; n=3 -> ResNet-20, see _CifarResNet
    base_channels: int = 16,
    seed: int = 0,
) -> ProxyTask:
    """CIFAR-100 (100 classes, same 32x32x3 images as CIFAR-10) trained with
    a real `_CifarResNet`, not `cifar_cnn_task`'s tiny hand-rolled `_SmallCNN`.

    This task exists specifically to prototype evaluating MULTIPLE optimizer
    candidates concurrently on a real, GPU-compute-bound model. Per
    `fitness/parallel.py`'s module docstring, every OTHER task in this file
    is so small that one candidate's wall-clock is dominated by the DSL's
    Python-level tree-walk between kernel launches, not GPU FLOPs -- so
    `ParallelEvaluator`'s process-pool concurrency mostly just overlaps CPU
    work across workers there, not actual GPU compute. A real conv net's
    conv/BatchNorm-heavy forward+backward pass is where concurrent GPU
    kernel execution across worker processes starts to matter for real
    throughput -- see the `tier2_cifar100_resnet_*` configs' headers for how
    to measure that on this machine before assuming it'll hold on an A100.

    No data augmentation (random crop/flip) on purpose, matching every other
    task in this file: this project compares optimizers against EACH OTHER
    on a fixed, reproducible data slice, not against publishing a SOTA
    accuracy number, so augmentation would only add training-noise variance
    across candidates without changing which optimizer looks better.
    """
    from torchvision import datasets, transforms

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(_CIFAR100_MEAN, _CIFAR100_STD)]
    )
    full_train = datasets.CIFAR100(data_dir, train=True, download=True, transform=transform)
    train_loader, val_loader = _fixed_subset_loaders(full_train, subset_size, val_size, batch_size, seed)
    return ProxyTask(
        name="cifar100_resnet",
        train_loader=train_loader,
        val_loader=val_loader,
        model_fn=lambda: _CifarResNet(num_classes=100, n=resnet_n, base_channels=base_channels),
        # ln(100) ~= 4.605 is the random-guess loss; 3.0 is just "clearly
        # learning something", an unverified starting point same as every
        # other task's target_val_loss here -- tune once real runs exist.
        target_val_loss=3.0,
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


_SHARD_HEADER_INT32 = 256  # 1024-byte header, matches modded-nanogpt's fineweb10B-gpt2 .bin shard format
_SHARD_MAGIC = 20240520


def _read_token_shard(path: Path) -> np.ndarray:
    """Memory-map one `fineweb_{train,val}_NNNNNN.bin` shard (GPT-2 BPE
    token ids, `uint16`, from the `kjj0/fineweb10B-gpt2` dataset used by
    modded-nanogpt / the nanoGPT speedrun lineage this project's
    `llama_pretrain_task` draws its data format from). Read-only memmap, not
    a full load into RAM -- each shard is ~200MB, and a run may open several.
    """
    header = np.fromfile(path, dtype=np.int32, count=_SHARD_HEADER_INT32)
    if header.size < 3:
        raise ValueError(f"{path}: too small to be a fineweb10B-gpt2 shard (truncated header)")
    if header[0] != _SHARD_MAGIC:
        raise ValueError(
            f"{path}: bad magic number {header[0]} (expected {_SHARD_MAGIC}) -- not a fineweb10B-gpt2 .bin shard"
        )
    if header[1] != 1:
        raise ValueError(f"{path}: unsupported shard format version {header[1]} (expected 1)")
    num_tokens = int(header[2])
    return np.memmap(path, dtype=np.uint16, mode="r", offset=_SHARD_HEADER_INT32 * 4, shape=(num_tokens,))


class _TokenWindowDataset(Dataset):
    """Non-overlapping `seq_len`-token windows drawn in order from a list of
    token shards, for next-token-prediction pretraining: `x = tokens[i:i+L]`,
    `y = tokens[i+1:i+L+1]` (shifted by one -- `y` and `x` overlap by `L-1`
    tokens WITHIN one example, which is exactly what causal LM training
    wants, not a train/val leakage concern; leakage is instead avoided here
    by `x`'s windows across DIFFERENT examples never overlapping, and by
    train/val drawing from entirely separate shard files, unlike
    `char_lm_task`'s single-corpus contiguous-range split).

    Opens shard files lazily, stopping as soon as `num_windows` worth of
    windows have been collected -- a run that only needs 4 shards' worth of
    tokens never memory-maps the other 99 available ones."""

    def __init__(self, shard_paths: list[Path], seq_len: int, num_windows: int):
        self.seq_len = seq_len
        self.shards: list[np.ndarray] = []
        self.offsets: list[tuple[int, int]] = []
        for path in shard_paths:
            if len(self.offsets) >= num_windows:
                break
            shard = _read_token_shard(path)
            shard_idx = len(self.shards)
            self.shards.append(shard)
            n_windows = (len(shard) - 1) // seq_len  # need seq_len + 1 raw tokens per window (x, then shifted y)
            for w in range(n_windows):
                if len(self.offsets) >= num_windows:
                    break
                self.offsets.append((shard_idx, w * seq_len))
        if len(self.offsets) < num_windows:
            raise ValueError(
                f"only {len(self.offsets)} windows of length {seq_len} available across "
                f"{len(shard_paths)} shard(s), need {num_windows} for the requested token budget -- "
                "download more shards (see scripts/prepare_fineweb10b.py)"
            )

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        shard_idx, start = self.offsets[idx]
        chunk = self.shards[shard_idx][start : start + self.seq_len + 1]
        x = torch.from_numpy(chunk[:-1].astype(np.int64))
        y = torch.from_numpy(chunk[1:].astype(np.int64))
        return x, y


def _lm_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    b, t, v = logits.shape
    return torch.nn.functional.cross_entropy(logits.reshape(b * t, v), y.reshape(b * t))


def _lm_correct(logits: torch.Tensor, y: torch.Tensor) -> tuple[int, int]:
    b, t, v = logits.shape
    flat_logits, flat_y = logits.reshape(b * t, v), y.reshape(b * t)
    correct = int((flat_logits.argmax(dim=-1) == flat_y).sum().item())
    return correct, flat_y.numel()


def llama_pretrain_task(
    data_dir: str = "./data/fineweb10B",
    seq_len: int = 1024,
    d_model: int = 768,
    n_layers: int = 13,
    n_heads: int = 12,
    ffn_dim: int = 2048,
    vocab_size: int = 50304,
    batch_size: int = 32,
    val_windows: int = 256,
    chinchilla_multiplier: float = 0.15,
    rope_theta: float = 10000.0,
    seed: int = 0,
) -> ProxyTask:
    """Pretrain a small Llama-style model (`fitness/llama.py`) on real text
    (FineWeb, GPT-2-BPE-tokenized, via the `kjj0/fineweb10B-gpt2` shards --
    see `scripts/prepare_fineweb10b.py`) for a data-constrained token budget
    of `chinchilla_multiplier` times the Hoffmann et al. compute-optimal
    ~20-tokens-per-parameter rule.

    `chinchilla_multiplier=0.15` is the sub-Chinchilla regime this project
    uses to keep a single candidate's training cheap enough to fit inside an
    evolutionary search, motivated by Wen et al.'s "Fantastic Pretraining
    Optimizers and Where to Find Them" (I: arXiv 2509.02046, II "Hyperball
    Optimization": arXiv 2606.16899) -- both benchmark optimizers by training
    many token-budget/model-size points including well below one Chinchilla
    epoch (paper I's stated range is "1-8x Chinchilla" at "0.1B-1.2B"
    parameters; neither paper publishes an exact architecture table or an
    exact 0.15x data point, so this task is this project's OWN
    reasonable-choice small Llama at the intended 130M-parameter scale, not
    a byte-for-byte reproduction -- see `fitness/llama.py`'s module
    docstring). Unlike every other task in this module, single-epoch training
    over a fixed token budget IS the intended regime (real LLM pretraining
    is single-pass over its data), so a config using this task should set
    `evolution.epochs: 1`.

    The model is built once here just to get its EXACT parameter count
    (`count_params`, not an estimate) before computing the token budget --
    `d_model=768, n_layers=13, n_heads=12, ffn_dim=2048, vocab_size=50304`
    (GPT-2's 50257-token BPE vocab, padded up to a multiple of 128 for
    tensor-core efficiency, standard practice in this lineage of code) lands
    at ~130.7M total parameters (weight-tied), hence "130M-class" rather
    than an exact 130,000,000.

    Training is genuinely expensive at this scale (see the module docstring
    and `experiments/configs/tier2_llama_pretrain.yaml` for realistic
    wall-clock expectations on an A100) -- this is NOT a tier1-style
    cheap proxy task, and `evolution.max_wall_time_s` /
    `evolution.num_workers` should be set accordingly.
    """
    torch.manual_seed(seed)
    probe_model = LlamaModel(vocab_size, d_model, n_layers, n_heads, ffn_dim, seq_len, rope_theta)
    param_count = count_params(probe_model)
    token_budget = round(chinchilla_multiplier * chinchilla_optimal_tokens(param_count))
    num_train_windows = token_budget // seq_len
    if num_train_windows < 1:
        raise ValueError(
            f"chinchilla_multiplier={chinchilla_multiplier} with {param_count} params and "
            f"seq_len={seq_len} yields a token budget of {token_budget}, under one window -- increase "
            "chinchilla_multiplier or lower seq_len"
        )

    data_path = Path(data_dir)
    train_shards = sorted(glob.glob(str(data_path / "fineweb_train_*.bin")))
    val_shards = sorted(glob.glob(str(data_path / "fineweb_val_*.bin")))
    if not train_shards or not val_shards:
        raise ValueError(
            f"no fineweb10B-gpt2 shards found under {data_dir!r} (expected files matching "
            "fineweb_train_*.bin and fineweb_val_*.bin) -- run scripts/prepare_fineweb10b.py first"
        )

    train_dataset = _TokenWindowDataset([Path(p) for p in train_shards], seq_len, num_train_windows)
    val_dataset = _TokenWindowDataset([Path(p) for p in val_shards], seq_len, val_windows)

    print(
        f"llama_pretrain_task: {param_count:,} params, chinchilla_multiplier={chinchilla_multiplier} -> "
        f"{token_budget:,} train tokens ({num_train_windows:,} windows of {seq_len}), "
        f"{len(train_dataset.shards)} train shard(s) opened"
    )

    return ProxyTask(
        name="llama_pretrain",
        train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(val_dataset, batch_size=batch_size, shuffle=False),
        model_fn=lambda: LlamaModel(vocab_size, d_model, n_layers, n_heads, ffn_dim, seq_len, rope_theta),
        # A rough starting point only, same caveat as char_lm_task's target:
        # tune once real runs have been observed. ~4.5 nats/token is well
        # above convergence for GPT-2-BPE at this scale/budget, chosen so
        # "time to target" is reachable at all within a 0.15x-Chinchilla
        # budget rather than an unreachable asymptotic value.
        target_val_loss=4.5,
        loss_fn=_lm_loss,
        accuracy_fn=_lm_correct,
    )


TASK_FACTORIES = {
    "mnist_mlp": mnist_mlp_task,
    "cifar_cnn": cifar_cnn_task,
    "cifar100_resnet": cifar100_resnet_task,
    "synthetic": synthetic_classification_task,
    "char_lm": char_lm_task,
    "induction_head": induction_head_task,
    "llama_pretrain": llama_pretrain_task,
}
"""Task-type name -> factory, the single source of truth `cli.py` and
`fitness/parallel.py` both resolve a YAML config's `task.type` against (a
`ProxyTask` itself isn't picklable -- several factories close over a lambda
`model_fn` -- so parallel workers rebuild their own task locally from this
same registry instead of receiving a constructed `ProxyTask`)."""
