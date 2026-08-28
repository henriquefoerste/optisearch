"""Tests for `fitness/llama.py` and `fitness/tasks.py::llama_pretrain_task`.

Uses tiny synthetic `.bin` shards (correct header, small token count) rather
than the real ~1GB fineweb10B-gpt2 download, so this suite stays fast and
hermetic -- `scripts/prepare_fineweb10b.py` is what a real run uses instead.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from optisearch.dsl.compiler import compile as compile_genome
from optisearch.fitness.evaluator import evaluate_seed
from optisearch.fitness.llama import (
    LlamaModel,
    apply_rope,
    chinchilla_optimal_tokens,
    count_params,
    precompute_rope,
)
from optisearch.fitness.tasks import _SHARD_HEADER_INT32, _SHARD_MAGIC, llama_pretrain_task
from optisearch.library import known_optimizers as lib


def _write_fake_shard(path, num_tokens: int, vocab_size: int, seed: int) -> None:
    header = np.zeros(_SHARD_HEADER_INT32, dtype=np.int32)
    header[0] = _SHARD_MAGIC
    header[1] = 1
    header[2] = num_tokens
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab_size, size=num_tokens, dtype=np.uint16)
    with open(path, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.tobytes())


@pytest.fixture
def fake_fineweb_dir(tmp_path):
    vocab_size = 64
    _write_fake_shard(tmp_path / "fineweb_train_000001.bin", num_tokens=20_000, vocab_size=vocab_size, seed=0)
    _write_fake_shard(tmp_path / "fineweb_train_000002.bin", num_tokens=20_000, vocab_size=vocab_size, seed=1)
    _write_fake_shard(tmp_path / "fineweb_val_000000.bin", num_tokens=4_000, vocab_size=vocab_size, seed=2)
    return tmp_path, vocab_size


# --- fitness/llama.py --------------------------------------------------


def test_llama_model_forward_and_backward_shapes():
    model = LlamaModel(vocab_size=100, d_model=32, n_layers=2, n_heads=4, ffn_dim=64, max_seq_len=16)
    x = torch.randint(0, 100, (3, 8))
    logits = model(x)
    assert logits.shape == (3, 8, 100)
    loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 100), torch.randint(0, 100, (24,)))
    loss.backward()
    assert torch.isfinite(loss)


def test_llama_model_ties_embedding_and_head_weights():
    model = LlamaModel(vocab_size=50, d_model=16, n_layers=1, n_heads=2, ffn_dim=32, max_seq_len=8)
    assert model.lm_head.weight is model.tok_emb.weight


def test_llama_attention_rejects_non_divisible_heads():
    with pytest.raises(ValueError, match="divisible"):
        LlamaModel(vocab_size=50, d_model=17, n_layers=1, n_heads=4, ffn_dim=32, max_seq_len=8)


def test_rope_rejects_odd_head_dim():
    with pytest.raises(ValueError, match="even"):
        precompute_rope(head_dim=5, max_seq_len=8)


def test_apply_rope_preserves_shape_and_is_finite():
    cos, sin = precompute_rope(head_dim=8, max_seq_len=16)
    x = torch.randn(2, 4, 10, 8)  # (batch, heads, seq, head_dim)
    out = apply_rope(x, cos, sin)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_count_params_matches_manual_sum():
    model = LlamaModel(vocab_size=100, d_model=32, n_layers=2, n_heads=4, ffn_dim=64, max_seq_len=16)
    assert count_params(model) == sum(p.numel() for p in model.parameters())


def test_chinchilla_optimal_tokens_uses_20x_rule():
    assert chinchilla_optimal_tokens(1_000_000) == 20_000_000
    assert chinchilla_optimal_tokens(1_000_000, tokens_per_param=10.0) == 10_000_000


def test_130m_class_config_lands_near_target():
    model = LlamaModel(vocab_size=50304, d_model=768, n_layers=13, n_heads=12, ffn_dim=2048, max_seq_len=1024)
    n = count_params(model)
    assert 120e6 < n < 140e6


# --- fitness/tasks.py::llama_pretrain_task ------------------------------


def test_llama_pretrain_task_raises_when_no_shards_present(tmp_path):
    with pytest.raises(ValueError, match="no fineweb10B-gpt2 shards"):
        llama_pretrain_task(data_dir=str(tmp_path), d_model=16, n_layers=1, n_heads=2, ffn_dim=32, vocab_size=64)


def test_llama_pretrain_task_raises_when_not_enough_windows(fake_fineweb_dir):
    data_dir, vocab_size = fake_fineweb_dir
    with pytest.raises(ValueError, match="only .* windows"):
        # chinchilla_multiplier=1.0 with a tiny model still needs far more
        # tokens than the two 20k-token fake shards provide.
        llama_pretrain_task(
            data_dir=str(data_dir),
            seq_len=32,
            d_model=256,
            n_layers=4,
            n_heads=4,
            ffn_dim=512,
            vocab_size=vocab_size,
            chinchilla_multiplier=1.0,
        )


def test_llama_pretrain_task_builds_task_with_tiny_config(fake_fineweb_dir):
    data_dir, vocab_size = fake_fineweb_dir
    task = llama_pretrain_task(
        data_dir=str(data_dir),
        seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_dim=64,
        vocab_size=vocab_size,
        batch_size=4,
        val_windows=8,
        chinchilla_multiplier=0.0002,  # tiny budget so the fake 20k-token shards are enough
    )
    assert task.name == "llama_pretrain"
    x, y = next(iter(task.train_loader))
    assert x.shape[1] == 16
    assert y.shape == x.shape
    model = task.model_fn()
    logits = model(x)
    assert logits.shape == (x.shape[0], 16, vocab_size)
    loss = task.loss_fn(logits, y)
    assert torch.isfinite(loss)
    correct, count = task.accuracy_fn(logits, y)
    assert count == x.shape[0] * 16
    assert 0 <= correct <= count


def test_llama_pretrain_task_end_to_end_one_training_step(fake_fineweb_dir):
    data_dir, vocab_size = fake_fineweb_dir
    task = llama_pretrain_task(
        data_dir=str(data_dir),
        seq_len=16,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_dim=64,
        vocab_size=vocab_size,
        batch_size=4,
        val_windows=8,
        chinchilla_multiplier=0.0002,
    )
    genome = lib.adamw()
    metrics = evaluate_seed(genome, task, lr=0.01, seed=0, epochs=1, max_wall_time_s=30.0, device="cpu")
    assert not metrics.diverged
    assert metrics.total_steps > 0
    assert metrics.val_loss < float("inf")


def test_llama_pretrain_task_compiles_and_steps_every_known_optimizer(fake_fineweb_dir):
    # Broader smoke check: the (B,T,V)-shaped loss/accuracy plumbing doesn't
    # assume anything optimizer-specific, so every seed genome in the
    # library should train one step without shape errors.
    data_dir, vocab_size = fake_fineweb_dir
    task = llama_pretrain_task(
        data_dir=str(data_dir),
        seq_len=16,
        d_model=32,
        n_layers=1,
        n_heads=4,
        ffn_dim=64,
        vocab_size=vocab_size,
        batch_size=4,
        val_windows=8,
        chinchilla_multiplier=0.0002,
    )
    model = task.model_fn()
    x, y = next(iter(task.train_loader))
    for factory in lib.ALL_FACTORIES.values():
        genome = factory()
        model_copy = task.model_fn()
        model_copy.load_state_dict(model.state_dict())
        optimizer = compile_genome(genome, model_copy.parameters(), lr=0.001)
        optimizer.zero_grad()
        task.loss_fn(model_copy(x), y).backward()
        optimizer.step()
