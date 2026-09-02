"""Tests for `fitness/tasks.py::cifar100_resnet_task` / `_CifarResNet`.

Uses a tiny FAKE CIFAR-100-shaped dataset (random tensors standing in for
`torchvision.datasets.CIFAR100`) rather than the real ~170MB download, so
this suite stays fast and hermetic -- same reasoning as
`test_llama_task.py`'s fake shards. `cifar100_resnet_task` itself (which DOES
hit the real download) is exercised separately, only when real data is
already present locally, via `test_cifar100_resnet_task_builds_with_real_data`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from optisearch.fitness.evaluator import evaluate_seed
from optisearch.fitness.tasks import ProxyTask, _CifarResNet, cifar100_resnet_task
from optisearch.library import known_optimizers as lib


def _fake_cifar100_task(num_train: int = 32, num_val: int = 16, batch_size: int = 8) -> ProxyTask:
    gen = torch.Generator().manual_seed(0)

    def make_split(n: int) -> TensorDataset:
        x = torch.randn(n, 3, 32, 32, generator=gen)
        y = torch.randint(0, 100, (n,), generator=gen)
        return TensorDataset(x, y)

    return ProxyTask(
        name="cifar100_resnet_fake",
        train_loader=DataLoader(make_split(num_train), batch_size=batch_size, shuffle=True),
        val_loader=DataLoader(make_split(num_val), batch_size=batch_size, shuffle=False),
        model_fn=lambda: _CifarResNet(num_classes=100, n=1, base_channels=8),  # ResNet-8, tiny for test speed
        target_val_loss=3.0,
    )


# --- _CifarResNet -------------------------------------------------------


def test_cifar_resnet_forward_and_backward_shapes():
    model = _CifarResNet(num_classes=100, n=1, base_channels=8)
    x = torch.randn(5, 3, 32, 32)
    logits = model(x)
    assert logits.shape == (5, 100)
    loss = torch.nn.functional.cross_entropy(logits, torch.randint(0, 100, (5,)))
    loss.backward()
    assert torch.isfinite(loss)


def test_cifar_resnet_depth_scales_with_n():
    small = sum(p.numel() for p in _CifarResNet(n=1, base_channels=8).parameters())
    big = sum(p.numel() for p in _CifarResNet(n=3, base_channels=8).parameters())
    assert big > small


# --- evaluate_seed end-to-end, real training step ------------------------


@pytest.mark.parametrize("factory", [lib.adamw, lib.lion, lib.sgd_momentum, lib.cautious_adamw])
def test_cifar100_resnet_trains_one_epoch_known_optimizers(factory):
    task = _fake_cifar100_task()
    genome = factory()
    metrics = evaluate_seed(genome, task, lr=1e-3, seed=0, epochs=1, max_wall_time_s=60.0, device="cpu")
    assert not metrics.diverged
    assert not metrics.timed_out
    assert metrics.total_steps > 0
    assert torch.isfinite(torch.tensor(metrics.val_loss))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device on this machine")
def test_cifar100_resnet_trains_one_epoch_on_cuda():
    task = _fake_cifar100_task()
    genome = lib.adamw()
    metrics = evaluate_seed(genome, task, lr=1e-3, seed=0, epochs=1, max_wall_time_s=60.0, device="cuda")
    assert not metrics.diverged
    assert not metrics.timed_out


# --- cifar100_resnet_task itself, only if real CIFAR-100 is already local ---


def _cifar100_already_downloaded(data_dir: str) -> bool:
    return (Path(data_dir) / "cifar-100-python").exists()


@pytest.mark.skipif(
    not _cifar100_already_downloaded("./data"),
    reason="real CIFAR-100 not already downloaded under ./data -- run once manually to populate it",
)
def test_cifar100_resnet_task_builds_with_real_data():
    task = cifar100_resnet_task(data_dir="./data", subset_size=64, val_size=32, batch_size=16)
    x, y = next(iter(task.train_loader))
    assert x.shape[1:] == (3, 32, 32)
    assert y.max().item() < 100
