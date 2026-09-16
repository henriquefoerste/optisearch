"""The automated suite uses `synthetic_classification_task` (no download,
trivial compute) so it runs hermetically and fast; `mnist_mlp_task` is
exercised too but skipped gracefully if the dataset can't be downloaded in
this environment, since real Tier-1 runs are a manual, GPU-side step (see
README) not a CI dependency.
"""

import statistics

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from optisearch.fitness import tasks
from optisearch.fitness.evaluator import evaluate, evaluate_seed
from optisearch.fitness.tasks import ProxyTask
from optisearch.library import known_optimizers as lib


def test_adam_improves_accuracy_on_synthetic_task():
    task = tasks.synthetic_classification_task(seed=0)
    genome = lib.adam()
    metrics = evaluate(genome, task, lr=0.05, seeds=[0], epochs=5, max_wall_time_s=30)

    assert len(metrics.per_seed) == 1
    result = metrics.per_seed[0]
    assert not result.diverged
    assert not result.timed_out
    assert result.val_acc > 0.4  # better than the 1/num_classes=0.25 random baseline
    assert metrics.num_state_tensors == 2  # m, v
    assert metrics.optimizer_memory_bytes > 0
    # Exact, dtype-aware expected value (see evaluator.py's `evaluate`), not
    # just "greater than zero" -- catches a regression back to the old
    # float32-bytes-per-element assumption.
    expected_bytes = metrics.num_state_tensors * sum(
        p.numel() * p.element_size() for p in task.model_fn().parameters()
    )
    assert metrics.optimizer_memory_bytes == expected_bytes


def test_diverging_optimizer_is_penalized_not_crashed():
    # An absurdly large learning rate should blow up quickly; the evaluator
    # must catch this and report diverged=True rather than raise/hang.
    task = tasks.synthetic_classification_task(seed=0)
    genome = lib.sgd_momentum()
    metrics = evaluate(genome, task, lr=1e6, seeds=[0], epochs=3, max_wall_time_s=30)
    assert metrics.per_seed[0].diverged
    assert not metrics.per_seed[0].timed_out


def test_timeout_is_recorded_separately_from_divergence():
    # A zero wall-time budget aborts on the very first batch, before any
    # NaN/Inf could occur -- this must be reported as timed_out, not
    # diverged, since the candidate itself is numerically fine.
    task = tasks.synthetic_classification_task(seed=0)
    genome = lib.adam()
    metrics = evaluate(genome, task, lr=0.01, seeds=[0], epochs=5, max_wall_time_s=0.0)
    result = metrics.per_seed[0]
    assert result.timed_out
    assert not result.diverged


@pytest.mark.integration
def test_adam_improves_accuracy_on_mnist_mlp(tmp_path):
    pytest.importorskip("torchvision")
    try:
        task = tasks.mnist_mlp_task(data_dir=str(tmp_path), subset_size=512, val_size=128, seed=0)
    except Exception as exc:  # network unavailable / dataset mirror down
        pytest.skip(f"MNIST download unavailable: {exc}")

    genome = lib.adam()
    metrics = evaluate(genome, task, lr=0.001, seeds=[0], epochs=2, max_wall_time_s=60)
    assert not metrics.per_seed[0].diverged
    assert metrics.per_seed[0].val_acc > 0.5


def test_evaluate_seed_is_deterministic_on_cpu():
    # Regression test for a live-observed bug: the SAME genome + hyperparams
    # + seed evaluated independently (two different processes/generations of
    # the same evolutionary run) produced different val_acc -- on CPU this
    # would mean the seeding itself is incomplete, not cuDNN (see the CUDA
    # variant below for that).
    task = tasks.synthetic_classification_task(seed=0)
    genome = lib.cautious_lion()

    first = evaluate_seed(genome, task, lr=0.01, seed=0, epochs=3, max_wall_time_s=30, device="cpu")
    second = evaluate_seed(genome, task, lr=0.01, seed=0, epochs=3, max_wall_time_s=30, device="cpu")

    assert first.val_acc == second.val_acc
    assert first.val_loss == second.val_loss
    assert first.grad_norm_mean == second.grad_norm_mean
    assert first.update_norm_mean == second.update_norm_mean


def _synthetic_conv_task(seed: int = 0) -> ProxyTask:
    """A tiny Conv2d+BatchNorm model over synthetic image-shaped tensors --
    no dataset download, but (unlike `synthetic_classification_task`'s plain
    MLP) it exercises cuDNN's convolution backward path, which is where the
    live-observed CUDA non-determinism actually came from (see
    `test_evaluate_seed_is_deterministic_on_cuda`)."""
    gen = torch.Generator().manual_seed(seed)
    num_classes = 4

    def make_split(n: int) -> TensorDataset:
        labels = torch.randint(0, num_classes, (n,), generator=gen)
        images = torch.randn(n, 3, 8, 8, generator=gen)
        return TensorDataset(images, labels)

    def model_fn() -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * 8 * 8, num_classes),
        )

    return ProxyTask(
        name="synthetic_conv",
        train_loader=DataLoader(make_split(128), batch_size=16, shuffle=True),
        val_loader=DataLoader(make_split(64), batch_size=16, shuffle=False),
        model_fn=model_fn,
        target_val_loss=0.5,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device to exercise cuDNN determinism")
def test_evaluate_seed_is_deterministic_on_cuda():
    # Before the `torch.backends.cudnn.deterministic`/`use_deterministic_algorithms`
    # fix in evaluator.py, this reproduced the live bug directly: the same
    # genome+hyperparams+seed on a conv+BatchNorm model gave a different
    # val_acc/val_loss on independent runs (cuDNN's default conv backward
    # algorithm is non-deterministic on GPU regardless of `torch.manual_seed`).
    task = _synthetic_conv_task(seed=0)
    genome = lib.adam()

    first = evaluate_seed(genome, task, lr=0.01, seed=0, epochs=2, max_wall_time_s=60, device="cuda")
    second = evaluate_seed(genome, task, lr=0.01, seed=0, epochs=2, max_wall_time_s=60, device="cuda")

    assert first.val_acc == second.val_acc
    assert first.val_loss == second.val_loss
    assert first.grad_norm_mean == second.grad_norm_mean
    assert first.update_norm_mean == second.update_norm_mean


def test_adam_beats_sgd_on_induction_head_task():
    # No download needed. Deliberately checks a *relative* claim (Adam
    # clearly outperforms plain SGD+momentum given the same epoch budget)
    # averaged over 2 seeds to smooth out this task's real run-to-run
    # variance, rather than an absolute accuracy floor like the other tests
    # here -- this task exists specifically because it discriminates between
    # optimizers where MNIST/CIFAR mostly don't (see `tasks.py` docstring).
    task = tasks.induction_head_task(seed=0, num_train=2000, num_val=400)

    adam_metrics = evaluate(lib.adam(), task, lr=3e-3, seeds=[0, 1], epochs=40, max_wall_time_s=60)
    sgd_metrics = evaluate(lib.sgd_momentum(), task, lr=3e-3, seeds=[0, 1], epochs=40, max_wall_time_s=60)

    adam_acc = statistics.fmean(s.val_acc for s in adam_metrics.per_seed if not s.diverged)
    sgd_acc = statistics.fmean(s.val_acc for s in sgd_metrics.per_seed if not s.diverged)
    assert adam_acc > sgd_acc + 0.3


@pytest.mark.integration
def test_adam_improves_loss_on_char_lm(tmp_path):
    try:
        task = tasks.char_lm_task(data_dir=str(tmp_path), subset_size=1000, val_size=200, seed=0)
    except Exception as exc:  # network unavailable / mirror down
        pytest.skip(f"tiny-shakespeare download unavailable: {exc}")

    genome = lib.adam()
    metrics = evaluate(genome, task, lr=3e-3, seeds=[0], epochs=2, max_wall_time_s=60)
    result = metrics.per_seed[0]
    assert not result.diverged
    assert result.val_loss < 4.0  # well below the ln(vocab_size)~=4.17 random baseline
