"""The automated suite uses `synthetic_classification_task` (no download,
trivial compute) so it runs hermetically and fast; `mnist_mlp_task` is
exercised too but skipped gracefully if the dataset can't be downloaded in
this environment, since real Tier-1 runs are a manual, GPU-side step (see
README) not a CI dependency.
"""

import statistics

import pytest

from optisearch.fitness import tasks
from optisearch.fitness.evaluator import evaluate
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
