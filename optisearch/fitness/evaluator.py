"""Trains a compiled optimizer on a `ProxyTask` and returns metrics.

Wall-clock-bounded and divergence-tolerant: a pathological candidate (NaN
gradients/updates, or one that's just slow) is aborted and heavily
penalized rather than allowed to stall an entire generation.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time

import torch
from torch import nn

from optisearch.dsl.compiler import compile
from optisearch.dsl.genome import OptimizerGenome
from optisearch.fitness.tasks import ProxyTask

# Must be set before CUDA's context is created in this process (cuBLAS reads
# it lazily at that point, not at import time -- plain `import torch` above
# doesn't itself touch CUDA). `evaluate_seed`'s own `torch.use_deterministic_
# algorithms(True)` isn't sufficient by itself for matmul-backed ops (cuBLAS
# warns and falls back to a non-deterministic algorithm without this var
# set, observed directly when writing the determinism regression test in
# tests/test_fitness_eval_smoke.py). `setdefault` so a caller that already
# set this explicitly (e.g. to the smaller `:16:8` workspace) isn't
# overridden. Only takes effect if this module is imported before any other
# code in the process touches CUDA -- true for every entry point this
# project ships (`optisearch.cli`, `scripts/run_islands.py`), since none of
# them do GPU work before building the task/evaluator.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@dataclasses.dataclass
class SeedMetrics:
    seed: int
    val_acc: float
    val_loss: float
    epoch_to_target_loss: int | None  # 1-indexed epoch first reaching the target, None if never
    wall_time_to_target_s: float | None  # wall-clock seconds until that epoch, None if never
    wall_time_s: float
    # `diverged` and `timed_out` are mutually exclusive failure reasons:
    # `diverged` means NaN/Inf gradients or updates were observed (a real
    # numerical failure of the candidate); `timed_out` means training was
    # still numerically healthy but exceeded `max_wall_time_s` (the
    # candidate is just slow, not broken). Conflating the two would bias
    # fitness comparisons against candidates that are merely slow.
    diverged: bool
    timed_out: bool
    total_steps: int
    # Secondary throughput diagnostic (not weighed by `scalarize`/
    # `objective_vector`): steps/second is far more repeatable across runs
    # than `wall_time_to_target_s` alone, since it isn't tied to a specific
    # epoch/target-loss threshold that a small accuracy fluctuation could
    # push a step earlier or later.
    steps_per_second: float
    grad_norm_mean: float
    grad_norm_final: float
    update_norm_mean: float
    update_norm_final: float

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class CandidateMetrics:
    per_seed: list[SeedMetrics]
    optimizer_memory_bytes: int
    num_state_tensors: int


def _norm_stats(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    return sum(values) / len(values), values[-1]


@torch.no_grad()
def _val_metrics(model: nn.Module, task: ProxyTask, device: str) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total_count = 0.0, 0, 0
    for x, y in task.val_loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        correct, count = task.accuracy_fn(logits, y)
        # Weighting the loss by `count` (whatever unit `accuracy_fn` counts
        # in -- examples for plain classification, tokens for
        # `llama_pretrain_task`'s per-token LM loss) rather than always by
        # batch size keeps this correct for BOTH: for classification, `count
        # == x.size(0)` exactly reproduces the original example-weighted
        # average; for the LM task, weighting by token count instead of
        # sequence count properly averages nats/token across a val set whose
        # last batch may have fewer sequences (still the same seq_len each).
        total_loss += task.loss_fn(logits, y).item() * count
        total_correct += correct
        total_count += count
    return total_correct / total_count, total_loss / total_count


def _steps_per_second(total_steps: int, wall_time_s: float) -> float:
    return total_steps / wall_time_s if wall_time_s > 0 else 0.0


def _failure_metrics(
    seed: int, wall_time_s: float, total_steps: int, *, diverged: bool, timed_out: bool
) -> SeedMetrics:
    return SeedMetrics(
        seed=seed,
        val_acc=0.0,
        val_loss=float("inf"),
        epoch_to_target_loss=None,
        wall_time_to_target_s=None,
        wall_time_s=wall_time_s,
        diverged=diverged,
        timed_out=timed_out,
        total_steps=total_steps,
        steps_per_second=_steps_per_second(total_steps, wall_time_s),
        grad_norm_mean=0.0,
        grad_norm_final=0.0,
        update_norm_mean=0.0,
        update_norm_final=0.0,
    )


def evaluate_seed(
    genome: OptimizerGenome,
    task: ProxyTask,
    lr: float,
    seed: int,
    epochs: int,
    max_wall_time_s: float,
    device: str = "cpu",
) -> SeedMetrics:
    torch.manual_seed(seed)
    # Without these, two evaluations of the SAME genome/hyperparams/seed on
    # CUDA can produce measurably different val_acc (observed live: 0.114 vs
    # 0.079 for a byte-identical genome+hyperparams+seed=0, a ~44% relative
    # swing) -- `torch.manual_seed` alone only fixes weight init and the
    # (CPU-side, since `_fixed_subset_loaders` passes no `generator=`)
    # shuffling RNG; cuDNN's default conv/pooling backward algorithms are
    # independently non-deterministic on GPU regardless of the Python seed.
    # `warn_only=True` on `use_deterministic_algorithms` logs instead of
    # raising for the rare op with no deterministic CUDA kernel, so this
    # can't turn a previously-working genome into a crash.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = task.model_fn().to(device)
    optimizer = compile(genome, model.parameters(), lr=lr)
    loss_fn = task.loss_fn

    grad_norms: list[float] = []
    update_norms: list[float] = []
    epoch_to_target_loss: int | None = None
    wall_time_to_target_s: float | None = None
    last_val_acc, last_val_loss = 0.0, float("inf")
    if device.startswith("cuda"):
        # Drain any async work still queued from `.to(device)`/`compile()`
        # above so `start` marks the true beginning of training, not some
        # earlier point still hidden behind the CUDA queue. Every timing
        # checkpoint further down (`.item()` on grad_norm/update_norm each
        # step, on val loss/accuracy each epoch) already forces its own
        # implicit sync as a side effect of reading the value into Python,
        # so no additional `torch.cuda.synchronize()` calls are needed past
        # this one -- wall-clock reads never race ahead of the GPU work
        # they're meant to be timing.
        torch.cuda.synchronize()
    start = time.monotonic()
    diverged = False
    timed_out = False

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in task.train_loader:
            if time.monotonic() - start > max_wall_time_s:
                timed_out = True
                break

            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss_fn(model(x), y).backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")).item()
            pre_step = [p.detach().clone() for p in model.parameters()]
            optimizer.step()
            update_norm = torch.sqrt(
                sum(((p.detach() - pre) ** 2).sum() for p, pre in zip(model.parameters(), pre_step))
            ).item()

            if not (math.isfinite(grad_norm) and math.isfinite(update_norm)):
                diverged = True
                break
            grad_norms.append(grad_norm)
            update_norms.append(update_norm)

        if diverged or timed_out:
            break

        last_val_acc, last_val_loss = _val_metrics(model, task, device)
        if not math.isfinite(last_val_loss):
            diverged = True
            break
        if epoch_to_target_loss is None and last_val_loss <= task.target_val_loss:
            epoch_to_target_loss = epoch
            wall_time_to_target_s = time.monotonic() - start

    wall_time_s = time.monotonic() - start
    total_steps = len(grad_norms)  # a step only counts once it's fully completed, on either path
    if diverged:
        return _failure_metrics(seed, wall_time_s, total_steps, diverged=True, timed_out=False)
    if timed_out:
        return _failure_metrics(seed, wall_time_s, total_steps, diverged=False, timed_out=True)

    grad_mean, grad_final = _norm_stats(grad_norms)
    update_mean, update_final = _norm_stats(update_norms)
    return SeedMetrics(
        seed=seed,
        val_acc=last_val_acc,
        val_loss=last_val_loss,
        epoch_to_target_loss=epoch_to_target_loss,
        wall_time_to_target_s=wall_time_to_target_s,
        wall_time_s=wall_time_s,
        diverged=False,
        timed_out=False,
        total_steps=total_steps,
        steps_per_second=_steps_per_second(total_steps, wall_time_s),
        grad_norm_mean=grad_mean,
        grad_norm_final=grad_final,
        update_norm_mean=update_mean,
        update_norm_final=update_final,
    )


def evaluate(
    genome: OptimizerGenome,
    task: ProxyTask,
    lr: float,
    seeds: list[int],
    epochs: int,
    max_wall_time_s: float,
    device: str = "cpu",
) -> CandidateMetrics:
    per_seed = [
        evaluate_seed(genome, task, lr, seed, epochs, max_wall_time_s, device) for seed in seeds
    ]
    # Exact, not an estimate: `compiler.py`'s `CompiledOptimizer.step` allocates
    # exactly one `torch.zeros_like(p)` buffer per `state_defs` entry per
    # parameter (see its `state[name] = torch.zeros_like(p)`), so summing each
    # parameter's own `element_size()` reproduces that allocation precisely --
    # correct regardless of the model's actual dtype, unlike a hardcoded
    # float32-bytes-per-element assumption.
    num_state_tensors = len(genome.state_defs)
    optimizer_memory_bytes = num_state_tensors * sum(
        p.numel() * p.element_size() for p in task.model_fn().parameters()
    )
    return CandidateMetrics(
        per_seed=per_seed,
        optimizer_memory_bytes=optimizer_memory_bytes,
        num_state_tensors=num_state_tensors,
    )
