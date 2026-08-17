"""Parallel candidate evaluation across a process pool.

Training one candidate is small: a tiny model (a few hundred KB of VRAM
observed in practice, out of a 12GB GPU) plus a DSL tree of ~10 primitive
nodes interpreted node-by-node in pure Python for every optimizer step.
Most of the wall-clock cost is that Python-level interpretation and
per-batch dispatch overhead, not raw GPU FLOPs -- so running candidates one
at a time doesn't come close to saturating either the GPU or the CPU.
`evaluate()` itself doesn't get faster; what changes is running several
candidates' training loops CONCURRENTLY.

Threads don't help here: PyTorch releases the GIL around individual CUDA
kernel launches, but the DSL's own tree-walk between those launches is
pure Python and stays GIL-bound, so multiple threads would mostly just
take turns. A `ProcessPoolExecutor` sidesteps the GIL entirely -- each
worker is a separate OS process with its own interpreter (and, on request,
its own CUDA context on the same physical GPU; concurrent CUDA contexts
from separate processes are a normal, supported thing, time-sliced by the
driver).

Two things this module exists specifically to handle:

1. `ProxyTask` isn't reliably picklable across a process boundary -- several
   factories in `fitness/tasks.py` close over a lambda `model_fn`, and
   lambdas can't be pickled by the stdlib `pickle` module `multiprocessing`
   uses. Workers are handed a `(task_type, task_kwargs)` pair instead (both
   plain strings/dicts, always picklable) and build their OWN local
   `ProxyTask` ONCE via `_worker_init`, reused for every genome that worker
   evaluates for the rest of the run -- not rebuilt per genome. `OptimizerGenome`
   and `CandidateMetrics` themselves ARE plain picklable dataclasses (no
   lambdas/closures anywhere in the DSL), so those cross the boundary with
   no custom serialization at all.

2. CUDA + the default `fork()` start method is a well-known bad
   combination: forking a process that already has a CUDA context
   initialized corrupts the child's context ("Cannot re-initialize CUDA in
   forked subprocess"). This module always uses the `spawn` start method
   (a fresh interpreter per worker) instead of relying on the platform
   default (`fork` on Linux), which is what makes `device="cuda"` safe here.
   The cost is a slower one-time worker startup (spawn re-imports `torch`
   etc. per worker) -- amortized across the whole run, since the pool is
   created once and reused for every generation, not recreated per genome.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from optisearch.dsl.genome import OptimizerGenome
from optisearch.fitness.evaluator import CandidateMetrics, evaluate
from optisearch.fitness.tasks import TASK_FACTORIES, ProxyTask

_worker_task: ProxyTask | None = None


def _worker_init(task_type: str, task_kwargs: dict) -> None:
    global _worker_task
    _worker_task = TASK_FACTORIES[task_type](**task_kwargs)


def _worker_evaluate(
    genome: OptimizerGenome, lr: float, seeds: list[int], epochs: int, max_wall_time_s: float, device: str
) -> CandidateMetrics:
    assert _worker_task is not None, "ParallelEvaluator worker used before _worker_init ran"
    return evaluate(genome, _worker_task, lr, seeds, epochs, max_wall_time_s, device)


class ParallelEvaluator:
    """`evaluate_all` returns metrics in the SAME order as the input
    genomes, regardless of which worker finishes first or in what order --
    callers (and telemetry) never need to know evaluation happened out of
    order. Must be `close()`d when done (releases the worker processes);
    `EvolutionLoop` does this in a `finally` block."""

    def __init__(self, task_type: str, task_kwargs: dict, num_workers: int):
        self._pool = ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(task_type, task_kwargs),
        )

    def evaluate_all(
        self,
        genomes: list[OptimizerGenome],
        lr: float,
        seeds: list[int],
        epochs: int,
        max_wall_time_s: float,
        device: str,
    ) -> list[CandidateMetrics]:
        futures = [
            self._pool.submit(_worker_evaluate, genome, lr, seeds, epochs, max_wall_time_s, device)
            for genome in genomes
        ]
        return [f.result() for f in futures]

    def close(self) -> None:
        self._pool.shutdown(wait=True)
