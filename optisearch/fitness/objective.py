"""Multi-objective fitness: a weighted scalarization (used by tournament
selection/elitism, which just need a single comparable number) plus a
Pareto-front ranking utility (used for analysis / keeping a diverse archive)
over the same underlying dimensions: performance, time-to-target-loss,
optimizer memory footprint, cross-seed variance, and program complexity.
"""

from __future__ import annotations

import dataclasses
import statistics

from optisearch.fitness.evaluator import CandidateMetrics


@dataclasses.dataclass(frozen=True)
class ObjectiveWeights:
    performance: float = 1.0
    time_to_target: float = 0.1
    memory: float = 1e-9  # optimizer_memory_bytes is O(1e5-1e7); scale down
    variance: float = 0.5
    complexity: float = 0.01
    diverged_penalty: float = 10.0
    # Deliberately softer than diverged_penalty: a timed-out candidate is
    # numerically healthy but slow, which is a much smaller failure than
    # producing NaN/Inf. See SeedMetrics.diverged/.timed_out.
    timeout_penalty: float = 5.0


DEFAULT_WEIGHTS = ObjectiveWeights()


def _mean(values: list[float], default: float = 0.0) -> float:
    return statistics.fmean(values) if values else default


@dataclasses.dataclass(frozen=True)
class _Components:
    """Shared raw ingredients for both `scalarize` (weighted sum) and
    `objective_vector` (Pareto dimensions) -- kept as one computation so the
    two can never quietly drift to score/rank different things, the way
    `objective_vector` used to omit time-to-target and the diverged/timeout
    fractions that `scalarize` already accounted for."""

    has_successes: bool
    performance: float
    variance: float
    time_term: float
    diverged_fraction: float
    timeout_fraction: float


def _compute_components(metrics: CandidateMetrics) -> _Components:
    diverged_fraction = sum(1 for s in metrics.per_seed if s.diverged) / len(metrics.per_seed)
    timeout_fraction = sum(1 for s in metrics.per_seed if s.timed_out) / len(metrics.per_seed)

    finite_seeds = [s for s in metrics.per_seed if not s.diverged and not s.timed_out]
    if not finite_seeds:
        return _Components(False, 0.0, 0.0, 0.0, diverged_fraction, timeout_fraction)

    accuracies = [s.val_acc for s in finite_seeds]
    performance = _mean(accuracies)
    variance = statistics.pstdev(accuracies) if len(accuracies) > 1 else 0.0

    # Real wall-clock time to reach the target loss, not the epoch number --
    # an epoch count alone can't distinguish "reached the target in the same
    # epoch but 10x slower per step" from a genuinely faster candidate. A
    # finite (non-diverged, non-timed-out) seed that simply never reached
    # the target loss within `epochs` scores 0 here, not "excluded" --
    # excluding it would let a candidate that only hits the target on 1 of
    # 10 seeds get the same time bonus as one that hits it on 10 of 10,
    # since neither `diverged_fraction` nor `timeout_fraction` covers
    # "ran to completion without ever reaching the target".
    time_term = _mean(
        [
            1.0 / max(s.wall_time_to_target_s, 1e-6) if s.wall_time_to_target_s is not None else 0.0
            for s in finite_seeds
        ]
    )

    return _Components(True, performance, variance, time_term, diverged_fraction, timeout_fraction)


def scalarize(
    metrics: CandidateMetrics, program_node_count: int, weights: ObjectiveWeights = DEFAULT_WEIGHTS
) -> float:
    """Higher is better. A candidate with no successful (non-diverged,
    non-timed-out) seeds gets `-inf`; otherwise failed seeds are excluded
    from the accuracy/variance terms but still cost a proportional penalty,
    so "diverges on 1 of 3 seeds" ranks worse than "stable on all 3" even
    when the surviving seeds looked good. Divergence (NaN/Inf) and timeout
    (numerically fine but slow) are penalized separately -- see
    `ObjectiveWeights.diverged_penalty` / `.timeout_penalty` -- so a slow but
    stable candidate isn't scored as if it had blown up."""
    c = _compute_components(metrics)
    if not c.has_successes:
        return float("-inf")

    return (
        weights.performance * c.performance
        + weights.time_to_target * c.time_term
        - weights.memory * metrics.optimizer_memory_bytes
        - weights.variance * c.variance
        - weights.complexity * program_node_count
        - weights.diverged_penalty * c.diverged_fraction
        - weights.timeout_penalty * c.timeout_fraction
    )


def objective_vector(metrics: CandidateMetrics, program_node_count: int) -> tuple[float, ...]:
    """`(performance, -memory, -variance, -complexity, time_term,
    -diverged_fraction, -timeout_fraction)` -- every entry oriented so
    "higher is better", which makes Pareto dominance a plain elementwise
    comparison. Deliberately the SAME dimensions `scalarize` scores (via the
    shared `_compute_components`), not a narrower subset of them -- a
    Pareto front computed over fewer objectives than the scalar fitness
    would rank differently from what selection actually optimizes for."""
    c = _compute_components(metrics)
    if not c.has_successes:
        return (float("-inf"),) * 7
    return (
        c.performance,
        -float(metrics.optimizer_memory_bytes),
        -c.variance,
        -float(program_node_count),
        c.time_term,
        -c.diverged_fraction,
        -c.timeout_fraction,
    )


def _dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    at_least_as_good = all(x >= y for x, y in zip(a, b))
    strictly_better = any(x > y for x, y in zip(a, b))
    return at_least_as_good and strictly_better


def pareto_rank(objective_vectors: list[tuple[float, ...]]) -> list[int]:
    """Standard non-dominated sorting: rank 0 is the Pareto-optimal front,
    rank 1 is the front after removing rank-0 members, etc."""
    n = len(objective_vectors)
    remaining = set(range(n))
    ranks = [0] * n
    current_rank = 0
    while remaining:
        front = {
            i
            for i in remaining
            if not any(_dominates(objective_vectors[j], objective_vectors[i]) for j in remaining if j != i)
        }
        for i in front:
            ranks[i] = current_rank
        remaining -= front
        current_rank += 1
    return ranks
