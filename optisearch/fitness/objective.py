"""Fitness: a weighted scalarization (used by tournament selection/elitism,
which just need a single comparable number) plus a Pareto-front ranking
utility (used for analysis / keeping a diverse archive) over the same two
underlying dimensions: performance, and reliability (divergence/timeout).

Deliberately just these two -- `time_to_target`, `memory`, and `complexity`
terms used to also compete in the sum, but `memory`'s raw-bytes weight
(tuned for a ~1M-param proxy task) silently came to dominate the score once
a 130M-param task was added (a single extra state buffer cost ~0.5 fitness,
dwarfing any realistic accuracy difference), and `variance` was always a
no-op under single-seed evaluation (`pstdev` of one value is 0). Reintroduce
a term only when it's actually being weighed by a real multi-seed/
scale-aware run, not by default -- see git history for the previous version
if one of these needs to come back."""

from __future__ import annotations

import dataclasses
import statistics

from optisearch.fitness.evaluator import CandidateMetrics


@dataclasses.dataclass(frozen=True)
class ObjectiveWeights:
    performance: float = 1.0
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
    two can never quietly drift to score/rank different things."""

    has_successes: bool
    performance: float
    diverged_fraction: float
    timeout_fraction: float


def _compute_components(metrics: CandidateMetrics) -> _Components:
    diverged_fraction = sum(1 for s in metrics.per_seed if s.diverged) / len(metrics.per_seed)
    timeout_fraction = sum(1 for s in metrics.per_seed if s.timed_out) / len(metrics.per_seed)

    finite_seeds = [s for s in metrics.per_seed if not s.diverged and not s.timed_out]
    if not finite_seeds:
        return _Components(False, 0.0, diverged_fraction, timeout_fraction)

    performance = _mean([s.val_acc for s in finite_seeds])
    return _Components(True, performance, diverged_fraction, timeout_fraction)


def scalarize(
    metrics: CandidateMetrics, program_node_count: int, weights: ObjectiveWeights = DEFAULT_WEIGHTS
) -> float:
    """Higher is better. A candidate with no successful (non-diverged,
    non-timed-out) seeds gets `-inf`; otherwise failed seeds are excluded
    from the accuracy term but still cost a proportional penalty, so
    "diverges on 1 of 3 seeds" ranks worse than "stable on all 3" even when
    the surviving seeds looked good. Divergence (NaN/Inf) and timeout
    (numerically fine but slow) are penalized separately -- see
    `ObjectiveWeights.diverged_penalty` / `.timeout_penalty` -- so a slow but
    stable candidate isn't scored as if it had blown up. `program_node_count`
    is accepted but unweighed here -- kept in the signature so callers/tests
    don't need a separate no-complexity code path; see the module docstring
    for why complexity/memory/time-to-target aren't scored by default."""
    c = _compute_components(metrics)
    if not c.has_successes:
        return float("-inf")

    return (
        weights.performance * c.performance
        - weights.diverged_penalty * c.diverged_fraction
        - weights.timeout_penalty * c.timeout_fraction
    )


def objective_vector(metrics: CandidateMetrics, program_node_count: int) -> tuple[float, ...]:
    """`(performance, -diverged_fraction, -timeout_fraction)` -- every entry
    oriented so "higher is better", which makes Pareto dominance a plain
    elementwise comparison. Deliberately the SAME dimensions `scalarize`
    scores (via the shared `_compute_components`), not a narrower or wider
    subset of them -- a Pareto front computed over different objectives than
    the scalar fitness would rank differently from what selection actually
    optimizes for."""
    c = _compute_components(metrics)
    if not c.has_successes:
        return (float("-inf"),) * 3
    return (c.performance, -c.diverged_fraction, -c.timeout_fraction)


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
