"""Selection: pure functions over `(genome, fitness)` pairs. No DSL
dependency, so these are trivial to test/reason about independently of the
compiler or fitness evaluator."""

from __future__ import annotations

import random

from optisearch.dsl.genome import OptimizerGenome

Scored = tuple[OptimizerGenome, float]


def tournament_select(scored: list[Scored], rng: random.Random, k: int = 3) -> OptimizerGenome:
    """Sample `k` candidates uniformly at random (without replacement) and
    return the fittest of them."""
    contenders = rng.sample(scored, k=min(k, len(scored)))
    return max(contenders, key=lambda pair: pair[1])[0]


def elites(scored: list[Scored], n: int) -> list[OptimizerGenome]:
    """The `n` fittest genomes, highest fitness first."""
    ranked = sorted(scored, key=lambda pair: pair[1], reverse=True)
    return [genome for genome, _ in ranked[:n]]
