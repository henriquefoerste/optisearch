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
    """The `n` fittest genomes, highest fitness first -- deduplicated by
    STRUCTURAL architecture (`OptimizerGenome.structural_fingerprint()`,
    hyperparameter values ignored) so a converged population doesn't hand
    `n` near-copies of the same architecture back to itself as "elites"
    every generation, the way a raw top-`n` would (see
    `RandomCrossover`'s docstring for how that specific monoculture
    compounds: crossing two same-architecture parents degrades into
    self-nesting bloat, not genuine recombination). May return FEWER than
    `n` if the scored population doesn't contain `n` distinct
    architectures -- deliberately not backfilled with a second-best
    instance of an architecture already kept, since that's exactly the
    near-copy this function exists to avoid; `_next_generation`'s own
    immigrant/offspring fill-up already covers whatever's left of
    `population_size`, so a smaller elite set here just means more of the
    next generation comes from fresh exploration instead of clones -- a
    reasonable trade, not a bug."""
    ranked = sorted(scored, key=lambda pair: pair[1], reverse=True)
    seen: set[str] = set()
    result: list[OptimizerGenome] = []
    for genome, _fitness in ranked:
        fp = genome.structural_fingerprint()
        if fp in seen:
            continue
        seen.add(fp)
        result.append(genome)
        if len(result) == n:
            break
    return result
