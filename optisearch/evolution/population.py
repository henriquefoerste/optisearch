"""Population initialization: known-optimizer seeds + genomes randomly
sampled from a small primitive grammar.

Randomly sampled genomes all share one fixed hyperparameter-key namespace
(`STANDARD_HYPERPARAMS`) so that any `Const`/`Rsqrt`/`ClipNorm`/`Lerp`/
`BiasCorrect` key reference is valid by construction -- mutation only ever
perturbs the *values* in that shared namespace, never introduces new keys.
Hand-encoded seed genomes (`library/known_optimizers.py`) intentionally use
their own smaller, optimizer-specific hyperparameter sets; crossing a random
genome's subtree into a seed can therefore reference a missing key, which is
an expected, valid failure mode handled by `validate.py` + `evolution/loop.py`'s
validate-and-retry contract, not by this module.
"""

from __future__ import annotations

import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import (
    Abs,
    Add,
    BiasCorrect,
    Centralize,
    ClipNorm,
    Const,
    Div,
    Grad,
    Lerp,
    Max,
    Mul,
    Neg,
    Node,
    Rsqrt,
    Sign,
    Sqrt,
    Square,
    StateRef,
    Sub,
)
from optisearch.dsl.validate import validate_genome
from optisearch.library import known_optimizers as lib

STANDARD_HYPERPARAMS: dict[str, float] = {
    "beta1": 0.9,
    "beta2": 0.999,
    "mu": 0.9,
    "eps": 1e-8,
    "one": 1.0,
    "max_norm": 1.0,
    "weight_decay": 0.0,
}

STATE_POOL = ("m", "v")
WEIGHT_DECAY_MODES = ("none", "coupled", "decoupled")

_UNARY_SIMPLE = (Sign, Abs, Sqrt, Square, Neg, Centralize)
_UNARY_KEYED = ((Rsqrt, "eps"), (ClipNorm, "max_norm"), (BiasCorrect, "beta1"))
_BINARY_SIMPLE = (Add, Sub, Mul, Div, Max)
_BETA_KEYS = ("beta1", "beta2", "mu")


def sample_leaf(rng: random.Random, state_names) -> Node:
    options: list[Node] = [Grad()]
    options += [StateRef(name) for name in state_names]
    options += [Const(key) for key in STANDARD_HYPERPARAMS]
    return rng.choice(options)


def sample_unary(rng: random.Random, child: Node) -> Node:
    if rng.random() < 0.6:
        return rng.choice(_UNARY_SIMPLE)(child)
    cls, key = rng.choice(_UNARY_KEYED)
    return cls(key, child)


def sample_binary(rng: random.Random, a: Node, b: Node) -> Node:
    if rng.random() < 0.7:
        return rng.choice(_BINARY_SIMPLE)(a, b)
    return Lerp(rng.choice(_BETA_KEYS), a, b)


def random_tree(rng: random.Random, state_names, max_depth: int) -> Node:
    if max_depth <= 1 or rng.random() < 0.35:
        return sample_leaf(rng, state_names)
    if rng.random() < 0.5:
        return sample_unary(rng, random_tree(rng, state_names, max_depth - 1))
    return sample_binary(
        rng,
        random_tree(rng, state_names, max_depth - 1),
        random_tree(rng, state_names, max_depth - 1),
    )


def random_genome(rng: random.Random, name: str = "random", max_depth: int = 4) -> OptimizerGenome:
    active_states = [s for s in STATE_POOL if rng.random() < 0.7] or [rng.choice(STATE_POOL)]
    state_defs = {s: random_tree(rng, active_states, max_depth) for s in active_states}
    return OptimizerGenome(
        name=name,
        state_defs=state_defs,
        direction_expr=random_tree(rng, active_states, max_depth),
        scale_expr=random_tree(rng, active_states, max_depth),
        hyperparams=dict(STANDARD_HYPERPARAMS),
        weight_decay_mode=rng.choice(WEIGHT_DECAY_MODES),
        cautious=rng.random() < 0.2,
    )


def sample_random_genome(
    rng: random.Random, max_depth: int = 4, max_attempts: int = 20, name: str = "random"
) -> OptimizerGenome | None:
    """A freshly random, validated genome, or `None` if `max_attempts` all
    failed validation. Used both to fill out `init_population` and (see
    `evolution/loop.py`'s `immigrant_count`) to inject brand-new structure
    into later generations, not just generation 0."""
    for i in range(max_attempts):
        genome = random_genome(rng, name=f"{name}-{i}", max_depth=max_depth)
        if validate_genome(genome):
            return genome
    return None


def seed_genomes() -> list[OptimizerGenome]:
    """Every factory in `library.ALL_FACTORIES`, called with its defaults,
    plus the Nesterov variant of `sgd_momentum` -- so a new optimizer added
    to the library automatically becomes a seed without touching this
    function."""
    genomes = [factory() for factory in lib.ALL_FACTORIES.values()]
    genomes.append(lib.sgd_momentum(nesterov=True))
    return genomes


def init_population(
    rng: random.Random, size: int, max_depth: int = 4, max_attempts: int = 20
) -> list[OptimizerGenome]:
    seeds = seed_genomes()
    initial_seeds = seeds if size >= len(seeds) else rng.sample(seeds, k=size)
    population = [g.clone() for g in initial_seeds]
    while len(population) < size:
        genome = sample_random_genome(rng, max_depth, max_attempts, name="random")
        population.append(genome if genome is not None else rng.choice(seeds).clone())
    return population[:size]
