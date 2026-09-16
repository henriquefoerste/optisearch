"""Population initialization: known-optimizer seeds + genomes randomly
sampled from a small primitive grammar.

Randomly sampled genomes all share one fixed hyperparameter-key namespace
(`STANDARD_HYPERPARAMS`) so that any `Const`/`Rsqrt`/`ClipNorm`/`Lerp`/
`BiasCorrect`/`Pow`/`DebiasWeight`/`Rectify`/`BlockRMS`/`BlockMask`/
`BlockCosSim` key reference is valid by construction -- mutation only ever
perturbs the *values* in that shared namespace, never introduces new keys.
Hand-encoded seed genomes
(`library/known_optimizers.py`) intentionally use their own smaller,
optimizer-specific hyperparameter sets; crossing a random genome's subtree
into a seed can therefore reference a missing key, which is an expected,
valid failure mode handled by `validate.py` + `evolution/loop.py`'s
validate-and-retry contract, not by this module.

Every `dsl/nodes.py` primitive is reachable from this grammar (`sample_leaf`
covers every 0-Node-child primitive -- including the "keyed leaves"
`DebiasWeight`/`Rectify`, which take hyperparameter keys but no Node operand
-- `sample_unary`/`sample_ternary` cover every 1- and 3-Node-child
primitive, `sample_binary` covers every 2-Node-child one); a primitive that
only ever appears via a seed genome (never freshly synthesized, and only
reachable via crossover/mutation targeting an *existing* instance of it) is
a gap worth closing here, not a deliberate restriction.
"""

from __future__ import annotations

import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import (
    LR,
    Abs,
    Add,
    BiasCorrect,
    BlockCosSim,
    BlockMask,
    BlockRMS,
    Centralize,
    Clamp,
    ClipNorm,
    ColMean,
    ColRMS,
    Const,
    DebiasWeight,
    Diag,
    Div,
    Grad,
    Lerp,
    Max,
    Mean,
    Min,
    Mul,
    Neg,
    Node,
    Norm,
    Outer,
    Param,
    Pow,
    Rectify,
    RowMean,
    RowRMS,
    Rsqrt,
    Sigmoid,
    Sign,
    Sqrt,
    Square,
    StateRef,
    StepValue,
    Sub,
    Transpose,
)
from optisearch.dsl.validate import DEFAULT_DRY_RUN_LR, DEFAULT_DRY_RUN_STEPS, validate_genome
from optisearch.library import known_optimizers as lib

STANDARD_HYPERPARAMS: dict[str, float] = {
    "beta1": 0.9,
    "beta2": 0.999,
    "mu": 0.9,
    "eps": 1e-8,
    "one": 1.0,
    "max_norm": 1.0,
    "weight_decay": 0.0,
    "exponent": 1.0,  # Pow's exponent -- starts at identity (x**1 == x)
    "threshold": 5.0,  # Rectify's n_sma_threshold, RAdam's paper default
    "block_size": 16.0,  # BlockRMS/BlockMask/BlockCosSim's tile size (MAGMA-style default)
    "block_mask_threshold": 0.0,  # BlockMask's RMS cutoff -- starts at identity (rms >= 0 always keeps every block)
}

STATE_POOL = ("m", "v")
WEIGHT_DECAY_MODES = ("none", "coupled", "decoupled")

_UNARY_SIMPLE = (
    Sign,
    Abs,
    Sqrt,
    Square,
    Neg,
    Centralize,
    Norm,
    Mean,
    Sigmoid,
    Transpose,
    Diag,
    RowMean,
    ColMean,
    RowRMS,
    ColRMS,
)
# Each entry is `(node_class, keys)`, `keys` a tuple of hyperparameter-key
# field values passed positionally BEFORE the single Node child (matching
# every keyed-unary primitive's own field order, e.g. `Rsqrt(eps_key, x)`,
# `BlockMask(threshold_key, block_size_key, x)`) -- `sample_unary` below
# unpacks `keys` with `cls(*keys, child)`, so a node needing more than one
# hyperparameter key (like `BlockMask`) slots in the same way a
# single-key one does.
_UNARY_KEYED = (
    (Rsqrt, ("eps",)),
    (ClipNorm, ("max_norm",)),
    (BiasCorrect, ("beta1",)),
    (Pow, ("exponent",)),
    (BlockRMS, ("block_size",)),
    (BlockMask, ("block_mask_threshold", "block_size")),
)
_BINARY_SIMPLE = (Add, Sub, Mul, Div, Max, Min, Outer)
_BETA_KEYS = ("beta1", "beta2", "mu")


def sample_leaf(rng: random.Random, state_names) -> Node:
    options: list[Node] = [Grad(), Param(), LR(), StepValue()]
    options += [StateRef(name) for name in state_names]
    options += [Const(key) for key in STANDARD_HYPERPARAMS]
    # "Keyed leaves": no Node-typed operand, but not a bare value lookup
    # either -- both compute a step/beta-dependent scalar. `children()`
    # reports arity 0 for these too (only Node-typed fields count), so
    # `_swap_same_arity` in evolution/mutation.py already treats them as
    # same-arity swap targets for one another and for Grad/StateRef/Const;
    # this is what lets them be freshly SYNTHESIZED as well, not just
    # survive as a mutation target once already present from a seed genome.
    options += [DebiasWeight(key) for key in _BETA_KEYS]
    options += [Rectify(key, "threshold") for key in _BETA_KEYS]
    return rng.choice(options)


def sample_unary(rng: random.Random, child: Node) -> Node:
    if rng.random() < 0.6:
        return rng.choice(_UNARY_SIMPLE)(child)
    cls, keys = rng.choice(_UNARY_KEYED)
    return cls(*keys, child)


def sample_binary(rng: random.Random, a: Node, b: Node) -> Node:
    roll = rng.random()
    if roll < 0.7:
        return rng.choice(_BINARY_SIMPLE)(a, b)
    # Keeps the original 70/30 simple/keyed split, subdividing the 30%
    # keyed share between the two keyed-binary primitives (Lerp, the
    # original one; BlockCosSim, added alongside the other block-ops
    # primitives) rather than giving BlockCosSim equal weight with the
    # 6-way _BINARY_SIMPLE pool.
    if roll < 0.91:
        return Lerp(rng.choice(_BETA_KEYS), a, b)
    return BlockCosSim("block_size", a, b)


def sample_ternary(rng: random.Random, x: Node, lo: Node, hi: Node) -> Node:
    """`Clamp` is currently the only 3-ary primitive, so there's no `rng`
    choice to make yet -- this exists (rather than inlining `Clamp(...)` at
    the one call site) so `_swap_same_arity` in `evolution/mutation.py` has
    a uniform `sample_leaf`/`sample_unary`/`sample_binary`/`sample_ternary`
    family to dispatch on by arity, the same way a second ternary primitive
    would slot in here later without `mutation.py` changing at all."""
    return Clamp(x, lo, hi)


def random_tree(rng: random.Random, state_names, max_depth: int) -> Node:
    if max_depth <= 1:
        return sample_leaf(rng, state_names)
    roll = rng.random()
    if roll < 0.35:
        return sample_leaf(rng, state_names)
    # Ternary (Clamp) needs 3 full subtrees, not 2 -- kept a minority share
    # (10%, carved out of what would otherwise be the unary share) and
    # gated on having depth budget left for all three children, so it
    # doesn't dominate tree size/blow past max_depth the way giving it
    # equal weight with unary/binary would.
    if max_depth > 2 and roll < 0.45:
        return sample_ternary(
            rng,
            random_tree(rng, state_names, max_depth - 1),
            random_tree(rng, state_names, max_depth - 1),
            random_tree(rng, state_names, max_depth - 1),
        )
    if roll < 0.675:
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
    rng: random.Random,
    max_depth: int = 4,
    max_attempts: int = 20,
    name: str = "random",
    lr: float = DEFAULT_DRY_RUN_LR,
    dry_run_steps: int = DEFAULT_DRY_RUN_STEPS,
) -> OptimizerGenome | None:
    """A freshly random, validated genome, or `None` if `max_attempts` all
    failed validation. Used both to fill out `init_population` and (see
    `evolution/loop.py`'s `immigrant_count`) to inject brand-new structure
    into later generations, not just generation 0. `lr` should be the
    experiment's actual learning rate (see `validate_genome`'s docstring) --
    otherwise a candidate that's only numerically stable at lr=0.01 could
    pass here and still diverge the moment the fitness evaluator trains it
    at the experiment's real, possibly very different, learning rate.
    `dry_run_steps` should likewise be at least the experiment's real
    per-candidate training step count when that's affordable -- the default
    5 steps only catches the crudest, most immediate divergence; a session's
    empirical check on this task's own search space found ~3% of genomes
    that pass at 5 steps still blow up somewhere before step 500 against the
    same synthetic gradient sequence (see `tier2_llama_pretrain_search.yaml`
    for a real per-candidate step count and its `dry_run_steps` setting)."""
    for i in range(max_attempts):
        genome = random_genome(rng, name=f"{name}-{i}", max_depth=max_depth)
        if validate_genome(genome, lr=lr, dry_run_steps=dry_run_steps):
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
    rng: random.Random,
    size: int,
    max_depth: int = 4,
    max_attempts: int = 20,
    lr: float = DEFAULT_DRY_RUN_LR,
    dry_run_steps: int = DEFAULT_DRY_RUN_STEPS,
) -> list[OptimizerGenome]:
    seeds = seed_genomes()
    initial_seeds = seeds if size >= len(seeds) else rng.sample(seeds, k=size)
    population = [g.clone() for g in initial_seeds]
    while len(population) < size:
        genome = sample_random_genome(rng, max_depth, max_attempts, name="random", lr=lr, dry_run_steps=dry_run_steps)
        population.append(genome if genome is not None else rng.choice(seeds).clone())
    return population[:size]
