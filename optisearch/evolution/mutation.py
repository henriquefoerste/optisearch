"""Mutation operators.

`MutationOperator` is the extension point a future LLM-driven operator
plugs into: `loop.py` only ever depends on this ABC (constructed via
dependency injection / a dotted import path from YAML), never on
`RandomMutation` directly, so an `LLMMutationOperator` satisfying the same
signature (using `context` -- currently unused here) drops in with zero
changes to `loop.py`.
"""

from __future__ import annotations

import abc
import math
import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Node
from optisearch.evolution._tree_ops import count_nodes, node_depth_at_index, replace_nth_node
from optisearch.evolution.population import (
    WEIGHT_DECAY_MODES,
    random_tree,
    sample_binary,
    sample_leaf,
    sample_ternary,
    sample_unary,
)

_BETA_LIKE_KEYS = {"beta1", "beta2", "mu"}
# Depth budget for structural mutation when the caller doesn't supply
# `context={"max_genome_depth": ...}` (e.g. existing tests calling
# `RandomMutation().mutate(genome, rng)` directly) -- matches
# `evolution/population.py`'s own `max_depth=4` default for the same
# random-tree-generation grammar `_mutate_grow` draws from.
_DEFAULT_MAX_DEPTH = 4


class MutationOperator(abc.ABC):
    @abc.abstractmethod
    def mutate(
        self, genome: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        ...


def _swap_same_arity(node, rng: random.Random, state_names) -> Node:
    children = node.children()
    arity = len(children)
    if arity == 0:
        return sample_leaf(rng, state_names)
    if arity == 1:
        return sample_unary(rng, children[0])
    if arity == 2:
        a, b = children
        return sample_binary(rng, a, b)
    if arity == 3:
        x, lo, hi = children
        return sample_ternary(rng, x, lo, hi)
    # A node type with no matching sample_* helper (e.g. a new 4+-ary
    # primitive added to dsl/nodes.py without a matching sampler here) would
    # otherwise crash the whole evolutionary loop uncaught -- see the
    # `Clamp` (arity 3) bug this replaced: `_mutate_structure` picks nodes
    # uniformly at random, including ones already inherited from a seed
    # genome (adabound/stable_adamw both contain a Clamp), so this path is
    # reachable in production, not just synthetic tests.
    raise ValueError(
        f"_swap_same_arity has no sampler for arity {arity} ({type(node).__name__!r}) -- "
        "add a sample_* helper for it in evolution/population.py"
    )


def _tree_slot_names(genome: OptimizerGenome) -> list[str]:
    return [*genome.state_defs.keys(), "direction", "scale"]


def _get_tree(genome: OptimizerGenome, slot: str):
    if slot == "direction":
        return genome.direction_expr
    if slot == "scale":
        return genome.scale_expr
    return genome.state_defs[slot]


def _set_tree(genome: OptimizerGenome, slot: str, new_root) -> None:
    if slot == "direction":
        genome.direction_expr = new_root
    elif slot == "scale":
        genome.scale_expr = new_root
    else:
        genome.state_defs[slot] = new_root


def _mutate_structure(genome: OptimizerGenome, rng: random.Random, max_depth: int) -> OptimizerGenome:
    # `max_depth` is unused here (kept only so every entry in `RandomMutation._KINDS`
    # shares one call signature) -- same-arity swap never grows the tree, so it
    # can't exceed whatever depth the tree already had.
    slot = rng.choice(_tree_slot_names(genome))
    root = _get_tree(genome, slot)
    state_names = list(genome.state_defs.keys())
    idx = rng.randrange(count_nodes(root))
    new_root = replace_nth_node(root, idx, [0], lambda n: _swap_same_arity(n, rng, state_names))
    _set_tree(genome, slot, new_root)
    return genome


def _mutate_grow(genome: OptimizerGenome, rng: random.Random, max_depth: int) -> OptimizerGenome:
    """Subtree mutation: replaces the ENTIRE subtree at a random position
    with a freshly generated one (`population.py::random_tree`), unlike
    `_mutate_structure`'s same-arity swap which only ever changes which
    operator sits at a position while reusing its existing children. The
    replacement's depth budget is `max_depth` minus however deep that
    position already sits (via `node_depth_at_index`) -- `max_depth` bounds
    the WHOLE tree, not each subtree independently. The result can have a
    different arity/size than what it replaced: a `Sign(x)` can become a
    `Clamp(x, lo, hi)` here (structural mutation alone never introduces a
    new primitive type onto an existing position, only subtree mutation
    does), or a large subtree can collapse to a single leaf. Nothing here
    caps how much a tree can grow beyond `max_depth`; that's left to
    selection -- `fitness/objective.py`'s complexity penalty, the wall-time
    timeout in `fitness/evaluator.py` (bigger trees mean more per-step
    Python-level interpretation, see `fitness/parallel.py`'s docstring),
    and `validate.py`'s hard depth ceiling all already exist to prune
    whatever doesn't earn its cost."""
    slot = rng.choice(_tree_slot_names(genome))
    root = _get_tree(genome, slot)
    state_names = list(genome.state_defs.keys())
    idx = rng.randrange(count_nodes(root))
    depth_at_target = node_depth_at_index(root, idx)
    remaining_depth = max(1, max_depth - depth_at_target)
    new_root = replace_nth_node(root, idx, [0], lambda _n: random_tree(rng, state_names, remaining_depth))
    _set_tree(genome, slot, new_root)
    return genome


_ZERO_ESCAPE_BOUND = 1e-9
_ZERO_ESCAPE_RANGE = (1e-6, 1.0)


def _mutate_hyperparam(genome: OptimizerGenome, rng: random.Random, max_depth: int) -> OptimizerGenome:
    if not genome.hyperparams:
        return genome
    # Every randomly sampled genome carries the full
    # `population.py::STANDARD_HYPERPARAMS` namespace regardless of which
    # keys its tree actually reaches (e.g. `threshold` sitting there with
    # no `Rectify` node anywhere) -- picking uniformly among ALL of
    # `hyperparams` mostly picks a key nothing reads, silently returning a
    # phenotypically-identical "mutant". Restrict to keys that can actually
    # change compiled behavior; fall back to the full set only if somehow
    # none are used (still better than crashing on an empty choice).
    # `sorted`, not a bare `list(...)` -- `used_hyperparam_keys()` returns a
    # `set`, whose iteration order depends on the process's PYTHONHASHSEED
    # (randomized per-process by default), so `rng.choice(list(a_set))`
    # silently picked a DIFFERENT key for the same `rng` state depending on
    # which process ran it -- a fixed integer seed stopped actually being
    # reproducible across runs. Sorting fixes the candidate order (still a
    # uniform `rng.choice` over the same membership, so the mutation's
    # DISTRIBUTION is unchanged) at zero cost -- this codebase already
    # treats determinism as worth paying for (see `fitness/evaluator.py`'s
    # CUDA-determinism settings).
    candidates = sorted(genome.used_hyperparam_keys()) or sorted(genome.hyperparams.keys())
    key = rng.choice(candidates)
    current = genome.hyperparams[key]
    if key in _BETA_LIKE_KEYS:
        value = min(max(current * math.exp(rng.gauss(0.0, 0.3)), 1e-3), 0.9999)
    elif abs(current) <= _ZERO_ESCAPE_BOUND:
        # A multiplicative step can never move a value away from exactly 0
        # (0 * factor == 0 for any factor) -- the old `max(value, 1e-12)`
        # floor turned this into a hard pin at exactly 1e-12 after the
        # first mutation, from which a zero-drift log-normal random walk
        # would need dozens of successive favorable draws to reach a scale
        # that matters (e.g. weight_decay ~1e-4..1e-2, which starts at 0.0
        # for every randomly sampled genome -- see
        # `population.py::STANDARD_HYPERPARAMS`). Jump straight to a fresh
        # log-uniform value instead, so a parameter that legitimately
        # starts at 0 is actually reachable by search, not just
        # theoretically mutable.
        lo, hi = _ZERO_ESCAPE_RANGE
        value = math.exp(rng.uniform(math.log(lo), math.log(hi)))
    else:
        value = max(current * math.exp(rng.gauss(0.0, 0.3)), 1e-12)
    genome.hyperparams[key] = value
    return genome


def _mutate_weight_decay_mode(genome: OptimizerGenome, rng: random.Random, max_depth: int) -> OptimizerGenome:
    choices = [m for m in WEIGHT_DECAY_MODES if m != genome.weight_decay_mode]
    genome.weight_decay_mode = rng.choice(choices)
    return genome


def _mutate_cautious(genome: OptimizerGenome, rng: random.Random, max_depth: int) -> OptimizerGenome:
    genome.cautious = not genome.cautious
    return genome


class RandomMutation(MutationOperator):
    """Point mutation (perturb a hyperparameter, swap a node for a
    same-arity replacement, or flip the weight-decay-mode/cautious flags),
    PLUS subtree mutation (`_mutate_grow`: regrow an entire random subtree,
    arity/size unconstrained) -- the two structural kinds differ in how
    disruptive they are: same-arity swap changes one operator without
    touching the rest of the tree; subtree mutation can reshape or resize
    an entire branch, including introducing a primitive of a different
    arity than whatever it replaces (see `_mutate_grow`'s docstring).

    Kinds are NOT chosen uniformly. A structural mutation on an
    already-well-tuned genome almost always makes fitness worse (moving
    away from a local optimum it took many generations to find), so
    selection weeds structural mutants out much faster than hyperparameter
    tweaks, which are far more often neutral-to-positive fine-tuning. Equal
    weights therefore bias the whole search toward hyperparameter search
    once any family pulls ahead -- confirmed in practice: a 200-generation
    run converged to one architecture by generation ~90 and spent the
    remaining 110 generations exclusively refining its two hyperparameters.
    Weighting the structural kinds higher pushes back on that bias without
    removing hyperparameter tuning entirely. Same-arity swap still gets a
    bit more weight than subtree mutation (0.25 vs. 0.20) since it's the
    less disruptive of the two -- more likely to survive selection at all,
    which matters for actually propagating whatever it finds."""

    _KINDS = (
        _mutate_hyperparam,
        _mutate_structure,
        _mutate_grow,
        _mutate_weight_decay_mode,
        _mutate_cautious,
    )
    _WEIGHTS = (0.30, 0.25, 0.20, 0.15, 0.10)

    def mutate(
        self, genome: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        max_depth = (context or {}).get("max_genome_depth", _DEFAULT_MAX_DEPTH)
        child = genome.clone()
        (kind,) = rng.choices(self._KINDS, weights=self._WEIGHTS, k=1)
        return kind(child, rng, max_depth)
