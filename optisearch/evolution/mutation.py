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
from optisearch.evolution._tree_ops import count_nodes, replace_nth_node
from optisearch.evolution.population import (
    WEIGHT_DECAY_MODES,
    sample_binary,
    sample_leaf,
    sample_unary,
)

_BETA_LIKE_KEYS = {"beta1", "beta2", "mu"}


class MutationOperator(abc.ABC):
    @abc.abstractmethod
    def mutate(
        self, genome: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        ...


def _swap_same_arity(node, rng: random.Random, state_names) -> Node:
    arity = len(node.children())
    if arity == 0:
        return sample_leaf(rng, state_names)
    if arity == 1:
        return sample_unary(rng, node.children()[0])
    a, b = node.children()
    return sample_binary(rng, a, b)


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


def _mutate_structure(genome: OptimizerGenome, rng: random.Random) -> OptimizerGenome:
    slot = rng.choice(_tree_slot_names(genome))
    root = _get_tree(genome, slot)
    state_names = list(genome.state_defs.keys())
    idx = rng.randrange(count_nodes(root))
    new_root = replace_nth_node(root, idx, [0], lambda n: _swap_same_arity(n, rng, state_names))
    _set_tree(genome, slot, new_root)
    return genome


def _mutate_hyperparam(genome: OptimizerGenome, rng: random.Random) -> OptimizerGenome:
    if not genome.hyperparams:
        return genome
    key = rng.choice(list(genome.hyperparams.keys()))
    factor = math.exp(rng.gauss(0.0, 0.3))
    value = genome.hyperparams[key] * factor
    if key in _BETA_LIKE_KEYS:
        value = min(max(value, 1e-3), 0.9999)
    else:
        value = max(value, 1e-12)
    genome.hyperparams[key] = value
    return genome


def _mutate_weight_decay_mode(genome: OptimizerGenome, rng: random.Random) -> OptimizerGenome:
    choices = [m for m in WEIGHT_DECAY_MODES if m != genome.weight_decay_mode]
    genome.weight_decay_mode = rng.choice(choices)
    return genome


def _mutate_cautious(genome: OptimizerGenome, rng: random.Random) -> OptimizerGenome:
    genome.cautious = not genome.cautious
    return genome


class RandomMutation(MutationOperator):
    """Classic point mutation: perturb a hyperparameter, swap a node for a
    same-arity replacement, or flip the weight-decay-mode/cautious flags.

    Kinds are NOT chosen uniformly. A structural mutation on an
    already-well-tuned genome almost always makes fitness worse (moving
    away from a local optimum it took many generations to find), so
    selection weeds structural mutants out much faster than hyperparameter
    tweaks, which are far more often neutral-to-positive fine-tuning. Equal
    weights therefore bias the whole search toward hyperparameter search
    once any family pulls ahead -- confirmed in practice: a 200-generation
    run converged to one architecture by generation ~90 and spent the
    remaining 110 generations exclusively refining its two hyperparameters.
    Weighting structural mutation higher pushes back on that bias without
    removing hyperparameter tuning entirely."""

    _KINDS = (
        _mutate_hyperparam,
        _mutate_structure,
        _mutate_weight_decay_mode,
        _mutate_cautious,
    )
    _WEIGHTS = (0.30, 0.45, 0.15, 0.10)

    def mutate(
        self, genome: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        child = genome.clone()
        (kind,) = rng.choices(self._KINDS, weights=self._WEIGHTS, k=1)
        return kind(child, rng)
