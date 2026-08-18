"""Crossover operators. See `mutation.py`'s docstring for why `loop.py`
only ever depends on the `CrossoverOperator` ABC."""

from __future__ import annotations

import abc
import dataclasses
import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import iter_nodes
from optisearch.evolution._tree_ops import count_nodes, replace_nth_node
from optisearch.evolution.mutation import RandomMutation

_MAX_SPLICE_ATTEMPTS = 6
_MAX_NAME_LEN = 40


def _short(name: str) -> str:
    """Bound a name to `_MAX_NAME_LEN` before it's used to build a new one.
    Without this, `f"cross({a.name},{b.name})"` embeds BOTH parents' full
    names every crossover; since names are read again on the next
    crossover, that recursion makes name length grow exponentially with
    lineage depth -- confirmed in practice: after ~80 generations of
    repeated crossover, a single genome's `name` field reached ~190KB,
    bloating one run's telemetry file to 36GB. Truncating each parent's
    name to a fixed length *before* concatenating keeps every genome's name
    bounded by a small constant, however deep its crossover lineage goes;
    the exact ancestry is still fully recoverable from `parent_ids` in
    telemetry, which this doesn't touch."""
    return name if len(name) <= _MAX_NAME_LEN else name[: _MAX_NAME_LEN - 1] + "…"


def _referenced_keys(node) -> set[str]:
    keys: set[str] = set()
    for n in iter_nodes(node):
        for f in dataclasses.fields(n):
            if f.name == "key" or f.name.endswith("_key"):
                keys.add(getattr(n, f.name))
    return keys


class CrossoverOperator(abc.ABC):
    @abc.abstractmethod
    def crossover(
        self, a: OptimizerGenome, b: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        ...


def _tree(genome: OptimizerGenome, slot: str):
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


class RandomCrossover(CrossoverOperator):
    """Subtree swap: pick a tree slot present in both parents (a state
    buffer name, or "direction"/"scale"), and splice a random subtree from
    `b`'s copy of that slot into a random position of `a`'s copy.

    Two genomes from the same family (e.g. two `cautious_lion()` descendants
    that only differ in a mutated hyperparameter *value*) have IDENTICAL
    tree topology -- `Const` nodes reference a hyperparameter *key*, not a
    value, so swapping a subtree between two such parents produces a
    byte-identical child regardless of what the hyperparameter values are.
    Once a population converges on one family (exactly what happened in
    practice: see the `cross(cautious-lion,cautious-lion)` entries filling
    an entire generation), naive subtree swap silently degrades into
    cloning. This retries a few (slot, position) combinations and only
    commits one that actually changes something; if every shared slot truly
    is identical between the two parents, it falls back to a point mutation
    so the caller still gets a genuinely new candidate instead of a clone
    mislabeled as a crossover.

    The spliced-in subtree brings ITS hyperparameter VALUES along with it
    (any key it references gets copied from `b` into the child), not just
    its structure. Without this, a donor subtree that only performed well
    under `b`'s tuned values (e.g. a particular `eps`) would arrive in the
    child still wired to `a`'s unrelated value for that same key -- the
    structure recombines but the tuning that made it good doesn't."""

    def crossover(
        self, a: OptimizerGenome, b: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        child = a.clone()
        donor = b.clone()

        shared_slots = ["direction", "scale"] + [s for s in child.state_defs if s in donor.state_defs]

        for _ in range(_MAX_SPLICE_ATTEMPTS):
            slot = rng.choice(shared_slots)
            donor_subtree = _tree(donor, slot)
            target_root = _tree(child, slot)
            idx = rng.randrange(count_nodes(target_root))
            new_root = replace_nth_node(target_root, idx, [0], lambda _n: donor_subtree)
            if new_root != target_root:
                _set_tree(child, slot, new_root)
                for key in _referenced_keys(donor_subtree):
                    if key in donor.hyperparams:
                        child.hyperparams[key] = donor.hyperparams[key]
                child.name = f"cross({_short(a.name)},{_short(b.name)})"
                return child

        return RandomMutation().mutate(child, rng)
