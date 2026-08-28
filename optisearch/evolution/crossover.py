"""Crossover operators. See `mutation.py`'s docstring for why `loop.py`
only ever depends on the `CrossoverOperator` ABC."""

from __future__ import annotations

import abc
import dataclasses
import json
import os
import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import iter_nodes
from optisearch.dsl.validate import DEFAULT_DRY_RUN_LR, DEFAULT_DRY_RUN_STEPS, DEFAULT_MAX_DEPTH, validate_genome
from optisearch.evolution._tree_ops import count_nodes, replace_nth_node
from optisearch.evolution.llm_backend import LLMBackend, LLMBackendError, backend_from_env
from optisearch.evolution.llm_prompt import PromptExtractionError, build_crossover_prompt, split_rationale_and_json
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


class LLMCrossoverError(Exception):
    """The LLM's response didn't turn into a usable genome (bad JSON, wrong
    schema, or a genome that failed `validate_genome`) -- caught internally
    by `LLMCrossoverOperator.crossover`, never propagated to the caller."""


def _child_from_llm_response(raw_text: str) -> tuple[OptimizerGenome, str]:
    """Parse an LLM completion into (genome, rationale-text-that-preceded-it).

    Deliberately layered as JSON-parse -> schema-parse -> caller-runs-
    validate_genome, rather than one big try/except, so a future caller can
    tell "not JSON at all" apart from "valid JSON, wrong genome schema" if
    that ever matters (e.g. for logging which failure mode is more common).
    Neither layer catches every way a response can be wrong -- e.g. a
    duplicate JSON key like `{"type": "Norm", "type": "Param"}` parses fine
    (json.loads silently keeps the last value) but silently produces a
    DIFFERENT, unintended node -- so the caller must still run
    `validate_genome` on the result; this function only guarantees the
    output IS a well-formed `OptimizerGenome`, not that it's the genome the
    model meant to describe.
    """
    try:
        rationale, json_text = split_rationale_and_json(raw_text)
    except PromptExtractionError as exc:
        raise LLMCrossoverError(str(exc)) from exc

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise LLMCrossoverError(f"LLM response was not valid JSON: {exc}") from exc

    try:
        genome = OptimizerGenome.from_dict(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise LLMCrossoverError(f"LLM response JSON did not match the genome schema: {exc}") from exc

    return genome, rationale


_DEFAULT_LLM_CROSSOVER_ATTEMPTS = 2


class LLMCrossoverOperator(CrossoverOperator):
    """Crossover via a locally-served LLM: serialize both parents plus the
    DSL's primitive semantics into a prompt (`llm_prompt.py`), ask for a
    child genome that recombines specific mechanisms from each, and parse
    the response back into an `OptimizerGenome`.

    Every response goes through the SAME `validate_genome` gate as
    `RandomCrossover`/`RandomMutation` output before being accepted --
    nothing about the LLM's own explanation of what it did is trusted,
    because it can't be: a 7B model tested during development produced a
    structurally valid, numerically-inert `Rectify` node and described it in
    prose as "the LARS trust ratio," and separately produced JSON with a
    duplicate `"type"` key and wrong field names that would raise `KeyError`
    on deserialization -- both survive an LLM's own confident-sounding
    rationale text unless something downstream actually re-derives what the
    genome computes. See `llm_prompt.py`'s module docstring for the full
    incident.

    Retries the SAME prompt up to `max_attempts` times (LLM sampling is
    stochastic, so a retry is not a no-op) before falling back to
    `RandomCrossover` -- which always returns *something* usable, so this
    operator never returns an invalid genome and never raises out of
    `crossover()`. `max_attempts` is kept small (default 2): each attempt is
    a real network round-trip to the LLM server, and `loop.py`'s own
    `max_operator_attempts` will call this operator again (possibly with
    different tournament-selected parents) if the fallback's result also
    fails validation, so attempts don't need to be exhausted here to get
    overall robustness -- just kept cheap per call.
    """

    def __init__(
        self,
        backend: LLMBackend | None = None,
        max_attempts: int | None = None,
    ) -> None:
        # `_resolve_operator` (cli.py) constructs operators with zero
        # arguments via a dotted import path, so configuration has to come
        # from the environment rather than constructor kwargs for the
        # production wiring path; tests instantiate this class directly
        # with an explicit `backend=` instead of going through that path.
        self.backend = backend or backend_from_env()
        self.max_attempts = max_attempts or int(
            os.environ.get("OPTISEARCH_LLM_CROSSOVER_ATTEMPTS", str(_DEFAULT_LLM_CROSSOVER_ATTEMPTS))
        )
        self._fallback = RandomCrossover()

    def crossover(
        self, a: OptimizerGenome, b: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        ctx = context or {}
        max_depth = ctx.get("max_genome_depth", DEFAULT_MAX_DEPTH)
        lr = ctx.get("lr", DEFAULT_DRY_RUN_LR)
        dry_run_steps = ctx.get("dry_run_steps", DEFAULT_DRY_RUN_STEPS)
        prompt = build_crossover_prompt(a, b, max_depth)

        for _attempt in range(self.max_attempts):
            try:
                raw_text = self.backend.generate(prompt)
                child, rationale = _child_from_llm_response(raw_text)
            except (LLMBackendError, LLMCrossoverError):
                continue
            if not validate_genome(child, max_depth=max_depth, lr=lr, dry_run_steps=dry_run_steps):
                continue
            child.name = _short(f"llm-cross({a.name},{b.name})")
            child.metadata["llm_crossover"] = {
                "model": getattr(self.backend, "model", type(self.backend).__name__),
                "rationale": rationale,
            }
            return child

        return self._fallback.crossover(a, b, rng, context)
