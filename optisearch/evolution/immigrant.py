"""Immigrant generators: what `evolution/loop.py`'s `immigrant_count` uses to
inject brand-new genomes into a population every generation (not just
generation 0). See `EvolutionConfig.immigrant_count`'s docstring for why this
exists at all -- without it, tournament selection only ever breeds FROM
genomes already in the population, so no genuinely new tree structure can
enter after generation 0.

Same plugin shape as `MutationOperator`/`CrossoverOperator`: an ABC that
`loop.py` depends on, concrete implementations resolved from a dotted path by
`cli.py`'s zero-argument `_resolve_operator`, so configuration for anything
beyond defaults has to come from the environment rather than constructor
kwargs on the production wiring path.
"""

from __future__ import annotations

import abc
import json
import os
import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.validate import DEFAULT_DRY_RUN_LR, DEFAULT_DRY_RUN_STEPS, DEFAULT_MAX_DEPTH, validate_genome
from optisearch.evolution.llm_backend import LLMBackend, LLMBackendError, backend_from_env
from optisearch.evolution.llm_prompt import PromptExtractionError, build_immigrant_prompt, split_rationale_and_json
from optisearch.evolution.population import sample_random_genome
from optisearch.library import known_optimizers as lib


class ImmigrantGenerator(abc.ABC):
    @abc.abstractmethod
    def generate(self, rng: random.Random, context: dict | None = None) -> OptimizerGenome | None:
        """A brand-new, validated genome, or `None` if generation failed
        after exhausting whatever internal retry budget the implementation
        uses -- same "may return None" contract as
        `population.sample_random_genome`, since `loop.py`'s
        `_next_generation` already knows how to handle a missed immigrant
        slot (it just doesn't fill that slot this generation)."""


class RandomImmigrantGenerator(ImmigrantGenerator):
    """The original `immigrant_count` behavior, unchanged: a fresh genome
    sampled from `population.py`'s random primitive grammar. The default
    immigrant generator -- `LLMImmigrantGenerator` below is opt-in via
    `operators.immigrant` in a YAML config, same as `LLMCrossoverOperator`."""

    def generate(self, rng: random.Random, context: dict | None = None) -> OptimizerGenome | None:
        ctx = context or {}
        return sample_random_genome(
            rng,
            max_depth=ctx.get("max_genome_depth", DEFAULT_MAX_DEPTH),
            max_attempts=ctx.get("max_operator_attempts", 20),
            lr=ctx.get("lr", DEFAULT_DRY_RUN_LR),
            dry_run_steps=ctx.get("dry_run_steps", DEFAULT_DRY_RUN_STEPS),
        )


class LLMImmigrantError(Exception):
    """The LLM's response didn't turn into a usable genome -- caught
    internally by `LLMImmigrantGenerator.generate`, never propagated."""


def _genome_from_llm_response(raw_text: str) -> tuple[OptimizerGenome, str]:
    """Same layered JSON-parse -> schema-parse split as
    `crossover.py::_child_from_llm_response` (see that function's docstring
    for why this doesn't try to catch every way a response can be wrong in
    one pass, and why the caller still must run `validate_genome`)."""
    try:
        rationale, json_text = split_rationale_and_json(raw_text)
    except PromptExtractionError as exc:
        raise LLMImmigrantError(str(exc)) from exc

    try:
        data = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise LLMImmigrantError(f"LLM response was not valid JSON: {exc}") from exc

    try:
        genome = OptimizerGenome.from_dict(data)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise LLMImmigrantError(f"LLM response JSON did not match the genome schema: {exc}") from exc

    return genome, rationale


_DEFAULT_LLM_IMMIGRANT_ATTEMPTS = 2
_KNOWN_OPTIMIZER_NAMES = tuple(lib.ALL_FACTORIES.keys())


class LLMImmigrantGenerator(ImmigrantGenerator):
    """Immigrant generation via a locally-served LLM: ask for a brand-new
    genome built directly from the DSL primitives (`llm_prompt.py`'s
    `build_immigrant_prompt`), not a recombination of two specific parents --
    the LLM analogue of `RandomImmigrantGenerator`, not of
    `LLMCrossoverOperator`.

    Every response goes through the same `validate_genome` gate as
    `RandomImmigrantGenerator`'s output before being accepted, for the exact
    reasons documented in `LLMCrossoverOperator`'s docstring (a 7B model's
    own confident-sounding rationale text is not evidence the genome is
    correct). Falls back to `RandomImmigrantGenerator` -- never `None` just
    because the LLM failed -- after exhausting `max_attempts`; only returns
    `None` if that fallback itself also fails (extremely unlikely, since
    `RandomImmigrantGenerator` already retries `max_operator_attempts` times
    internally).

    Each call rotates through `llm_prompt.py`'s focus hints (via an internal
    counter) rather than reusing the same prompt every time -- immigrants
    are meant to inject DIVERSE new structure, and always asking the same
    question tends to get the same handful of answers even at nonzero
    sampling temperature.
    """

    def __init__(self, backend: LLMBackend | None = None, max_attempts: int | None = None) -> None:
        self.backend = backend or backend_from_env()
        self.max_attempts = max_attempts or int(
            os.environ.get("OPTISEARCH_LLM_IMMIGRANT_ATTEMPTS", str(_DEFAULT_LLM_IMMIGRANT_ATTEMPTS))
        )
        self._fallback = RandomImmigrantGenerator()
        self._focus_counter = 0

    def generate(self, rng: random.Random, context: dict | None = None) -> OptimizerGenome | None:
        ctx = context or {}
        max_depth = ctx.get("max_genome_depth", DEFAULT_MAX_DEPTH)
        lr = ctx.get("lr", DEFAULT_DRY_RUN_LR)
        dry_run_steps = ctx.get("dry_run_steps", DEFAULT_DRY_RUN_STEPS)
        prompt = build_immigrant_prompt(max_depth, focus_index=self._focus_counter, known_names=_KNOWN_OPTIMIZER_NAMES)
        self._focus_counter += 1

        for _attempt in range(self.max_attempts):
            try:
                raw_text = self.backend.generate(prompt)
                genome, rationale = _genome_from_llm_response(raw_text)
            except (LLMBackendError, LLMImmigrantError):
                continue
            if not validate_genome(genome, max_depth=max_depth, lr=lr, dry_run_steps=dry_run_steps):
                continue
            genome.name = f"llm-immigrant-{self._focus_counter}"
            genome.metadata["llm_immigrant"] = {
                "model": getattr(self.backend, "model", type(self.backend).__name__),
                "rationale": rationale,
            }
            return genome

        return self._fallback.generate(rng, context)
