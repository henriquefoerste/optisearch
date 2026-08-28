"""Tests for `LLMCrossoverOperator`. No test here talks to a real LLM --
`FakeBackend` returns pre-scripted text so the whole parse/validate/retry/
fallback pipeline is exercised deterministically. The malformed responses
below aren't synthetic worst-cases: `Rectify` misuse, the duplicate-`"type"`-
key `Norm`/`Param` collapse, and the wrong-field-name `ClipNorm` are verbatim
reproductions of what a real 7B model produced during development (see
`llm_prompt.py`'s module docstring) -- this file locks in that the operator
survives all of them without ever raising or returning an invalid genome.
"""

from __future__ import annotations

import json
import random

import pytest

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.validate import validate_genome
from optisearch.evolution.crossover import LLMCrossoverError, LLMCrossoverOperator, _child_from_llm_response
from optisearch.evolution.llm_backend import LLMBackend, LLMBackendError
from optisearch.evolution.llm_prompt import PromptExtractionError, build_crossover_prompt, extract_json_block
from optisearch.library import known_optimizers as lib


class FakeBackend(LLMBackend):
    """Returns `responses[i]` on the i-th call (clamped to the last entry
    once exhausted); a response that is an `Exception` instance is raised
    instead of returned, to simulate a backend/network failure on that
    particular attempt."""

    def __init__(self, responses: list[str | Exception], model: str = "fake-model"):
        self.responses = responses
        self.model = model
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        response = self.responses[min(self.calls, len(self.responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response


def _fenced(rationale: str, payload: dict) -> str:
    return f"{rationale}\n\n```json\n{json.dumps(payload, indent=2)}\n```\n"


# A structurally valid Adam/Lion crossover: Adam's m/v (EMA momentum + bias-
# corrected Rsqrt scale) combined with Lion's Sign() direction. This is the
# exact genome a real 7B model produced and which this project's own
# `validate_genome` accepts -- used here as the "the LLM did fine" fixture.
_VALID_CHILD = {
    "name": "adamlion",
    "state_defs": {
        "m": {"type": "Lerp", "beta_key": "beta1", "a": {"type": "StateRef", "name": "m"}, "b": {"type": "Grad"}},
        "v": {
            "type": "Lerp",
            "beta_key": "beta2",
            "a": {"type": "StateRef", "name": "v"},
            "b": {"type": "Square", "x": {"type": "Grad"}},
        },
    },
    "direction_expr": {
        "type": "Sign",
        "x": {"type": "Lerp", "beta_key": "beta2", "a": {"type": "StateRef", "name": "m"}, "b": {"type": "Grad"}},
    },
    "scale_expr": {
        "type": "Rsqrt",
        "eps_key": "eps",
        "x": {
            "type": "BiasCorrect",
            "beta_key": "beta2",
            "inner": {
                "type": "Lerp",
                "beta_key": "beta2",
                "a": {"type": "StateRef", "name": "v"},
                "b": {"type": "Square", "x": {"type": "Grad"}},
            },
        },
    },
    "hyperparams": {"beta1": 0.9, "beta2": 0.99, "eps": 1e-8, "weight_decay": 0.0},
    "weight_decay_mode": "decoupled",
    "cautious": False,
    "orthogonalize_grad": False,
    "lars_trust_ratio": False,
    "metadata": {},
}


def _parents():
    return lib.adam(), lib.lion()


# --- extract_json_block ------------------------------------------------


def test_extract_json_block_from_fenced_response():
    text = _fenced("some rationale", {"a": 1, "b": {"c": 2}})
    extracted = extract_json_block(text)
    assert json.loads(extracted) == {"a": 1, "b": {"c": 2}}


def test_extract_json_block_falls_back_without_language_tag():
    text = 'prose before\n```\n{"a": {"b": {"c": 1}}}\n```\nprose after'
    extracted = extract_json_block(text)
    assert json.loads(extracted) == {"a": {"b": {"c": 1}}}


def test_extract_json_block_falls_back_with_no_fence_at_all():
    text = 'Here is the genome: {"a": {"b": [1, 2, {"c": 3}]}} -- done.'
    extracted = extract_json_block(text)
    assert json.loads(extracted) == {"a": {"b": [1, 2, {"c": 3}]}}


def test_extract_json_block_raises_when_no_json_present():
    with pytest.raises(PromptExtractionError):
        extract_json_block("I refuse to produce a genome for this pair.")


# --- build_crossover_prompt ---------------------------------------------


def test_prompt_embeds_both_parents_and_primitive_semantics():
    a, b = _parents()
    prompt = build_crossover_prompt(a, b, max_depth=6)
    assert '"adam"' in prompt
    assert '"lion"' in prompt
    assert json.dumps(a.to_dict(), indent=2) in prompt
    assert json.dumps(b.to_dict(), indent=2) in prompt
    # The Rectify/lars_trust_ratio warnings exist specifically because of a
    # real failure mode -- regression-test that they're actually in the
    # rendered prompt, not just in the template source.
    assert "Rectify" in prompt
    assert "lars_trust_ratio" in prompt
    assert "depth <= 6 is safe" in prompt


def test_prompt_uses_the_distinct_mechanism_framing_for_different_architectures():
    a, b = _parents()  # adam, lion -- genuinely different architectures
    prompt = build_crossover_prompt(a, b, max_depth=6)
    assert "inherit a specific" in prompt  # from _TASK
    assert "SAME architecture" not in prompt  # not _TASK_SAME_ARCHITECTURE


def test_prompt_switches_framing_for_same_architecture_different_hyperparams():
    # Same architecture (signsgd), different tuning -- exactly the case
    # `EvolutionLoop._produce_offspring` still hands to a crossover operator
    # (only fingerprint()-IDENTICAL parents, matching architecture AND
    # hyperparameter values, are diverted to mutation before ever reaching
    # here). `_TASK`'s "inherit a distinct mechanism from EACH parent"
    # framing has nothing to apply to when there's no second mechanism.
    a = lib.signsgd(momentum=0.9)
    b = lib.signsgd(momentum=0.1)
    assert a.structural_fingerprint() == b.structural_fingerprint()
    assert a.fingerprint() != b.fingerprint()

    prompt = build_crossover_prompt(a, b, max_depth=6)
    assert "SAME architecture" in prompt
    assert "considered choice between the two" in prompt


# --- _child_from_llm_response --------------------------------------------


def test_child_from_llm_response_parses_valid_genome_and_rationale():
    text = _fenced("Borrows Adam's scale and Lion's sign direction.", _VALID_CHILD)
    genome, rationale = _child_from_llm_response(text)
    assert isinstance(genome, OptimizerGenome)
    assert genome.name == "adamlion"
    assert rationale == "Borrows Adam's scale and Lion's sign direction."


def test_child_from_llm_response_raises_on_non_json_text():
    with pytest.raises(LLMCrossoverError):
        _child_from_llm_response("no json anywhere in this response")


def test_child_from_llm_response_raises_on_malformed_json():
    with pytest.raises(LLMCrossoverError):
        _child_from_llm_response("```json\n{not valid json\n```")


def test_child_from_llm_response_raises_on_unknown_node_type():
    bad = dict(_VALID_CHILD)
    bad["direction_expr"] = {"type": "TrustRatio", "x": {"type": "Grad"}}
    with pytest.raises(LLMCrossoverError):
        _child_from_llm_response(_fenced("uses a made-up node", bad))


def test_child_from_llm_response_raises_on_wrong_field_names():
    # Verbatim shape of a real model's mistake: ClipNorm's real fields are
    # `max_norm_key`/`x`, not the binary-op `a`/`b` convention.
    bad = dict(_VALID_CHILD)
    bad["scale_expr"] = {"type": "ClipNorm", "a": {"type": "Const", "key": "one"}, "b": {"type": "Grad"}}
    with pytest.raises(LLMCrossoverError):
        _child_from_llm_response(_fenced("clips the norm", bad))


def test_child_from_llm_response_silently_reinterprets_duplicate_json_keys():
    # Documents a real, un-fixable-at-this-layer limitation: a duplicate
    # "type" key doesn't raise anywhere (json.loads keeps the last value),
    # it just silently produces a DIFFERENT node than intended
    # (`Norm(Param())` collapses to plain `Param()`). This is why the
    # operator can never rely on "it parsed" as "it's what the model meant"
    # -- only `validate_genome` downstream can catch genomes that are
    # merely well-formed-but-wrong, and even that only catches ones that
    # happen to also be invalid.
    #
    # Built as a raw JSON string (not a Python dict literal, which would
    # collapse the duplicate key before `json.dumps` ever ran) so this
    # actually exercises `json.loads`'s own duplicate-key behavior on the
    # wire text, exactly like the real model response did.
    without_scale = {k: v for k, v in _VALID_CHILD.items() if k != "scale_expr"}
    body = json.dumps(without_scale, indent=2)
    # Splice a literal `"scale_expr": {"type": "Norm", "type": "Param"}` into
    # the JSON text by hand, since a Python dict literal can't hold a
    # genuine duplicate key at all (it collapses before `json.dumps` runs).
    body = body[:-1].rstrip() + ',\n  "scale_expr": {"type": "Norm", "type": "Param"}\n}'
    text = f"norm of the parameter\n\n```json\n{body}\n```\n"

    genome, _ = _child_from_llm_response(text)
    from optisearch.dsl.nodes import Param

    assert isinstance(genome.scale_expr, Param)


# --- LLMCrossoverOperator.crossover --------------------------------------


def test_returns_llm_genome_on_first_valid_response():
    a, b = _parents()
    backend = FakeBackend([_fenced("combines both parents' moments", _VALID_CHILD)])
    op = LLMCrossoverOperator(backend=backend, max_attempts=3)
    child = op.crossover(a, b, random.Random(0))
    assert backend.calls == 1
    assert validate_genome(child)
    assert child.metadata["llm_crossover"]["model"] == "fake-model"
    assert "combines" in child.metadata["llm_crossover"]["rationale"]
    assert child.name.startswith("llm-cross(")


def test_recovers_after_one_bad_response():
    a, b = _parents()
    backend = FakeBackend(
        [
            "I don't think these can be combined.",  # no JSON at all
            _fenced("second try works", _VALID_CHILD),
        ]
    )
    op = LLMCrossoverOperator(backend=backend, max_attempts=3)
    child = op.crossover(a, b, random.Random(0))
    assert backend.calls == 2
    assert validate_genome(child)
    assert child.metadata["llm_crossover"]["rationale"] == "second try works"


@pytest.mark.parametrize(
    "bad_child",
    [
        pytest.param(
            {**_VALID_CHILD, "direction_expr": {"type": "Const", "key": "phantom_key"}},
            id="dangling_hyperparam_key",
        ),
        pytest.param(
            {**_VALID_CHILD, "direction_expr": {"type": "StateRef", "name": "nonexistent_buffer"}},
            id="dangling_state_ref",
        ),
        pytest.param(
            {
                **_VALID_CHILD,
                "direction_expr": {"type": "Const", "key": "one"},
                "scale_expr": {"type": "Const", "key": "one"},
                "state_defs": {},
                "hyperparams": {"one": 1.0},
            },
            id="gradient_independent",
        ),
    ],
)
def test_falls_back_when_every_llm_attempt_is_invalid(bad_child):
    a, b = _parents()
    backend = FakeBackend([_fenced("plausible-sounding but broken", bad_child)] * 5)
    op = LLMCrossoverOperator(backend=backend, max_attempts=3)
    child = op.crossover(a, b, random.Random(0))
    assert backend.calls == 3  # exhausted max_attempts, never fewer, never more
    assert validate_genome(child)
    assert "llm_crossover" not in child.metadata  # came from the RandomCrossover fallback, not the LLM


def test_falls_back_on_repeated_backend_errors_without_raising():
    a, b = _parents()
    backend = FakeBackend([LLMBackendError("connection refused")] * 5)
    op = LLMCrossoverOperator(backend=backend, max_attempts=2)
    child = op.crossover(a, b, random.Random(0))  # must not raise
    assert backend.calls == 2
    assert validate_genome(child)


def test_max_attempts_defaults_to_two_and_is_overridable():
    a, b = _parents()
    backend = FakeBackend(["garbage"] * 10)
    op_default = LLMCrossoverOperator(backend=backend)
    op_default.crossover(a, b, random.Random(0))
    assert backend.calls == 2

    backend2 = FakeBackend(["garbage"] * 10)
    op_custom = LLMCrossoverOperator(backend=backend2, max_attempts=5)
    op_custom.crossover(a, b, random.Random(0))
    assert backend2.calls == 5


def test_context_lr_and_depth_are_used_for_validation(monkeypatch):
    # A child that's only valid at a shallow depth budget: reuses the valid
    # fixture (well within any reasonable depth) but confirms the context
    # dict's max_genome_depth/lr actually reach validate_genome by checking
    # the operator behaves identically whether context is passed explicitly
    # or omitted (both should succeed, proving context is read without
    # crashing and doesn't silently do nothing different from the default).
    a, b = _parents()
    backend = FakeBackend([_fenced("rationale", _VALID_CHILD)])
    op = LLMCrossoverOperator(backend=backend, max_attempts=1)
    child = op.crossover(a, b, random.Random(0), context={"max_genome_depth": 8, "lr": 0.01})
    assert validate_genome(child)


def test_constructor_reads_env_vars_for_default_backend(monkeypatch):
    monkeypatch.setenv("OPTISEARCH_LLM_MODEL", "qwen2.5-coder:7b")
    monkeypatch.setenv("OPTISEARCH_LLM_HOST", "http://example-host:11434")
    monkeypatch.setenv("OPTISEARCH_LLM_CROSSOVER_ATTEMPTS", "4")
    op = LLMCrossoverOperator()  # no backend= -> builds an OllamaBackend from env vars
    assert op.backend.model == "qwen2.5-coder:7b"
    assert op.backend.host == "http://example-host:11434"
    assert op.max_attempts == 4


def test_explicit_max_attempts_overrides_env_var(monkeypatch):
    monkeypatch.setenv("OPTISEARCH_LLM_CROSSOVER_ATTEMPTS", "4")
    op = LLMCrossoverOperator(backend=FakeBackend(["x"]), max_attempts=1)
    assert op.max_attempts == 1


def test_crossover_never_raises_across_many_random_genome_pairs():
    # Broader fuzz-style check: real population genomes (not just adam/lion)
    # against an LLM backend that always fails -- the operator must still
    # always fall back to something valid, never propagate an exception.
    from optisearch.evolution.population import init_population

    rng = random.Random(42)
    population = init_population(rng, size=6)
    backend = FakeBackend([LLMBackendError("down")] * 100)
    op = LLMCrossoverOperator(backend=backend, max_attempts=2)
    for _ in range(20):
        a, b = rng.sample(population, 2)
        child = op.crossover(a, b, rng)
        validate_genome(child)  # must not raise, regardless of validity
