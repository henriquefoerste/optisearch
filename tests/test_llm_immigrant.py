"""Tests for `LLMImmigrantGenerator` (see `evolution/immigrant.py`). Mirrors
`test_llm_crossover.py`'s structure: `FakeBackend` returns pre-scripted text,
no test here talks to a real LLM.
"""

from __future__ import annotations

import json
import random

import pytest

from optisearch.dsl.validate import validate_genome
from optisearch.evolution.immigrant import (
    LLMImmigrantError,
    LLMImmigrantGenerator,
    RandomImmigrantGenerator,
    _genome_from_llm_response,
)
from optisearch.evolution.llm_backend import LLMBackend, LLMBackendError
from optisearch.evolution.llm_prompt import build_immigrant_prompt


class FakeBackend(LLMBackend):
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


# A structurally valid, gradient-dependent genome unrelated to any existing
# seed -- Lion's Sign() direction combined with a running-max (not EMA)
# second moment, scaled by Rsqrt. Doesn't need to be a "good" optimizer, just
# a valid one, since this file tests the parse/validate/retry/fallback
# pipeline, not optimizer quality.
_VALID_IMMIGRANT = {
    "name": "maxlion",
    "state_defs": {
        "v": {"type": "Max", "a": {"type": "StateRef", "name": "v"}, "b": {"type": "Square", "x": {"type": "Grad"}}},
    },
    "direction_expr": {"type": "Sign", "x": {"type": "Grad"}},
    "scale_expr": {"type": "Rsqrt", "eps_key": "eps", "x": {"type": "StateRef", "name": "v"}},
    "hyperparams": {"eps": 1e-8, "weight_decay": 0.0},
    "weight_decay_mode": "none",
    "cautious": False,
    "orthogonalize_grad": False,
    "lars_trust_ratio": False,
    "metadata": {},
}


# --- build_immigrant_prompt -------------------------------------------------


def test_prompt_has_no_parent_genomes_but_has_primitive_semantics():
    prompt = build_immigrant_prompt(max_depth=6, known_names=("adam", "lion"))
    assert "Rectify" in prompt
    assert "lars_trust_ratio" in prompt
    assert "depth <= 6 is safe" in prompt
    assert "already-known" in prompt.lower()
    assert "adam" in prompt and "lion" in prompt


def test_prompt_rotates_focus_hint_by_index():
    prompt_0 = build_immigrant_prompt(max_depth=4, focus_index=0)
    prompt_1 = build_immigrant_prompt(max_depth=4, focus_index=1)
    assert prompt_0 != prompt_1


def test_prompt_focus_index_wraps_around():
    from optisearch.evolution.llm_prompt import _IMMIGRANT_FOCUS_HINTS

    n = len(_IMMIGRANT_FOCUS_HINTS)
    assert build_immigrant_prompt(max_depth=4, focus_index=0) == build_immigrant_prompt(max_depth=4, focus_index=n)


# --- _genome_from_llm_response ----------------------------------------------


def test_genome_from_llm_response_parses_valid_genome_and_rationale():
    text = _fenced("A sign-direction update scaled by a running-max second moment.", _VALID_IMMIGRANT)
    genome, rationale = _genome_from_llm_response(text)
    assert genome.name == "maxlion"
    assert rationale.startswith("A sign-direction update")


def test_genome_from_llm_response_raises_on_non_json_text():
    with pytest.raises(LLMImmigrantError):
        _genome_from_llm_response("I don't have a new idea right now.")


def test_genome_from_llm_response_raises_on_malformed_json():
    with pytest.raises(LLMImmigrantError):
        _genome_from_llm_response("```json\n{not valid json\n```")


def test_genome_from_llm_response_raises_on_unknown_node_type():
    bad = dict(_VALID_IMMIGRANT)
    bad["direction_expr"] = {"type": "TrustRatio", "x": {"type": "Grad"}}
    with pytest.raises(LLMImmigrantError):
        _genome_from_llm_response(_fenced("uses a made-up node", bad))


# --- RandomImmigrantGenerator -----------------------------------------------


def test_random_immigrant_generator_returns_valid_genome():
    gen = RandomImmigrantGenerator()
    genome = gen.generate(random.Random(0), context={"max_operator_attempts": 30})
    assert genome is not None
    assert validate_genome(genome)


# --- LLMImmigrantGenerator.generate -----------------------------------------


def test_returns_llm_genome_on_first_valid_response():
    backend = FakeBackend([_fenced("a novel running-max second moment", _VALID_IMMIGRANT)])
    gen = LLMImmigrantGenerator(backend=backend, max_attempts=3)
    genome = gen.generate(random.Random(0))
    assert backend.calls == 1
    assert validate_genome(genome)
    assert genome.metadata["llm_immigrant"]["model"] == "fake-model"
    assert "running-max" in genome.metadata["llm_immigrant"]["rationale"]
    assert genome.name.startswith("llm-immigrant-")


def test_recovers_after_one_bad_response():
    backend = FakeBackend(
        ["I refuse to invent one.", _fenced("second try works", _VALID_IMMIGRANT)]
    )
    gen = LLMImmigrantGenerator(backend=backend, max_attempts=3)
    genome = gen.generate(random.Random(0))
    assert backend.calls == 2
    assert validate_genome(genome)
    assert genome.metadata["llm_immigrant"]["rationale"] == "second try works"


@pytest.mark.parametrize(
    "bad_genome",
    [
        pytest.param({**_VALID_IMMIGRANT, "direction_expr": {"type": "Const", "key": "phantom"}}, id="dangling_key"),
        pytest.param(
            {**_VALID_IMMIGRANT, "direction_expr": {"type": "StateRef", "name": "nope"}}, id="dangling_state_ref"
        ),
        pytest.param(
            {
                **_VALID_IMMIGRANT,
                "direction_expr": {"type": "Const", "key": "one"},
                "scale_expr": {"type": "Const", "key": "one"},
                "state_defs": {},
                "hyperparams": {"one": 1.0},
            },
            id="gradient_independent",
        ),
    ],
)
def test_falls_back_when_every_llm_attempt_is_invalid(bad_genome):
    backend = FakeBackend([_fenced("plausible-sounding but broken", bad_genome)] * 5)
    gen = LLMImmigrantGenerator(backend=backend, max_attempts=3)
    genome = gen.generate(random.Random(0), context={"max_operator_attempts": 30})
    assert backend.calls == 3
    assert genome is not None
    assert validate_genome(genome)
    assert "llm_immigrant" not in genome.metadata  # came from the RandomImmigrantGenerator fallback


def test_falls_back_on_repeated_backend_errors_without_raising():
    backend = FakeBackend([LLMBackendError("connection refused")] * 5)
    gen = LLMImmigrantGenerator(backend=backend, max_attempts=2)
    genome = gen.generate(random.Random(0), context={"max_operator_attempts": 30})  # must not raise
    assert backend.calls == 2
    assert genome is not None
    assert validate_genome(genome)


def test_max_attempts_defaults_to_two_and_is_overridable():
    backend = FakeBackend(["garbage"] * 10)
    gen_default = LLMImmigrantGenerator(backend=backend)
    gen_default.generate(random.Random(0))
    assert backend.calls == 2

    backend2 = FakeBackend(["garbage"] * 10)
    gen_custom = LLMImmigrantGenerator(backend=backend2, max_attempts=5)
    gen_custom.generate(random.Random(0))
    assert backend2.calls == 5


def test_constructor_reads_env_vars_for_default_backend(monkeypatch):
    monkeypatch.setenv("OPTISEARCH_LLM_MODEL", "qwen2.5-coder:7b")
    monkeypatch.setenv("OPTISEARCH_LLM_HOST", "http://example-host:11434")
    monkeypatch.setenv("OPTISEARCH_LLM_IMMIGRANT_ATTEMPTS", "4")
    gen = LLMImmigrantGenerator()
    assert gen.backend.model == "qwen2.5-coder:7b"
    assert gen.backend.host == "http://example-host:11434"
    assert gen.max_attempts == 4


def test_focus_index_advances_across_calls():
    backend = FakeBackend([_fenced("ok", _VALID_IMMIGRANT)] * 5)
    gen = LLMImmigrantGenerator(backend=backend, max_attempts=1)
    gen.generate(random.Random(0))
    gen.generate(random.Random(0))
    assert gen._focus_counter == 2


def test_generate_never_raises_across_many_calls():
    backend = FakeBackend([LLMBackendError("down")] * 100)
    gen = LLMImmigrantGenerator(backend=backend, max_attempts=2)
    rng = random.Random(42)
    for _ in range(10):
        genome = gen.generate(rng, context={"max_operator_attempts": 30})
        if genome is not None:
            validate_genome(genome)  # must not raise, regardless of validity
