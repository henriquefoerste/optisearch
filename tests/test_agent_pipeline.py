"""Tests for the four-agent (Theorist/Designer/Engineer/Reviewer) pipeline
in `evolution/agents.py`. Mirrors `test_llm_immigrant.py`'s structure:
`FakeBackend` returns pre-scripted text, no test here talks to a real LLM or
a real Ollama server. The Engineer stage's "compile + train" half is NOT
faked -- it runs a real (tiny, hermetic) training loop against
`synthetic_classification_task` (see that task's own docstring for why it
exists: no download, trivial compute, safe for the test suite).
"""

from __future__ import annotations

import json
import random

import pytest

from optisearch.dsl.validate import validate_genome
from optisearch.evolution.agents import (
    DesignerAgent,
    EngineerAgent,
    EngineerResult,
    MultiAgentCrossoverOperator,
    MultiAgentImmigrantGenerator,
    ReviewerAgent,
    ReviewVerdict,
    TheoristAgent,
    _extract_hypothesis_name,
    _fallback_engineer_report,
    _repair_numeric_literal_keys,
    _ScreenedCandidate,
    _smoke_rank_key,
)
from optisearch.evolution.llm_backend import LLMBackend, LLMBackendError
from optisearch.evolution.llm_prompt import (
    _THEORIST_FOCUS_HINTS,
    build_designer_prompt,
    build_engineer_report_prompt,
    build_reviewer_prompt,
    build_theorist_prompt,
)
from optisearch.fitness.evaluator import SeedMetrics
from optisearch.fitness.tasks import synthetic_classification_task


class FakeBackend(LLMBackend):
    def __init__(self, responses: list[str | Exception], model: str = "fake-model"):
        self.responses = responses
        self.model = model
        self.calls = 0
        self.prompts: list[str] = []
        self.schemas: list[dict | None] = []

    def generate(self, prompt: str, schema: dict | None = None) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        self.schemas.append(schema)
        response = self.responses[min(self.calls, len(self.responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response


def _fenced(rationale: str, payload: dict) -> str:
    return f"{rationale}\n\n```json\n{json.dumps(payload, indent=2)}\n```\n"


def _structured(rationale: str, genome_payload: dict) -> str:
    """DesignerAgent's response shape when structured output (`genome_json_schema`) is requested: a single JSON
    object `{"rationale": ..., "genome": ...}`, no surrounding prose or code fence -- see agents.py::DesignerAgent."""
    return json.dumps({"rationale": rationale, "genome": genome_payload})


_VALID_HYPOTHESIS = """\
NAME: Running-Max Sign Momentum
CORE IDEA: Blend a sign-based direction with a running-max second moment instead of an EMA.
STATE/MOMENTUM MECHANISM: v = max(v_prev, grad^2), a running max that never decays.
SCALE MECHANISM: 1/(sqrt(v)+eps), an Adam-style adaptive scale built from the running max.
DIRECTION MECHANISM: sign(grad), discarding magnitude.
FLAGS: none
THEORETICAL RATIONALE: A running max never forgets a large past gradient, making the effective step size more \
conservative after an outlier than a decaying EMA would be.
EXPECTED BEHAVIOR / RISKS: Should help on noisy/spiky gradients; risk is the scale staying too small for too long \
after one large early spike.
"""

# A structurally valid, gradient-dependent genome faithful to `_VALID_HYPOTHESIS` above -- doesn't need to be a
# "good" optimizer, just a valid one, since most of this file tests the parse/validate/retry/fallback pipeline.
_VALID_DESIGN = {
    "name": "maxsign",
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


def _tiny_task():
    return synthetic_classification_task(num_train=64, num_val=32, num_classes=4, batch_size=16, seed=0)


# --- prompt builders ---------------------------------------------------------


def test_theorist_prompt_has_vocabulary_and_known_names():
    prompt = build_theorist_prompt(known_names=("adam", "lion"))
    assert "CANNOT express" in prompt
    assert "adam" in prompt and "lion" in prompt
    assert "NAME:" in prompt


def test_theorist_prompt_rotates_and_wraps_focus_hint():
    p0 = build_theorist_prompt(focus_index=0)
    p1 = build_theorist_prompt(focus_index=1)
    assert p0 != p1
    n = len(_THEORIST_FOCUS_HINTS)
    assert build_theorist_prompt(focus_index=0) == build_theorist_prompt(focus_index=n)


def test_theorist_prompt_includes_avoid_clause_when_titles_given():
    prompt = build_theorist_prompt(avoid_titles=("Some Earlier Idea",))
    assert "Some Earlier Idea" in prompt
    assert "avoid repeating" in prompt.lower()


def test_designer_prompt_embeds_hypothesis_and_schema():
    prompt = build_designer_prompt(_VALID_HYPOTHESIS, max_depth=5)
    assert "Running-Max Sign Momentum" in prompt
    assert "Rectify" in prompt  # from the shared _PRIMITIVE_DOCS block
    assert "depth <= 5 is safe" in prompt


def test_engineer_report_prompt_embeds_exact_metric_numbers():
    metrics = SeedMetrics(
        seed=0, val_acc=0.4321, val_loss=1.2345, epoch_to_target_loss=None, wall_time_to_target_s=None,
        wall_time_s=2.5, diverged=False, timed_out=False, total_steps=10, steps_per_second=4.0,
        grad_norm_mean=0.5, grad_norm_final=0.4, update_norm_mean=0.1, update_norm_final=0.05,
    ).to_dict()
    prompt = build_engineer_report_prompt(
        hypothesis=_VALID_HYPOTHESIS, genome_name="maxsign", node_count=5, tree_depth=3, cautious=False,
        orthogonalize_grad=False, lars_trust_ratio=False, weight_decay_mode="none", task_name="synthetic",
        epochs=1, lr=0.01, metrics=metrics, baseline_acc=0.25,
    )
    assert "0.4321" in prompt
    assert "1.2345" in prompt
    assert "CRITICAL" in prompt
    assert "0.25" in prompt


def test_reviewer_prompt_embeds_genome_json_and_criteria():
    metrics = SeedMetrics(
        seed=0, val_acc=0.9, val_loss=0.1, epoch_to_target_loss=1, wall_time_to_target_s=1.0, wall_time_s=1.0,
        diverged=False, timed_out=False, total_steps=10, steps_per_second=10.0, grad_norm_mean=1.0,
        grad_norm_final=1.0, update_norm_mean=1.0, update_norm_final=1.0,
    ).to_dict()
    prompt = build_reviewer_prompt(
        hypothesis=_VALID_HYPOTHESIS, genome_json=json.dumps(_VALID_DESIGN), node_count=5, tree_depth=3,
        known_names=("adam",), engineer_report="Looked stable.", task_name="synthetic", epochs=1, lr=0.01,
        metrics=metrics, baseline_acc=0.25,
    )
    assert "maxsign" in prompt
    assert "REJECT immediately" in prompt
    assert "Looked stable." in prompt
    assert '"verdict"' in prompt


def test_reviewer_prompt_precomputes_baseline_comparison_above():
    # A live-Ollama re-measurement found the model sometimes asserts an above-baseline val_acc is "below" the
    # baseline (a plain arithmetic mistake, not a missing-data fabrication) -- the comparison is now computed in
    # Python and stated explicitly so the model never has to do this arithmetic itself.
    metrics = SeedMetrics(
        seed=0, val_acc=0.1094, val_loss=2.3, epoch_to_target_loss=None, wall_time_to_target_s=None, wall_time_s=1.0,
        diverged=False, timed_out=False, total_steps=4, steps_per_second=4.0, grad_norm_mean=1.0,
        grad_norm_final=1.0, update_norm_mean=1.0, update_norm_final=1.0,
    ).to_dict()
    prompt = build_reviewer_prompt(
        hypothesis=_VALID_HYPOTHESIS, genome_json=json.dumps(_VALID_DESIGN), node_count=5, tree_depth=3,
        known_names=("adam",), engineer_report="n/a", task_name="synthetic", epochs=1, lr=0.01,
        metrics=metrics, baseline_acc=0.1,
    )
    assert "val_acc is ABOVE the random-guess baseline" in prompt
    assert "0.1094 > 0.1" in prompt


def test_reviewer_prompt_precomputes_baseline_comparison_below():
    metrics = SeedMetrics(
        seed=0, val_acc=0.05, val_loss=2.3, epoch_to_target_loss=None, wall_time_to_target_s=None, wall_time_s=1.0,
        diverged=False, timed_out=False, total_steps=4, steps_per_second=4.0, grad_norm_mean=1.0,
        grad_norm_final=1.0, update_norm_mean=1.0, update_norm_final=1.0,
    ).to_dict()
    prompt = build_reviewer_prompt(
        hypothesis=_VALID_HYPOTHESIS, genome_json=json.dumps(_VALID_DESIGN), node_count=5, tree_depth=3,
        known_names=("adam",), engineer_report="n/a", task_name="synthetic", epochs=1, lr=0.01,
        metrics=metrics, baseline_acc=0.1,
    )
    assert "val_acc is BELOW the random-guess baseline" in prompt
    assert "0.05 < 0.1" in prompt


# --- TheoristAgent ------------------------------------------------------


def test_theorist_propose_returns_text_on_success():
    agent = TheoristAgent(FakeBackend([_VALID_HYPOTHESIS]))
    result = agent.propose(focus_index=0, known_names=())
    assert result == _VALID_HYPOTHESIS.strip()


def test_theorist_propose_returns_none_on_backend_error():
    agent = TheoristAgent(FakeBackend([LLMBackendError("down")]))
    assert agent.propose(focus_index=0, known_names=()) is None


def test_theorist_propose_returns_none_on_empty_response():
    agent = TheoristAgent(FakeBackend(["   "]))
    assert agent.propose(focus_index=0, known_names=()) is None


def test_extract_hypothesis_name_reads_name_line():
    assert _extract_hypothesis_name(_VALID_HYPOTHESIS) == "Running-Max Sign Momentum"


def test_extract_hypothesis_name_falls_back_when_no_name_line():
    assert _extract_hypothesis_name("no labeled format here") == "no labeled format here"


def test_extract_hypothesis_name_strips_markdown_bold():
    # Real, observed model output despite the "plain text" instruction -- see Round 2 tuning report.
    assert _extract_hypothesis_name("**NAME:** ExpDecayAdam**\n\nCORE IDEA: blah") == "ExpDecayAdam"


# --- _repair_numeric_literal_keys (Round 2 finding: schema guarantees a *_key/key field is a STRING, not that it's a
# real declared hyperparams name -- the model sometimes writes the literal number itself, e.g. Const(key="0.0")) ----


def test_repair_numeric_literal_keys_fixes_a_literal_number_used_as_a_key():
    bad = {
        **_VALID_DESIGN,
        "scale_expr": {"type": "Rsqrt", "eps_key": "1e-8", "x": {"type": "StateRef", "name": "v"}},
    }
    genome = _genome_from(bad)
    assert "1e-8" not in genome.hyperparams
    _repair_numeric_literal_keys(genome)
    assert genome.hyperparams["1e-8"] == pytest.approx(1e-8)
    assert validate_genome(genome)  # now passes the "*_key must exist in hyperparams" check


def test_repair_numeric_literal_keys_leaves_a_genuine_typo_alone():
    bad = {
        **_VALID_DESIGN,
        "scale_expr": {"type": "Rsqrt", "eps_key": "totally_undeclared_name", "x": {"type": "StateRef", "name": "v"}},
    }
    genome = _genome_from(bad)
    _repair_numeric_literal_keys(genome)
    assert "totally_undeclared_name" not in genome.hyperparams  # not a number -- correctly left for validate_genome
    assert not validate_genome(genome)


def test_repair_numeric_literal_keys_is_a_no_op_on_an_already_valid_genome():
    genome = _genome_from(_VALID_DESIGN)
    before = dict(genome.hyperparams)
    _repair_numeric_literal_keys(genome)
    assert genome.hyperparams == before


# --- _smoke_rank_key ---------------------------------------------------------


def _candidate_with_metrics(*, diverged=False, timed_out=False, val_acc=0.0) -> _ScreenedCandidate:
    metrics = SeedMetrics(0, val_acc, 0.5, None, None, 1.0, diverged, timed_out, 5, 5.0, 1.0, 1.0, 1.0, 1.0)
    return _ScreenedCandidate(
        genome=_genome_from(_VALID_DESIGN),
        hypothesis_text="n/a",
        engineer_result=EngineerResult(metrics=metrics, report="n/a", effective_lr=0.01),
        verdict=ReviewVerdict(accept=False, reasoning="n/a"),
        provenance={},
    )


def test_smoke_rank_key_prefers_not_diverged_over_diverged():
    healthy = _candidate_with_metrics(val_acc=0.05)
    diverged = _candidate_with_metrics(diverged=True, val_acc=0.9)  # even a fabricated high val_acc loses
    assert _smoke_rank_key(healthy) > _smoke_rank_key(diverged)


def test_smoke_rank_key_prefers_not_timed_out_over_timed_out():
    completed = _candidate_with_metrics(val_acc=0.05)
    timed_out = _candidate_with_metrics(timed_out=True, val_acc=0.9)
    assert _smoke_rank_key(completed) > _smoke_rank_key(timed_out)


def test_smoke_rank_key_prefers_higher_val_acc_among_equally_healthy():
    better = _candidate_with_metrics(val_acc=0.4)
    worse = _candidate_with_metrics(val_acc=0.1)
    assert _smoke_rank_key(better) > _smoke_rank_key(worse)


# --- DesignerAgent --------------------------------------------------------


def test_designer_parses_valid_response_on_first_try():
    backend = FakeBackend([_structured("faithful mapping", _VALID_DESIGN)])
    agent = DesignerAgent(backend)
    result = agent.design(_VALID_HYPOTHESIS, max_depth=6, lr=0.01, dry_run_steps=5, max_attempts=3)
    assert result is not None
    genome, rationale = result
    assert genome.name == "maxsign"
    assert rationale == "faithful mapping"
    assert backend.calls == 1
    assert backend.schemas[0] is not None  # requested Ollama structured output


def test_designer_recovers_after_one_bad_response():
    backend = FakeBackend(["not json at all", _structured("second try works", _VALID_DESIGN)])
    agent = DesignerAgent(backend)
    result = agent.design(_VALID_HYPOTHESIS, max_depth=6, lr=0.01, dry_run_steps=5, max_attempts=3)
    assert result is not None
    assert backend.calls == 2


def test_designer_returns_none_after_exhausting_attempts_on_invalid_genome():
    bad = {**_VALID_DESIGN, "direction_expr": {"type": "Const", "key": "phantom"}}
    backend = FakeBackend([_structured("plausible but broken", bad)] * 5)
    agent = DesignerAgent(backend)
    result = agent.design(_VALID_HYPOTHESIS, max_depth=6, lr=0.01, dry_run_steps=5, max_attempts=3)
    assert result is None
    assert backend.calls == 3


# --- EngineerAgent --------------------------------------------------------


def test_engineer_run_trains_and_uses_llm_report():
    backend = FakeBackend(["Training was stable and learned a bit above baseline."])
    agent = EngineerAgent(
        backend, task=_tiny_task(), epochs=1, lr=0.05, max_wall_time_s=10.0, device="cpu", baseline_acc=0.25
    )
    result = agent.run(_genome_from(_VALID_DESIGN), _VALID_HYPOTHESIS)
    assert result.report == "Training was stable and learned a bit above baseline."
    assert result.metrics.total_steps > 0


def test_engineer_run_uses_genomes_own_lr_over_the_smoke_default():
    genome_with_lr = _genome_from({**_VALID_DESIGN, "hyperparams": {**_VALID_DESIGN["hyperparams"], "lr": 0.2}})
    backend = FakeBackend(["Trained at the genome's own lr."])
    agent = EngineerAgent(
        backend, task=_tiny_task(), epochs=1, lr=0.05, max_wall_time_s=10.0, device="cpu", baseline_acc=0.25
    )
    result = agent.run(genome_with_lr, _VALID_HYPOTHESIS)
    assert result.effective_lr == 0.2
    assert "lr=0.2" in backend.prompts[0]
    assert "lr=0.05" not in backend.prompts[0]


def test_engineer_run_falls_back_to_engineer_default_lr_when_genome_has_none():
    genome = _genome_from(_VALID_DESIGN)
    assert "lr" not in genome.hyperparams
    backend = FakeBackend(["ok"])
    agent = EngineerAgent(
        backend, task=_tiny_task(), epochs=1, lr=0.05, max_wall_time_s=10.0, device="cpu", baseline_acc=0.25
    )
    result = agent.run(genome, _VALID_HYPOTHESIS)
    assert result.effective_lr == 0.05


def test_engineer_run_falls_back_to_templated_report_on_backend_error():
    backend = FakeBackend([LLMBackendError("down")])
    agent = EngineerAgent(
        backend, task=_tiny_task(), epochs=1, lr=0.05, max_wall_time_s=10.0, device="cpu", baseline_acc=0.25
    )
    result = agent.run(_genome_from(_VALID_DESIGN), _VALID_HYPOTHESIS)
    assert result.report.startswith("[fallback report]")


def test_engineer_run_catches_hard_training_exception(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr("optisearch.evolution.agents.evaluate_seed", _boom)
    backend = FakeBackend(["should never be called"])
    agent = EngineerAgent(
        backend, task=_tiny_task(), epochs=1, lr=0.05, max_wall_time_s=10.0, device="cpu", baseline_acc=0.25
    )
    result = agent.run(_genome_from(_VALID_DESIGN), _VALID_HYPOTHESIS)
    assert result.metrics.diverged is True
    assert "RuntimeError" in result.report
    assert backend.calls == 0


def test_fallback_engineer_report_covers_diverged_timed_out_and_success():
    diverged = SeedMetrics(0, 0.0, float("inf"), None, None, 1.0, True, False, 3, 3.0, 0, 0, 0, 0)
    timed_out = SeedMetrics(0, 0.0, float("inf"), None, None, 30.0, False, True, 5, 0.17, 0, 0, 0, 0)
    ok = SeedMetrics(0, 0.9, 0.1, 1, 1.0, 1.0, False, False, 10, 10.0, 1.0, 1.0, 1.0, 1.0)
    assert "diverged" in _fallback_engineer_report(diverged, 0.25)
    assert "timed out" in _fallback_engineer_report(timed_out, 0.25)
    assert "above baseline" in _fallback_engineer_report(ok, 0.25)


# --- ReviewerAgent --------------------------------------------------------


def _ok_metrics() -> SeedMetrics:
    return SeedMetrics(0, 0.9, 0.1, 1, 1.0, 1.0, False, False, 10, 10.0, 1.0, 1.0, 1.0, 1.0)


def test_reviewer_accepts_on_valid_accept_json():
    backend = FakeBackend([_fenced("looks good", {"verdict": "accept"})])
    agent = ReviewerAgent(backend)
    verdict = agent.review(
        _VALID_HYPOTHESIS, _genome_from(_VALID_DESIGN), "stable", _ok_metrics(), "synthetic", 1, 0.01, 0.25, 3
    )
    assert verdict.accept is True
    assert verdict.reasoning == "looks good"


def test_reviewer_rejects_on_valid_reject_json():
    backend = FakeBackend([_fenced("too weak", {"verdict": "reject"})])
    agent = ReviewerAgent(backend)
    verdict = agent.review(
        _VALID_HYPOTHESIS, _genome_from(_VALID_DESIGN), "weak", _ok_metrics(), "synthetic", 1, 0.01, 0.25, 3
    )
    assert verdict.accept is False


def test_reviewer_defaults_to_reject_on_unparseable_response():
    backend = FakeBackend(["I decline to answer in the requested format."] * 3)
    agent = ReviewerAgent(backend)
    verdict = agent.review(
        _VALID_HYPOTHESIS, _genome_from(_VALID_DESIGN), "n/a", _ok_metrics(), "synthetic", 1, 0.01, 0.25, 3
    )
    assert verdict.accept is False
    assert backend.calls == 3


def test_reviewer_defaults_to_reject_on_repeated_backend_errors():
    backend = FakeBackend([LLMBackendError("down")] * 2)
    agent = ReviewerAgent(backend)
    verdict = agent.review(
        _VALID_HYPOTHESIS, _genome_from(_VALID_DESIGN), "n/a", _ok_metrics(), "synthetic", 1, 0.01, 0.25, 2
    )
    assert verdict.accept is False
    assert backend.calls == 2


def test_reviewer_ignores_an_unrecognized_verdict_string():
    backend = FakeBackend([_fenced("hedging", {"verdict": "maybe"})])
    agent = ReviewerAgent(backend)
    verdict = agent.review(
        _VALID_HYPOTHESIS, _genome_from(_VALID_DESIGN), "n/a", _ok_metrics(), "synthetic", 1, 0.01, 0.25, 1
    )
    assert verdict.accept is False


def test_reviewer_rejects_gradient_independent_direction_without_calling_backend():
    # Round 2 tuning finding: a genome whose scale reaches Grad() but whose direction is just Param() (no gradient
    # dependence at all) used to slip past the Reviewer -- this is now a hard, deterministic pre-check.
    genome_independent_direction = _genome_from({
        **_VALID_DESIGN,
        "direction_expr": {"type": "Param"},
        "scale_expr": {"type": "Rsqrt", "eps_key": "eps", "x": {"type": "StateRef", "name": "v"}},
    })
    backend = FakeBackend([_fenced("looks good", {"verdict": "accept"})])  # would accept if the backend were asked
    agent = ReviewerAgent(backend)
    verdict = agent.review(
        _VALID_HYPOTHESIS, genome_independent_direction, "n/a", _ok_metrics(), "synthetic", 1, 0.01, 0.25, 1
    )
    assert verdict.accept is False
    assert backend.calls == 0  # rejected before spending a backend call
    assert "direction_expr never reaches Grad" in verdict.reasoning


def test_reviewer_accepts_direction_that_reaches_grad_via_state_defs():
    # direction_expr itself doesn't literally contain Grad(), but transitively reaches it through a StateRef --
    # must NOT be flagged by the new gate (matches dsl.validate._reachable_from_update's own transitivity rule).
    genome_indirect = _genome_from({
        **_VALID_DESIGN,
        "state_defs": {"m": {"type": "Lerp", "beta_key": "beta1", "a": {"type": "StateRef", "name": "m"},
                              "b": {"type": "Grad"}}},
        "direction_expr": {"type": "Sign", "x": {"type": "StateRef", "name": "m"}},
    })
    backend = FakeBackend([_fenced("looks good", {"verdict": "accept"})])
    agent = ReviewerAgent(backend)
    verdict = agent.review(
        _VALID_HYPOTHESIS, genome_indirect, "n/a", _ok_metrics(), "synthetic", 1, 0.01, 0.25, 1
    )
    assert backend.calls == 1  # NOT short-circuited -- direction does depend on the gradient, just indirectly
    assert verdict.accept is True


# --- MultiAgentImmigrantGenerator (full pipeline) ----------------------------


def _genome_from(payload: dict):
    from optisearch.dsl.genome import OptimizerGenome

    return OptimizerGenome.from_dict(payload)


def test_full_pipeline_accepts_on_first_attempt():
    backend = FakeBackend(
        [
            _VALID_HYPOTHESIS,
            _structured("faithful mapping", _VALID_DESIGN),
            "Training was stable and clearly above baseline.",
            _fenced("clear positive signal", {"verdict": "accept"}),
        ]
    )
    gen = MultiAgentImmigrantGenerator(
        backend=backend, pipeline_attempts=1, designer_attempts=1, reviewer_attempts=1,
        smoke_task=_tiny_task(), smoke_epochs=1, smoke_lr=0.05, smoke_max_wall_time_s=10.0,
        smoke_device="cpu", baseline_acc=0.25,
    )
    genome = gen.generate(random.Random(0), context={"max_genome_depth": 6, "lr": 0.001, "dry_run_steps": 5})
    assert genome is not None
    assert validate_genome(genome)
    assert backend.calls == 4
    meta = genome.metadata["agent_pipeline"]
    assert meta["theorist_hypothesis"] == _VALID_HYPOTHESIS.strip()
    assert meta["designer_rationale"] == "faithful mapping"
    assert meta["reviewer_reasoning"] == "clear positive signal"
    assert meta["admitted_via"] == "reviewer_accept"
    assert "smoke_metrics" in meta
    assert genome.name.startswith("agent-")


def test_full_pipeline_uses_designer_proposed_lr_not_the_smoke_default():
    # 0.01 (comfortably distinct from the 0.05 smoke default below) is also
    # chosen to actually pass validate_genome's dry-run magnitude check for
    # this fixture's Rsqrt-against-a-zero-initial-state first step -- see
    # this test's own diagnostic run if that ever needs re-deriving.
    design_with_lr = {**_VALID_DESIGN, "hyperparams": {**_VALID_DESIGN["hyperparams"], "lr": 0.01}}
    backend = FakeBackend(
        [
            _VALID_HYPOTHESIS,
            _structured("faithful mapping, lr=0.01 chosen for the sign-based direction", design_with_lr),
            "Trained at lr=0.01 as proposed by the Designer.",
            _fenced("clear positive signal", {"verdict": "accept"}),
        ]
    )
    gen = MultiAgentImmigrantGenerator(
        backend=backend, pipeline_attempts=1, designer_attempts=1, reviewer_attempts=1,
        smoke_task=_tiny_task(), smoke_epochs=1, smoke_lr=0.05, smoke_max_wall_time_s=10.0,
        smoke_device="cpu", baseline_acc=0.25,
    )
    genome = gen.generate(random.Random(0), context={"max_genome_depth": 6, "lr": 0.001, "dry_run_steps": 5})
    assert genome is not None
    assert genome.hyperparams["lr"] == 0.01
    assert genome.metadata["agent_pipeline"]["effective_lr"] == 0.01
    # the Reviewer prompt must have been told the REAL lr the candidate trained at, not the 0.05 smoke default.
    reviewer_prompt = backend.prompts[-1]
    assert "lr=0.01" in reviewer_prompt


def test_picks_best_of_n_smoke_result_when_reviewer_always_rejects():
    # Every attempt DOES produce a valid, really-trained genome -- just never an accepted one -- so the new
    # "repeat until accepted, else best-of-N" contract must return the best-trained one, NOT the random fallback.
    one_attempt = [
        _VALID_HYPOTHESIS,
        _structured("faithful mapping", _VALID_DESIGN),
        "Inconclusive smoke test.",
        _fenced("marginal, reject", {"verdict": "reject"}),
    ]
    backend = FakeBackend(one_attempt * 2)
    gen = MultiAgentImmigrantGenerator(
        backend=backend, pipeline_attempts=2, designer_attempts=1, reviewer_attempts=1,
        smoke_task=_tiny_task(), smoke_epochs=1, smoke_lr=0.05, smoke_max_wall_time_s=10.0,
        smoke_device="cpu", baseline_acc=0.25,
    )
    genome = gen.generate(random.Random(0), context={"max_operator_attempts": 30})
    assert genome is not None
    assert validate_genome(genome)
    assert backend.calls == 8
    meta = genome.metadata["agent_pipeline"]
    assert meta["admitted_via"] == "best_of_n_smoke_test"
    assert meta["reviewer_reasoning"] == "marginal, reject"


def test_falls_back_to_random_when_no_valid_genome_is_ever_produced():
    # Every Designer call returns unparseable garbage -- no attempt EVER reaches the Engineer/Reviewer, so there is
    # nothing to rank; this is the one case that must still fall back to RandomImmigrantGenerator.
    backend = FakeBackend([_VALID_HYPOTHESIS, "not json at all, sorry"] * 3)
    gen = MultiAgentImmigrantGenerator(
        backend=backend, pipeline_attempts=3, designer_attempts=1, reviewer_attempts=1,
        smoke_task=_tiny_task(), baseline_acc=0.25,
    )
    genome = gen.generate(random.Random(0), context={"max_operator_attempts": 30})
    assert genome is not None
    assert validate_genome(genome)
    assert backend.calls == 6  # 3 attempts x (1 theorist + 1 designer), Engineer/Reviewer never run
    assert "agent_pipeline" not in genome.metadata


def test_falls_back_to_random_when_theorist_always_fails():
    backend = FakeBackend([LLMBackendError("down")] * 5)
    gen = MultiAgentImmigrantGenerator(
        backend=backend, pipeline_attempts=3, designer_attempts=1, reviewer_attempts=1,
        smoke_task=_tiny_task(), baseline_acc=0.25,
    )
    genome = gen.generate(random.Random(0), context={"max_operator_attempts": 30})
    assert genome is not None
    assert validate_genome(genome)
    assert backend.calls == 3  # only the Theorist was ever called -- Designer/Engineer/Reviewer never run
    assert "agent_pipeline" not in genome.metadata


def test_pipeline_attempts_defaults_to_ten():
    gen = MultiAgentImmigrantGenerator(backend=FakeBackend([]), smoke_task=_tiny_task())
    assert gen.pipeline_attempts == 10


def test_generate_never_raises_across_many_calls():
    backend = FakeBackend([LLMBackendError("down")] * 200)
    gen = MultiAgentImmigrantGenerator(
        backend=backend, pipeline_attempts=2, designer_attempts=1, reviewer_attempts=1,
        smoke_task=_tiny_task(), baseline_acc=0.25,
    )
    rng = random.Random(42)
    for _ in range(5):
        genome = gen.generate(rng, context={"max_operator_attempts": 30})
        if genome is not None:
            validate_genome(genome)  # must not raise, regardless of validity


def test_constructor_reads_env_vars(monkeypatch):
    monkeypatch.setenv("OPTISEARCH_LLM_MODEL", "qwen2.5-coder:7b")
    monkeypatch.setenv("OPTISEARCH_AGENT_PIPELINE_ATTEMPTS", "5")
    monkeypatch.setenv("OPTISEARCH_AGENT_SMOKE_BASELINE_ACC", "0.2")
    gen = MultiAgentImmigrantGenerator(smoke_task=_tiny_task())
    assert gen.backend.model == "qwen2.5-coder:7b"
    assert gen.pipeline_attempts == 5
    assert gen.baseline_acc == pytest.approx(0.2)


# --- MultiAgentCrossoverOperator ---------------------------------------------

_PARENT_B_DESIGN = {
    "name": "parentB",
    "state_defs": {},
    "direction_expr": {"type": "Grad"},
    "scale_expr": {"type": "Const", "key": "one"},
    "hyperparams": {"one": 1.0},
    "weight_decay_mode": "none",
    "cautious": False,
    "orthogonalize_grad": False,
    "lars_trust_ratio": False,
    "metadata": {},
}


def _parent_genomes():
    a = _genome_from(_VALID_DESIGN)
    a.name = "parentA"
    b = _genome_from(_PARENT_B_DESIGN)
    return a, b


def test_crossover_accepts_on_first_attempt():
    child_design = {**_VALID_DESIGN, "name": "crossed"}
    backend = FakeBackend(
        [
            _structured("borrowed the running-max state from A, the fixed scale from B", child_design),
            "Trained fine on the smoke task.",
            _fenced("clear positive signal", {"verdict": "accept"}),
        ]
    )
    op = MultiAgentCrossoverOperator(
        backend=backend, crossover_attempts=1, reviewer_attempts=1, smoke_task=_tiny_task(),
        smoke_epochs=1, smoke_lr=0.05, smoke_max_wall_time_s=10.0, smoke_device="cpu", baseline_acc=0.25,
    )
    a, b = _parent_genomes()
    child = op.crossover(a, b, random.Random(0), context={"max_genome_depth": 6, "lr": 0.001, "dry_run_steps": 5})
    assert validate_genome(child)
    assert backend.calls == 3
    meta = child.metadata["agent_crossover"]
    assert meta["parent_a"] == "parentA"
    assert meta["parent_b"] == "parentB"
    assert meta["crossover_rationale"] == "borrowed the running-max state from A, the fixed scale from B"
    assert meta["admitted_via"] == "reviewer_accept"
    assert child.name.startswith("agent-cross(")


def test_crossover_picks_best_of_n_when_reviewer_always_rejects():
    child_design = {**_VALID_DESIGN, "name": "crossed"}
    one_attempt = [
        _structured("rationale", child_design),
        "Inconclusive.",
        _fenced("marginal, reject", {"verdict": "reject"}),
    ]
    backend = FakeBackend(one_attempt * 2)
    op = MultiAgentCrossoverOperator(
        backend=backend, crossover_attempts=2, reviewer_attempts=1, smoke_task=_tiny_task(),
        smoke_epochs=1, smoke_lr=0.05, smoke_max_wall_time_s=10.0, smoke_device="cpu", baseline_acc=0.25,
    )
    a, b = _parent_genomes()
    child = op.crossover(a, b, random.Random(0), context={"max_operator_attempts": 30})
    assert validate_genome(child)
    assert backend.calls == 6
    assert child.metadata["agent_crossover"]["admitted_via"] == "best_of_n_smoke_test"


def test_crossover_falls_back_to_random_crossover_when_no_valid_child_is_ever_produced():
    backend = FakeBackend(["not json at all"] * 3)
    op = MultiAgentCrossoverOperator(
        backend=backend, crossover_attempts=3, reviewer_attempts=1, smoke_task=_tiny_task(), baseline_acc=0.25,
    )
    a, b = _parent_genomes()
    child = op.crossover(a, b, random.Random(0), context={"max_operator_attempts": 30})
    assert validate_genome(child)
    assert backend.calls == 3  # only the crossover-generation call per attempt, Engineer/Reviewer never run
    assert "agent_crossover" not in child.metadata


def test_crossover_attempts_defaults_to_ten():
    op = MultiAgentCrossoverOperator(backend=FakeBackend([]), smoke_task=_tiny_task())
    assert op.crossover_attempts == 10


def test_crossover_never_raises_across_many_calls():
    backend = FakeBackend([LLMBackendError("down")] * 200)
    op = MultiAgentCrossoverOperator(
        backend=backend, crossover_attempts=2, reviewer_attempts=1, smoke_task=_tiny_task(), baseline_acc=0.25,
    )
    a, b = _parent_genomes()
    rng = random.Random(42)
    for _ in range(5):
        child = op.crossover(a, b, rng, context={"max_operator_attempts": 30})
        validate_genome(child)  # must not raise, regardless of validity


def test_crossover_constructor_reads_env_vars(monkeypatch):
    monkeypatch.setenv("OPTISEARCH_LLM_MODEL", "qwen2.5-coder:7b")
    monkeypatch.setenv("OPTISEARCH_AGENT_CROSSOVER_ATTEMPTS", "7")
    op = MultiAgentCrossoverOperator(smoke_task=_tiny_task())
    assert op.backend.model == "qwen2.5-coder:7b"
    assert op.crossover_attempts == 7
