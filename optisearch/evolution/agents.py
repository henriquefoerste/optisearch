"""Four-agent LLM pipeline for designing brand-new optimizer genomes end to
end: a **Theorist** proposes a natural-language hypothesis for a new
mechanism, a **Designer** instantiates it faithfully as an `OptimizerGenome`
in the DSL, an **Engineer** compiles and really trains it on a small, fast
smoke task and writes a factual report of what happened, and a **Reviewer**
decides whether the candidate is worth the (much more expensive) real fitness
evaluation or should be discarded.

Two operators wire this up:

- `MultiAgentImmigrantGenerator` implements `ImmigrantGenerator` (see
  `evolution/immigrant.py`) -- Theorist proposes a hypothesis from scratch,
  Designer instantiates it.
- `MultiAgentCrossoverOperator` implements `CrossoverOperator` (see
  `evolution/crossover.py`) -- same Engineer/Reviewer screening loop, but the
  candidate-producing step is an LLM crossover of two specific parents
  (`llm_prompt.py::build_crossover_prompt`, same as `LLMCrossoverOperator`)
  instead of a Theorist/Designer pair; there is no separate "hypothesis" to
  propose, the crossover prompt/rationale IS the design brief.

Both plug into `evolution/loop.py` exactly like their non-agentic
counterparts (`RandomImmigrantGenerator`/`LLMImmigrantGenerator`,
`RandomCrossover`/`LLMCrossoverOperator`) -- same `immigrant_count`/
`crossover_prob` slots, same `validate_genome` safety gate applied to
whatever the LLM produces before it ever reaches the Engineer. Select either
the same way as any other operator:

    operators:
      immigrant: "optisearch.evolution.agents:MultiAgentImmigrantGenerator"
      crossover: "optisearch.evolution.agents:MultiAgentCrossoverOperator"

## The screening loop: repeat until accepted, else best-of-N

Both operators repeat their whole "produce a candidate, train it for real on
the smoke task, ask the Reviewer" cycle up to `pipeline_attempts` (immigrant)
/ `crossover_attempts` (crossover) times, defaulting to 10. The FIRST attempt
the Reviewer accepts is returned immediately, no further attempts are spent.
If NONE of the attempts get accepted, the candidate that trained BEST on the
smoke task across all attempts is used instead (ranked by: not diverged,
then not timed out, then highest val_acc -- see `_smoke_rank_key`) --
NOT a random fallback. A random fallback (`RandomImmigrantGenerator`/
`RandomCrossover`) is the LAST resort, reserved for the case where not even
ONE attempt produced a genome that passed `validate_genome` at all (e.g. the
backend is unreachable, or the LLM never once returns parseable JSON) --
there is then nothing to rank, so a random genome/splice is the only option
left. `genome.metadata["agent_pipeline"]`/`["agent_crossover"]` records
which path admitted the final genome via its `"admitted_via"` field
(`"reviewer_accept"` or `"best_of_n_smoke_test"`), so telemetry always shows
which one happened.

This pipeline is substantially more expensive per slot than
`LLMImmigrantGenerator`/`LLMCrossoverOperator` -- one attempt is up to (for
immigrants) 1 Theorist call + up to `designer_attempts` Designer calls, or
(for crossover) 1 LLM crossover call, PLUS in both cases one REAL (if
small/fast) training run + 1 Engineer report call + up to `reviewer_attempts`
Reviewer calls -- repeated up to 10 times by default. Keep
`EvolutionConfig.immigrant_count`/the crossover slot count modest; the point
is a small number of thoroughly screened candidates per generation, not a
replacement for the cheap, high-volume single-shot operators.

Configured entirely through environment variables (constructed with zero
arguments from a dotted path by `cli.py`, same as every other operator):
`OPTISEARCH_LLM_HOST`/`OPTISEARCH_LLM_MODEL`/`OPTISEARCH_LLM_TIMEOUT`/
`OPTISEARCH_LLM_TEMPERATURE` (shared backend config, see
`llm_backend.py::backend_from_env`), `OPTISEARCH_AGENT_PIPELINE_ATTEMPTS`
(immigrant, default 10), `OPTISEARCH_AGENT_CROSSOVER_ATTEMPTS` (crossover,
default 10), `OPTISEARCH_AGENT_DESIGNER_ATTEMPTS` (default 3 -- raised from 2 during
tuning after observing many Designer failures succeed on a bare retry, see
experiments/AGENT_IMMIGRANT_TUNING_REPORT.md),
`OPTISEARCH_AGENT_REVIEWER_ATTEMPTS` (default 2),
`OPTISEARCH_AGENT_SMOKE_EPOCHS` (default 1), `OPTISEARCH_AGENT_SMOKE_LR`
(default 0.01 -- deliberately independent of the search's own `lr`, since
the smoke task is a fixed small proxy, not whatever model/task the real
search is configured for), `OPTISEARCH_AGENT_SMOKE_MAX_WALL_TIME_S`
(default 30), `OPTISEARCH_AGENT_SMOKE_DEVICE` (default "cpu"),
`OPTISEARCH_AGENT_SMOKE_BASELINE_ACC` (default 0.1, matching the default
smoke task's 10 balanced classes), `OPTISEARCH_AGENT_SMOKE_SUBSET_SIZE`
(default 512), `OPTISEARCH_AGENT_SMOKE_VAL_SIZE` (default 128).
"""

from __future__ import annotations

import dataclasses
import json
import os
import random

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Grad, StateRef, count_nodes, iter_nodes, tree_depth
from optisearch.dsl.validate import DEFAULT_DRY_RUN_LR, DEFAULT_DRY_RUN_STEPS, DEFAULT_MAX_DEPTH, validate_genome
from optisearch.evolution.crossover import CrossoverOperator, RandomCrossover, _short
from optisearch.evolution.immigrant import ImmigrantGenerator, RandomImmigrantGenerator
from optisearch.evolution.llm_backend import LLMBackend, LLMBackendError, backend_from_env
from optisearch.evolution.llm_prompt import (
    PromptExtractionError,
    build_crossover_prompt,
    build_designer_prompt,
    build_engineer_report_prompt,
    build_reviewer_prompt,
    build_theorist_prompt,
    genome_json_schema,
    split_rationale_and_json,
)
from optisearch.fitness.evaluator import SeedMetrics, evaluate_seed
from optisearch.fitness.tasks import ProxyTask, cifar_cnn_task
from optisearch.library import known_optimizers as lib

_KNOWN_OPTIMIZER_NAMES = tuple(lib.ALL_FACTORIES.keys())


def _complexity(genome: OptimizerGenome) -> tuple[int, int]:
    trees = [genome.direction_expr, genome.scale_expr, *genome.state_defs.values()]
    return sum(count_nodes(t) for t in trees), max(tree_depth(t) for t in trees)


def _direction_depends_on_gradient(genome: OptimizerGenome) -> bool:
    """Whether `direction_expr` ALONE (transitively through `StateRef` into
    the `state_defs` entries it names, same walk `dsl.validate`'s
    `_reachable_from_update` uses for direction+scale together) reaches a
    `Grad()` node. Narrower, deliberately, than `validate_genome`'s own
    gradient-reachability check, which is an OR across direction AND scale
    -- `validate.py`'s own docstring documents that permissiveness as
    intentional ("how much a genome should lean on the gradient... is a
    matter of quality, left to fitness-driven selection"), correct for a
    structural gate every genome passes through regardless of origin.
    The Reviewer is a different kind of gate (an LLM-pipeline-specific
    QUALITY screen), and Round 2 tuning found a real example this
    permissiveness let through it: an accepted genome with
    `direction_expr = Param()` -- the update's primary direction never
    touches the gradient at all, closer to pure exponential decay than
    gradient descent, and the Reviewer's own reasoning gave no sign it
    noticed even with the full genome JSON in front of it. Exposed as a
    hard, deterministic fact `ReviewerAgent.review` gates on directly,
    not left for the LLM to (unreliably) derive from the raw tree."""
    visited: set[str] = set()

    def walk(node):
        for n in iter_nodes(node):
            yield n
            if isinstance(n, StateRef) and n.name in genome.state_defs and n.name not in visited:
                visited.add(n.name)
                yield from walk(genome.state_defs[n.name])

    return any(isinstance(n, Grad) for n in walk(genome.direction_expr))


def _repair_numeric_literal_keys(genome: OptimizerGenome) -> OptimizerGenome:
    """Round 2 tuning finding: even with `genome_json_schema()` guaranteeing
    every `"key"`/`"*_key"` field is a STRING, the model still sometimes
    writes the literal number itself in that slot (`Const(key="1e-8")`,
    `Const(key="0.0")`) instead of a symbolic hyperparams name -- a schema
    can enforce TYPE, not this kind of semantic intent. Whenever such a
    reference isn't already a declared `hyperparams` key AND parses cleanly
    as a float, this is almost certainly exactly that mistake (a real typo'd
    symbolic name, e.g. `"sg_prev"`, does NOT parse as a float and is left
    alone -- `validate_genome` still rejects those, which is correct, since
    guessing a value for a genuinely undeclared name would be fabricating
    intent, not repairing a mechanical slip). Mutates `genome.hyperparams`
    in place and returns it for convenient chaining; safe to call on every
    genome regardless of whether it needs repair (a no-op otherwise)."""
    trees = [genome.direction_expr, genome.scale_expr, *genome.state_defs.values()]
    for tree in trees:
        for node in iter_nodes(tree):
            for f in dataclasses.fields(node):
                if f.name != "key" and not f.name.endswith("_key"):
                    continue
                key = getattr(node, f.name)
                if key in genome.hyperparams:
                    continue
                try:
                    value = float(key)
                except (TypeError, ValueError):
                    continue
                genome.hyperparams[key] = value
    return genome


def _extract_hypothesis_name(hypothesis: str) -> str:
    """Pull the `NAME:` line out of a Theorist hypothesis (see
    `build_theorist_prompt`'s labeled format) for `avoid_titles` tracking.
    Falls back to a truncated prefix of the whole hypothesis if the model
    didn't follow the format -- this is only used to nudge future Theorist
    calls away from repeats, not parsed for correctness anywhere. Strips a
    single layer of markdown bold (`**NAME:** X**` -> `X`) before and after
    the colon -- Round 2 tuning found this is the model's most common way of
    not following the "plain text, no markdown" instruction verbatim, and
    the un-stripped `**` noise was polluting `avoid_titles` with near-
    duplicate-looking entries (`"** ExpDecayAdam"` vs `"ExpDecayAdam**"`).
    Doesn't handle doubled/nested bold (`"** **X** **"`) -- a rarer case,
    left to the truncated-prefix fallback rather than a full markdown
    parser for what is only a cosmetic tracking field."""
    for line in hypothesis.splitlines():
        stripped = line.strip().strip("*").strip()
        if stripped.upper().startswith("NAME:"):
            return stripped.split(":", 1)[1].strip().strip("*").strip()
    return hypothesis[:40].strip()


# --- Theorist -----------------------------------------------------------


class TheoristAgent:
    """Wraps an `LLMBackend` to produce ONE natural-language optimizer
    hypothesis (`build_theorist_prompt`) -- no DSL/JSON involved, so there
    is nothing here for `validate_genome` to check; the Designer stage is
    what turns this into something that can fail validation. Returns `None`
    (rather than an empty/garbage string) if the backend is unreachable or
    returns nothing usable, so `MultiAgentImmigrantGenerator` can skip
    straight to its next pipeline attempt without the Designer having to
    guess at an empty hypothesis."""

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def propose(
        self, focus_index: int, known_names: tuple[str, ...], avoid_titles: tuple[str, ...] = ()
    ) -> str | None:
        prompt = build_theorist_prompt(focus_index=focus_index, known_names=known_names, avoid_titles=avoid_titles)
        try:
            text = self.backend.generate(prompt).strip()
        except LLMBackendError:
            return None
        return text or None


# --- Designer -------------------------------------------------------------


class DesignerAgent:
    """Wraps an `LLMBackend` to turn one Theorist hypothesis into a
    validated `OptimizerGenome`. Requests structured output
    (`genome_json_schema()`, passed as `LLMBackend.generate(...,
    schema=...)`) so the response is guaranteed well-formed JSON shaped
    `{"rationale": ..., "genome": ...}` -- no fence-searching, and no more
    of the malformed-brace/invented-node-name failures this pipeline's own
    tuning history (see `experiments/AGENT_IMMIGRANT_TUNING_REPORT.md`)
    root-caused to a 7B model losing track of nesting on deep trees. That
    guarantee is STRUCTURAL only (a backend that ignores `schema` just gets
    plain, unconstrained text back, handled by the same `except` clause as
    before); `validate_genome` remains the gate for everything the schema
    can't express (a `"*_key"` naming a hyperparam that doesn't exist, a
    `StateRef` to a missing buffer, gradient-reachability, dry-run
    stability) -- same "retry the same prompt a few times, LLM sampling is
    stochastic" contract as `LLMCrossoverOperator`/`LLMImmigrantGenerator`.
    Unlike those two, returning `None` here does NOT trigger a random
    fallback by itself -- `MultiAgentImmigrantGenerator` treats a failed
    Designer as "this hypothesis didn't pan out, ask the Theorist for a
    fresh one" rather than substituting a random genome for a hypothesis
    nobody asked for."""

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def design(
        self, hypothesis: str, max_depth: int, lr: float, dry_run_steps: int, max_attempts: int
    ) -> tuple[OptimizerGenome, str] | None:
        prompt = build_designer_prompt(hypothesis, max_depth)
        schema = genome_json_schema()
        for _attempt in range(max_attempts):
            try:
                raw_text = self.backend.generate(prompt, schema=schema)
                data = json.loads(raw_text)
                rationale = data["rationale"]
                genome = _repair_numeric_literal_keys(OptimizerGenome.from_dict(data["genome"]))
            except (
                LLMBackendError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                AttributeError,
            ):
                continue
            if not validate_genome(genome, max_depth=max_depth, lr=lr, dry_run_steps=dry_run_steps):
                continue
            return genome, rationale
        return None


# --- Engineer ---------------------------------------------------------------


@dataclasses.dataclass
class EngineerResult:
    metrics: SeedMetrics
    report: str
    # The lr this candidate was ACTUALLY trained at -- `genome.hyperparams["lr"]`
    # (the Designer's own proposed value) when present, else `EngineerAgent.lr`'s
    # generic smoke-test fallback. Downstream reporting/review prompts must use
    # THIS, not `EngineerAgent.lr` blindly, or they'd state a wrong number
    # whenever the genome carries its own lr -- exactly the kind of fabricated
    # number `build_engineer_report_prompt`'s "CRITICAL" instruction forbids.
    effective_lr: float


def _fallback_engineer_report(metrics: SeedMetrics, baseline_acc: float) -> str:
    """Deterministic, non-LLM report used when the Engineer's own backend
    call fails or returns nothing -- built directly from `metrics` so the
    pipeline can still reach the Reviewer with a usable (if terser) summary
    instead of aborting the whole attempt over one failed LLM call."""
    if metrics.diverged:
        return f"[fallback report] Training diverged after {metrics.total_steps} step(s)."
    if metrics.timed_out:
        return (
            f"[fallback report] Training timed out after {metrics.total_steps} step(s), "
            f"wall_time_s={metrics.wall_time_s:.1f}."
        )
    learned = metrics.val_acc > baseline_acc
    return (
        f"[fallback report] Completed {metrics.total_steps} step(s) in {metrics.wall_time_s:.1f}s. "
        f"val_acc={metrics.val_acc:.4f} (baseline={baseline_acc:.4f}, "
        f"{'above' if learned else 'at/below'} baseline), val_loss={metrics.val_loss:.4f}. "
        f"grad_norm_mean={metrics.grad_norm_mean:.4g}, update_norm_mean={metrics.update_norm_mean:.4g}."
    )


class EngineerAgent:
    """Compiles a genome and trains it for real on a small, fast smoke task
    (`fitness.evaluator.evaluate_seed`) -- deterministic, no LLM involved in
    the training itself -- then asks the LLM for a strictly-grounded prose
    report of what happened (`build_engineer_report_prompt`), for the
    Reviewer to read. `run` never raises: a genome that reaches here already
    passed `validate_genome`'s own dry run (via `DesignerAgent`), so a hard
    exception during REAL training (as opposed to the ordinary NaN/timeout
    paths `evaluate_seed` already handles internally) is unexpected, but is
    still caught and reported as a failure rather than propagated --
    consistent with every other operator in this pipeline never raising out
    of its public method."""

    def __init__(
        self,
        backend: LLMBackend,
        task: ProxyTask,
        epochs: int,
        lr: float,
        max_wall_time_s: float,
        device: str,
        baseline_acc: float,
    ) -> None:
        self.backend = backend
        self.task = task
        self.epochs = epochs
        self.lr = lr
        self.max_wall_time_s = max_wall_time_s
        self.device = device
        self.baseline_acc = baseline_acc

    def run(self, genome: OptimizerGenome, hypothesis: str) -> EngineerResult:
        # The Designer is instructed to propose hyperparams["lr"] as this
        # genome's OWN characteristic base learning rate (see
        # `build_designer_prompt`) -- `dsl/compiler.py::compile()` already
        # honors that automatically wherever it compiles this genome, but
        # `effective_lr` is computed here too so the report/review prompts
        # below state the number that was ACTUALLY used, not this agent's
        # generic smoke-test default (`self.lr`) when the two differ.
        effective_lr = genome.hyperparams.get("lr", self.lr)
        try:
            metrics = evaluate_seed(
                genome, self.task, effective_lr, seed=0, epochs=self.epochs,
                max_wall_time_s=self.max_wall_time_s, device=self.device,
            )
        except Exception as exc:  # noqa: BLE001 -- see class docstring
            metrics = SeedMetrics(
                seed=0,
                val_acc=0.0,
                val_loss=float("inf"),
                epoch_to_target_loss=None,
                wall_time_to_target_s=None,
                wall_time_s=0.0,
                diverged=True,
                timed_out=False,
                total_steps=0,
                steps_per_second=0.0,
                grad_norm_mean=0.0,
                grad_norm_final=0.0,
                update_norm_mean=0.0,
                update_norm_final=0.0,
            )
            report = f"[fallback report] Training raised {type(exc).__name__}: {exc}. Treated as a divergence failure."
            return EngineerResult(metrics=metrics, report=report, effective_lr=effective_lr)

        node_count, depth = _complexity(genome)
        prompt = build_engineer_report_prompt(
            hypothesis=hypothesis,
            genome_name=genome.name,
            node_count=node_count,
            tree_depth=depth,
            cautious=genome.cautious,
            orthogonalize_grad=genome.orthogonalize_grad,
            lars_trust_ratio=genome.lars_trust_ratio,
            weight_decay_mode=genome.weight_decay_mode,
            task_name=self.task.name,
            epochs=self.epochs,
            lr=effective_lr,
            metrics=metrics.to_dict(),
            baseline_acc=self.baseline_acc,
        )
        try:
            report = self.backend.generate(prompt).strip()
        except LLMBackendError:
            report = ""
        if not report:
            report = _fallback_engineer_report(metrics, self.baseline_acc)
        return EngineerResult(metrics=metrics, report=report, effective_lr=effective_lr)


# --- Reviewer -----------------------------------------------------------


@dataclasses.dataclass
class ReviewVerdict:
    accept: bool
    reasoning: str


class ReviewerAgent:
    """Final accept/reject gate (`build_reviewer_prompt`). Parses a fenced
    ```json {"verdict": "accept"|"reject"} block the same way every
    JSON-producing prompt in this pipeline is parsed; unlike a genome (where
    a parse failure can fall back to a KNOWN-SAFE random alternative), there
    is no safe substitute for a verdict the model failed to give clearly --
    so any parse failure, unrecognized verdict string, or repeated backend
    error defaults to REJECT after exhausting `max_attempts`, never ACCEPT.
    This mirrors the reviewer prompt's own "default to reject when evidence
    is weak" instruction at the code level, not just the prompt level."""

    def __init__(self, backend: LLMBackend) -> None:
        self.backend = backend

    def review(
        self,
        hypothesis: str,
        genome: OptimizerGenome,
        engineer_report: str,
        metrics: SeedMetrics,
        task_name: str,
        epochs: int,
        lr: float,
        baseline_acc: float,
        max_attempts: int,
    ) -> ReviewVerdict:
        # Hard, deterministic gate -- see _direction_depends_on_gradient's
        # docstring for why this can't be left to the LLM's own reading of
        # the tree. No backend call spent on a genome that fails it.
        if not _direction_depends_on_gradient(genome):
            return ReviewVerdict(
                accept=False,
                reasoning=(
                    "Rejected by a deterministic pre-check: direction_expr never reaches Grad() (even transitively "
                    "through state_defs), so the update's primary direction does not depend on the gradient at all "
                    "-- closer to pure decay/normalization than gradient-based optimization, regardless of what the "
                    "scale expression does."
                ),
            )
        node_count, depth = _complexity(genome)
        prompt = build_reviewer_prompt(
            hypothesis=hypothesis,
            genome_json=json.dumps(genome.to_dict(), indent=2),
            node_count=node_count,
            tree_depth=depth,
            known_names=_KNOWN_OPTIMIZER_NAMES,
            engineer_report=engineer_report,
            task_name=task_name,
            epochs=epochs,
            lr=lr,
            metrics=metrics.to_dict(),
            baseline_acc=baseline_acc,
        )
        for _attempt in range(max_attempts):
            try:
                raw_text = self.backend.generate(prompt)
                rationale, json_text = split_rationale_and_json(raw_text)
                data = json.loads(json_text)
                verdict = str(data["verdict"]).strip().lower()
            except (LLMBackendError, PromptExtractionError, json.JSONDecodeError, KeyError, TypeError):
                continue
            if verdict not in ("accept", "reject"):
                continue
            return ReviewVerdict(accept=verdict == "accept", reasoning=rationale)
        return ReviewVerdict(
            accept=False, reasoning="reviewer response could not be parsed after all attempts; defaulting to reject"
        )


# --- Shared screening-loop machinery (used by both operators below) --------


@dataclasses.dataclass
class _ScreenedCandidate:
    """One fully-screened attempt: a genome that passed `validate_genome`,
    was really trained on the smoke task, and was reviewed -- whether or not
    the Reviewer accepted it. `provenance` holds whatever stage-specific
    fields (`theorist_hypothesis`/`designer_rationale` for an immigrant,
    `parent_a`/`parent_b`/`crossover_rationale` for a crossover child) get
    merged into `genome.metadata` if this candidate ends up being the one
    returned -- see `_attach_pipeline_metadata`."""

    genome: OptimizerGenome
    hypothesis_text: str  # what was shown to the Engineer/Reviewer as "the design brief"
    engineer_result: EngineerResult
    verdict: ReviewVerdict
    provenance: dict


def _smoke_rank_key(candidate: _ScreenedCandidate) -> tuple[bool, bool, float]:
    """Ranking key for "which attempt trained best on the smoke test" when
    no attempt gets a Reviewer accept (see module docstring's "repeat until
    accepted, else best-of-N" section). Higher is better: prefer NOT
    diverged, then NOT timed out, then higher val_acc -- deliberately the
    same ordering `_fallback_engineer_report` already uses to describe a
    result in prose, just turned into a sortable tuple. `max()` over this
    key picks the healthiest, best-learning candidate among a set that the
    Reviewer rejected outright; it does not second-guess an actual REJECT
    verdict's correctness, only picks the least-bad option when every
    verdict this round was reject."""
    m = candidate.engineer_result.metrics
    return (not m.diverged, not m.timed_out, m.val_acc)


def _attach_pipeline_metadata(
    genome: OptimizerGenome,
    metadata_key: str,
    model_name: str,
    provenance: dict,
    engineer_result: EngineerResult,
    verdict: ReviewVerdict,
    admitted_via: str,
) -> None:
    """Records the full reasoning chain on the genome that's about to be
    returned, at `genome.metadata[metadata_key]` -- `admitted_via` is either
    `"reviewer_accept"` (this exact candidate got a real ACCEPT verdict) or
    `"best_of_n_smoke_test"` (every attempt this round was rejected; this is
    just the healthiest one of them, see `_smoke_rank_key`) -- telemetry
    should always be able to tell the two apart, they are very different
    strength claims about the same genome."""
    genome.metadata[metadata_key] = {
        "model": model_name,
        **provenance,
        "engineer_report": engineer_result.report,
        "effective_lr": engineer_result.effective_lr,
        "smoke_metrics": engineer_result.metrics.to_dict(),
        "reviewer_reasoning": verdict.reasoning,
        "admitted_via": admitted_via,
    }


# --- Pipeline orchestrator ------------------------------------------------


_DEFAULT_PIPELINE_ATTEMPTS = 10
_DEFAULT_CROSSOVER_ATTEMPTS = 10
_DEFAULT_DESIGNER_ATTEMPTS = 3
_DEFAULT_REVIEWER_ATTEMPTS = 2
_DEFAULT_SMOKE_EPOCHS = 1
_DEFAULT_SMOKE_LR = 0.01
_DEFAULT_SMOKE_MAX_WALL_TIME_S = 30.0
_DEFAULT_SMOKE_DEVICE = "cpu"
_DEFAULT_SMOKE_BASELINE_ACC = 0.1
_DEFAULT_SMOKE_SUBSET_SIZE = 512
_DEFAULT_SMOKE_VAL_SIZE = 128


def _default_smoke_task() -> ProxyTask:
    """The Engineer's quick-training sanity check: a small CIFAR-10 CNN
    slice (a few seconds on CPU), independent of whatever task the main
    evolutionary search itself is configured for -- this is a cheap "does it
    learn at all" screen, not a stand-in for the real fitness evaluator
    `EvolutionLoop` uses once a genome is admitted. Deliberately a real
    conv/BatchNorm-heavy CNN (`fitness.tasks.cifar_cnn_task`'s `_SmallCNN`)
    rather than a plain MLP -- this project's own CIFAR-100/ResNet search
    configs (`experiments/configs/tier2_cifar100_*.yaml`) are exactly the
    kind of image-classification, conv-network search this smoke test should
    predict well for, and a dense-MLP-on-MNIST smoke signal (this module's
    original default) has no BatchNorm/conv-specific failure mode to catch at
    all. Still not identical to whatever specific model/task a given search
    actually runs (CIFAR-10 vs CIFAR-100/ResNet-20, or an entirely different
    task like the char-LM/Llama ones) -- pass a custom `smoke_task=` for a
    closer match (e.g. a tiny slice of the real search task itself) if that
    mismatch matters for your run. The default random-guess baseline accuracy
    for THIS specific task (10 balanced classes) is ~0.1, matching
    `_DEFAULT_SMOKE_BASELINE_ACC` -- override both together (a custom
    `smoke_task=`/`baseline_acc=`) if you swap the task."""
    return cifar_cnn_task(
        subset_size=int(os.environ.get("OPTISEARCH_AGENT_SMOKE_SUBSET_SIZE", str(_DEFAULT_SMOKE_SUBSET_SIZE))),
        val_size=int(os.environ.get("OPTISEARCH_AGENT_SMOKE_VAL_SIZE", str(_DEFAULT_SMOKE_VAL_SIZE))),
    )


class MultiAgentImmigrantGenerator(ImmigrantGenerator):
    """Orchestrates Theorist -> Designer -> Engineer -> Reviewer into one
    `ImmigrantGenerator`. One `generate()` call runs up to `pipeline_attempts`
    full cycles (a fresh hypothesis each time): the first cycle whose
    Designer output validates AND whose Reviewer verdict is "accept" is
    returned immediately; if none of them get accepted, the cycle that
    trained BEST on the smoke task among all attempts is used instead (see
    module docstring's "repeat until accepted, else best-of-N" section and
    `_smoke_rank_key`) -- only if NOT EVEN ONE attempt produced a
    validate_genome-passing genome at all does this fall back to
    `RandomImmigrantGenerator`. The whole reasoning chain is attached at
    `genome.metadata["agent_pipeline"]` (hypothesis, designer rationale,
    engineer report + raw smoke metrics, reviewer reasoning, and
    `admitted_via`) for telemetry. Never raises, never returns an invalid
    genome, same contract as `LLMImmigrantGenerator`.

    See this module's docstring for environment variable configuration and
    the cost tradeoff versus `LLMImmigrantGenerator`."""

    def __init__(
        self,
        backend: LLMBackend | None = None,
        pipeline_attempts: int | None = None,
        designer_attempts: int | None = None,
        reviewer_attempts: int | None = None,
        smoke_task: ProxyTask | None = None,
        smoke_epochs: int | None = None,
        smoke_lr: float | None = None,
        smoke_max_wall_time_s: float | None = None,
        smoke_device: str | None = None,
        baseline_acc: float | None = None,
    ) -> None:
        # `_resolve_operator` (cli.py) constructs operators with zero
        # arguments via a dotted import path, so configuration has to come
        # from the environment rather than constructor kwargs for the
        # production wiring path; tests instantiate this class directly
        # with explicit kwargs (in particular `backend=`/`smoke_task=`)
        # instead of going through that path.
        self.backend = backend or backend_from_env()
        self.pipeline_attempts = pipeline_attempts or int(
            os.environ.get("OPTISEARCH_AGENT_PIPELINE_ATTEMPTS", str(_DEFAULT_PIPELINE_ATTEMPTS))
        )
        self.designer_attempts = designer_attempts or int(
            os.environ.get("OPTISEARCH_AGENT_DESIGNER_ATTEMPTS", str(_DEFAULT_DESIGNER_ATTEMPTS))
        )
        self.reviewer_attempts = reviewer_attempts or int(
            os.environ.get("OPTISEARCH_AGENT_REVIEWER_ATTEMPTS", str(_DEFAULT_REVIEWER_ATTEMPTS))
        )
        epochs = smoke_epochs or int(os.environ.get("OPTISEARCH_AGENT_SMOKE_EPOCHS", str(_DEFAULT_SMOKE_EPOCHS)))
        lr = smoke_lr or float(os.environ.get("OPTISEARCH_AGENT_SMOKE_LR", str(_DEFAULT_SMOKE_LR)))
        max_wall_time_s = smoke_max_wall_time_s or float(
            os.environ.get("OPTISEARCH_AGENT_SMOKE_MAX_WALL_TIME_S", str(_DEFAULT_SMOKE_MAX_WALL_TIME_S))
        )
        device = smoke_device or os.environ.get("OPTISEARCH_AGENT_SMOKE_DEVICE", _DEFAULT_SMOKE_DEVICE)
        self.baseline_acc = baseline_acc or float(
            os.environ.get("OPTISEARCH_AGENT_SMOKE_BASELINE_ACC", str(_DEFAULT_SMOKE_BASELINE_ACC))
        )

        self._theorist = TheoristAgent(self.backend)
        self._designer = DesignerAgent(self.backend)
        self._engineer = EngineerAgent(
            self.backend,
            task=smoke_task or _default_smoke_task(),
            epochs=epochs,
            lr=lr,
            max_wall_time_s=max_wall_time_s,
            device=device,
            baseline_acc=self.baseline_acc,
        )
        self._reviewer = ReviewerAgent(self.backend)
        self._fallback = RandomImmigrantGenerator()
        self._focus_counter = 0
        self._recent_hypothesis_names: list[str] = []

    def generate(self, rng: random.Random, context: dict | None = None) -> OptimizerGenome | None:
        ctx = context or {}
        max_depth = ctx.get("max_genome_depth", DEFAULT_MAX_DEPTH)
        admit_lr = ctx.get("lr", DEFAULT_DRY_RUN_LR)
        dry_run_steps = ctx.get("dry_run_steps", DEFAULT_DRY_RUN_STEPS)

        best: _ScreenedCandidate | None = None
        for _pipeline_attempt in range(self.pipeline_attempts):
            hypothesis = self._theorist.propose(
                focus_index=self._focus_counter,
                known_names=_KNOWN_OPTIMIZER_NAMES,
                avoid_titles=tuple(self._recent_hypothesis_names[-5:]),
            )
            self._focus_counter += 1
            if hypothesis is None:
                continue
            self._recent_hypothesis_names.append(_extract_hypothesis_name(hypothesis))

            designed = self._designer.design(
                hypothesis, max_depth=max_depth, lr=admit_lr, dry_run_steps=dry_run_steps,
                max_attempts=self.designer_attempts,
            )
            if designed is None:
                continue
            genome, designer_rationale = designed

            engineer_result = self._engineer.run(genome, hypothesis)
            verdict = self._reviewer.review(
                hypothesis=hypothesis,
                genome=genome,
                engineer_report=engineer_result.report,
                metrics=engineer_result.metrics,
                task_name=self._engineer.task.name,
                epochs=self._engineer.epochs,
                lr=engineer_result.effective_lr,
                baseline_acc=self.baseline_acc,
                max_attempts=self.reviewer_attempts,
            )
            candidate = _ScreenedCandidate(
                genome=genome,
                hypothesis_text=hypothesis,
                engineer_result=engineer_result,
                verdict=verdict,
                provenance={"theorist_hypothesis": hypothesis, "designer_rationale": designer_rationale},
            )
            if best is None or _smoke_rank_key(candidate) > _smoke_rank_key(best):
                best = candidate

            if verdict.accept:
                genome.name = f"agent-{self._focus_counter}"
                _attach_pipeline_metadata(
                    genome, "agent_pipeline", getattr(self.backend, "model", type(self.backend).__name__),
                    candidate.provenance, engineer_result, verdict, admitted_via="reviewer_accept",
                )
                return genome

        if best is not None:
            genome = best.genome
            genome.name = f"agent-{self._focus_counter}"
            _attach_pipeline_metadata(
                genome, "agent_pipeline", getattr(self.backend, "model", type(self.backend).__name__),
                best.provenance, best.engineer_result, best.verdict, admitted_via="best_of_n_smoke_test",
            )
            return genome

        return self._fallback.generate(rng, context)


class MultiAgentCrossoverOperator(CrossoverOperator):
    """The crossover counterpart of `MultiAgentImmigrantGenerator`, same
    "repeat until accepted, else best-of-N" screening loop (see module
    docstring), but the candidate-producing step is an LLM crossover of the
    two given parents (`llm_prompt.py::build_crossover_prompt(..., structured=True)`,
    the same prompt body `LLMCrossoverOperator` uses, with a different
    response-format trailer) instead of a Theorist/Designer pair -- there is
    no separate hypothesis to propose here, the crossover rationale IS the
    design brief shown to the Engineer/Reviewer. Like `DesignerAgent`, this
    requests Ollama structured output (`genome_json_schema()`) so the child
    is guaranteed well-formed `{"rationale": ..., "genome": ...}` JSON --
    `LLMCrossoverOperator` still uses the older unconstrained prose+fence
    path (`structured=False`), unchanged.

    One `crossover()` call runs up to `crossover_attempts` cycles against
    the SAME prompt (LLM sampling is stochastic, so a retry is not a no-op,
    same reasoning as `LLMCrossoverOperator`'s own retry loop): the first
    cycle whose child validates AND whose Reviewer verdict is "accept" is
    returned immediately; if none of them get accepted, the child that
    trained BEST on the smoke task among all attempts is used instead; only
    if NOT EVEN ONE attempt produced a validate_genome-passing child does
    this fall back to `RandomCrossover` -- same final safety net as
    `LLMCrossoverOperator`. The whole reasoning chain is attached at
    `genome.metadata["agent_crossover"]` (parent names, crossover rationale,
    engineer report + raw smoke metrics, reviewer reasoning, and
    `admitted_via`) for telemetry. Never raises, never returns an invalid
    genome.

    See this module's docstring for environment variable configuration and
    the cost tradeoff versus `LLMCrossoverOperator`."""

    def __init__(
        self,
        backend: LLMBackend | None = None,
        crossover_attempts: int | None = None,
        reviewer_attempts: int | None = None,
        smoke_task: ProxyTask | None = None,
        smoke_epochs: int | None = None,
        smoke_lr: float | None = None,
        smoke_max_wall_time_s: float | None = None,
        smoke_device: str | None = None,
        baseline_acc: float | None = None,
    ) -> None:
        # Same zero-argument production-wiring contract as
        # `MultiAgentImmigrantGenerator.__init__` -- see its docstring.
        self.backend = backend or backend_from_env()
        self.crossover_attempts = crossover_attempts or int(
            os.environ.get("OPTISEARCH_AGENT_CROSSOVER_ATTEMPTS", str(_DEFAULT_CROSSOVER_ATTEMPTS))
        )
        self.reviewer_attempts = reviewer_attempts or int(
            os.environ.get("OPTISEARCH_AGENT_REVIEWER_ATTEMPTS", str(_DEFAULT_REVIEWER_ATTEMPTS))
        )
        epochs = smoke_epochs or int(os.environ.get("OPTISEARCH_AGENT_SMOKE_EPOCHS", str(_DEFAULT_SMOKE_EPOCHS)))
        lr = smoke_lr or float(os.environ.get("OPTISEARCH_AGENT_SMOKE_LR", str(_DEFAULT_SMOKE_LR)))
        max_wall_time_s = smoke_max_wall_time_s or float(
            os.environ.get("OPTISEARCH_AGENT_SMOKE_MAX_WALL_TIME_S", str(_DEFAULT_SMOKE_MAX_WALL_TIME_S))
        )
        device = smoke_device or os.environ.get("OPTISEARCH_AGENT_SMOKE_DEVICE", _DEFAULT_SMOKE_DEVICE)
        self.baseline_acc = baseline_acc or float(
            os.environ.get("OPTISEARCH_AGENT_SMOKE_BASELINE_ACC", str(_DEFAULT_SMOKE_BASELINE_ACC))
        )

        self._engineer = EngineerAgent(
            self.backend,
            task=smoke_task or _default_smoke_task(),
            epochs=epochs,
            lr=lr,
            max_wall_time_s=max_wall_time_s,
            device=device,
            baseline_acc=self.baseline_acc,
        )
        self._reviewer = ReviewerAgent(self.backend)
        self._fallback = RandomCrossover()

    def crossover(
        self, a: OptimizerGenome, b: OptimizerGenome, rng: random.Random, context: dict | None = None
    ) -> OptimizerGenome:
        ctx = context or {}
        max_depth = ctx.get("max_genome_depth", DEFAULT_MAX_DEPTH)
        lr = ctx.get("lr", DEFAULT_DRY_RUN_LR)
        dry_run_steps = ctx.get("dry_run_steps", DEFAULT_DRY_RUN_STEPS)
        prompt = build_crossover_prompt(a, b, max_depth, structured=True)
        schema = genome_json_schema()

        best: _ScreenedCandidate | None = None
        for _attempt in range(self.crossover_attempts):
            try:
                raw_text = self.backend.generate(prompt, schema=schema)
                data = json.loads(raw_text)
                rationale = data["rationale"]
                child = _repair_numeric_literal_keys(OptimizerGenome.from_dict(data["genome"]))
            except (
                LLMBackendError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                AttributeError,
            ):
                continue
            if not validate_genome(child, max_depth=max_depth, lr=lr, dry_run_steps=dry_run_steps):
                continue

            hypothesis_text = (
                f"LLM crossover child of parent A ({a.name!r}) and parent B ({b.name!r}). "
                f"Crossover rationale: {rationale}"
            )
            engineer_result = self._engineer.run(child, hypothesis_text)
            verdict = self._reviewer.review(
                hypothesis=hypothesis_text,
                genome=child,
                engineer_report=engineer_result.report,
                metrics=engineer_result.metrics,
                task_name=self._engineer.task.name,
                epochs=self._engineer.epochs,
                lr=engineer_result.effective_lr,
                baseline_acc=self.baseline_acc,
                max_attempts=self.reviewer_attempts,
            )
            candidate = _ScreenedCandidate(
                genome=child,
                hypothesis_text=hypothesis_text,
                engineer_result=engineer_result,
                verdict=verdict,
                provenance={"parent_a": a.name, "parent_b": b.name, "crossover_rationale": rationale},
            )
            if best is None or _smoke_rank_key(candidate) > _smoke_rank_key(best):
                best = candidate

            if verdict.accept:
                child.name = _short(f"agent-cross({a.name},{b.name})")
                _attach_pipeline_metadata(
                    child, "agent_crossover", getattr(self.backend, "model", type(self.backend).__name__),
                    candidate.provenance, engineer_result, verdict, admitted_via="reviewer_accept",
                )
                return child

        if best is not None:
            genome = best.genome
            genome.name = _short(f"agent-cross({a.name},{b.name})")
            _attach_pipeline_metadata(
                genome, "agent_crossover", getattr(self.backend, "model", type(self.backend).__name__),
                best.provenance, best.engineer_result, best.verdict, admitted_via="best_of_n_smoke_test",
            )
            return genome

        return self._fallback.crossover(a, b, rng, context)
