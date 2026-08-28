"""Prompt template for `LLMCrossoverOperator` (see `crossover.py`).

Kept in its own module so the (long) primitive-semantics text is easy to
find and update independently of the operator's control flow, and so tests
can import `build_crossover_prompt`/`extract_json_block` without pulling in
`llm_backend.py`.

The primitive descriptions below say what each node ACTUALLY computes, not
just its field signature -- a model that only sees `Rectify(beta2_key,
threshold_key)` has nothing to stop it from plugging an unrelated
hyperparameter into `beta2_key` because the type happens to match. This was
observed in practice: a 7B model asked to combine SGD+Nesterov with LARS
first invented a `Rectify(beta2_key="trust_coeff", threshold_key="one")`
node -- syntactically valid, numerically inert (it evaluates to ~1.0 every
step, a no-op), and described in the accompanying rationale as "the LARS
trust ratio" -- and after being told explicitly not to hand-build the
`||param||/||grad||` ratio inside the tree, produced a genome with a
`{"type": "Norm", "type": "Param"}` node (a duplicate JSON key that silently
collapses to `{"type": "Param"}`) and a `ClipNorm` with `a`/`b` fields
instead of its real `max_norm_key`/`x` fields. Neither the extra semantic
detail nor the explicit "don't do X" instruction reliably prevented this
class of error -- which is why `crossover.py` never trusts this prompt's
output without a full `validate_genome` pass, and this docstring records
that finding rather than pretending the prompt fixes it.
"""

from __future__ import annotations

import json
import re

from optisearch.dsl.genome import OptimizerGenome

_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class PromptExtractionError(ValueError):
    """No JSON object could be located in an LLM response at all -- distinct
    from `json.JSONDecodeError`/genome-schema errors, which mean a JSON
    object WAS found but is broken, since the caller may want to treat
    "model didn't even attempt JSON" differently from "model attempted and
    got it wrong"."""


def split_rationale_and_json(text: str) -> tuple[str, str]:
    """Split a free-form LLM response into (prose before the genome, genome
    JSON text). Prefers a ```json ... ``` fenced block (matched by the fence
    markers alone, not by brace-balancing -- the JSON itself can contain
    arbitrarily nested `{}`, but it never contains a literal ``` sequence,
    so this is the reliable delimiter). Falls back to the outermost `{...}`
    span for a model that skipped fencing or used a fence with no language
    tag -- in that case, "rationale" is just whatever preceded the first
    `{`, which may be empty."""
    match = _JSON_FENCE_RE.search(text)
    if match:
        return text[: match.start()].strip(), match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise PromptExtractionError("no JSON object found in LLM response")
    return text[:start].strip(), text[start : end + 1]


def extract_json_block(text: str) -> str:
    """Convenience wrapper around `split_rationale_and_json` for callers
    that only want the JSON half."""
    return split_rationale_and_json(text)[1]


_PRIMITIVE_DOCS = """\
## DSL primitives — what each node ACTUALLY computes, not just its signature
A field typed "Node" holds another node (nested JSON); a field ending in "_key" or named "key" is a STRING naming a
  hyperparameter (never a literal number). Do not invent node types outside this list, and do not use a node for something
  other than what it computes below — matching a hyperparameter name to a "_key" field slot is not enough; the field must
  receive a value that plays the ROLE described here.

Leaves:
- Grad() -> the current gradient of this parameter at this step.
- Param() -> the current parameter value p (start-of-step, before any update this step).
- LR() -> the current learning rate, exposed for the rare case a formula needs lr INSIDE a nonlinear op (the compiler
  always ALSO applies lr as an outer multiplier on the whole update — don't use LR() as a general-purpose scale knob).
- StepValue() -> the raw step count as a float (1-indexed). Use only for genuinely LINEAR step-dependence (e.g. a schedule
  that decays like 1/step); most step-dependence should go through BiasCorrect/DebiasWeight instead (which are
  beta**step-shaped, not linear).
- StateRef(name) -> reads a state buffer's value as of last step (t-1). Must name an entry declared in state_defs.
- Const(key) -> reads a scalar hyperparameter by name. This is the ONLY way a literal number enters the tree.

Unary (x: Node):
- Sign(x) -> elementwise sign(x) in {-1,0,1}. Deliberately DISCARDS the magnitude of x, keeps only its direction (this is
  what makes Lion/SignSGD "sign-based": no per-element step-size information survives past this node).
- Abs(x), Sqrt(x) (input clamped >=0 first), Square(x), Neg(x) -> standard elementwise ops.
- Rsqrt(eps_key, x) -> 1/(sqrt(x)+eps), eps OUTSIDE the sqrt. This exact placement matters: 1/sqrt(x+eps) is a DIFFERENT,
  non-equivalent formula — don't substitute one for the other.
- Centralize(x) -> gradient centralization: subtract the per-tensor mean over all dims except dim 0 (no-op on 1-D tensors).
- ClipNorm(max_norm_key, x) -> rescales x so its own (per-tensor) L2 norm never exceeds max_norm. Per-tensor only — there
  is no global, across-all-parameters clipping in this DSL.
- Norm(x) -> the WHOLE tensor's L2 norm, collapsed to a single scalar that broadcasts back. Use this specifically when a
  mechanism should depend on a tensor's overall magnitude rather than a per-element quantity (this is how LARS's trust
  ratio and NovoGrad's per-tensor second moment are built).
- Mean(x) -> whole-tensor mean, a scalar.
- Pow(exponent_key, x) -> x ** exponent (x clamped >=0 first); exponent is a fixed hyperparameter, not itself a formula.

Ternary:
- Clamp(x, lo, hi) -> elementwise clamp of x between two SUB-EXPRESSION bounds lo/hi (not fixed numbers) — use this
  specifically when the bounds themselves are formulas that change over training (e.g. a schedule built from StepValue()).

Binary (a, b: Node):
- Add, Sub, Mul, Div -> standard elementwise arithmetic.
- Max(a,b) -> elementwise max. Used for an infinity-norm-style RUNNING MAX second moment (an alternative to an EMA, e.g.
  AdaMax) — very different behavior from Lerp: it never decays below its highest recent input.
- Min(a,b) -> elementwise min. Used to hard-cap one quantity by another (e.g. clip a per-element step size against a
  smoothed reference of itself).
- Lerp(beta_key, a, b) -> beta*a + (1-beta)*b. The standard EMA-blend building block — almost every momentum/second-moment
  buffer in this DSL is "Lerp(some_beta, old_state, new_observation)".

Composite:
- BiasCorrect(beta_key, inner) -> inner / (1 - beta**step). Corrects an EMA that started at zero so its early-step average
  isn't artificially small (standard Adam-style debiasing).
- DebiasWeight(beta_key) -> just the denominator (1 - beta**step) alone, as a standalone scalar — for when you need that
  exact quantity somewhere OTHER than dividing a moment estimate (e.g. inside a sqrt, as part of a smoothing schedule).
- Rectify(beta2_key, threshold_key) -> RAdam's variance-rectification scalar (rho_t). This is a PURE function of step
  count and beta2 ONLY — it has zero tensor/gradient dependence, and it does not compute anything resembling a "trust
  ratio," a warmup multiplier, or a generic adaptive-scaling knob. It returns exactly 0.0 (skip the update entirely) below
  threshold_key (an "effective sample size" cutoff, meant to be a small integer-like value such as 5), and otherwise a
  specific ratio derived from RAdam's paper. Do NOT reach for this node just because you need "some adaptive scalar" — if
  what you actually want is LARS-style magnitude-aware scaling, that is the lars_trust_ratio flag below, not this node.

## Genome-level flags — NOT tree nodes, applied once by the compiler to the whole optimizer
- "cautious" (bool): after computing direction*scale, zero out any coordinate where that update's sign disagrees with the
  raw gradient's sign, then rescale to preserve the update's overall magnitude (Cautious Optimizers, De et al. 2024).
  Composes with ANY direction/scale tree — it's a pure post-processing mask, not something that needs its own Node.
- "orthogonalize_grad" (bool): before anything else runs, replace the gradient with its component orthogonal to the
  current parameter vector, rescaled to preserve the original gradient's norm (OrthoGrad). Also composes with any tree;
  runs first, upstream of every node above.
- "lars_trust_ratio" (bool): before any momentum buffer accumulates the gradient, rescale the gradient by `trust_coeff *
  ||param|| / ||grad||` (using hyperparams["trust_coeff"]; falls back to 1.0 if either norm is ~0). This MUST be this
  flag, not a scale_expr multiplier — a scale_expr multiplier would apply the CURRENT step's ratio to an update built from
  an ALREADY multi-step-accumulated momentum buffer, which is a different and wrong computation whenever the ratio changes
  between steps (and ||param||/||grad|| change every step). If a crossover wants LARS-style magnitude-aware scaling, set
  this flag directly; do not hand-build ||param||/||grad|| out of Norm(Param())/Norm(Grad()) inside the tree, and do not
  repurpose an unrelated node (like Rectify) to fake this effect.
- "weight_decay_mode": "none" | "coupled" (weight decay folded directly into the gradient before anything else runs,
  torch.optim.SGD/Adam-style L2) | "decoupled" (weight decay applied straight to the parameter, independent of the
  gradient-based update, AdamW-style)."""

_SCHEMA_AND_CONSTRAINTS = """\
## Genome schema (JSON)
{{
  "name": "<string>",
  "state_defs": {{ "<buffer_name>": <Node> }},
  "direction_expr": <Node>,
  "scale_expr": <Node>,
  "hyperparams": {{ "<key>": <float> }},
  "weight_decay_mode": "none" | "coupled" | "decoupled",
  "cautious": <bool>,
  "orthogonalize_grad": <bool>,
  "lars_trust_ratio": <bool>,
  "metadata": {{}}
}}
- state_defs: each entry evaluated fresh every step against the snapshot at t-1, then committed.
- The compiled update is: param -= lr * direction_expr * scale_expr (+ weight decay per weight_decay_mode).
- hyperparams MUST contain every key referenced by any "key"/"*_key" field anywhere in the trees.

A Node in JSON is: {{"type": "<ClassName>", "<field>": <value or nested Node>, ...}}

## Hard constraints (violating ANY of these makes the genome invalid/unusable)
1. Every "key"/"*_key" field value must exist in "hyperparams".
2. Every StateRef(name) must have a matching entry in "state_defs".
3. "direction_expr" or "scale_expr" must reach a Grad() node — directly, or by following a StateRef into its
   state_defs entry, transitively. A genome whose output never depends on the gradient at all is invalid.
4. Keep every tree (each state_defs entry, direction_expr, scale_expr) shallow — depth <= {max_depth} is safe.
5. Every node must be used for what it actually computes (see descriptions above) — a hyperparameter that merely
   fits a field's type is not sufficient justification for using that node there.
6. Output must be strictly valid JSON: no comments, no trailing commas, lowercase true/false, plain numbers
   (e.g. 1e-8, not 1e-8f), and no field name repeated twice in the same object."""

_TASK = """\
## Your task
Produce ONE child genome that is a genuine crossover of these two parents: it must recognizably inherit a specific
  mechanism from EACH parent (state a moment/scale/flag it borrowed from A, and a distinct one from B), not be a copy of
  one parent or random noise. A good crossover typically takes the STATE/MOMENTUM mechanism from one parent and the
  SCALE/NORMALIZATION mechanism (or a genome-level flag like cautious/orthogonalize_grad/decoupled weight decay) from the
  other. Every mechanism you add must do what its node/flag description above says it does — if you can't point to which
  description justifies a node, don't include it.

Respond in exactly this format:
1. One short paragraph (3-5 sentences): which mechanism came from Parent A, which from Parent B, and why the combination
  is a coherent optimizer design — not just "both use a gradient".
2. Then a single fenced ```json code block containing ONLY the child genome JSON, satisfying the schema and constraints
  above exactly."""

# Used instead of `_TASK` when `build_crossover_prompt` detects the two
# parents share a `structural_fingerprint()` -- identical direction/scale/
# state trees and flags, differing only in hyperparameter values. `_TASK`'s
# "inherit a distinct mechanism from EACH parent" framing has nothing to
# apply to in that case: there IS no second mechanism to borrow, only a
# different tuning of the same one. Asked the ordinary way anyway, a model
# tends to either reproduce one parent (the exact clone this whole prompt
# exists to avoid) or bolt on an unrelated node just to look different from
# a mechanism-borrowing story it can't actually tell. This asks for the
# thing that's actually available here -- a considered hyperparameter/flag
# choice between the two -- while still leaving room for a genuinely new
# mechanism if the model has a real, stated reason for one.
_TASK_SAME_ARCHITECTURE = """\
## Your task
Parent A and Parent B are the SAME architecture (identical direction_expr/scale_expr/state_defs trees and the same
  cautious/orthogonalize_grad/lars_trust_ratio flags) -- they differ ONLY in hyperparameter values and/or
  weight_decay_mode. There is no second mechanism here to borrow, so do not invent an unrelated new node just to look
  different from the parents; that produces something that LOOKS like a crossover but isn't grounded in either
  parent's actual design. Instead, produce ONE child that makes a genuinely considered choice between the two
  parents' tunings: e.g. take whichever value or flag setting from each parent is more likely to help (say why), or a
  principled interpolation of a shared hyperparameter. If you have a specific, well-justified reason a different
  mechanism would improve on both parents, you may propose that instead -- but the response must say explicitly why,
  not use novelty as a substitute for justification.

Respond in exactly this format:
1. One short paragraph (3-5 sentences): what you chose to change relative to the shared architecture, and why.
2. Then a single fenced ```json code block containing ONLY the child genome JSON, satisfying the schema and constraints
  above exactly."""

_PREAMBLE = """\
You are assisting a research system that evolves neural-network gradient-based optimizers (like Adam, Lion, AdaBelief)
  represented as small typed expression trees in a custom DSL. Your job is genetic "crossover": given two parent
  optimizers, produce ONE new child optimizer that meaningfully combines mechanisms from both parents — not a syntactic
  shuffle, but a plausible new optimizer design that borrows the parents' actual ideas (e.g. one parent's momentum update
  combined with the other's second-moment/scaling mechanism, or a hybrid update rule)."""


_IMMIGRANT_PREAMBLE = """\
You are assisting a research system that evolves neural-network gradient-based optimizers (like Adam, Lion, AdaBelief)
  represented as small typed expression trees in a custom DSL. Your job here is NOT crossover — you are producing a
  brand-new "immigrant" genome from scratch, built directly out of the DSL primitives below, to inject genuinely novel
  structure into a population that would otherwise only ever recombine genomes already in it. Do not describe or
  reproduce one specific existing optimizer verbatim (see the "already-known" list below) — invent a new combination of
  mechanisms, even if it borrows an idea or two from a known design."""

_IMMIGRANT_TASK = """\
## Your task
Design ONE brand-new optimizer genome from the primitives above. It does not need a crossover lineage — it just needs to
  be a coherent, plausible optimizer design, not random noise. {focus_hint}
Already-known optimizers in this project's library (do not simply reproduce one of these under a new name):
  {known_names}.

Respond in exactly this format:
1. One short paragraph (2-4 sentences): what mechanism(s) this optimizer uses and why they form a coherent design — not
  just "it uses a gradient".
2. Then a single fenced ```json code block containing ONLY the genome JSON, satisfying the schema and constraints above
  exactly."""

# Rotated across immigrant-prompt calls (see `build_immigrant_prompt`'s `focus_index`) so repeated generation requests
# don't all converge on the same handful of ideas -- sampling stochasticity (temperature) alone tends to still cluster
# around whatever mechanism the model reaches for first; naming a specific angle up front pushes it somewhere different
# each time without constraining WHAT the resulting genome looks like.
_IMMIGRANT_FOCUS_HINTS = (
    "Focus on an unusual STATE/MOMENTUM mechanism (how state_defs accumulates information across steps).",
    "Focus on an unusual SCALE mechanism (how scale_expr turns accumulated state into a per-element step size).",
    "Focus on an unusual DIRECTION mechanism (how direction_expr decides which way to move, independent of scale).",
    "Focus on combining a genome-level flag (cautious, orthogonalize_grad, or decoupled weight decay) with a state/scale "
    "mechanism that doesn't normally appear alongside it.",
    "Focus on a running-max-based (Max node) alternative to the usual EMA (Lerp node) second-moment estimate.",
    "Focus on a norm-aware (Norm/ClipNorm node) mechanism operating at the whole-tensor level rather than per-element.",
)


def build_immigrant_prompt(max_depth: int, focus_index: int = 0, known_names: tuple[str, ...] = ()) -> str:
    """Prompt for `LLMImmigrantGenerator` (see `evolution/immigrant.py`): no parent genomes, just the DSL's own
    vocabulary plus a rotating `focus_index` (see `_IMMIGRANT_FOCUS_HINTS`) so repeated calls aren't all pulled toward
    the same handful of ideas. `known_names` is typically `library.known_optimizers.ALL_FACTORIES.keys()`, passed in
    from `immigrant.py` rather than imported here to keep this module free of a dependency on the optimizer library."""
    focus_hint = _IMMIGRANT_FOCUS_HINTS[focus_index % len(_IMMIGRANT_FOCUS_HINTS)]
    names = ", ".join(known_names) if known_names else "(none listed)"
    return "\n\n".join(
        [
            _IMMIGRANT_PREAMBLE,
            _PRIMITIVE_DOCS,
            _SCHEMA_AND_CONSTRAINTS.format(max_depth=max_depth),
            _IMMIGRANT_TASK.format(focus_hint=focus_hint, known_names=names),
        ]
    )


def build_crossover_prompt(a: OptimizerGenome, b: OptimizerGenome, max_depth: int) -> str:
    parent_a_json = json.dumps(a.to_dict(), indent=2)
    parent_b_json = json.dumps(b.to_dict(), indent=2)
    # `EvolutionLoop._produce_offspring` already skips calling this operator
    # at all when the two parents are `fingerprint()`-identical (exact
    # architecture AND hyperparameter-value match), so this only ever sees
    # the weaker case: same ARCHITECTURE, different tuning. See
    # `_TASK_SAME_ARCHITECTURE`'s docstring for why that still needs a
    # different prompt than two genuinely different parents.
    same_architecture = a.structural_fingerprint() == b.structural_fingerprint()
    task = _TASK_SAME_ARCHITECTURE if same_architecture else _TASK
    return "\n\n".join(
        [
            _PREAMBLE,
            _PRIMITIVE_DOCS,
            _SCHEMA_AND_CONSTRAINTS.format(max_depth=max_depth),
            f'## Parent A — "{a.name}"\n```json\n{parent_a_json}\n```',
            f'## Parent B — "{b.name}"\n```json\n{parent_b_json}\n```',
            task,
        ]
    )
