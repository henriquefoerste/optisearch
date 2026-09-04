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

import dataclasses
import functools
import json
import re

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Node

_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@functools.lru_cache(maxsize=1)
def genome_json_schema() -> dict:
    """A JSON Schema for `{"rationale": <string>, "genome": <OptimizerGenome dict>}`,
    built by introspecting every registered `dsl.nodes.Node` subclass
    (`Node.__subclasses__()` + `dataclasses.fields`) rather than hand-listing
    them -- a new primitive added to `nodes.py` is automatically covered here
    too. Every field on every node is either another `Node` (recursive
    `$ref`) or a plain string (a hyperparameter/state-buffer-name reference
    -- see `nodes.py`'s module docstring: fields are only ever one or the
    other, never a bare number).

    Passed as `LLMBackend.generate(..., schema=...)` to `DesignerAgent` --
    for `OllamaBackend` this is compiled server-side into a sampling grammar
    (see `llm_backend.py`), which makes the class of error this project has
    actually hit (a mismatched brace, an invented node-type string, a
    `Const` using `"value"` instead of `"key"`) IMPOSSIBLE to emit rather
    than merely warned against in prose -- see the module docstring above
    for the specific incident report-driven prompt wording alone didn't
    reliably prevent. This is a STRUCTURAL guarantee only: it cannot express
    the DSL's cross-referential rules (a `"*_key"` value must name an entry
    that actually exists in `"hyperparams"`, a `StateRef` name must match a
    `state_defs` key, the tree must reach `Grad()`) -- `validate_genome`
    remains the gate for those, exactly as it already is for every other
    genome-producing prompt in this module."""
    node_defs: dict[str, dict] = {}
    variants: list[dict] = []
    for cls in Node.__subclasses__():
        properties: dict[str, dict] = {"type": {"const": cls.__name__}}
        required = ["type"]
        for f in dataclasses.fields(cls):
            properties[f.name] = {"$ref": "#/$defs/Node"} if f.type == "Node" else {"type": "string"}
            required.append(f.name)
        node_defs[cls.__name__] = {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }
        variants.append({"$ref": f"#/$defs/{cls.__name__}"})
    node_defs["Node"] = {"oneOf": variants}

    genome_schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "state_defs": {"type": "object", "additionalProperties": {"$ref": "#/$defs/Node"}},
            "direction_expr": {"$ref": "#/$defs/Node"},
            "scale_expr": {"$ref": "#/$defs/Node"},
            "hyperparams": {"type": "object", "additionalProperties": {"type": "number"}},
            "weight_decay_mode": {"enum": ["none", "coupled", "decoupled"]},
            "cautious": {"type": "boolean"},
            "orthogonalize_grad": {"type": "boolean"},
            "lars_trust_ratio": {"type": "boolean"},
        },
        "required": [
            "name", "state_defs", "direction_expr", "scale_expr", "hyperparams",
            "weight_decay_mode", "cautious", "orthogonalize_grad", "lars_trust_ratio",
        ],
        "additionalProperties": False,
    }

    return {
        "type": "object",
        "properties": {"rationale": {"type": "string"}, "genome": genome_schema},
        "required": ["rationale", "genome"],
        "additionalProperties": False,
        "$defs": node_defs,
    }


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
- Const(key) -> reads a scalar hyperparameter by name. This is the ONLY way a literal number enters the tree --
  there is NO other syntax for a bare number inside direction_expr/scale_expr/state_defs. If your formula needs
  a specific constant (a clip bound like 2.0, an exponent like 0.5, a threshold like 1e-3), you MUST invent a
  hyperparams entry for it (e.g. "clip_hi": 2.0) and write Const("clip_hi") -- never Const("2") or Const("0.5")
  (the "key" field is always a NAME you chose, never the digits of the number itself; a real, observed mistake
  is writing the number as a quoted string in the key slot, e.g. {{"type": "Const", "key": "1"}} instead of
  adding a named hyperparams entry).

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

## Every valid "type" string, exhaustive — do not invent a variant spelling of any of these
Grad, StateRef, Param, LR, StepValue, Const, Sign, Abs, Sqrt, Square, Neg, Rsqrt, Centralize, ClipNorm, Norm, Mean,
  Pow, Clamp, Add, Sub, Mul, Div, Max, Min, Lerp, BiasCorrect, DebiasWeight, Rectify. (Note it is "Div", not
  "Divide"; "Sub", not "Subtract"; "Mul", not "Multiply" -- a real, observed mistake is inventing a longer-form
  name that isn't in this exact list, which breaks parsing immediately.)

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
- hyperparams SHOULD contain an "lr" entry: this genome's OWN base learning rate, read directly by the compiler
  and used INSTEAD OF whatever lr an external caller would otherwise apply -- the same
  read-directly-off-hyperparams mechanism weight_decay/trust_coeff already use, not a tree node. Every optimizer
  mechanism has a different characteristic lr scale (e.g. a Sign()-based direction moves exactly "lr" every
  coordinate every step with no adaptive normalization, so it typically needs an order of magnitude smaller lr
  than an Rsqrt-normalized adaptive scale, which keeps step sizes roughly self-normalized already) -- choose a
  specific, deliberately reasoned value, not a copy of some generic default like 0.001. Do NOT also reference "lr"
  via a Const("lr") node inside a tree -- if a formula genuinely needs the running lr value INSIDE a nonlinear
  expression, that is exactly what the dedicated LR() node above is for.

A Node in JSON is: {{"type": "<ClassName>", "<field>": <value or nested Node>, ...}}

## Worked example (a complete, valid genome — study the EXACT nesting and field names)
This mini-AdamW-like genome shows every JSON mechanic you need: a "key"/"*_key" field is always a STRING that
  names an entry in "hyperparams" (never the number itself), every field a node's constructor lists below is
  present (none omitted), and StateRef names match state_defs keys exactly.
```json
{{
  "name": "worked-example",
  "state_defs": {{
    "m": {{
      "type": "Lerp", "beta_key": "beta1",
      "a": {{"type": "StateRef", "name": "m"}},
      "b": {{"type": "Grad"}}
    }},
    "v": {{
      "type": "Lerp", "beta_key": "beta2",
      "a": {{"type": "StateRef", "name": "v"}},
      "b": {{"type": "Square", "x": {{"type": "Grad"}}}}
    }}
  }},
  "direction_expr": {{
    "type": "BiasCorrect", "beta_key": "beta1",
    "inner": {{"type": "StateRef", "name": "m"}}
  }},
  "scale_expr": {{
    "type": "Rsqrt", "eps_key": "eps",
    "x": {{
      "type": "BiasCorrect", "beta_key": "beta2",
      "inner": {{"type": "StateRef", "name": "v"}}
    }}
  }},
  "hyperparams": {{"lr": 0.001, "beta1": 0.9, "beta2": 0.999, "eps": 1e-08}},
  "weight_decay_mode": "decoupled",
  "cautious": false,
  "orthogonalize_grad": false,
  "lars_trust_ratio": false,
  "metadata": {{}}
}}
```
Note `"eps_key": "eps"` above (a KEY NAME) paired with `"eps": 1e-08` inside "hyperparams" (the actual VALUE) --
  a real, observed failure mode is writing `"eps_key": "1e-08"` directly (the number itself, or its string form,
  in the key-name slot) instead of naming a hyperparams entry. Every `*_key`/`key` field is ALWAYS one of the
  string names already declared in "hyperparams", never a literal number.

DEPTH, counted on this same example: a leaf ("type" with no nested Node field, e.g. StateRef/Grad/Const) is depth 1;
  each Node-typed field nested inside adds 1. `"v"`'s state_defs entry above is depth 3 (Lerp -> Square -> Grad).
  `"scale_expr"` is also depth 3 (Rsqrt -> BiasCorrect -> StateRef). A real, observed failure mode is a tree that
  quietly reaches depth 6-7 -- this happens FASTER than it looks, because composing two ordinary mechanisms nests
  them: e.g. "bias-corrected EMA, clamped between a lower and upper schedule" is already Clamp(BiasCorrect(Lerp(...)),
  lo, hi) = depth 4 BEFORE the lo/hi schedules themselves (each their own subtree) are counted. Count the depth of
  EVERY tree you write (state_defs entries, direction_expr, scale_expr, each counted separately) before finalizing
  your answer, not just at the end from memory -- prefer fewer, well-chosen mechanisms over stacking several ideas
  into one path.

## Hard constraints (violating ANY of these makes the genome invalid/unusable)
1. Every "key"/"*_key" field value must be a STRING that exists in "hyperparams" -- never a literal number
   (see the worked example's warning above).
2. Every StateRef(name) must have a matching entry in "state_defs".
3. "direction_expr" or "scale_expr" must reach a Grad() node — directly, or by following a StateRef into its
   state_defs entry, transitively. A genome whose output never depends on the gradient at all is invalid.
4. Keep every tree (each state_defs entry, direction_expr, scale_expr) shallow — depth <= {max_depth} is safe.
5. Every node must be used for what it actually computes (see descriptions above) — a hyperparameter that merely
   fits a field's type is not sufficient justification for using that node there.
6. Every field listed in a node's description above is REQUIRED -- e.g. Sign/Sqrt/Square/Neg/Rsqrt/Norm/Pow all
   need their "x" field present, Const always needs "key" present. Do not omit a field because its value seems
   implied; a missing required field makes the whole response unparseable, not just that one node.
7. Output must be strictly valid JSON: no comments, no trailing commas, lowercase true/false, plain numbers
   (e.g. 1e-8, not 1e-8f), and no field name repeated twice in the same object.
8. Respond with EXACTLY ONE fenced ```json code block containing ONLY the genome object above -- nothing else
   inside the fence, and no second JSON-like block anywhere else in your response (prose belongs before the
   fence, never after it, and never as another {{...}} elsewhere)."""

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

# Structured-output twin of _TASK -- same guidance body, different response-format trailer, used by
# MultiAgentCrossoverOperator (agents.py) via build_crossover_prompt(..., structured=True), paired with
# genome_json_schema() passed as LLMBackend.generate(..., schema=...). LLMCrossoverOperator keeps using plain
# _TASK/_TASK_SAME_ARCHITECTURE (prose+fence) unchanged -- structured=False is the default.
_TASK_STRUCTURED = """\
## Your task
Produce ONE child genome that is a genuine crossover of these two parents: it must recognizably inherit a specific
  mechanism from EACH parent (state a moment/scale/flag it borrowed from A, and a distinct one from B), not be a copy of
  one parent or random noise. A good crossover typically takes the STATE/MOMENTUM mechanism from one parent and the
  SCALE/NORMALIZATION mechanism (or a genome-level flag like cautious/orthogonalize_grad/decoupled weight decay) from the
  other. Every mechanism you add must do what its node/flag description above says it does — if you can't point to which
  description justifies a node, don't include it.

Your response is constrained to a JSON object shaped exactly `{"rationale": <string>, "genome": <the genome object>}`
  -- you cannot produce anything else, so there is no fence or surrounding prose to format. Put a short paragraph
  (3-5 sentences) in "rationale": which mechanism came from Parent A, which from Parent B, and why the combination is a
  coherent optimizer design — not just "both use a gradient". Put the child genome itself, satisfying the schema and
  constraints above exactly, in "genome"."""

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

# Structured-output twin of _TASK_SAME_ARCHITECTURE -- see _TASK_STRUCTURED's comment above.
_TASK_SAME_ARCHITECTURE_STRUCTURED = """\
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

Your response is constrained to a JSON object shaped exactly `{"rationale": <string>, "genome": <the genome object>}`
  -- you cannot produce anything else, so there is no fence or surrounding prose to format. Put a short paragraph
  (3-5 sentences) in "rationale": what you chose to change relative to the shared architecture, and why. Put the
  child genome itself, satisfying the schema and constraints above exactly, in "genome"."""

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


_THEORIST_PREAMBLE = """\
You are the Theorist in a four-agent research pipeline (Theorist -> Designer -> Engineer -> Reviewer) that discovers
  new neural-network gradient-based optimizers (in the tradition of Adam, Lion, AdaBelief, RAdam) by evolutionary
  search over a small typed DSL of expression trees. Your ONLY job is to propose ONE hypothesis for a new optimizer
  mechanism, in plain language grounded in real optimization theory. You do NOT write code, JSON, or DSL syntax --
  that is the Designer's job, downstream of you. A Designer agent will read your hypothesis and try to build it
  faithfully; write it precisely enough that a careful engineer could implement it without guessing your intent."""

_THEORIST_VOCABULARY = """\
## What this DSL CAN express (so your hypothesis is buildable)
An optimizer here is: zero or more STATE buffers (each an expression re-computed fresh every step from the previous
  step's state plus the gradient -- the natural home for momentum/EMA/running-max accumulators), a DIRECTION
  expression (which way to move), and a SCALE expression (how far to move that way); the compiled update is
  `param -= lr * direction * scale`, optionally masked/adjusted by a few whole-optimizer FLAGS. Concretely, you can
  combine:
- State/momentum mechanisms: an exponential moving average (EMA) of the gradient or its square (Adam/AdaBelief-style),
  a running MAX of an accumulated quantity instead of an EMA (AdaMax-style -- never decays, only grows), or any
  elementwise arithmetic combination of a state buffer with the current gradient.
- Scale/normalization mechanisms: divide by (a smoothed estimate of) the gradient's magnitude (Adam/RMSProp-style
  adaptive scaling), clamp a per-tensor quantity's L2 norm, use a WHOLE-TENSOR norm (not per-element) as a scale
  factor (LARS/NovoGrad-style magnitude awareness), raise something to a fixed power, or clamp a value between two
  (possibly step-dependent) bounds (AdaBound-style schedules).
- Direction mechanisms: the raw (possibly momentum-smoothed) gradient, or its SIGN only (Lion/SignSGD-style --
  discards magnitude entirely, keeps only which way each coordinate should move).
- Bias correction: Adam-style debiasing of an EMA that started at zero, or RAdam's variance-rectification term (a
  pure function of step count, not a general "adaptive scaling" knob).
- Whole-optimizer flags (apply once, not per-element trees): "cautious" masking (zero out any coordinate where the
  final update disagrees in sign with the raw gradient), "orthogonalize_grad" (project the gradient orthogonal to the
  current parameter vector before anything else runs), "lars_trust_ratio" (rescale the gradient by a
  ||param||/||gradient||-based trust ratio before it enters any momentum buffer), and weight decay as either coupled
  (added into the gradient, classic L2) or decoupled (applied straight to the parameter, AdamW-style).

## What this DSL CANNOT express -- do not hypothesize these
- Anything needing a SECOND backward pass or curvature/Hessian information (Sophia, AdaHessian-style methods).
- Matrix (not elementwise) preconditioning -- Shampoo, SOAP, Muon-style methods need a fundamentally different
  per-parameter-MATRIX representation this tree-based, per-element DSL does not have.
- Reductions across DIFFERENT parameters/tensors (a global gradient norm over the whole model, cross-layer statistics).
- Per-step PHASE-SWITCHING logic shared across the whole optimizer, or state that alternates behavior by step parity.
- Loss-value or closure dependence (the update may only depend on gradients/state/the parameter itself, not the loss).
- Exponential/logarithmic/trigonometric functions of a tensor -- there is no Exp/Log/Sin node. If a mechanism needs
  exponential DECAY over training, build it from what exists instead: a Lerp-based EMA already decays
  geometrically, or beta**step-shaped terms (BiasCorrect/DebiasWeight) already are an exponential of step count."""

_THEORIST_FOCUS_HINTS = (
    "Focus on VARIANCE REDUCTION or robustness to noisy/heavy-tailed gradients -- what would make an update less "
    "sensitive to a single outlier minibatch than Adam's plain EMA-of-squares is?",
    "Focus on an alternative to the EMA-of-squared-gradient second-moment estimate entirely -- something that adapts "
    "faster after a regime change (e.g. a loss landscape shift) than a slow-decaying EMA can.",
    "Focus on combining a SIGN-based direction (Lion-style) with a scale mechanism that Lion itself does NOT use -- "
    "Lion's own scale is just a fixed lr, so any real per-element or per-tensor scale added on top is new territory.",
    "Focus on a magnitude-aware (whole-tensor Norm-based) mechanism operating somewhere OTHER than LARS's usual "
    "grad-preprocessing role -- e.g. as part of a state accumulator or a bound in a Clamp-based schedule.",
    "Focus on how a genome-level flag (cautious / orthogonalize_grad / decoupled weight decay) could be combined "
    "with an UNUSUAL state or scale mechanism that doesn't normally appear alongside it in the known-optimizer "
    "literature.",
    "Focus on a step-dependent SCHEDULE (built from StepValue or a beta**step-shaped bias-correction term) "
    "controlling something other than a bias-correction denominator -- e.g. a bound, a blend weight, or a clip "
    "threshold that tightens or loosens over training.",
    "Focus on asymmetric treatment of the gradient's sign or magnitude -- e.g. a mechanism that treats large and "
    "small gradient coordinates, or positive and negative ones, according to genuinely different rules.",
)

_THEORIST_TASK = """\
## Your task
Propose exactly ONE hypothesis for a new optimizer mechanism. {focus_hint}

Do not simply redescribe one of these already-known optimizers in this project's library under a new name (a
  hypothesis that IS one of these, even with a cosmetic twist, will be rejected downstream): {known_names}.
{avoid_clause}
Prefer a mechanism buildable from AT MOST 2 state buffers and shallow nesting (roughly 3-4 primitive ops deep per
  field) over a more elaborate one -- your hypothesis gets transcribed by hand into a strict nested-JSON tree
  afterward, by a process that has no way to ask you clarifying questions, so a simpler idea that gets built
  EXACTLY right is more useful than an ambitious one that only gets built approximately (or not at all). If your
  idea genuinely needs more than that, say so explicitly, but the default should be the simplest formulation that
  still tests your core idea.
Respond in EXACTLY this labeled format (plain text, no JSON, no markdown code fences):

NAME: <a short, specific name for this mechanism, 2-5 words>
CORE IDEA: <one or two sentences, the essential trick>
STATE/MOMENTUM MECHANISM: <what state buffer(s) this needs and how each updates every step, or "none -- stateless">
SCALE MECHANISM: <how accumulated state becomes a per-element or per-tensor step-size multiplier, or "none -- fixed lr">
DIRECTION MECHANISM: <which way each coordinate moves -- raw gradient, sign-only, momentum-smoothed, etc.>
FLAGS: <any of cautious / orthogonalize_grad / lars_trust_ratio / weight_decay_mode(coupled|decoupled), or "none">
CHARACTERISTIC LEARNING RATE: <a specific numeric order of magnitude this mechanism should use as its OWN base lr
  (e.g. "~1e-2", "~3e-4") -- NOT a single shared lr copied from some other optimizer -- and one sentence why,
  grounded in how the mechanism scales its update (e.g. a sign-based direction moves exactly "lr" every
  coordinate every step with no adaptive normalization, so it typically needs an order of magnitude smaller lr
  than a per-element-normalized adaptive scale, which keeps step sizes roughly self-normalized already).>
THEORETICAL RATIONALE: <2-4 sentences: WHY this should help, grounded in a real optimization-theory concept
  (variance, curvature, robustness, convergence rate, implicit regularization, ...) -- not just "it might work".>
EXPECTED BEHAVIOR / RISKS: <1-2 sentences: what training regime should benefit most, and one concrete failure mode
  to watch for (e.g. instability at high lr, doesn't help on well-conditioned problems, adds noise early in training).>

Be concrete and specific everywhere above -- vague statements like "adapts better" or "more robust" without saying
  HOW are not useful to the Designer who has to turn this into an exact formula next."""


def build_theorist_prompt(
    focus_index: int = 0, known_names: tuple[str, ...] = (), avoid_titles: tuple[str, ...] = ()
) -> str:
    """Prompt for `agents.py::TheoristAgent`: no DSL, no JSON -- a single natural-language optimizer hypothesis in a
    fixed labeled format the Designer prompt below can embed directly. `focus_index` rotates through
    `_THEORIST_FOCUS_HINTS` the same way `build_immigrant_prompt`'s `focus_index` does, for the same reason (repeated
    calls at nonzero temperature still cluster around whatever mechanism the model reaches for first unless nudged
    toward a specific angle each time). `avoid_titles` lists this run's own previously proposed hypothesis names, so
    back-to-back Theorist calls within one search don't keep re-proposing the same idea."""
    focus_hint = _THEORIST_FOCUS_HINTS[focus_index % len(_THEORIST_FOCUS_HINTS)]
    names = ", ".join(known_names) if known_names else "(none listed)"
    avoid_clause = (
        f"Also avoid repeating any of these hypotheses already proposed earlier this run: {', '.join(avoid_titles)}.\n"
        if avoid_titles
        else ""
    )
    return "\n\n".join(
        [
            _THEORIST_PREAMBLE,
            _THEORIST_VOCABULARY,
            _THEORIST_TASK.format(focus_hint=focus_hint, known_names=names, avoid_clause=avoid_clause),
        ]
    )


_DESIGNER_PREAMBLE = """\
You are the Designer in a four-agent research pipeline (Theorist -> Designer -> Engineer -> Reviewer) that discovers
  new neural-network gradient-based optimizers. The Theorist below has proposed ONE hypothesis in plain language.
  Your ONLY job is to instantiate that hypothesis FAITHFULLY as a single OptimizerGenome in this project's DSL -- you
  are a translator, not a co-author: do not substitute a different mechanism you find more familiar, do not drop a
  piece of the hypothesis because it's inconvenient, and do not add mechanisms the hypothesis never asked for. If
  some part of the hypothesis genuinely cannot be expressed exactly in this DSL, implement the closest faithful
  approximation and say so explicitly in your rationale -- do not silently substitute something else and describe it
  as if it were the same thing."""

_DESIGNER_TASK = """\
## The hypothesis to implement
{hypothesis}

## Your task
Translate the hypothesis above into ONE OptimizerGenome. Every field of the hypothesis (STATE/MOMENTUM, SCALE,
  DIRECTION, FLAGS) should be traceable to a specific node or flag in your output -- if the hypothesis said "none"
  for a field, your genome doesn't need a node for it, but every field that DID specify a mechanism must show up
  somewhere in state_defs/direction_expr/scale_expr/flags.

You MUST also set hyperparams["lr"] to this genome's OWN base learning rate (see the schema notes above for why --
  this is NOT the same thing as some experiment-wide default). Start from the hypothesis's CHARACTERISTIC LEARNING
  RATE field, then refine it if your concrete formula's actual numerical scale calls for something different (e.g.
  a state buffer that accumulates without ever being renormalized will produce a LARGER raw update over time than
  one that is Rsqrt-normalized every step, so it wants a correspondingly smaller lr to compensate). Do not copy a
  generic default like 0.001 without reasoning about THIS genome's own update magnitude.

Before you finalize the genome, cross-check it against itself -- this is where most rejected genomes actually go
  wrong, not the JSON syntax: (1) list every `StateRef(name)` you wrote anywhere in `direction_expr`/`scale_expr`/
  `state_defs`, and confirm each `name` is also a KEY in `state_defs` -- a buffer you read but never defined is
  invalid, full stop (e.g. writing `{{"type": "StateRef", "name": "grad_max"}}` in `scale_expr` while `state_defs`
  is `{{}}` or simply doesn't have a `"grad_max"` entry). (2) List every `"key"`/`"*_key"` value you wrote anywhere,
  and confirm each one is also a KEY in `hyperparams` -- this applies to ORDINARY symbolic names too, not just the
  literal-number mistake above (e.g. writing `{{"type": "BiasCorrect", "beta_key": "decay_sign_beta", ...}}` while
  `hyperparams` never defines a `"decay_sign_beta"` entry is exactly as invalid as a missing state_defs entry).
  Every name you invent for a state buffer or a hyperparameter must appear TWICE in your output: once where you use
  it, once where you declare it.

Your response is constrained to a JSON object shaped exactly `{{"rationale": <string>, "genome": <the genome
  object>}}` -- you cannot produce anything else, so there is no fence or surrounding prose to format. Put a short
  paragraph (3-5 sentences) in "rationale" mapping each hypothesis field to the specific DSL node(s)/flag(s) you
  used for it, explicitly noting any place you had to approximate rather than implement it exactly, AND stating the
  lr value you chose and why. Put the genome itself, satisfying the schema and constraints above exactly, in
  "genome"."""


def build_designer_prompt(hypothesis: str, max_depth: int) -> str:
    """Prompt for `agents.py::DesignerAgent`: same DSL vocabulary/schema/constraints text as
    `build_immigrant_prompt`/`build_crossover_prompt` (kept identical on purpose -- the Designer must respect the
    exact same hard constraints every other genome-producing prompt does), but grounded in a specific Theorist
    hypothesis instead of a generic focus hint or a pair of parent genomes. Paired with `genome_json_schema()`
    passed as `LLMBackend.generate(..., schema=...)` -- the response-shape instruction above describes a contract
    the schema itself enforces server-side (see that function's docstring), not just a formatting request the
    model could ignore."""
    return "\n\n".join(
        [
            _DESIGNER_PREAMBLE,
            _PRIMITIVE_DOCS,
            _SCHEMA_AND_CONSTRAINTS.format(max_depth=max_depth),
            _DESIGNER_TASK.format(hypothesis=hypothesis.strip()),
        ]
    )


_ENGINEER_PREAMBLE = """\
You are the Engineer in a four-agent research pipeline (Theorist -> Designer -> Engineer -> Reviewer) that discovers
  new neural-network gradient-based optimizers. A candidate genome designed from the hypothesis below has just been
  compiled into a real PyTorch optimizer and trained for real on a small, fast smoke-test task. Your ONLY job is to
  write a short, STRICTLY FACTUAL technical report of what was observed, for a Reviewer who will decide whether this
  candidate is worth a full, much more expensive fitness evaluation. You do not decide accept/reject -- only report
  facts and flag anomalies.

CRITICAL: every number you state must come EXACTLY from the "Observed metrics" section below. Do not invent,
  estimate, or meaningfully round any number that isn't given to you verbatim. If something isn't in the data, say
  it isn't known rather than guessing."""

_ENGINEER_TASK = """\
## Hypothesis this candidate implements
{hypothesis}

## Genome
name: {genome_name}
complexity: {node_count} nodes, tree depth {tree_depth}
flags: cautious={cautious}, orthogonalize_grad={orthogonalize_grad}, lars_trust_ratio={lars_trust_ratio}, \
weight_decay_mode={weight_decay_mode}

## Observed metrics (smoke test: {task_name}, {epochs} epoch(s), lr={lr})
diverged: {diverged}
timed_out: {timed_out}
total_steps_completed: {total_steps}
wall_time_s: {wall_time_s:.2f}
val_loss: {val_loss}
val_acc: {val_acc}
random-guess baseline accuracy for this task: {baseline_acc}
grad_norm_mean: {grad_norm_mean}
grad_norm_final: {grad_norm_final}
update_norm_mean: {update_norm_mean}
update_norm_final: {update_norm_final}

## Your task
Write a short technical report (4-8 sentences, plain prose, no JSON/markdown) covering, in order:
1. Whether training was numerically stable (diverged / timed_out status, and whether a timeout still completed any
  steps at all).
2. Whether it learned anything beyond the random-guess baseline given above (compare val_acc/val_loss to it
  directly).
3. Any notable pattern in the gradient/update norms (e.g. update_norm growing much faster than grad_norm suggests an
  aggressive effective step size; near-zero final norms alongside no learning suggests a stalled/dead update).
4. One closing sentence stating whether this smoke test alone looks superficially promising, concerning, or
  inconclusive -- "inconclusive" is a legitimate and often correct answer for a single short run on a tiny task, say
  so plainly rather than forcing a stronger claim than the data supports."""


def build_engineer_report_prompt(
    hypothesis: str,
    genome_name: str,
    node_count: int,
    tree_depth: int,
    cautious: bool,
    orthogonalize_grad: bool,
    lars_trust_ratio: bool,
    weight_decay_mode: str,
    task_name: str,
    epochs: int,
    lr: float,
    metrics: dict,
    baseline_acc: float,
) -> str:
    """Prompt for `agents.py::EngineerAgent`'s post-training report. `metrics` is a `SeedMetrics.to_dict()` (or
    equivalent) -- every value referenced by `_ENGINEER_TASK`'s template must be present in it. Kept strictly
    read-only/summarizing by instruction (see `_ENGINEER_PREAMBLE`'s "CRITICAL" paragraph) since, unlike the
    JSON-producing prompts above, nothing downstream re-derives or validates prose -- the Reviewer prompt also gets
    the raw `metrics` directly and is told to trust those over this report if they ever disagree."""
    return "\n\n".join(
        [
            _ENGINEER_PREAMBLE,
            _ENGINEER_TASK.format(
                hypothesis=hypothesis.strip(),
                genome_name=genome_name,
                node_count=node_count,
                tree_depth=tree_depth,
                cautious=cautious,
                orthogonalize_grad=orthogonalize_grad,
                lars_trust_ratio=lars_trust_ratio,
                weight_decay_mode=weight_decay_mode,
                task_name=task_name,
                epochs=epochs,
                lr=lr,
                baseline_acc=baseline_acc,
                **metrics,
            ),
        ]
    )


_REVIEWER_PREAMBLE = """\
You are the Reviewer, the final gate in a four-agent research pipeline (Theorist -> Designer -> Engineer -> Reviewer)
  that discovers new neural-network gradient-based optimizers. Your job is a SCREENING decision: should this
  candidate be admitted into the evolutionary population for a full, much more expensive fitness evaluation (real
  training on the actual search task, potentially minutes of compute), or discarded now? This is not a final
  judgment of quality -- an admitted candidate still has to survive tournament selection and be out-competed by
  everything else in the population. Default to REJECT when the evidence is weak, contradictory, or merely "not
  obviously broken" -- ACCEPT is reserved for candidates with a real, specific, positive signal, not merely the
  absence of failure.

If the Engineer's report and the raw "Observed metrics" below ever disagree, trust the raw metrics -- the report is
  a summary, the metrics are ground truth.

CRITICAL: the "Observed metrics" you're given are single-point aggregates (a mean and a final value each for
  gradient/update norms, one val_acc, one val_loss) from ONE short smoke-test run -- NOT a per-step time series.
  You have no data showing how any quantity changed OVER THE COURSE of training. Do not claim a "trend"
  ("decreasing," "increasing," "stabilizing," "becoming more aggressive/conservative over time," or similar) for
  any metric -- that claim is never supported by what you were actually given, no matter how plausible it sounds,
  and asserting one anyway is exactly the kind of confident-but-fabricated reasoning this screening step exists to
  prevent, not commit itself. If you want to say training "looked stable," ground that in the actual diverged/
  timed_out flags and the finite loss/norm VALUES you have -- not an invented trajectory. Likewise, when comparing
  a candidate to a known optimizer by name, name one whose actual mechanism (not just vibe) matches what THIS
  genome's direction_expr/scale_expr actually compute -- e.g. do not call a plain `Grad()`-direction genome
  "signsgd-like" when it never uses a `Sign()` node anywhere; check the JSON, not the genome's self-chosen name."""

_REVIEWER_CRITERIA = """\
## Screening criteria
REJECT immediately if ANY of these hold:
- diverged is true, or timed_out is true with total_steps_completed at or near 0.
- val_loss is not a finite number.
- val_acc is at or below the random-guess baseline given below after training completed.
- The genome is trivially equivalent to (or a cosmetic rename of) one of the already-known optimizers listed below,
  with no real distinguishing mechanism.
- node_count/tree_depth is excessive for what the genome actually computes (needless complexity with no matching
  behavioral justification in the hypothesis).
- The Designer's own rationale admits it could not faithfully implement the hypothesis's core mechanism.

ACCEPT only if ALL of these hold:
- Training was numerically stable (not diverged, not timed_out before completing meaningful progress).
- There is genuine learning signal on this smoke test: val_acc meaningfully above the random-guess baseline, or
  val_loss meaningfully below what an untrained/random model would produce.
- The genome is a coherent, mechanism-faithful instantiation of a hypothesis that is genuinely distinct from the
  already-known optimizers listed below -- not just a hyperparameter retuning of one of them.

Anything genuinely marginal (stable, some weak learning signal, nothing clearly wrong) should lean REJECT -- state
  in your reasoning that it's a marginal call. The one exception: if the underlying MECHANISM is unusually novel or
  theoretically interesting even though this one short smoke test is inconclusive, you may ACCEPT anyway, but you
  must say explicitly why the novelty justifies the extra fitness-evaluation cost despite inconclusive evidence --
  do not use novelty as a rubber stamp for a candidate that otherwise looks weak."""

_REVIEWER_TASK = """\
## Hypothesis
{hypothesis}

## Genome
```json
{genome_json}
```
complexity: {node_count} nodes, tree depth {tree_depth}

## Already-known optimizers in this project's library (for the "trivially equivalent" check above)
{known_names}

## Engineer's report
{engineer_report}

## Observed metrics (smoke test: {task_name}, {epochs} epoch(s), lr={lr})
diverged: {diverged}
timed_out: {timed_out}
total_steps_completed: {total_steps}
val_loss: {val_loss}
val_acc: {val_acc}
random-guess baseline accuracy for this task: {baseline_acc}
val_acc vs. baseline (computed for you -- do not recompute or contradict this):
  {val_acc} {baseline_cmp} {baseline_acc}, i.e. val_acc is {above_baseline_word} the random-guess baseline

## Your task
Apply the screening criteria above. Respond in exactly this format:
1. One short paragraph (2-4 sentences) reasoning through the criteria, citing the SPECIFIC numbers that drove your
  decision.
2. Then a single fenced ```json code block containing ONLY: {{"verdict": "accept"}} or {{"verdict": "reject"}}"""


def build_reviewer_prompt(
    hypothesis: str,
    genome_json: str,
    node_count: int,
    tree_depth: int,
    known_names: tuple[str, ...],
    engineer_report: str,
    task_name: str,
    epochs: int,
    lr: float,
    metrics: dict,
    baseline_acc: float,
) -> str:
    """Prompt for `agents.py::ReviewerAgent`. Gets BOTH the Engineer's prose report and the raw `metrics` dict
    (`SeedMetrics.to_dict()`-shaped) directly, told explicitly to trust the latter over the former if they conflict
    -- the same "don't just trust the LLM's own summary" caution `llm_prompt.py`'s module docstring documents for
    every other stage of this pipeline applies here too, one more link down the chain.

    The val_acc-vs-baseline comparison is computed HERE, in Python, rather than left for the model to do inline --
    a live-Ollama re-measurement of the Reviewer's anti-fabrication correction (see
    `experiments/AGENT_IMMIGRANT_TUNING_REPORT.md`'s Round 3 section) found that fix stopped the specific
    "decreasing trend" hallucination it targeted, but a different, real problem surfaced in the same batch: in 3 of
    7 tied-val_acc cases the model asserted a val_acc that was numerically ABOVE the baseline (e.g. 0.1094 vs 0.1)
    was "below" it -- a plain arithmetic mistake, not a missing-data fabrication, so no amount of "don't invent
    trends" wording could have prevented it. Comparisons this simple and this load-bearing for the accept/reject
    decision shouldn't be left to the model's own arithmetic when Python can just state the answer."""
    names = ", ".join(known_names) if known_names else "(none listed)"
    baseline_cmp = ">" if metrics["val_acc"] > baseline_acc else ("<" if metrics["val_acc"] < baseline_acc else "==")
    above_baseline_word = "ABOVE" if metrics["val_acc"] > baseline_acc else (
        "BELOW" if metrics["val_acc"] < baseline_acc else "EQUAL TO"
    )
    return "\n\n".join(
        [
            _REVIEWER_PREAMBLE,
            _REVIEWER_CRITERIA,
            _REVIEWER_TASK.format(
                hypothesis=hypothesis.strip(),
                genome_json=genome_json,
                node_count=node_count,
                tree_depth=tree_depth,
                known_names=names,
                engineer_report=engineer_report.strip(),
                task_name=task_name,
                epochs=epochs,
                lr=lr,
                baseline_acc=baseline_acc,
                baseline_cmp=baseline_cmp,
                above_baseline_word=above_baseline_word,
                **metrics,
            ),
        ]
    )


def build_crossover_prompt(
    a: OptimizerGenome, b: OptimizerGenome, max_depth: int, structured: bool = False
) -> str:
    """`structured=True` (used by `agents.py::MultiAgentCrossoverOperator`, paired with
    `genome_json_schema()` passed as `LLMBackend.generate(..., schema=...)`) swaps the response-format trailer for
    one describing the schema-enforced `{"rationale": ..., "genome": ...}` object shape instead of prose+fence --
    same guidance body either way. `LLMCrossoverOperator` keeps calling this with the default `structured=False`
    (unconstrained backend, prose+fence parsing) unchanged."""
    parent_a_json = json.dumps(a.to_dict(), indent=2)
    parent_b_json = json.dumps(b.to_dict(), indent=2)
    # `EvolutionLoop._produce_offspring` already skips calling this operator
    # at all when the two parents are `fingerprint()`-identical (exact
    # architecture AND hyperparameter-value match), so this only ever sees
    # the weaker case: same ARCHITECTURE, different tuning. See
    # `_TASK_SAME_ARCHITECTURE`'s docstring for why that still needs a
    # different prompt than two genuinely different parents.
    same_architecture = a.structural_fingerprint() == b.structural_fingerprint()
    if structured:
        task = _TASK_SAME_ARCHITECTURE_STRUCTURED if same_architecture else _TASK_STRUCTURED
    else:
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
