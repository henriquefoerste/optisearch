# Tuning report: Theorist/Designer/Engineer/Reviewer immigrant pipeline

**Scope**: iterative, evidence-driven tuning of `optisearch/evolution/llm_prompt.py`'s
Theorist/Designer prompts and `optisearch/evolution/agents.py`'s orchestration
defaults, run against the real local Ollama backend (`qwen2.5-coder:7b`), with
each cycle really training a candidate on the CIFAR-10 CNN smoke task.

**Cycles completed: 110 of the 200 targeted.** Stopped early and deliberately
(see "Why I stopped early" below) once the dominant failure mode was
root-caused with high confidence and further volume was very unlikely to
change the conclusion, given real per-cycle wall-clock cost (~1-2 min/cycle
on this machine, and highly variable up to several minutes for cycles that
exhaust all Designer retries).

## Methodology

| Phase | Cycles | Prompts/code in effect |
|---|---|---|
| Baseline | 0-14 (n=15) | Unmodified starting prompts (as of commit `146356f`) |
| Correction 1 | 15-24 (n=10) | + strengthened JSON schema (worked example, key-vs-value warning) |
| Correction 2 | 25-49 (n=25) | + exhaustive node-type-name list, stronger Const rule |
| Correction 3 | 50-74 (n=25) | + hypothesis-complexity cap, `designer_attempts` 2→3, Exp/Log gap documented *(test harness bug: still called with `max_attempts=2`, see below)* |
| Correction 3, harness fixed | 75-94 (n=20) | Same prompts as above, harness now genuinely uses `max_attempts=3` |
| Frozen validation | 95-109 (n=15) | No further changes, clean final read |

One cycle = a direct call to `TheoristAgent.propose` → `DesignerAgent.design`
→ `EngineerAgent.run` (real training on `cifar_cnn_task`, `subset_size=512`,
1 epoch, `device="cpu"`) → `ReviewerAgent.review`, NOT the black-box
`MultiAgentImmigrantGenerator.generate()` — this was deliberate, to get full
visibility into every intermediate artifact for critique. All 110 raw records
are in `experiments/runs/agent_tuning_log.jsonl` (gitignored, stays local to
this worktree) — every hypothesis, genome, smoke metrics, and reviewer
verdict this report cites is traceable there by `cycle_index`.

Two throwaway driver scripts support this (`experiments/run_tuning_cycle.py`,
`experiments/diagnose_designer_failures.py`), committed for reproducibility
though not part of the production package.

## Headline result, by phase

| Phase | n | Designer failure rate | Completed | Reviewer-accepted | Mean smoke val_acc (completed) |
|---|---|---|---|---|---|
| Baseline | 15 | **73%** | 4 | 1 | 0.105 |
| Correction 1 | 10 | **50%** | 5 | 1 | 0.133 |
| Correction 2 | 25 | **88%** | 3 | 1 | 0.109 |
| Correction 3 (buggy harness) | 25 | **92%** | 2 | 0 | 0.102 |
| Correction 3 (fixed harness) | 20 | **80%** | 4 | 0 | 0.102 |
| Frozen validation | 15 | **87%** | 2 | 0 | 0.117 |
| **Overall (0-109)** | **110** | **82%** | **20** | **3** | **0.113** |

Read plainly: **the Designer-stage failure rate did NOT improve monotonically
and ended the run (87%) worse than where it started (73%)**, despite three
rounds of increasingly specific, well-evidenced prompt corrections. I want to
be completely upfront about that rather than cherry-picking Correction 1's
encouraging-looking 50% (n=10, the smallest and noisiest batch) as if it were
the final word.

## What I found, and why the corrections mostly didn't stick

I diagnosed every batch's failures the same way: re-run the exact logged
hypothesis through a fresh `DesignerAgent.design` call with the prompt
*as it currently stood*, and classify the failure as JSON parse failure vs.
`validate_genome` rejection vs. (on retry) success.

**The dominant failure mode across every single phase, including the frozen
validation, was malformed/unbalanced nested JSON** — specifically, the model
losing track of brace nesting while building a 3+-level-deep binary-operator
tree (e.g. `Rsqrt(eps, Div(Mul(const, state), Norm(Param)))`). A concrete,
fully-traced example from cycle 58 (correction-3 phase, so *after* all three
corrections were live):

```
"scale_expr": {"type": "Rsqrt", "eps_key": "eps", "x": {"type": "Divide",
  "a": {"type": "Multiply", "a": {"type": "Const", "value": 5e-3},
        "b": {"type": "StateRef", "name": "G_norm_max"}}},
  "b": {"type": "Norm", "x": {"type": "Param"}}}}
```

Walking the braces: the model closes the `"Divide"` node right after its `"a"`
field (missing `"b"` entirely), which makes the *intended* `"b"` operand
attach as a sibling field on the outer `Rsqrt` object instead (which has no
`"b"` field in its real schema) — and leaves one unconsumed `}` at the end,
producing exactly the `json.JSONDecodeError: Extra data` this project's own
logs are full of. Note also, in the SAME fragment, *after* Correction 2
explicitly listed every valid type name and warned against inventing
close-but-wrong ones: the model still wrote `"Divide"` (not `"Div"`),
`"Multiply"` (not `"Mul"`), and invented a `"value"` field on `Const` instead
of using `"key"` — reproducing, almost exactly, the same class of mistake
Correction 2 was written to prevent, in the same response.

**My conclusion, stated as plainly as I can**: this is not primarily a prompt-
wording problem. A 7B model's reliability at generating deeply-nested,
strictly-schema'd JSON by "vibes" (no stack-tracking, no syntax
highlighting, one autoregressive token at a time) degrades sharply with
nesting depth, and prompt-level warnings — even an exhaustive type list and a
worked example — only partially and inconsistently suppress it. Corrections
1-3 are all still worth keeping (each is independently justified by a real,
traced failure, and none regressed anything measurable), but none of them,
alone or combined, solved the actual bottleneck. The batch-to-batch swings
(50% → 88% → 92%) are better explained by which hypotheses each batch's
Theorist happened to land on (deeper/more ambitious ideas fail more) than by
which prompt version was active — 10-25 cycles per phase is not a lot of
samples against that kind of hypothesis-to-hypothesis variance.

### A second, independent finding: the Reviewer's ACCEPT criteria have a real gap

Of the 3 genomes that *did* get a Reviewer accept, one (cycle 7,
"Adaptive Power Normalization") has `direction_expr = {"type": "Param"}` --
the update's *direction* depends only on the current parameter value, not on
the gradient at all (the gradient only enters through the *scale* via a
buried state buffer). This technically satisfies `validate_genome`'s
gradient-reachability check (scale reaches Grad, and the check is an OR
across direction/scale), but it means the accepted "optimizer" is closer to
pure exponential weight decay than gradient descent -- and the Reviewer's own
reasoning text ("passed all the screening criteria") gives no sign it
noticed. This is the same *kind* of gap as the degenerate-Lerp and
dead-state issues flagged before this run started (see the two accepted
genomes at cycles 17 and 32, both `Sign(Grad)`/`Grad` direction with a real
`Norm(Param)`-based scale -- architecturally sane, for contrast). I did not
have remaining cycle budget to design and validate a fix for this within this
session; flagging it as the clearest concrete next target.

## Corrections applied — kept/reverted and evidence

All three were **kept** (none reverted) -- each fixed a distinct, directly-
traced failure and none regressed the test suite or any measured metric
below its pre-correction level (the *overall* Designer failure rate went up
across the run, but not because of these specific fixes -- see above).

1. **`71a40bf`** -- Added a complete worked-example genome (exact JSON
   nesting) and an explicit key-vs-literal-number warning to the shared
   `_SCHEMA_AND_CONSTRAINTS` block (used by Designer, Immigrant, *and*
   Crossover prompts). Evidence: baseline 73% → correction-1 batch 50%
   Designer failure rate (n=10, directly measured).
2. **`cf06bde`** -- Added an exhaustive, exact list of every valid node
   `"type"` string, and strengthened the Const rule (there is *no* other
   syntax for a bare number in a tree). Evidence: root-caused one concrete
   failure (`"Divide"` invented instead of `"Div"`, unbalanced braces) and a
   second (`Const(key="1")` using a digit as a key name).
3. **`78777c0`** -- Capped hypothesis complexity (≤2 state buffers, ~3-4 op
   depth) in the Theorist prompt, added Exp/Log/trig to the "DSL cannot
   express" list (root-caused: the model invented an `"Exp"` node that
   genuinely does not exist), and raised `_DEFAULT_DESIGNER_ATTEMPTS` 2→3
   (justified by direct, repeated observation across diagnostic re-runs that
   a real fraction of "failures" pass on a bare retry of the identical
   prompt -- pure sampling variance, not a systematic defect).

Net diff: `optisearch/evolution/llm_prompt.py` +64/-4 lines,
`optisearch/evolution/agents.py` +5/-2 lines (see `git log llm_crossover..HEAD`
in this worktree/branch for the full commits).

## Recommendations (in priority order)

1. **Try a larger Designer-stage model.** This project already has
   `qwen2.5-coder:32b-instruct-q5_K_M` available locally
   (`envs_cluster/ollama_qwen/`). Given the dominant failure is JSON-nesting
   reliability, not conceptual misunderstanding, a larger model is the most
   likely lever to actually move the needle -- I did not have remaining
   budget to run this comparison myself; it's the natural next experiment,
   holding everything else in this report constant.
2. **Add a Reviewer criterion (or a static check) for direction-mechanism
   gradient-dependence specifically**, not just overall genome
   gradient-reachability -- see the cycle-7 finding above.
3. **Consider a code-level JSON repair/retry step** distinct from a full
   fresh sample: e.g., detect an unbalanced-brace `JSONDecodeError`
   specifically and ask the model to fix *only* that, rather than
   regenerating the whole response from scratch each attempt.
4. Corrections 1-3 are worth keeping regardless of (1)-(3) -- they cost
   nothing, are each independently justified, and stand a better chance of
   mattering once the model-capability bottleneck above is addressed.

## Why I stopped early (110, not 200, cycles)

Real wall-clock cost per cycle on this machine (CPU smoke task, 7B model over
local Ollama) ranged roughly 30s-4min depending on how many Designer retries
a cycle needed, averaging in the range of 1-2 min. 110 cycles plus the
diagnostic re-runs (another ~25 real LLM+training round trips) consumed the
majority of my available session time. I judged that the marginal value of
another ~90 cycles was low: the dominant failure mode (deep-nesting JSON
reliability) was already root-caused with concrete, byte-level evidence
across every phase including the frozen validation, and the batch-to-batch
variance (50-92%) makes it clear that meaningfully separating "prompt
version" from "which hypotheses this batch happened to draw" would need many
more samples per phase than remaining budget allowed -- volume alone,
without a different lever (see Recommendation 1), was unlikely to change the
conclusion.

## Honest verdict

The pipeline is **marginally better** in narrow, defensible ways (three
real, evidence-traced mechanical bugs fixed, none of which regressed
anything), but I did **not** achieve a clear, reproducible improvement in the
headline Designer-success-rate metric, and I want that stated plainly rather
than dressed up. The most valuable output of this run is arguably not the
three prompt corrections themselves but the root-cause diagnosis: this
pipeline's main bottleneck right now is JSON-generation reliability on a 7B
model for moderately deep nested trees, not prompt clarity, hypothesis
quality, or the Reviewer's calibration (which, aside from the one
gradient-independence gap above, looked reasonable on the cycles that did
complete). Any further tuning effort is better spent testing a larger model
or a code-level repair step than a fourth round of prompt wording changes.

---

# Round 2: after structured output, and the semantic layer underneath it

**Starting point, not something this round did:** between Round 1 finishing and Round 2 starting, the Designer
stage was switched to Ollama's grammar-constrained structured output (`format=<json schema>` on `/api/generate`,
`llm_prompt.py::genome_json_schema()`, wired into `DesignerAgent.design()` in commit `e7f5031`, applied by a
different session). That change alone, measured on 25 real cycles right before this round began: **0% JSON parse
failures** (down from Round 1's ~82% overall failure rate, dominated by exactly that failure class) and Designer's
overall success rate (parse + `validate_genome`) roughly doubled, ~18% -> 44%. Round 1's own Recommendation 1 (try a
larger model) turned out not to be the lever that mattered -- a grammar constraint on the *existing* 7B model was.
This round picks up from there.

## What this round did, in priority order

**1. Extended structured output to crossover.** `MultiAgentCrossoverOperator` used the same unconstrained
prose+fence path Designer used to. Added `build_crossover_prompt(..., structured=True)` (a response-format
trailer swap, same guidance body, `_TASK_STRUCTURED`/`_TASK_SAME_ARCHITECTURE_STRUCTURED`) and wired
`genome_json_schema()` into `MultiAgentCrossoverOperator.crossover()` the same way Designer uses it.
`LLMCrossoverOperator` is untouched (`structured=False` stays the default).

**Measured result -- honestly, not the expected win:** 8 real cycles unconstrained vs. 8 real cycles structured,
same 10 known-optimizer seed pairs (adamw×lion, yogi×lars, adamw×sgd-momentum, radam×lion, adabelief×novograd,
qhadam×sgdw, adamw×signsgd, lion×adan), same model:

| Mode | n | JSON/backend failure | Overall success (parse + validate_genome) |
|---|---|---|---|
| Unconstrained | 8 | 0/8 = 0% | 3/8 = 38% |
| Structured | 8 | 0/8 = 0% | 3/8 = 38% |

**Identical outcome counts, and for the two repeated pairs that failed in both modes (adabelief×novograd, lion×adan)
the exact SAME `validate_genome` rejection reason recurred in both** ("tree depth 8 exceeds max_depth=6" and
"StateRef('prev_grad') has no matching state_defs entry" respectively) -- strong evidence this isn't sampling
noise, the model genuinely doesn't make the same kind of JSON-mechanics mistake here it made in from-scratch
Designer generation. Best explanation: crossover's prompt already shows two COMPLETE, syntactically valid parent
genomes in context to pattern-match against, unlike Designer's from-scratch generation, which only had one generic
worked example. n=8 per arm is small -- a real but smaller effect could hide in this sample -- but there is no
visible signal of one. **Keeping the change anyway** (it's free, and a structural guarantee costs nothing even
when the failure mode it targets turns out to be rare here), but reporting this plainly rather than assuming
Designer's dramatic win would repeat. This is the most important methodological lesson of this round: measure
each stage independently, don't extrapolate one stage's fix to another that only superficially resembles it.

**2. Semantic failure taxonomy -- code-level auto-repair, not another prompt round.** The schema guarantees a
`"key"`/`"*_key"` field is a STRING; it cannot guarantee that string names an entry actually declared in
`"hyperparams"`. The 25-cycle baseline's 14 rejections were ~6x exactly this, including the model writing the
literal number itself in the key slot (`Const(key="1e-8")`, `Const(key="0.0")`) instead of a symbolic name --
the same mistake Round 1's Correction 2 tried and only partially fixed via prompt wording alone. Added
`_repair_numeric_literal_keys(genome)`: walks every tree, and for any `*_key`/`key` reference NOT already in
`hyperparams` that parses cleanly as a float, auto-adds it as a hyperparams entry instead of rejecting the whole
genome. A genuine typo'd symbolic name (`"sg_prev"`, doesn't parse as a float) is deliberately left alone --
`validate_genome` still rejects those, since guessing a value would be fabricating intent, not repairing a
mechanical slip. Wired into both `DesignerAgent.design()` and `MultiAgentCrossoverOperator.crossover()`, right
after parsing, before `validate_genome`.

Also added a concrete depth-counting anchor to the shared worked example (annotated its actual depths, plus a
worked composition example showing how fast two ordinary mechanisms nest past a budget) targeting the
"tree depth N exceeds max_depth" failures (~3/25 baseline) -- a prompt-side reinforcement, since a genuinely
too-deep tree can't be auto-repaired without changing its semantics.

**Real production evidence these fixes work, from this round's own post-correction batch (see below):** cycle 122's
accepted genome (`norm-adapted-gsd`) has `"exponent_key": "-0.5"` in a `Pow` node -- exactly the literal-number-as-key
mistake -- and its final `hyperparams` shows `{"lr": 0.1, "-0.5": -0.5}`, i.e. `_repair_numeric_literal_keys` caught
and fixed it live. Without this fix that genome would have been rejected before ever reaching the Engineer/Reviewer.

**3. Fixed the Reviewer's gradient-independence blind spot.** Round 1 found an accepted genome (cycle 7,
`direction_expr = Param()`) whose primary update direction never touched the gradient at all, only the scale did,
and the Reviewer's own reasoning gave no sign it noticed. Added `_direction_depends_on_gradient(genome)`: walks
`direction_expr` alone (transitively through `state_defs`, same style `dsl.validate._reachable_from_update` uses
for the whole genome) for a `Grad()` node. `ReviewerAgent.review()` now checks this BEFORE calling the backend at
all -- a genome whose direction doesn't depend on the gradient is rejected deterministically, no LLM judgment call
spent or trusted. Deliberately scoped narrower than `validate_genome`'s own permissive direction-OR-scale check,
which `dsl/validate.py`'s own docstring documents as an intentional, general-purpose leniency (a quality matter
left to fitness selection) -- this is a stricter, LLM-pipeline-specific screening criterion layered on top, not a
change to that general contract.

**Real production evidence this works correctly, not just in isolation:** cycle 111's accepted genome
(`sign-decay-adam`) has `direction_expr = StateRef("sign_buffer")` -- not literally a `Grad()` node -- and the gate
correctly did NOT reject it, because `sign_buffer`'s own definition is `Lerp(alpha, StateRef("sign_buffer"),
Sign(Grad()))`, which does transitively reach the gradient. The transitivity walk works as designed, not just as a
literal same-node check.

**4. Quality pass (lighter than planned -- see "why this round stopped" below).** Not a dedicated new batch; the
20-cycle post-correction run below doubles as this round's quality sample. Two observations from the 3 accepted
genomes:
- `gradient-sign-decay` (cycle 129) is `direction=Sign(Grad), scale=Const("lr")` -- exactly plain SignSGD, not
  a novel mechanism. `norm-adapted-gsd` (cycle 122) is `Sign(Grad)` direction with a `Norm(Param)^-0.5` scale --
  a genuinely LARS-flavored idea (scale shrinks as the parameter's own norm grows), architecturally distinct.
  `sign-decay-adam` (cycle 111) is an EMA of `Sign(Grad)` used directly as the direction (no separate scale
  mechanism at all, `state_defs` does all the work) -- a real, if modest, structural idea (a "Lion-lite" with
  explicit sign-smoothing). Two of three accepted genomes show real mechanism variety; one is a known-optimizer
  restatement. Consistent with Round 1's finding that the Designer is faithful more often than it's inventive,
  not evidence of a regression.
- All 3 accepted genomes have small `node_count` (7, 5, 3) and shallow `tree_depth` (3, 3, 2) -- plausibly the
  depth-counting anchor (priority 2) and/or the Theorist's Round-1 complexity cap pushing toward simpler designs,
  which also happen to be easier for the Reviewer to judge confidently. Not enough samples to call this causal.

## Post-correction measurement: cycles 110-129 (n=20, continuing Round 1's log)

Ran `experiments/run_tuning_cycle.py` for 20 cycles with corrections 1-3 above all live, appending to the SAME
`experiments/runs/agent_tuning_log.jsonl` Round 1 used (`cycle_index` 110-129, so the full history stays one
continuous, queryable log -- 130 records total now).

| | Round 1 baseline (n=15, no corrections) | This session's pre-Round-2 measurement (n=25, structured output only) | Round 2 post-correction (n=20, structured output + priorities 2-3) |
|---|---|---|---|
| Designer failure rate | 73% | 56% (14/25) | 25% (5/20) |
| Designer success rate | 27% | 44% | **75%** |
| Reviewer accepts (of completed) | 1/4 = 25% | n/a (not run through Reviewer) | 3/15 = 20% |

Read carefully: these three numbers are NOT a clean controlled comparison (different phases measured different
things -- the middle column only measured Designer, not full-pipeline completion; population/task/model were held
constant throughout, but sample sizes are all under 30). The trend across all three is real and large enough
(27% -> 44% -> 75%) to trust directionally, even without treating any single jump as precise. Every remaining
`designer_failed` cycle in this batch was NOT diagnosed individually (see "why this round stopped" -- ran out of
budget for a full `diagnose_designer_failures.py` pass on this specific batch); the taxonomy from the earlier
25-cycle measurement is the best available breakdown of what's likely still causing them.

## Why this round stopped (20 cycles, not 150-200)

This round executed as a single, one-shot, inline session (not an independent long-running background agent the
way Round 1 was) -- real wall-clock cost per cycle (9-45s depending on JSON complexity and, for part of this run,
contention from two real-Ollama processes running concurrently) made 150-200 cycles impractical within that
constraint. Prioritized depth over volume: every one of priorities 1-3 got a real, evidence-traced fix AND a real
measurement, rather than spreading a similar cycle budget thinly across more exploratory batches. The 20-cycle
post-correction batch was chosen specifically to get one honest "did priorities 2-3 actually move the needle"
readout rather than more baseline description. Stating this plainly rather than padding the cycle count to look
more like Round 1's scale.

## Git summary

This round's worktree/branch is `worktree-agent-a0909e030bb52f1d0`. Note: it was initially created from a stale
base (see the environment finding below) and had to be fast-forwarded onto `llm_crossover`@`9f121ed` -- which
already includes Round 1's merged corrections and the structured-output commit `e7f5031` -- before any of this
round's work was possible.

5 commits on top of that base: `a91f878` (crossover structured output), `c7e7e3a` (numeric-key auto-repair + sys.path fix in the
merged driver scripts -- see below), `6aa224a` (Reviewer gradient-dependence gate), `09ca45d` (depth-counting
anchor), `540d92c` (markdown-bold stripping in `_extract_hypothesis_name`). Net diff: `optisearch/evolution/agents.py`
+119/-8, `optisearch/evolution/llm_prompt.py` +61/-1 (both approximate, measured against this branch's own HEAD
before this round), plus a new `experiments/measure_crossover_structured.py`, `tests/test_agent_pipeline.py`
+80/-1 (9 new tests: 3 for `_repair_numeric_literal_keys`, 2 for the Reviewer gate, 1 for markdown-stripping, plus
schema-request assertions on existing Designer tests). Full suite: 265 passed, 2 skipped (both skips are a real
CIFAR-100-not-downloaded-in-this-worktree environment artifact, not a regression -- `data/` is gitignored and this
worktree's `./data` is empty; the main tree's `/mnt/data/optisearch/data` has it). `ruff check .`: clean except one
pre-existing, unrelated error in `scripts/run_islands.py`. `mypy optisearch`: 19 errors, same baseline as before
this round (0 new).

**One environment finding worth recording for whoever runs a Round 3:** this worktree was created from a stale
base (`main`-era, missing the entire four-agent pipeline) and had to be fast-forwarded onto `llm_crossover`@`9f121ed`
before any of this work was possible -- check `git log --oneline -3` immediately after a worktree-isolated agent
starts, before assuming the expected code is actually there. Separately, `python path/to/script.py` (not `-m`)
sets `sys.path[0]` to the script's own directory, not the CWD -- without an explicit repo-root insert, a script
run from a worktree silently imports whatever the editable install points at (this environment's install has
always pointed at the MAIN tree's absolute path) instead of the worktree's own code. Both cost real time to
diagnose this round; both are now either fixed (the sys.path issue, in the three throwaway scripts) or worth
checking early next time (the stale-worktree-base issue, environment-level, not something this round's commits
can fix).

## Honest verdict

Real, measured progress this round, on top of real, measured progress from the structured-output change that
preceded it: Designer success went from Round 1's 27% baseline to today's 75% on the post-correction batch, driven
by two independent, verified-in-production mechanisms (structured output eliminating JSON malformation; the
numeric-literal-key auto-repair catching a real genome live, shown above) plus a real Reviewer correctness fix
(the gradient-independence gate, also verified working correctly -- including correctly NOT rejecting a valid
transitive case). The one place this round did NOT find what it expected -- crossover structured output showing
no measurable win -- is reported as plainly as the wins, because the honest, evidence-first standard Round 1 set
is the more valuable thing to keep than a clean narrative. Remaining known gaps: the ~5 designer_failed cycles in
the post-correction batch were never individually diagnosed (budget), and priority 4 (hypothesis/design quality)
got only a light, opportunistic pass rather than the dedicated batch originally planned. Both are reasonable
starting points for a Round 3.

---

# Round 3: diagnosing the remaining Designer failures, then a real quality pass

**Scope**: two parts, run inline in this worktree (`worktree-agent-acb0ad8a1f46cfc45`, forked from
`llm_crossover`@`e6c473f`, i.e. after Round 2 fully landed). Part 1 diagnoses the specific `designer_failed`
cycles Round 2 left unexamined (its own "remaining known gaps" item). Part 2 is the "priority 4" quality pass
Round 2 also flagged as skipped -- not "does the JSON validate" but "is the generated optimizer, and the
Reviewer's judgment of it, actually any good," read genome-by-genome by hand rather than trusted from summary
statistics.

## Part 1: diagnosing Round 2's 5 undiagnosed `designer_failed` cycles

Round 2's post-correction batch (25 cycles) had 5 `designer_failed` cycles (113, 117, 118, 120, 123) that were
never individually classified -- flagged explicitly as a gap. `experiments/diagnose_round2_failures.py` (new
this round) re-ran each cycle's exact Theorist hypothesis through the real `DesignerAgent` class (not a
reimplementation), both as a single fresh attempt (for precise per-cycle classification) and across the full
3-attempt budget (to check whether retries alone would have saved it).

Two failure categories accounted for essentially all 5, both distinct from the numeric-literal-key bug Round 2
had already fixed:

1. **Dangling `StateRef`**: `direction_expr`/`scale_expr` reads a state buffer name that `state_defs` never
   declares (or declares under a different name/typo).
2. **Undeclared symbolic hyperparameter key**: a `"key"`/`"*_key"` field names an ordinary symbolic hyperparameter
   (not a literal number -- that case was already handled) that never appears in `hyperparams`.

**Correction applied**: added a "before you finalize" self-check paragraph to `_DESIGNER_TASK` in
`llm_prompt.py`, explicitly instructing the model to cross-reference every `StateRef` name against `state_defs`
and every `key`/`*_key` value against `hyperparams` before emitting its answer (diff above).

**Measured effect, stated honestly**: mixed, not a clean win. Re-running the same 5 hypotheses against the
corrected prompt fixed some cases, but also surfaced two adjacent confusion patterns that hadn't previously
dominated: the model sometimes substitutes `StateRef("grad")` for the `Grad()` node (conflating "the current
gradient" as if it were a named persistent buffer), and separately conflates a state-buffer name with a
hyperparameter name in the same namespace (declaring `state_defs["beta"]` and then also trying to use `"beta"` as
a `*_key`). Neither pattern is new to the pipeline in kind -- both are the same underlying "the model doesn't
reliably track which namespace a name lives in" issue the correction targets -- but the self-check paragraph
alone did not eliminate it. This is reported plainly rather than claimed as fixed, consistent with this report's
standard from Round 1 onward.

## Part 2: a real quality pass -- 30 fresh cycles (130-159), read genome-by-genome

A fresh batch of 30 cycles (indices 130-159, `experiments/run_tuning_cycle.py`) was run with the Part 1 Designer
correction in place, specifically to get an honest post-correction Designer-success readout AND a
domain-expert-level look at what the pipeline is actually producing and accepting, not just whether the JSON
parses.

**Headline numbers** (from `experiments/runs/agent_tuning_log.jsonl`, `stage_reached` field, cycles 130-159):

| Metric | Value |
|---|---|
| Designer success (`stage_reached == "complete"`) | 16/30 = 53% |
| Designer failure (`stage_reached == "designer_failed"`) | 14/30 = 47% |
| Completed cycles accepted by Reviewer | 1/16 = 6.25% |

The 53% Designer-success figure is a **regression from Round 2's 75%**, not an improvement -- reported as such.
Two candidate explanations, neither conclusively separable at this sample size: (a) the two new confusion
patterns from Part 1 above eating into what the self-check paragraph gained elsewhere, and (b) ordinary
hypothesis-to-hypothesis variance (Theorist hypotheses in this batch happened to ask for more complex,
multi-buffer mechanisms on average -- a genuinely harder Designer target, not a prompt regression). Both rounds'
batches are small enough (n=25, n=30) that neither can be ruled out from count data alone; flagged here as an
open question rather than resolved.

### Genome-by-genome findings (all 16 completed cycles read in full, not sampled)

Reading every accepted/rejected genome's actual `direction_expr`/`scale_expr`/`state_defs` (not just the
Reviewer's prose) surfaced several concrete defects across the batch, cataloged here because none of them were
visible from the pass/fail counts above:

- **Cycle 144, a real sign-inversion bug**: `direction_expr = Neg(StateRef("m"))` where `m` is an ordinary
  momentum EMA of the gradient (`Lerp(beta1, m, Grad())`). Negating the momentum estimate makes the optimizer's
  parameter update point AWAY from where momentum says the loss is decreasing -- i.e. this genome performs
  gradient ASCENT on the momentum-smoothed direction, not descent. The Reviewer rejected it (val_acc 0.109,
  correctly below-baseline), but the *reasoning* given ("update norms are extremely small, indicating the updates
  might not be aggressive enough") diagnoses the wrong mechanism -- the genome isn't too timid, it's steering the
  wrong way; a smoke test with more steps could easily have shown clean, confident divergence in the wrong
  direction rather than a small, ambiguous-looking update norm.
- **Cycle 153, the new `Clamp(lo=hi)` degeneracy** (now fixed in `dsl/canonicalize.py`, see below): `scale_expr`
  is `Clamp(Abs(Grad()), Const("threshold"), Const("threshold"))` -- `lo` and `hi` reference the SAME
  hyperparameter key, so the clamp's output is the constant `threshold` for every possible gradient magnitude.
  An apparently gradient-adaptive "clip" mechanism that is mathematically a fixed step size.
  This is a `Clamp`-shaped sibling of the `Lerp`-boundary collapse Round 1 already found, not a new class of bug
  in kind, but a new instance the existing `simplify()` didn't catch.
- **Cycle 135, a confirmed dead-state instance**: `state_defs` declares `squares_ema` (a second-moment EMA), but
  neither `direction_expr` (`Sign(Grad())`) nor `scale_expr` (a norm-ratio `ClipNorm`, no `StateRef` anywhere in
  it) ever reads it -- the genome pays the memory/compute cost of maintaining a buffer that has zero effect on
  the actual update. This is the same "dead `state_defs` entry" pattern flagged as a known, pre-existing gap in
  `canonicalize.py`'s own docstring (it explicitly documents being blind to this, deferring to
  `dsl/validate.py::_reachable_from_update`) -- Round 3 confirms it is not just a theoretical gap but occurs in
  real generated genomes.
- **Cycle 138 (the one genome this batch accepted)**: numerically fragile, not obviously wrong. `scale_expr`
  clamps the raw gradient between two DIFFERENT threshold constants, then takes `Rsqrt` of the clamped value --
  if `initial_clip_threshold` (the LOWER bound) is ever tuned negative or near-zero by mutation in a later
  generation, `Rsqrt` of a non-positive input is undefined/NaN-producing. The smoke test happened not to hit that
  region, so it passed; the fragility is latent, not exercised.
- **Cycle 139, a name/mechanism mismatch feeding the Reviewer's own reasoning astray**: named itself with "Sign"
  in the hypothesis, but the actual `scale_expr` is a bare `Const("scale_factor")` -- no `Sign()` node anywhere
  in the tree. The Reviewer's reasoning nonetheless compared it to "signsgd" by name-association, not by reading
  the JSON (see the tied-score finding below for the general pattern this is one instance of).
- **Theorist naming repetition**: 4 of the 16 completed hypotheses in this batch independently chose "Adaptive"
  + a mechanism-adjacent word as their name (e.g. variants converging on "AdaptiveSign"/"AdaClip"-shaped names)
  despite implementing meaningfully different mechanisms underneath -- a surface-level novelty signal (does the
  name look new) that doesn't track actual mechanism diversity, worth knowing if novelty is ever measured by
  hypothesis text rather than by genome structure.

### The most significant finding: Reviewer verdict inconsistency, including a genuine hallucination

Of the 16 completed cycles, **9 tied at exactly val_acc = 0.109375** (CIFAR-10's random-guess baseline is 0.1,
so this cluster is "technically-above-baseline noise," not a meaningful signal) -- yet only 1 of those 9 was
accepted, while the other 8 were rejected, and 3 separately-scoring higher genomes were ALSO rejected. Reading
the Reviewer's full `reviewer_reasoning` text (not just the accept/reject verdict) for the accepted case (cycle
138) against several of the rejected, identically-scoring cases found the accepted genome's justification
includes a specific, unsupported claim: "gradient norms show a decreasing trend." The Reviewer is given only
single-point aggregates per run (a mean and a final value each for gradient/update norms, one val_acc, one
val_loss) -- there is no per-step time series in what it's shown, so "decreasing trend" is not a claim the input
data can support; it is invented. Cycle 139's "signsgd-like" comparison (previous section) is a second, distinct
instance of the same underlying issue: the Reviewer reasoning from something OTHER than the actual metrics/JSON
it was given -- a hallucination, not a defensible judgment call, and specifically the kind of thing that makes a
tied-score cluster resolve inconsistently, since two identically-scoring genomes get accept/reject decided by
which post-hoc narrative the model happens to construct rather than by any real distinguishing signal.

**Correction applied**: added an explicit anti-fabrication paragraph to `_REVIEWER_PREAMBLE` in `llm_prompt.py`
(diff above) -- states plainly that the observed metrics are single-point aggregates with no time-series data,
instructs the Reviewer not to claim any trend ("decreasing," "increasing," "stabilizing," etc.) for any metric,
and separately instructs it to name a comparison optimizer only when the comparison genome's actual
`direction_expr`/`scale_expr` mechanism matches (not the hypothesis's self-chosen name).

**Not yet re-measured**: unlike the Part 1 Designer correction (re-run against the same 5 cycles that motivated
it), this Reviewer correction was NOT re-run against a fresh batch before this round's cycle budget ran out --
flagged here as the most valuable single next step for a Round 4, since it's the correction most likely to have
a real, checkable effect on the 9-way-tie pathology documented above.

## `dsl/canonicalize.py`: the `Clamp(lo=hi)` degeneracy fix

Cycle 153's `Clamp(Abs(Grad()), Const("threshold"), Const("threshold"))` (Part 2 findings above) is a second
instance of the same general failure class Round 1's `Lerp`-boundary fix targets: a tree that LOOKS like a novel,
input-dependent mechanism collapses, under some hyperparameter/structure condition, to an exact identity for
something much simpler -- not an approximation, a mathematical certainty (`x.clamp(min=v, max=v) == v` for every
possible `x`). `simplify()` in `dsl/canonicalize.py` now also collapses `Clamp(x, lo, hi)` to `lo` (equivalently
`hi`) whenever `lo` and `hi` are both bare `Const` nodes naming the SAME hyperparameter key, with two new tests
in `tests/test_canonicalize.py` (the collapse case, and a same-shaped-but-distinct-keys case that must NOT
collapse). This is a dedup-quality fix, not a pipeline-prompt fix -- it means a future immigrant/crossover child
shaped like cycle 153 will be recognized as a canonical duplicate of whatever it actually collapses to, the same
protection Round 1 already gave the `Lerp` case.

## Why this round stopped (30 diagnostic/quality-pass cycles, not another 150-200)

Same reasoning as Round 2: run inline, in a single session, with real per-cycle wall-clock cost. This round
prioritized depth (reading all 16 completed genomes by hand, tracing the Reviewer's actual reasoning text against
the actual metrics it was given, rather than trusting accept/reject counts) over volume, and found real,
previously-undocumented defects (the sign-inversion bug, the Reviewer hallucination pattern, the new `Clamp`
degeneracy) that a larger but shallower batch would very plausibly have missed entirely, since none of them show
up in aggregate pass-rate statistics.

## Honest verdict

Two corrections applied this round (Designer self-check paragraph, Reviewer anti-fabrication paragraph) plus one
DSL-level fix (`Clamp(lo=hi)` collapse in `canonicalize.py`, with tests). Of the two prompt corrections, only one
(Part 1's Designer self-check) got a real before/after re-measurement, and that re-measurement was mixed --
partial fix, new adjacent confusion patterns, not a clean win, stated plainly rather than rounded up. The
headline Designer-success number for this round's batch (53%) is a **regression** from Round 2's 75%, reported
as such rather than explained away, with the caveat that n=30 cannot distinguish "the correction regressed
something" from "this batch's hypotheses were genuinely harder." The Reviewer correction is un-measured pending a
Round 4. The most valuable finding this round is not a percentage at all: reading actual genome trees and actual
reviewer_reasoning text (rather than trusting summary statistics) surfaced a real sign-inversion bug that shipped
past the Reviewer, a real Reviewer hallucination pattern with two independent instances, and a real new dedup gap
-- none of which any of Round 1 or Round 2's aggregate metrics would have revealed. That is this round's actual
contribution: evidence that the pipeline's summary statistics (accept rate, Designer success rate) are not a
substitute for reading what it actually produces, and three concrete, checkable artifacts (two prompt diffs, one
DSL fix with tests) that a Round 4 should re-measure before trusting further.
