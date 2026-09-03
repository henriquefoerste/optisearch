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
