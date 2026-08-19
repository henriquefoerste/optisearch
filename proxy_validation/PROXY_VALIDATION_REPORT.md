# Proxy validation: does `induction_head` (38k params) predict optimizer quality at 28x model scale?

## Question

`experiments/runs/tier1_induction_head_diverse.jsonl` (200-generation evolutionary
search, complete run) found optimizers that dominate a tiny attention-only
transformer (38,272 params) on the synthetic `induction_head` task. All of
its top-20-by-fitness genomes are structural variants of `tiger`
(`library/known_optimizers.py`) with one shared mutation: their momentum
buffer's update collapsed from `tiger`'s real EMA (`Lerp(beta, m, grad)`)
down to a bare `Grad()` -- i.e. no persistent memory at all, just last
step's raw gradient. That is exactly the kind of shortcut a search on a
tiny, few-epoch proxy could favor for reasons specific to that regime (real
momentum simply has less time to pay off before a short training horizon
ends) rather than reasons that hold in general. This experiment checks
that directly: **do these evolved genomes, and the broader "sign of a
gradient blend" family, still rank the same way once the model is ~28x
bigger, with everything else (task difficulty, learning rate, epoch
budget) held fixed?**

## Method

**Candidates (7)** -- pulled from the run's telemetry by exact
`candidate_id` (not retyped by hand, so byte-identical to what the search
evaluated), plus 4 canonical reference genomes:

| name | source | direction_expr (informal) | momentum state |
|---|---|---|---|
| `evolved_A_dominant` | fit=0.9930, 16/20 of the run's top-20 share this shape | `sign(lerp(beta; m, grad))` | `m = grad` (no EMA) |
| `evolved_B_nested_sign` | fit=0.9868, the one structurally novel entry in the top-20 | `sign(lerp(beta; sign(lerp(beta; m, grad)), grad))` | `m = grad` (no EMA) |
| `evolved_C_lagged_sign` | fit=0.9820 | `sign(m)` (no blend with current grad at all) | `m = grad` (no EMA) |
| `canonical_tiger` | `library/known_optimizers.py` | `sign(lerp(beta; m, grad))` | `m = lerp(beta; m, grad)` -- **real EMA**, the evolved genomes' actual ancestor |
| `canonical_lion` | same | `sign(lerp(beta1; m, grad))` | real EMA (separate beta2) |
| `canonical_adam` | same | bias-corrected `m / (sqrt(v)+eps)` | real EMA (2nd moment too) |
| `canonical_sgd_momentum` | same | raw momentum buffer, no sign/normalization | real EMA |

**Tasks:** same `induction_head_task` family, same *difficulty*
(`vocab_size=32, seq_len=16` in both -- same number of key/value pairs to
recall), differing only in model width/depth:

| | vocab_size | seq_len | d_model | n_layers | n_heads | num_train | **params** |
|---|---|---|---|---|---|---|---|
| small (matches the actual search config) | 32 | 16 | 64 | 2 | 4 | 2000 | **38,272** |
| large | 32 | 16 | 256 | 4 | 8 | 4000 | **1,071,616** (28.0x) |

An earlier attempt also scaled `vocab_size`/`seq_len` up alongside the
model (more pairs to recall = a strictly harder task, not just a bigger
model) -- even canonical `adam` couldn't learn that version in 40 epochs at
this lr, which would have conflated "does the optimizer scale to a bigger
model" with "does the optimizer solve a harder problem". Holding task
difficulty fixed isolates the question this report actually asks.

**Fixed across both tasks, deliberately NOT re-tuned per scale:** `lr=0.003`
(the search's actual lr), 25 epochs, seeds `[0, 1]`. Not re-tuning is a
methodological choice: it tests "does this exact, already-tuned genome
transfer to a bigger model", not "does the best possible tuning of this
genome's family transfer" (a different, more expensive question -- see
Caveats).

Script: `run_validation.py`. Raw per-epoch/per-seed curves: `results.json`.

## Results

Mean final `val_acc` across 2 seeds, ranked best to worst:

**Small task (38k params, matches the actual search):**

| rank | candidate | final_acc | best_acc |
|---|---|---|---|
| 1 | evolved_B_nested_sign | **0.994** | 0.998 |
| 2 | evolved_C_lagged_sign | 0.988 | 0.995 |
| 3 | evolved_A_dominant | 0.984 | 0.998 |
| 4 | canonical_lion | 0.935 | 0.970 |
| 5 | canonical_adam | 0.855 | 0.855 |
| 6 | canonical_tiger (evolved genomes' real ancestor) | 0.135 | 0.182 |
| 7 | canonical_sgd_momentum | 0.028 | 0.037 |

**Large task (1.07M params, 28x):**

| rank | candidate | final_acc | best_acc |
|---|---|---|---|
| 1 | canonical_sgd_momentum | **0.216** | 0.228 |
| 2 | evolved_C_lagged_sign | 0.161 | 0.178 |
| 3 | canonical_adam | 0.146 | 0.184 |
| 4 | evolved_B_nested_sign | 0.099 | 0.116 |
| 5 | evolved_A_dominant | 0.096 | 0.106 |
| 6 | canonical_lion | 0.076 | 0.132 |
| 7 | canonical_tiger | 0.042 | 0.056 |

(chance level = 1/32 = 0.031 in both; nothing diverged (no NaN/Inf) in
either task, so every number above reflects real, if sometimes weak,
learning.)

**Rank correlation (small vs. large): Spearman rho = -0.036** -- i.e.
essentially zero, marginally negative. The three evolved genomes go from
occupying ranks 1-3 on the small task to ranks 4-5 on the large one.
`canonical_sgd_momentum` goes from dead last (worst by a wide margin, barely
above chance) to first place. `canonical_tiger` -- the evolved genomes'
own true-EMA ancestor -- is worst on the large task despite still beating
plain SGD on the small one.

| candidate | small rank | large rank |
|---|---|---|
| evolved_B_nested_sign | 1 | 4 |
| evolved_C_lagged_sign | 2 | 2 |
| evolved_A_dominant | 3 | 5 |
| canonical_lion | 4 | 6 |
| canonical_adam | 5 | 3 |
| canonical_tiger | 6 | 7 |
| canonical_sgd_momentum | 7 | 1 |

## A closer look: nobody had clearly converged by epoch 25 at the large scale

Per-epoch curves (seed 0) for three representative candidates show three
different dynamics, not just "everyone fails the same way":

- `evolved_A_dominant`: slow but still climbing at epoch 25 (0.056 -> 0.101,
  loss still falling) -- may simply need a longer horizon at this scale,
  not necessarily "wrong".
- `canonical_sgd_momentum`: flat/chance through epoch 5, then breaks out
  and climbs fast (0.050 -> 0.225 by epoch 20) -- the classic
  "momentum needs to build up first" pattern.
- `canonical_adam`: fastest START (0.184 at epoch 1, better than anyone
  else's epoch-1 number) but then **stalls and its val_loss creeps back up**
  (2.76 -> 3.15) -- looks like it's overfitting or mildly unstable at this
  lr/width combination, not simply slow.

This matters for interpreting the headline result: 25 epochs may be too
short a horizon to call a clean final verdict at the larger scale --
several candidates were still moving when the budget ended.

## Conclusion

**No -- as currently configured, `induction_head` at 38k params does not
reliably predict optimizer ranking at 28x model scale.** The rank
correlation is statistically indistinguishable from zero. The specific
genomes the search favored (sign of a *volatile, memory-less* blend of the
last two raw gradients) look like a genuine artifact of the tiny/short
regime the search ran in: real momentum (`canonical_tiger`, `lion`, `adam`,
`sgd_momentum` all keep a true EMA) simply doesn't have time to pay off
before this proxy's short training horizon ends, so the search kept
selecting AGAINST it -- exactly the failure mode this validation set out to
check for.

This does **not** mean the search's fitness function or task implementation
is broken (see the mechanistic validation from the prior conversation turn:
the model genuinely learns an induction-head circuit, attention weights
concentrate on the correct source position, etc.) -- it means fitness on
this ONE small/fast proxy, alone, is not a trustworthy signal for how an
optimizer will behave on a meaningfully larger model of the same task
family.

## Caveats / what this does NOT establish

- **lr was not re-tuned per scale.** This experiment tests "does this exact
  tuned genome transfer", not "does the best possible tuning of this
  genome's family transfer". It's plausible a smaller lr (a well-known
  rule of thumb for wider models) would change the large-task numbers
  substantially, including possibly for the evolved genomes.
- **Only 2 seeds.** Rankings this close together (e.g. epoch-25 accuracies
  in the 0.04-0.22 band) deserve more seeds before treating small
  differences as reliable, though the headline result -- near-zero rank
  correlation -- is large enough that more seeds are unlikely to reverse
  the conclusion entirely.
- **Only one "larger" point was tested (28x).** No sweep across
  intermediate sizes, so we don't know where in that range the ranking
  starts to break down, or whether it breaks down monotonically.
- **25 epochs may have cut off genomes that were still improving** (see
  above) -- a longer budget could change the large-task ranking further,
  in either direction.

## Recommended next step

If the goal is optimizers that generalize beyond this exact tiny proxy,
either (a) evolve directly on a somewhat larger model (even a partial
scale-up, given how cheap this task is, ~35s/candidate at 1M params on
this GPU), (b) make the fitness function multi-scale (evaluate each
candidate at 2-3 sizes and combine), or (c) treat single-proxy fitness
as a first-pass filter only, with a mandatory scale-transfer check like
this one before trusting a "winner".

## Files in this folder

- `run_validation.py` -- the script that produced everything below (rerun
  it to reproduce; it re-derives the 3 evolved genomes from
  `experiments/runs/tier1_induction_head_diverse.jsonl` by `candidate_id`,
  so it stays byte-identical to the actual search output).
- `results.json` -- raw per-epoch, per-seed curves for all 7 candidates x
  2 tasks (this report's tables are summaries of this file).
