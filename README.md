# optisearch

Evolutionary search over a typed DSL of gradient-based optimizers.

An optimizer (Adam, Lion, AdaBelief, SGD+momentum, ...) is represented as an
`OptimizerGenome`: a set of state buffers (each defined by an update expression
tree) plus `direction`/`scale` expression trees built from a small set of typed
primitives (`dsl/nodes.py`). Genomes compile to a real `torch.optim.Optimizer`
(`dsl/compiler.py`) and can be statically/dynamically validated (`dsl/validate.py`)
before being trained.

This MVP implements:

- the DSL (primitives, genome, compiler, validator)
- a library of 26 known optimizers hand-encoded in the DSL
  (`library/known_optimizers.py`), used both as population seeds and as a
  numerical-reconstruction test suite verified directly against either
  `torch.optim` or the real `pytorch_optimizer` (kozistr) package's source
  where available, falling back to a hand-derived reference from the
  published equations otherwise: Adam, AdamW, Lion, AdaBelief,
  SGD(+Nesterov), AdaMax, QHAdam, Adan, C-AdamW/C-Lion (Cautious
  Optimizers), AdaDelta, Yogi, AggMo, AdEMAMix, QHM, SGDW, SignSGD, Tiger,
  AdaBound, AdaMod, LARS, NovoGrad, OrthoGrad(+AdamW), PAdam, RAdam,
  StableAdamW.

  Getting this far required 9 primitives beyond the original set (`Param`,
  `Norm`, `Mean`, `Min`, `Clamp`, `Pow`, `StepValue`, `LR`, `DebiasWeight`,
  `Rectify`) plus two compiler-level grad-preprocessing flags
  (`orthogonalize_grad`, `lars_trust_ratio`) for mechanisms that must run
  *before* a momentum buffer accumulates the gradient, not as a `scale_expr`
  multiplier on the final direction. Several otherwise-plausible candidates
  were deferred after reading the real source turned up genuine
  architectural gaps, not just missing primitives: per-step phase-switching
  state shared across the whole optimizer (SWATS), step-parity-alternating
  buffers (PNM/AdaPNM), cross-parameter global reductions (Adai, AvaGrad),
  post-step manifold reprojection of the parameter itself (Nero), loss/closure
  dependence (AliG), and non-zero/self-referential state initialization this
  project's always-zero-init compiler can't reproduce (several others, each
  noted in their factory's docstring). Also not expressible without a much
  bigger DSL extension: RAdam/NAdam's *exact* momentum-decay schedule needs
  a scalar conditional beyond what `Rectify` covers; Sophia/AdaHessian need
  a Hessian-diagonal estimate from a second backward pass; Shampoo/SOAP/Muon
  need matrix, not elementwise, preconditioning -- architecturally different
  from the per-parameter primitive tree this DSL is built on.
- a classic evolutionary loop (random mutation/crossover, tournament
  selection + elitism) driven by a multi-objective fitness evaluated on
  cheap "Tier 1" proxy tasks (`fitness/tasks.py`): small MNIST/CIFAR
  subsets, a char-level tiny-transformer LM on tiny-Shakespeare
  (`char_lm`, the nanoGPT-speedrun-style proxy most correlated with real
  LLM training), and a synthetic attention-only induction-heads/
  associative-recall task (`induction_head`) that -- unlike the dense
  classifiers above -- actually separates optimizers by optimization
  quality rather than just by whether they avoid diverging
- a JSONL telemetry recorder logging every candidate + lineage + metrics,
  tagged with a per-run `run_id` (a telemetry path can safely accumulate
  records from multiple runs -- `generation` numbering alone restarts at 0
  every run and isn't enough to tell them apart; records predating `run_id`
  itself are tolerated too, not just ones from a different run) and
  accompanied by a `<path>.meta.<run_id>.json` sidecar per run (config,
  git-independent environment info, wall-clock duration) written once at the
  end of `cli.run()` -- one file per run_id, so reusing a telemetry path
  never overwrites an earlier run's provenance
- real Pareto-front ranking (`fitness/objective.py::pareto_rank`), computed
  over the same objective dimensions `scalarize` scores (performance,
  memory, variance, complexity, time-to-target, diverged/timeout fractions)
  and recorded every generation (`pareto_rank` in telemetry) alongside the
  scalarized fitness used for selection -- not just an unused utility, and
  not a narrower objective set than what selection actually optimizes
- checkpoint/resume: set `evolution.checkpoint_path` in the config and a
  long search survives a crash, picking back up from the last completed
  generation instead of restarting. The checkpoint carries a schema
  version, the original run's `run_id` (a resumed run keeps counting as the
  same logical run, not a new one), and a fingerprint of the experiment
  that produced it (config hash, task, population size, lr, seeds, epochs,
  operator classes) -- resuming under a different experiment is a hard
  error by default (`evolution.checkpoint_strict`, default `true`), and a
  fully-finished checkpoint refuses to silently redo its last generation

**Explicitly out of scope for this MVP** (future work): scientific/experimental
RAG, Tier 2/3 evaluation, and fine-tuning. The `MutationOperator`/
`CrossoverOperator` interfaces (`evolution/mutation.py`, `evolution/crossover.py`)
and the telemetry schema are designed so those can be added later without
changing `evolution/loop.py`.

### LLM-driven operators

Two operators use a locally-served LLM (Ollama by default,
`evolution/llm_backend.py`) instead of pure randomness, and share the same
safety contract: every response goes through the SAME `validate_genome` gate
as every other operator before being accepted, and both fall back to their
random counterpart if the model's response doesn't parse into a valid genome
within their attempts budget -- neither can return an invalid genome or raise
out of its public method.

- `evolution/crossover.py::LLMCrossoverOperator` serializes both parents plus
  the DSL's primitive semantics into a prompt (`evolution/llm_prompt.py`) and
  asks for a child genome that recombines specific mechanisms from each
  parent. Falls back to `RandomCrossover`.
- `evolution/immigrant.py::LLMImmigrantGenerator` asks for a brand-new genome
  built directly from the DSL primitives (no parents) -- what
  `EvolutionConfig.immigrant_count` injects into a population every
  generation instead of just at generation 0 (see that field's docstring).
  Rotates through a set of "focus hints" (a state/scale/direction/flag
  mechanism to build around) across calls so repeated immigrant requests
  aren't all pulled toward the same handful of ideas even at nonzero sampling
  temperature. Falls back to `RandomImmigrantGenerator` (the original
  `immigrant_count` behavior: `population.py`'s random primitive grammar).

Select either the same way as any other operator:

```yaml
operators:
  mutation: "optisearch.evolution.mutation:RandomMutation"
  crossover: "optisearch.evolution.crossover:LLMCrossoverOperator"
  immigrant: "optisearch.evolution.immigrant:LLMImmigrantGenerator"
```

Configured entirely through environment variables (since operators are
constructed with zero arguments from the dotted path above):
`OPTISEARCH_LLM_HOST` (default `http://localhost:11434`), `OPTISEARCH_LLM_MODEL`
(default `qwen2.5-coder:7b`), `OPTISEARCH_LLM_TIMEOUT` (seconds, default `120`),
`OPTISEARCH_LLM_TEMPERATURE` (default `0.7`) are shared by both operators;
`OPTISEARCH_LLM_CROSSOVER_ATTEMPTS` (default `2`) and
`OPTISEARCH_LLM_IMMIGRANT_ATTEMPTS` (default `2`) are separate per-operator
retry budgets. None of this is a guarantee the model's output is *good* --
only that it's a genome the compiler can actually run; see
`evolution/llm_prompt.py`'s module docstring for a concrete example of a
structurally-valid, semantically-empty genome an LLM produced during
development, and why prompt-level guidance alone didn't stop it.

For running this on a server without internet access (e.g. the A100 node
used for long searches), `envs_cluster/ollama_qwen/` packages the Ollama
binary plus `qwen2.5-coder:7b` and `qwen2.5-coder:32b-instruct-q5_K_M`
(already-downloaded, ready to extract and serve with no network calls) the
same way `envs_cluster/optisearch_cluster.tar.gz` packages the Python
environment -- see that directory's `README.md` for the transfer/extract/
serve steps.

### Four-agent design pipeline

`evolution/agents.py` adds a fourth kind of LLM operator, one level more
thorough (and more expensive) than `LLMImmigrantGenerator`/
`LLMCrossoverOperator`: instead of one LLM call producing a genome directly,
it runs specialized LLM calls (all against the same local Ollama backend) in
sequence, each with its own carefully scoped prompt, and actually TRAINS
every candidate for real before deciding whether it earns a spot in the
population:

1. **Theorist** (immigrants only) proposes ONE natural-language hypothesis
   for a new optimizer mechanism -- no DSL, no JSON -- grounded in what this
   project's DSL can and cannot express (see `build_theorist_prompt`),
   rotating through a set of focus hints (variance reduction, sign-based
   directions, magnitude-aware scaling, ...) the same way
   `LLMImmigrantGenerator`'s focus hints do. Crossover has no Theorist step --
   the crossover prompt/rationale (recombining two specific parents) already
   *is* the design brief.
2. **Designer** (immigrants) / the crossover LLM call itself (crossover)
   turns that brief into a genome using the same DSL vocabulary/schema every
   other genome-producing prompt uses (`build_designer_prompt`/
   `build_crossover_prompt`) -- told explicitly to flag any place it had to
   approximate rather than invent a substitute mechanism, and (per the
   shared schema notes) to propose `hyperparams["lr"]` as this genome's OWN
   characteristic base learning rate rather than assume some shared default.
3. **Engineer** compiles the genome and REALLY trains it (deterministically,
   no LLM involved) on a small, fast smoke task (a tiny CIFAR-10 CNN slice
   by default -- deliberately conv/BatchNorm-based, not a plain MLP, to
   predict well for this project's own image-classification search configs
   like `tier2_cifar100_*.yaml` -- at the genome's own proposed lr when it
   has one), then writes a
   strictly-grounded prose report of the observed metrics for the Reviewer
   (`build_engineer_report_prompt`, explicitly forbidden from inventing
   numbers not in the data).
4. **Reviewer** applies an explicit accept/reject checklist (numerical
   stability, genuine learning signal above a random-guess baseline, genuine
   novelty versus the known-optimizer library) and decides whether the
   candidate is worth the real fitness evaluator's cost or should be
   discarded (`build_reviewer_prompt`) -- defaults to reject whenever parsing
   its own verdict fails, never accept.

**Repeat until accepted, else best-of-N.** Steps 1-4 (immigrants) or 2-4
(crossover) repeat up to 10 times by default (`pipeline_attempts`/
`crossover_attempts`). The FIRST attempt the Reviewer accepts is returned
immediately. If NONE of the 10 are accepted, the attempt that trained BEST
on the smoke task (ranked: not diverged, then not timed out, then highest
val_acc) is used instead -- not a random substitute, since every attempt
already passed `validate_genome` and was really trained; a random genome
(`RandomImmigrantGenerator`/`RandomCrossover`) is the last resort, reserved
for the case where NOT EVEN ONE attempt produced a valid genome at all (e.g.
the LLM never once returns parseable JSON). `genome.metadata["agent_pipeline"]`/
`["agent_crossover"]` records the full reasoning chain (hypothesis/crossover
rationale, engineer report + raw smoke metrics, reviewer reasoning) plus an
`"admitted_via"` field (`"reviewer_accept"` or `"best_of_n_smoke_test"`) so
telemetry always shows which path admitted the genome.

Like every other LLM operator here, a genome that reaches the loop still has
to pass the same `validate_genome` gate, and neither operator ever raises or
returns an invalid genome. This is substantially costlier per slot than
`LLMImmigrantGenerator`/`LLMCrossoverOperator` (up to 10 real training runs
plus several LLM calls each), so `immigrant_count`/the crossover slot count
should stay small; see the module's own docstring for the full
`OPTISEARCH_AGENT_*` env var list and
`experiments/configs/tier1_mnist_agent_pipeline.yaml` for a ready-to-run
example:

```yaml
operators:
  crossover: "optisearch.evolution.agents:MultiAgentCrossoverOperator"
  immigrant: "optisearch.evolution.agents:MultiAgentImmigrantGenerator"
```

### Tier-2 task: real Llama pretraining

`fitness/tasks.py::llama_pretrain_task` trains a small Llama-style model
(`fitness/llama.py`: RMSNorm, RoPE, SwiGLU, no biases, weight-tied
embeddings; ~130.7M parameters at the default dimensions, computed exactly by
`fitness/llama.count_params`, not assumed) on real text -- GPT-2-BPE-tokenized
FineWeb (`kjj0/fineweb10B-gpt2` on Hugging Face, the same shard format
modded-nanogpt / the nanoGPT speedrun lineage uses) -- for a token budget of
`chinchilla_multiplier` times the Hoffmann et al. ~20-tokens-per-parameter
compute-optimal rule. The default `chinchilla_multiplier: 0.15` (a
sub-Chinchilla, data-constrained regime) is motivated by Wen et al.'s
"Fantastic Pretraining Optimizers and Where to Find Them" (I: arXiv
2509.02046, II "Hyperball Optimization": arXiv 2606.16899), which benchmark
optimizers across a range of token-budget/model-size points below and above
one Chinchilla epoch; neither paper publishes an exact architecture table or
an exact 0.15x data point, so this task is this project's own reasonable
130M-class design at that motivating scale, not a reproduction -- see
`fitness/llama.py`'s and `llama_pretrain_task`'s docstrings for the full
rationale and the exact parameter-count math.

Unlike every tier1 task, this is genuinely expensive at the full
`chinchilla_multiplier: 0.15` -- measured on an RTX 3060 (fp32, TF32
matmuls), throughput was ~7000-7500 tokens/s and still memory-limited before
compute-limited; extrapolating that to an A100 (no A100 was available to
benchmark directly) suggests roughly 2-4h per candidate/seed at 0.15x, but
treat that as a rough band to confirm with one real timed run, not a
committed number. Also note `batch_size: 16`, not 32 -- the same
extrapolation suggests `batch_size: 32` risks OOM even on a 40GB A100 at
fp32 with no gradient checkpointing (it reliably OOMs already on this
project's 12GB dev GPU well before reaching 32).

Three configs, meant to be run in this order:

1. `tier2_llama_pretrain_smoke.yaml` -- tiny dimensions, a few minutes,
   confirms the pipeline works at all (shards present, model builds, a
   genome trains without diverging or OOMing) before committing to anything
   longer.
2. `tier2_llama_pretrain_search.yaml` -- the FULL 130M-class architecture and
   real data, but a much smaller `chinchilla_multiplier` (0.003, a starting
   point extrapolated from the RTX 3060 numbers above to land around 2-5
   minutes/candidate on an A100 -- rescale it linearly once you've timed one
   real candidate on the actual machine, see the config's own header
   comment for the exact formula). This is the config the evolutionary
   search loop should actually run with -- `tier2_llama_pretrain.yaml`'s
   0.15x is too expensive to run generation after generation against.
3. `tier2_llama_pretrain.yaml` -- the full 0.15x budget, meant as a one-off,
   higher-fidelity final check of whatever genome the search in step 2
   converges on, not as the search config itself.

Needs pre-tokenized data shards before any of them can run:

```bash
python scripts/prepare_fineweb10b.py --num-train-shards 4 --out-dir data/fineweb10B
```

(needs internet; see `envs_cluster/fineweb10B/README.md` for transferring the
downloaded shards to a server that has none, same pattern as
`envs_cluster/ollama_qwen/`).

## Setup

If you already have a CUDA-enabled `torch` in some environment (e.g. a conda
env), just install this package into it without touching torch:

```bash
conda activate <your-env>   # needs torch, torchvision, pyyaml, pytest
pip install -e . --no-deps
pytest
```

Otherwise, plain `pip install -e ".[dev]"` resolves `torch` from PyPI, which
bundles full CUDA and can be extremely slow to download depending on your
network (multiple GB across `torch` + `nvidia-*` wheels). Installing `torch`/
`torchvision` from PyTorch's own CPU wheel index first is much faster and is
enough to develop and run the test suite (everything here trains on tiny
tensors); switch to a CUDA build separately when you're ready to run a real
search on a GPU:

```bash
python3 -m venv .venv && source .venv/bin/activate

# fast path (CPU-only, enough for tests):
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -e ".[dev]"

# GPU path, when actually running a search (pick the CUDA build matching
# your driver, e.g. https://pytorch.org/get-started/locally/):
# pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision

pytest

# lint / type-check (also run in CI, see .github/workflows/ci.yml):
ruff check .
mypy optisearch  # informational for now -- see [tool.mypy] in pyproject.toml
```

## Running a search

```bash
python -m optisearch.cli --config experiments/configs/tier1_mnist.yaml
```

`experiments/configs/tier1_mnist.yaml` defaults to `device: cuda`; drop it to
`cpu` if you're not on the GPU path above. Telemetry (every candidate +
lineage + metrics) is written as JSONL to the path under `telemetry.path` in
the config.

### Parallel evaluation

Set `evolution.num_workers` above 1 to evaluate a generation's candidates
concurrently across a process pool (`fitness/parallel.py`) instead of one at
a time. This matters because a single candidate barely touches either the
CPU or the GPU -- the model is tiny (a few hundred KB of VRAM observed for
one candidate on a 12GB card) and most of the wall-clock cost is the DSL
tree being interpreted node-by-node in Python between tiny CUDA kernel
launches, so running candidates one at a time leaves most of the machine
idle. Threads don't help (that Python-level interpretation stays GIL-bound
regardless of CUDA); this uses real OS processes instead, each with its own
CUDA context on the same GPU. A reasonable starting point is around half
your CPU core count (`nproc`); push it higher if GPU memory allows and wall
time keeps dropping, lower if it doesn't (context-switching overhead from
too many concurrent CUDA contexts eventually outweighs the benefit).

### Wall-clock noise in telemetry

`wall_time_to_target_s` is real elapsed time, which means it inherits
whatever noise the machine has: system load, CUDA warm-up on the first
candidate a worker process evaluates, and contention between concurrent
workers under `num_workers > 1`. It is recorded per seed but is not part of
the scalarized fitness (see `fitness/objective.py`'s module docstring for
why the search was simplified down to just performance + a
divergence/timeout penalty) -- it's a reported-only diagnostic. Two
mitigations are in place if you're reading it for that purpose: every timing
checkpoint (`evaluator.py::evaluate_seed`) reads through a `.item()` call,
which forces an implicit CUDA sync, so a reading never races ahead of GPU
work still queued; and `steps_per_second` is recorded alongside as a
throughput diagnostic that isn't tied to a specific epoch/target-loss
threshold, so it's less sensitive to a small accuracy fluctuation nudging
that threshold a step earlier or later. Neither mitigation is a substitute
for repeated-trial statistics (e.g. median over several runs per seed),
which this MVP does not do.
