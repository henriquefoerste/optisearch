# Handoff: optisearch — LLM immigrants + Llama-130M proxy task

Repo: /mnt/data/optisearch, branch `llm_crossover` (all work below is UNCOMMITTED —
do not commit without asking me first).

## What was built this session

1. **LLM-driven immigrants** (parallel to existing `LLMCrossoverOperator`):
   - New `ImmigrantGenerator` ABC in `optisearch/evolution/immigrant.py`, with
     `RandomImmigrantGenerator` (wraps `sample_random_genome`) and
     `LLMImmigrantGenerator` (calls Ollama, validates via `validate_genome`,
     falls back to random on any failure — never raises, never returns invalid genome).
   - Shared backend construction: `optisearch/evolution/llm_backend.py::backend_from_env()`
     (env vars: `OPTISEARCH_LLM_HOST`, `OPTISEARCH_LLM_MODEL`, `OPTISEARCH_LLM_TIMEOUT`,
     `OPTISEARCH_LLM_TEMPERATURE`; immigrant-specific: `OPTISEARCH_LLM_IMMIGRANT_ATTEMPTS`).
   - New prompt builder `build_immigrant_prompt` in `llm_prompt.py`, rotates through 6
     "focus hints" (state/scale/direction mechanism angles) across calls for diversity.
   - Wired through `loop.py` (`EvolutionLoop.__init__(immigrant_op=...)`) and `cli.py`
     (`operators.immigrant:` YAML key, default `RandomImmigrantGenerator`).
   - Tests: `tests/test_llm_immigrant.py` (~18 tests). Full suite: 179 passing.

2. **New Tier-2 proxy task: Llama-130M pretraining** (per user request, motivated by
   Wen et al. "Fantastic Pretraining Optimizers and Where to Find Them" I/II — note
   neither paper publishes an exact arch table or "0.15x" datapoint; this is an
   honest approximation, documented as such everywhere).
   - `optisearch/fitness/llama.py` (NEW): from-scratch Llama arch (RMSNorm, RoPE,
     SwiGLU, tied embeddings, no biases). `LlamaModel(vocab_size=50304, d_model=768,
     n_layers=13, n_heads=12, ffn_dim=2048, max_seq_len=1024)` = exactly 130,666,752 params.
   - `optisearch/fitness/tasks.py`: generalized `ProxyTask` with pluggable
     `loss_fn`/`accuracy_fn` (was hardcoded to classification CrossEntropy). New
     `llama_pretrain_task(...)` reads real FineWeb `.bin` shards, computes
     `token_budget = chinchilla_multiplier * chinchilla_optimal_tokens(param_count)`.
   - `optisearch/fitness/evaluator.py`: `_val_metrics`/`evaluate_seed` now use
     `task.loss_fn`/`task.accuracy_fn` instead of hardcoded CrossEntropy+classification acc.
   - Data: `scripts/prepare_fineweb10b.py` downloads `kjj0/fineweb10B-gpt2` shards.
     Already downloaded 4 train + 1 val shard (~954MB) into `data/fineweb10B/` locally,
     and packaged into `envs_cluster/fineweb10B/fineweb10B_shards.tar` for the server.
   - Tests: `tests/test_llama_task.py` (13 tests), all passing, incl. a real training
     step and a smoke test compiling every known optimizer against the task.

3. **Three configs for this task** (`experiments/configs/`):
   - `tier2_llama_pretrain_smoke.yaml` — tiny model, sanity check, minutes. Already
     run for real on both a local RTX 3060 and the user's A100 server — works.
   - `tier2_llama_pretrain_search.yaml` — the ACTUAL search-loop config: full 130M
     arch, `chinchilla_multiplier: 0.003` (cheap proxy of the proxy), population=16,
     generations=15, batch_size=16, max_wall_time_s=900/candidate. **User is running
     this right now on the A100** — this is the open thread, see below.
   - `tier2_llama_pretrain.yaml` — full `chinchilla_multiplier=0.15`, ONE-OFF final
     validation config for whatever genome the search converges on, NOT for the loop
     itself (estimated ~2-4h/candidate, never directly measured on A100).

4. **Deployment**: `envs_cluster/README.md` has a full step-by-step "Deploy completo
   no servidor A100" section (3 offline packages: python env, ollama+qwen, fineweb
   shards — extract each, `conda-unpack`, `pip install -e . --no-deps`, run configs
   in order smoke → search → final).

## Open thread — DO NOT re-derive, just continue

User ran `tier2_llama_pretrain_search.yaml` for real on the A100. They checked
`experiments/runs/tier2_llama_pretrain_search.jsonl` and got "file not found" +
JSONDecodeError. This is verified NOT a bug — the reason (from just re-reading
`optisearch/telemetry/recorder.py`, confirmed correct): in sequential mode
(`num_workers: 1`), `EvolutionLoop` evaluates the **entire generation** (all 16
candidates) before any `Recorder.record()` call happens, and the JSONL file is
only created by the FIRST successful `record()` write. So with population_size=16
and an unconfirmed ~3-15min/candidate estimate, the file can legitimately take
~50min-4h to appear — not stuck.

**Already told the user**: check `nvidia-smi` (GPU utilization/memory) and
`ps aux | grep optisearch.cli` (process alive, how long running) to confirm it's
alive vs. hung. Also gave them a standalone Python snippet to directly time ONE
candidate (`evaluate_seed` on one genome, batch_size=16, chinchilla_multiplier=0.003)
without waiting for the full generation — this is the fastest way to get a real
A100 per-candidate number. Waiting on their reply with either that number or
confirmation the run is progressing.

## Known uncertain number — do not treat as fact

No real full-130M-model A100 timing exists yet. Chain of estimates so far:
- Pure matmul benchmark (3060): initial "~2-5 min/candidate" guess — too optimistic.
- Real `evaluate_seed` end-to-end (3060, batch_size=4): ~25-26 min for the
  `_search` config's token budget — real pipeline has fixed per-step overhead
  (parameter cloning + exact grad/update norm every step for telemetry) that pure
  matmul timing misses.
- Real A100 run of the `_smoke` config (tiny model): only ~2x speedup vs 3060 —
  attributed to the smoke model being overhead-dominated, NOT representative of the
  full 130M config's expected speedup.
- Conclusion given to user: treat "a few minutes to ~15 min/candidate" as a
  working assumption only; get one real A100 number before trusting/rescaling.
  Rescaling formula already given: `new_multiplier = 0.003 * (target_s / observed_s)`.

## Deferred, not yet acted on

User asked "wouldn't it be worth increasing population_size?" (trading generations
for population to fight single-seed-eval noise / premature convergence). My answer:
wait for the first real timing number before touching this — offered to prep an
alternate 32×8 config once we know the real per-candidate cost. Not done yet.

## Standing rules for this repo/session

- Never commit without explicit user ask (nothing here has been committed).
- All the LLM-crossover/immigrant/Llama-task work is real, tested (179 tests pass,
  clean ruff, no new mypy errors beyond a pre-existing 18-error baseline unrelated
  to these files).
