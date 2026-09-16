"""Island-model orchestration: run N independent populations for a while,
then merge their survivors into one population and let crossover recombine
across islands.

Why this exists: `RandomCrossover`'s own docstring (evolution/crossover.py)
already documents the failure mode this is meant to fix -- once a SINGLE
population converges on one architecture family, subtree swap between two
near-identical parents degrades into cloning with a fancier lineage name (see
`tier1_induction_head_diverse[_v2]`'s runs, where >90% of the top candidates
by generation ~90 were the same `signsgd`/`lion` direction tree with only
hyperparameters or dead sub-expressions differing). Isolating islands means
each one can converge to a DIFFERENT family without competing against the
others' already-refined incumbents; the merge step gives `RandomCrossover`
genuinely different topologies to recombine, instead of two copies of the
same tree.

This deliberately does NOT modify `evolution/loop.py`, `population.py`,
`crossover.py`, or `mutation.py` -- every phase below is a normal
`EvolutionLoop` run. The only thing this script does that a plain
`python -m optisearch.cli` invocation can't is seed a phase's STARTING
population from something other than `init_population()`'s own
seeds+random mix; it does that by writing a checkpoint file in exactly the
format `EvolutionLoop._write_checkpoint` produces (see loop.py's
docstring: "a checkpoint records ... population + RNG state ... resumes
from it on the next run() call if the file already exists") and letting
`EvolutionLoop.run()` load it through its normal, already-tested resume
path. The merge phase uses the same trick: its "checkpoint" is just every
island's own final population, concatenated.

Usage:

    python scripts/run_islands.py --config experiments/configs/tier1_induction_head_diverse_v2.yaml \\
        --num-islands 3 --seeded-islands 1 --island-generations 120 --merge-generations 60

Each phase gets its own telemetry JSONL + meta sidecar (same format
`optisearch.cli` produces), named `<tag>_island{i}.jsonl` / `<tag>_merged.jsonl`
under `--out-dir`, so `scripts/best_diverse.py` and `optisearch.report` work
on them unmodified.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import yaml

from optisearch.cli import _build_task, _config_hash, _resolve_operator, _write_run_meta
from optisearch.dsl.genome import OptimizerGenome
from optisearch.evolution.loop import EvolutionConfig, EvolutionLoop, Individual, _write_checkpoint
from optisearch.evolution.population import sample_random_genome, seed_genomes
from optisearch.fitness.objective import DEFAULT_WEIGHTS, ObjectiveWeights
from optisearch.library import known_optimizers as lib
from optisearch.telemetry.recorder import Recorder

_DEFAULT_MUTATION_PATH = "optisearch.evolution.mutation:RandomMutation"
_DEFAULT_CROSSOVER_PATH = "optisearch.evolution.crossover:RandomCrossover"
_DEFAULT_IMMIGRANT_PATH = "optisearch.evolution.immigrant:RandomImmigrantGenerator"

# `ALL_FACTORIES`' own keys, plus the one seed `seed_genomes()` adds that
# isn't a distinct ALL_FACTORIES entry (the nesterov variant of the same
# `sgd_momentum` factory) -- the complete vocabulary `--island-seeds`
# accepts.
_KNOWN_SEED_NAMES = set(lib.ALL_FACTORIES) | {"sgd_momentum_nesterov"}

# Empirically observed on this task/hardware (tier1_induction_head_diverse:
# population=32, epochs=40, seeds=[0,1], num_workers=8 on this machine's
# GPU -- ~14h for 6400 evaluations). Only used to print a rough ETA, never
# to gate anything -- every task/config combination has its own real cost.
_OBSERVED_SECONDS_PER_CANDIDATE = 50785.29 / 6400


def _parse_island_seed_spec(spec: str) -> list[str]:
    """`""` -> no named seeds (pure random island). `"all"` -> every known
    optimizer (`seed_genomes()`'s full catalog, the old `--seeded-islands`
    behavior). Otherwise a comma-separated list of `ALL_FACTORIES`/
    `sgd_momentum_nesterov` names, e.g. `"lion"` or `"adam,adamw,lars"`."""
    spec = spec.strip()
    if spec == "":
        return []
    names = [n.strip() for n in spec.split(",")]
    if "all" in names:
        if len(names) > 1:
            raise ValueError(f"island-seeds spec {spec!r} mixes 'all' with explicit names -- use one or the other")
        return ["all"]
    unknown = set(names) - _KNOWN_SEED_NAMES
    if unknown:
        raise ValueError(
            f"unknown optimizer name(s) {sorted(unknown)} in island-seeds spec {spec!r} -- "
            f"choose from {sorted(_KNOWN_SEED_NAMES)}"
        )
    return names


def _named_seed_genomes(names: list[str]) -> list[OptimizerGenome]:
    if names == ["all"]:
        return seed_genomes()
    genomes = []
    for name in names:
        if name == "sgd_momentum_nesterov":
            genomes.append(lib.sgd_momentum(nesterov=True))
        else:
            genomes.append(lib.ALL_FACTORIES[name]())
    return genomes


def _build_island_population(
    rng: random.Random,
    size: int,
    chosen_seeds: list[OptimizerGenome],
    max_depth: int,
    lr: float,
    max_attempts: int,
) -> list[OptimizerGenome]:
    """`chosen_seeds` (already-instantiated genomes, e.g. from
    `_named_seed_genomes`) first -- one clone each, or a random subset of
    them if there are more than `size` -- then the rest of the population
    filled with fresh random genomes. Deliberately NEVER falls back to an
    UNCHOSEN known-optimizer seed the way `population.py::init_population`'s
    own `rng.choice(seeds).clone()` fallback does -- the whole point of a
    hand-picked seed list is that only THOSE families are present at
    generation 0, so a random-sampling failure raises instead of silently
    smuggling in something the caller didn't ask for."""
    population: list[OptimizerGenome] = []
    if chosen_seeds:
        pool = chosen_seeds if size >= len(chosen_seeds) else rng.sample(chosen_seeds, k=size)
        population.extend(g.clone() for g in pool)
    while len(population) < size:
        genome = None
        for _attempt in range(3):  # a handful of extra full attempt-budgets, not one
            genome = sample_random_genome(
                rng, max_depth=max_depth, max_attempts=max_attempts, name=f"random-{len(population)}", lr=lr
            )
            if genome is not None:
                break
        if genome is None:
            raise RuntimeError(
                f"could not sample a valid random genome for slot {len(population)} after repeated attempts "
                "-- max_genome_depth or lr may be too aggressive for this task's dry-run shape"
            )
        population.append(genome)
    return population[:size]


def _seed_checkpoint(
    loop: EvolutionLoop, population: list[OptimizerGenome], operator_label: str
) -> None:
    """Write a checkpoint at `loop.config.checkpoint_path` containing
    `population` as generation 0's starting point, so the next `loop.run()`
    call resumes from it instead of calling `init_population()`. Must be
    called BEFORE `loop.run()`, and only when no checkpoint already exists
    (an existing one means a previous invocation of this script is mid-run
    and should resume from ITS OWN state, not be overwritten)."""
    individuals = [
        Individual(genome, parent_ids=[], operator_applied=operator_label) for genome in population
    ]
    for ind in individuals:
        loop._archive_genome(ind.genome)
    _write_checkpoint(
        loop.config.checkpoint_path,
        run_id=loop.run_id,
        next_generation=0,
        completed=False,
        fingerprint=loop._checkpoint_fingerprint,
        population=individuals,
        rng=loop.rng,
        seen_fingerprints=loop._seen_fingerprints,
    )


def _load_finished_population(recorder: Recorder, run_id: str) -> list[Individual] | None:
    """If `recorder`'s telemetry already holds a COMPLETED run with this
    `run_id` (i.e. a previous invocation of this script already finished
    this exact phase), reconstruct its final generation as `Individual`s
    instead of re-running it. Returns `None` if this run_id isn't present
    at all (nothing to resume from this way; `loop.run()` will either run
    fresh or resume via its own checkpoint)."""
    records = [r for r in recorder.load() if r.get("run_id") == run_id]
    if not records:
        return None
    last_gen = max(r["generation"] for r in records)
    return [
        Individual(
            genome=OptimizerGenome.from_dict(r["genome"]),
            parent_ids=r["parent_ids"],
            operator_applied=r["operator_applied"],
            candidate_id=r["candidate_id"],
        )
        for r in records
        if r["generation"] == last_gen
    ]


def _best_fitness(recorder: Recorder, run_id: str) -> float | None:
    records = [r for r in recorder.load() if r.get("run_id") == run_id]
    if not records:
        return None
    last_gen = max(r["generation"] for r in records)
    return max(r["fitness_scalar"] for r in records if r["generation"] == last_gen)


def _run_phase(
    *,
    task,
    task_spec,
    mutation_op,
    crossover_op,
    immigrant_op,
    evo_cfg: EvolutionConfig,
    telemetry_path: Path,
    seed_population: list[OptimizerGenome],
    seed_operator_label: str,
    phase_label: str,
    raw_config_for_meta: dict,
) -> list[Individual]:
    """Run one phase (an island or the merge) to completion, resuming
    transparently if a previous invocation already finished or partially
    finished it. Returns the final generation's population."""
    recorder = Recorder(telemetry_path)
    loop = EvolutionLoop(
        task, mutation_op, crossover_op, recorder, evo_cfg, task_spec=task_spec, immigrant_op=immigrant_op
    )

    checkpoint_exists = Path(evo_cfg.checkpoint_path).exists()
    if not checkpoint_exists:
        # An existing checkpoint (finished or not) always wins over seeding
        # -- it's the authoritative record of what this phase's population
        # already is, from either a completed run or a crash mid-run. This
        # branch is only reachable on a genuinely fresh start for the phase.
        _seed_checkpoint(loop, seed_population, seed_operator_label)

    print(f"[{phase_label}] population={evo_cfg.population_size} generations={evo_cfg.generations} "
          f"crossover_prob={evo_cfg.crossover_prob} rng_seed={evo_cfg.rng_seed}")

    started_at = datetime.now(timezone.utc).isoformat()
    start_perf = time.perf_counter()
    try:
        final_population = loop.run()
    except ValueError as exc:
        if "already completed run" not in str(exc):
            raise
        # This phase finished in a previous invocation of this script.
        # `loop.run_id` is a freshly generated uuid4 (see EvolutionLoop.__init__)
        # that `run()` never got to overwrite with the checkpoint's real
        # run_id here -- it raises the "already completed" error BEFORE
        # that assignment. Read the checkpoint file directly for the run_id
        # its telemetry was actually recorded under.
        print(f"[{phase_label}] already completed in a previous run -- loading its final population")
        checkpoint_run_id = json.loads(Path(evo_cfg.checkpoint_path).read_text())["run_id"]
        final_population = _load_finished_population(recorder, checkpoint_run_id)
        if final_population is None:
            raise RuntimeError(
                f"checkpoint at {evo_cfg.checkpoint_path} is marked completed for run_id "
                f"{checkpoint_run_id!r}, but {telemetry_path} has no records under that run_id"
            ) from exc
        best = _best_fitness(recorder, checkpoint_run_id)
        print(f"[{phase_label}] best fitness (from telemetry): {best}")
        return final_population

    duration_s = time.perf_counter() - start_perf
    finished_at = datetime.now(timezone.utc).isoformat()
    meta_path = _write_run_meta(
        str(telemetry_path),
        run_id=loop.run_id,
        config_hash=evo_cfg.config_hash,
        config=raw_config_for_meta,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=duration_s,
    )
    best = _best_fitness(recorder, loop.run_id)
    print(
        f"[{phase_label}] done in {duration_s / 3600:.2f}h -- best fitness {best:.4f} "
        f"-- telemetry {telemetry_path} -- meta {meta_path}"
    )
    return final_population


def _run_island_subprocess(
    *,
    cfg: dict,
    mutation_path: str,
    crossover_path: str,
    immigrant_path: str,
    evo_cfg: EvolutionConfig,
    telemetry_path: str,
    seed_population_dicts: list[dict],
    seed_operator_label: str,
    phase_label: str,
    raw_config_for_meta: dict,
) -> list[dict]:
    """`--parallel`'s per-island entry point, run inside its own OS process
    (see `main()`'s `ProcessPoolExecutor`). Must be a top-level function
    (not a closure) to be picklable by `multiprocessing`, and every
    argument must be picklable too -- which is why this takes the raw `cfg`
    dict + operator dotted-path STRINGS and rebuilds `task`/`mutation_op`/
    `crossover_op` locally, exactly like `fitness/parallel.py`'s
    `_worker_init` rebuilds its own task from `(task_type, task_kwargs)`
    rather than receiving a live `ProxyTask` (several task factories close
    over a lambda `model_fn`, which plain `pickle` can't serialize).
    `EvolutionConfig`/`ObjectiveWeights` themselves ARE plain, lambda-free
    dataclasses and cross the process boundary with no special handling.

    Returns plain dicts (`OptimizerGenome.to_dict()` + the rest of
    `Individual`'s fields) rather than `Individual`/`OptimizerGenome`
    objects -- not strictly required (those are picklable too), but keeps
    the boundary consistent with how every other cross-process handoff in
    this codebase already works."""
    task = _build_task(cfg)
    task_spec = (cfg["task"]["type"], cfg["task"].get("kwargs", {}))
    mutation_op = _resolve_operator(mutation_path)
    crossover_op = _resolve_operator(crossover_path)
    immigrant_op = _resolve_operator(immigrant_path)
    seed_population = [OptimizerGenome.from_dict(d) for d in seed_population_dicts]

    final_pop = _run_phase(
        task=task,
        task_spec=task_spec,
        mutation_op=mutation_op,
        crossover_op=crossover_op,
        immigrant_op=immigrant_op,
        evo_cfg=evo_cfg,
        telemetry_path=Path(telemetry_path),
        seed_population=seed_population,
        seed_operator_label=seed_operator_label,
        phase_label=phase_label,
        raw_config_for_meta=raw_config_for_meta,
    )
    return [
        {
            "genome": ind.genome.to_dict(),
            "parent_ids": ind.parent_ids,
            "operator_applied": ind.operator_applied,
            "candidate_id": ind.candidate_id,
        }
        for ind in final_pop
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Base experiment YAML (same schema as optisearch.cli)")
    parser.add_argument("--num-islands", type=int, default=3)
    parser.add_argument(
        "--seeded-islands",
        type=int,
        default=1,
        help="Simple mode (ignored if --island-seeds is passed at all): first N islands start from the "
        "full known-optimizer-seed + random mix; the rest start from pure random genomes only (never a "
        "known optimizer), to force genuinely different starting basins instead of every island "
        "re-finding the same seed's family.",
    )
    parser.add_argument(
        "--island-seeds",
        action="append",
        default=None,
        metavar="SPEC",
        help="Fine-grained mode: pass once per island, IN ORDER (so --num-islands 3 needs exactly 3 of "
        "these), overriding --seeded-islands entirely. Each SPEC is a comma-separated list of "
        "optimizer names from library/known_optimizers.ALL_FACTORIES (e.g. 'lion' or 'adam,adamw,lars'), "
        "the literal 'all' for the full seed catalog, or '' for no named seeds (pure random). Whatever "
        "the named seeds don't fill of --island-population is topped up with random genomes, same as "
        "always. Example: --num-islands 3 --island-seeds lion --island-seeds 'adam,adamw,lars' "
        "--island-seeds '' gives one Lion-only island, one Adam-family island, and one pure-random island.",
    )
    parser.add_argument(
        "--island-population",
        type=int,
        default=None,
        help="Population size per island. Defaults to the base config's population_size UNCHANGED "
        "(i.e. total cost = num_islands x the base run's cost) -- shrinking this raises elite_count's "
        "effective selection pressure per island and risks premature within-island convergence before "
        "any structure has time to differentiate.",
    )
    parser.add_argument("--island-generations", type=int, default=120)
    parser.add_argument("--merge-generations", type=int, default=60)
    parser.add_argument(
        "--merge-crossover-prob",
        type=float,
        default=0.5,
        help="crossover_prob for the merge phase only. Higher than a typical single-population run's "
        "default (0.2) is the point here: islands should now hold genuinely different topologies, so "
        "recombination is worth favoring over point mutation for this phase.",
    )
    parser.add_argument("--rng-seed-base", type=int, default=None, help="Defaults to the base config's rng_seed")
    parser.add_argument("--tag", default=None, help="Defaults to the base config's task_tier + '_islands'")
    parser.add_argument("--out-dir", default="experiments/runs")
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run all islands CONCURRENTLY (one OS process per island, via ProcessPoolExecutor with the "
        "'spawn' start method -- same CUDA-safety approach as fitness/parallel.py's ParallelEvaluator) "
        "instead of one after another. Each island's own EvolutionLoop still spawns its OWN nested pool "
        "of `evolution.num_workers` training workers when that's >1 in the base config, so total "
        "concurrent processes = num_islands x num_workers -- printed below before anything starts. Worth "
        "it mainly when GPU compute has headroom beyond one island's worker pool (this task's tiny models "
        "rarely saturate a big GPU's real FLOPs even at 'nvidia-smi shows 99% utilization', since that "
        "metric means 'some kernel was running', not 'using full occupancy' -- see run_validation's docs). "
        "The merge phase always runs after, never in parallel with the islands (it needs all of them done "
        "first). Output from different islands will interleave in the terminal -- every line is already "
        "prefixed with its phase label so it stays attributable.",
    )
    args = parser.parse_args()

    raw_text = Path(args.config).read_text()
    cfg = yaml.safe_load(raw_text)
    base_evo_cfg = dict(cfg.get("evolution", {}))
    base_config_hash = _config_hash(raw_text)

    mutation_path = cfg.get("operators", {}).get("mutation", _DEFAULT_MUTATION_PATH)
    crossover_path = cfg.get("operators", {}).get("crossover", _DEFAULT_CROSSOVER_PATH)
    immigrant_path = cfg.get("operators", {}).get("immigrant", _DEFAULT_IMMIGRANT_PATH)
    task = _build_task(cfg)
    task_spec = (cfg["task"]["type"], cfg["task"].get("kwargs", {}))
    mutation_op = _resolve_operator(mutation_path)
    crossover_op = _resolve_operator(crossover_path)
    immigrant_op = _resolve_operator(immigrant_path)

    weights = ObjectiveWeights(**cfg["fitness_weights"]) if "fitness_weights" in cfg else DEFAULT_WEIGHTS

    island_population = args.island_population or base_evo_cfg.get("population_size", 32)
    rng_seed_base = args.rng_seed_base if args.rng_seed_base is not None else base_evo_cfg.get("rng_seed", 0)
    tag = args.tag or f"{base_evo_cfg.get('task_tier', 'run')}_islands"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.island_seeds is not None:
        if len(args.island_seeds) != args.num_islands:
            raise ValueError(
                f"--island-seeds was passed {len(args.island_seeds)} time(s) but --num-islands is "
                f"{args.num_islands} -- pass exactly one SPEC per island, in order"
            )
        island_seed_specs = list(args.island_seeds)
    else:
        if args.seeded_islands < 0 or args.seeded_islands > args.num_islands:
            raise ValueError(
                f"--seeded-islands ({args.seeded_islands}) must be in [0, --num-islands ({args.num_islands})]"
            )
        island_seed_specs = ["all" if i < args.seeded_islands else "" for i in range(args.num_islands)]
    # Parse eagerly, before any compute happens, so a typo'd optimizer name
    # fails fast instead of after island 0 has already run for hours.
    island_seed_names = [_parse_island_seed_spec(spec) for spec in island_seed_specs]

    total_island_evals = args.num_islands * island_population * args.island_generations
    merged_size = args.num_islands * island_population
    total_merge_evals = merged_size * args.merge_generations
    total_evals = total_island_evals + total_merge_evals
    eta_hours = total_evals * _OBSERVED_SECONDS_PER_CANDIDATE / 3600
    print("Plan:")
    for i, spec in enumerate(island_seed_specs):
        label = spec if spec else "none (pure random)"
        print(f"  island {i}: population={island_population} generations={args.island_generations} seeds=[{label}]")
    print(f"  merge:    population={merged_size} generations={args.merge_generations} "
          f"crossover_prob={args.merge_crossover_prob}")
    print(
        f"Total candidate evaluations: {total_evals} (islands: {total_island_evals}, merge: {total_merge_evals}). "
        f"Rough ETA at this task/hardware's last observed rate: {eta_hours:.1f}h "
        f"({'sequential' if not args.parallel else 'divided across islands running in parallel, not multiplied'}).\n"
    )
    if args.parallel:
        workers_per_island = base_evo_cfg.get("num_workers", 1)
        total_processes = args.num_islands * workers_per_island
        print(
            f"--parallel: {args.num_islands} islands running concurrently, each with its own "
            f"num_workers={workers_per_island} training pool -> up to {total_processes} concurrent "
            f"processes total. Lower evolution.num_workers in the config if that oversubscribes this "
            f"machine's CPU cores or the GPU stops keeping up.\n"
        )

    def make_evo_cfg(*, population_size, generations, rng_seed, checkpoint_path, task_tier, crossover_prob):
        c = dict(base_evo_cfg)
        c["population_size"] = population_size
        c["generations"] = generations
        c["rng_seed"] = rng_seed
        c["checkpoint_path"] = str(checkpoint_path)
        c["task_tier"] = task_tier
        c["crossover_prob"] = crossover_prob
        c["weights"] = weights
        c["config_hash"] = f"{base_config_hash}-{task_tier}"
        return EvolutionConfig(**c)

    # Build every island's parameters up front, identically whether they'll
    # run sequentially or concurrently -- none of this touches CUDA or the
    # task/operators, so it's cheap and safe to do entirely in this process.
    island_jobs = []
    for i in range(args.num_islands):
        island_tier = f"{tag}_island{i}"
        evo_cfg = make_evo_cfg(
            population_size=island_population,
            generations=args.island_generations,
            rng_seed=rng_seed_base + i,
            checkpoint_path=out_dir / f"{island_tier}.ckpt.json",
            task_tier=island_tier,
            crossover_prob=base_evo_cfg.get("crossover_prob", 0.2),
        )
        chosen_seeds = _named_seed_genomes(island_seed_names[i])
        seed_rng = random.Random(evo_cfg.rng_seed)
        seed_population = _build_island_population(
            seed_rng,
            island_population,
            chosen_seeds,
            max_depth=evo_cfg.max_genome_depth,
            lr=evo_cfg.lr,
            max_attempts=evo_cfg.max_operator_attempts,
        )
        spec_label = island_seed_specs[i] or "none (pure random)"
        island_jobs.append(
            dict(
                evo_cfg=evo_cfg,
                telemetry_path=out_dir / f"{island_tier}.jsonl",
                seed_population=seed_population,
                phase_label=f"island {i} [{spec_label}]",
                raw_config_for_meta={
                    **cfg,
                    "_island_script_args": vars(args),
                    "_island_index": i,
                    "_island_seeds": spec_label,
                },
            )
        )

    island_finalists: list[Individual] = []
    if args.parallel:
        with ProcessPoolExecutor(
            max_workers=args.num_islands, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(
                    _run_island_subprocess,
                    cfg=cfg,
                    mutation_path=mutation_path,
                    crossover_path=crossover_path,
                    immigrant_path=immigrant_path,
                    evo_cfg=job["evo_cfg"],
                    telemetry_path=str(job["telemetry_path"]),
                    seed_population_dicts=[g.to_dict() for g in job["seed_population"]],
                    seed_operator_label="seed",
                    phase_label=job["phase_label"],
                    raw_config_for_meta=job["raw_config_for_meta"],
                )
                for job in island_jobs
            ]
            for future in futures:
                for d in future.result():
                    island_finalists.append(
                        Individual(
                            genome=OptimizerGenome.from_dict(d["genome"]),
                            parent_ids=d["parent_ids"],
                            operator_applied=d["operator_applied"],
                            candidate_id=d["candidate_id"],
                        )
                    )
    else:
        for job in island_jobs:
            final_pop = _run_phase(
                task=task,
                task_spec=task_spec,
                mutation_op=mutation_op,
                crossover_op=crossover_op,
                immigrant_op=immigrant_op,
                evo_cfg=job["evo_cfg"],
                telemetry_path=job["telemetry_path"],
                seed_population=job["seed_population"],
                seed_operator_label="seed",
                phase_label=job["phase_label"],
                raw_config_for_meta=job["raw_config_for_meta"],
            )
            island_finalists.extend(final_pop)

    merge_tier = f"{tag}_merged"
    merge_cfg = make_evo_cfg(
        population_size=len(island_finalists),
        generations=args.merge_generations,
        rng_seed=rng_seed_base + args.num_islands,
        checkpoint_path=out_dir / f"{merge_tier}.ckpt.json",
        task_tier=merge_tier,
        crossover_prob=args.merge_crossover_prob,
    )
    merged_genomes = [ind.genome for ind in island_finalists]
    # Note: `_seed_checkpoint` wraps these as fresh Individuals (parent_ids=[]),
    # which loses each finalist's within-island lineage. That's an acceptable
    # trade: telemetry for the island phases already has the full lineage
    # under each finalist's original candidate_id, and the merge phase's own
    # parent_ids (populated by ordinary mutation/crossover from generation 1
    # onward) is what actually matters for interpreting ITS results.
    final_merge_pop = _run_phase(
        task=task,
        task_spec=task_spec,
        mutation_op=mutation_op,
        crossover_op=crossover_op,
        immigrant_op=immigrant_op,
        evo_cfg=merge_cfg,
        telemetry_path=out_dir / f"{merge_tier}.jsonl",
        seed_population=merged_genomes,
        seed_operator_label="island_finalist",
        phase_label="merge",
        raw_config_for_meta={
            **cfg,
            "_island_script_args": vars(args),
            "_merged_from": [f"{tag}_island{i}" for i in range(args.num_islands)],
        },
    )
    del final_merge_pop

    print(f"\nDone. Merged telemetry: {out_dir / f'{merge_tier}.jsonl'}")
    print(f"Inspect with: python scripts/best_diverse.py {out_dir / f'{merge_tier}.jsonl'} --top 20")


if __name__ == "__main__":
    main()
