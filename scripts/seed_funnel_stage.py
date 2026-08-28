"""Seed a fresh `EvolutionLoop` run's generation 0 from survivor genomes
recorded in a PREVIOUS run's telemetry JSONL, instead of `init_population()`'s
own known-optimizer + random mix. This is the building block for a
multi-stage funnel: a cheap task (e.g. MNIST) filters many candidates down
to whatever "worked decently", those survivors get re-evaluated starting a
new population on a harder-but-still-cheap task (e.g. a small Llama
pretrained on a tiny token budget), and so on with increasing task cost --
see the design discussion this script came out of for the full reasoning.

Deliberately does NOT modify `evolution/loop.py` or `evolution/population.py`
-- reuses the exact checkpoint-seeding trick `run_islands.py` already uses
for islands (see that module's docstring for why): write a checkpoint in
`EvolutionLoop._write_checkpoint`'s own format, then let `EvolutionLoop.run()`
resume from it through its normal, already-tested resume path. Imports
`_build_island_population`/`_seed_checkpoint`/`_run_phase` directly from
`run_islands.py` rather than duplicating them -- none of that logic is
actually island-specific, it just takes a list of `OptimizerGenome`s to seed
with, which here comes from a previous stage's survivors instead of a
hand-picked list of named optimizers. Like `run_islands.py`'s own
`_run_phase`, this does NOT wire through a custom `operators.immigrant` from
the config -- every stage always gets the default `RandomImmigrantGenerator`.

Selection from `--survivors`' telemetry, in order:
  1. Structural dedup (same trick as `best_diverse.py`, which this imports):
     keep only the best-fitness instance per distinct architecture (its
     direction/scale/state/wd_mode/cautious/orthograd/lars), so a family
     that got hyperparameter-mutated hundreds of times doesn't crowd out
     everything else going into the next stage.
  2. Drop non-finite fitness (`-inf`, i.e. every seed diverged or timed out
     for that architecture) -- these never "worked" at all.
  3. `--min-fitness` / `--top-n` narrow the survivor set further, in that
     order, both optional. Deliberately NOT applied by default: the whole
     point of this funnel design (see the discussion above) is carrying
     forward everything that worked decently, not just the current stage's
     best-by-fitness, since a cheap proxy's fitness ranking is noisy and may
     not transfer to the next, harder stage.

Whatever's left is handed to `_build_island_population`, which fills the
rest of the next stage's `population_size` with fresh random genomes if
there are too few survivors, or takes a random subset of them (NOT a
fitness-sorted truncation -- see that function's own docstring) if there
are more survivors than population slots; pass --top-n if you want a strict
fitness cutoff instead.

Usage:
    python scripts/seed_funnel_stage.py \\
        --survivors experiments/runs/stage1_mnist.jsonl \\
        --config experiments/configs/stage2_llama10m.yaml \\
        --tag stage2_llama10m
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import yaml
from best_diverse import best_diverse
from run_islands import _DEFAULT_CROSSOVER_PATH, _DEFAULT_MUTATION_PATH, _build_island_population, _run_phase

from optisearch.cli import _build_task, _config_hash, _resolve_operator
from optisearch.dsl.genome import OptimizerGenome
from optisearch.evolution.loop import EvolutionConfig
from optisearch.fitness.objective import DEFAULT_WEIGHTS, ObjectiveWeights
from optisearch.telemetry.recorder import Recorder


def _load_survivors(path: str, min_fitness: float | None, top_n: int | None) -> tuple[list[dict], int]:
    total = len(Recorder(path).load())
    deduped = best_diverse(path, top=total or 1)
    survivors = [r for r in deduped if math.isfinite(r["fitness_scalar"])]
    if min_fitness is not None:
        survivors = [r for r in survivors if r["fitness_scalar"] >= min_fitness]
    if top_n is not None:
        survivors = survivors[:top_n]
    return survivors, total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--survivors", required=True, help="Telemetry JSONL from the previous funnel stage")
    parser.add_argument("--config", required=True, help="Next stage's experiment YAML (same schema as optisearch.cli)")
    parser.add_argument(
        "--min-fitness",
        type=float,
        default=None,
        help="Drop deduped survivors below this fitness_scalar. Default: keep every architecture that had "
        "at least one non-diverged/non-timed-out seed, regardless of how good.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Keep only the top N deduped survivors by fitness. Default: keep all of them -- see the module "
        "docstring for why that's the default rather than always cutting to population_size.",
    )
    parser.add_argument("--tag", default=None, help="Telemetry/checkpoint file basename. Defaults to the config's task_tier.")
    parser.add_argument("--out-dir", default="experiments/runs")
    args = parser.parse_args()

    raw_text = Path(args.config).read_text()
    cfg = yaml.safe_load(raw_text)
    base_evo_cfg = dict(cfg.get("evolution", {}))

    survivors, total_candidates = _load_survivors(args.survivors, args.min_fitness, args.top_n)
    if not survivors:
        raise ValueError(
            f"no usable survivors in {args.survivors!r} after filtering ({total_candidates} candidates total) "
            "-- nothing to seed the next stage with"
        )
    survivor_genomes = [OptimizerGenome.from_dict(r["genome"]) for r in survivors]
    print(
        f"{args.survivors}: {total_candidates} candidates -> {len(survivor_genomes)} survivors selected "
        f"(structurally deduped, finite fitness"
        f"{f', min_fitness>={args.min_fitness}' if args.min_fitness is not None else ''}"
        f"{f', top_n={args.top_n}' if args.top_n is not None else ''})"
    )

    task = _build_task(cfg)
    task_spec = (cfg["task"]["type"], cfg["task"].get("kwargs", {}))
    mutation_op = _resolve_operator(cfg.get("operators", {}).get("mutation", _DEFAULT_MUTATION_PATH))
    crossover_op = _resolve_operator(cfg.get("operators", {}).get("crossover", _DEFAULT_CROSSOVER_PATH))
    weights = ObjectiveWeights(**cfg["fitness_weights"]) if "fitness_weights" in cfg else DEFAULT_WEIGHTS

    tag = args.tag or base_evo_cfg.get("task_tier", "funnel_stage")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evo_cfg_kwargs = dict(base_evo_cfg)
    evo_cfg_kwargs["checkpoint_path"] = str(out_dir / f"{tag}.ckpt.json")
    evo_cfg_kwargs["task_tier"] = tag
    evo_cfg_kwargs["weights"] = weights
    evo_cfg_kwargs["config_hash"] = _config_hash(raw_text)
    evo_cfg = EvolutionConfig(**evo_cfg_kwargs)

    seed_rng = random.Random(evo_cfg.rng_seed)
    seed_population = _build_island_population(
        seed_rng,
        evo_cfg.population_size,
        survivor_genomes,
        max_depth=evo_cfg.max_genome_depth,
        lr=evo_cfg.lr,
        max_attempts=evo_cfg.max_operator_attempts,
    )
    print(
        f"population_size={evo_cfg.population_size}: "
        f"{min(len(survivor_genomes), evo_cfg.population_size)} slot(s) from survivors, "
        f"{max(evo_cfg.population_size - len(survivor_genomes), 0)} filled with fresh random genomes."
    )

    _run_phase(
        task=task,
        task_spec=task_spec,
        mutation_op=mutation_op,
        crossover_op=crossover_op,
        evo_cfg=evo_cfg,
        telemetry_path=out_dir / f"{tag}.jsonl",
        seed_population=seed_population,
        seed_operator_label="funnel_seed",
        phase_label=tag,
        raw_config_for_meta={**cfg, "_funnel_seed_args": vars(args), "_funnel_seed_from": args.survivors},
    )


if __name__ == "__main__":
    main()
