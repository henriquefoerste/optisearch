"""Orchestrates the evolutionary search.

This is the one place that wires everything else together, and the one
place that ever constructs concrete `MutationOperator`/`CrossoverOperator`
instances by name (via `cli.py`'s dotted-path resolution) -- the loop itself
only depends on the ABCs, so a future `LLMMutationOperator`/
`LLMCrossoverOperator` plugs in with zero changes here.

Mutation/crossover operators are allowed to produce invalid genomes; this
loop (not the operators) is responsible for calling `validate_genome` after
every mutation/crossover and retrying (bounded by
`EvolutionConfig.max_operator_attempts`) or falling back to cloning an
already-evaluated parent.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import pickle
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import count_nodes, tree_depth
from optisearch.dsl.validate import validate_genome
from optisearch.evolution.crossover import CrossoverOperator
from optisearch.evolution.mutation import MutationOperator
from optisearch.evolution.population import init_population, sample_random_genome
from optisearch.evolution.selection import elites, tournament_select
from optisearch.fitness.evaluator import evaluate
from optisearch.fitness.objective import DEFAULT_WEIGHTS, ObjectiveWeights, objective_vector, pareto_rank, scalarize
from optisearch.fitness.parallel import ParallelEvaluator
from optisearch.fitness.tasks import ProxyTask
from optisearch.telemetry.recorder import Recorder, build_record, new_candidate_id


@dataclasses.dataclass
class EvolutionConfig:
    population_size: int = 12
    generations: int = 5
    lr: float = 0.01
    seeds: list[int] = dataclasses.field(default_factory=lambda: [0])
    epochs: int = 3
    max_wall_time_s: float = 60.0
    device: str = "cpu"
    tournament_k: int = 3
    elite_count: int = 2
    # Brand-new random genomes injected EVERY generation (not just gen 0),
    # on top of elites + mutation/crossover offspring. Without this, once
    # one family pulls ahead, tournament selection only ever breeds FROM
    # existing population members -- there is no route for a genuinely new
    # structure to enter after generation 0, which is exactly how a
    # 200-generation run ended up spending its last 110 generations only
    # re-tuning two hyperparameters of a single architecture.
    immigrant_count: int = 0
    crossover_prob: float = 0.5
    # >1 evaluates a generation's candidates concurrently across a process
    # pool instead of one at a time -- see fitness/parallel.py for why this
    # needs processes (not threads) and needs `task_spec` below. Requires
    # `EvolutionLoop`'s `task_spec` constructor argument to be set; 1 (the
    # default) preserves the original sequential behavior exactly, no
    # process pool is created at all.
    num_workers: int = 1
    max_operator_attempts: int = 5
    max_genome_depth: int = 4
    task_tier: str = "tier1"
    config_hash: str = "unset"
    weights: ObjectiveWeights = dataclasses.field(default_factory=lambda: DEFAULT_WEIGHTS)
    rng_seed: int = 0
    # If set, the loop writes its population + RNG state to this path after
    # every generation (atomically: write to a temp file, then os.replace)
    # and resumes from it on the next `run()` call if the file already
    # exists -- so a long search doesn't lose all progress to a crash.
    checkpoint_path: str | None = None
    # A checkpoint records a fingerprint of the experiment that produced it
    # (config_hash, task identity, population_size, lr, seeds, epochs,
    # mutation/crossover operator classes). By default a fingerprint
    # mismatch on resume is a hard error -- e.g. resuming a char-LM
    # population under an MNIST config, or a config_hash that no longer
    # matches, would otherwise continue silently on data that doesn't mean
    # what the rest of the run assumes it means. Set False only to
    # deliberately resume across a fingerprint change (a warning is still
    # printed).
    checkpoint_strict: bool = True

    def __post_init__(self) -> None:
        if self.population_size <= 0:
            raise ValueError(f"population_size must be > 0, got {self.population_size}")
        if self.generations <= 0:
            raise ValueError(f"generations must be > 0, got {self.generations}")
        if not self.seeds:
            raise ValueError("seeds must be a non-empty list")
        if self.epochs <= 0:
            raise ValueError(f"epochs must be > 0, got {self.epochs}")
        if self.max_wall_time_s <= 0:
            raise ValueError(f"max_wall_time_s must be > 0, got {self.max_wall_time_s}")
        if self.tournament_k <= 0:
            raise ValueError(f"tournament_k must be > 0, got {self.tournament_k}")
        if self.elite_count < 0:
            raise ValueError(f"elite_count must be >= 0, got {self.elite_count}")
        if self.elite_count > self.population_size:
            raise ValueError(
                f"elite_count ({self.elite_count}) cannot exceed population_size ({self.population_size})"
            )
        if self.immigrant_count < 0:
            raise ValueError(f"immigrant_count must be >= 0, got {self.immigrant_count}")
        if not 0.0 <= self.crossover_prob <= 1.0:
            raise ValueError(f"crossover_prob must be in [0, 1], got {self.crossover_prob}")
        if self.num_workers <= 0:
            raise ValueError(f"num_workers must be >= 1, got {self.num_workers}")
        if self.max_operator_attempts <= 0:
            raise ValueError(f"max_operator_attempts must be > 0, got {self.max_operator_attempts}")
        if self.max_genome_depth <= 0:
            raise ValueError(f"max_genome_depth must be > 0, got {self.max_genome_depth}")


@dataclasses.dataclass
class Individual:
    genome: OptimizerGenome
    parent_ids: list[str]
    operator_applied: str
    candidate_id: str = dataclasses.field(default_factory=new_candidate_id)


def _genome_complexity(genome: OptimizerGenome) -> dict[str, int]:
    trees = [genome.direction_expr, genome.scale_expr, *genome.state_defs.values()]
    return {
        "node_count": sum(count_nodes(t) for t in trees),
        "tree_depth": max(tree_depth(t) for t in trees),
    }


# Bumped whenever the checkpoint payload shape changes; a checkpoint written
# by a different schema version is refused outright rather than partially
# decoded, since a silent partial-read could hand `run()` a corrupt
# population/RNG state.
CHECKPOINT_SCHEMA_VERSION = 1


def _rng_state_to_str(rng: random.Random) -> str:
    return base64.b64encode(pickle.dumps(rng.getstate())).decode("ascii")


def _rng_state_from_str(data: str):
    return pickle.loads(base64.b64decode(data.encode("ascii")))


@dataclasses.dataclass
class _Checkpoint:
    run_id: str
    next_generation: int
    completed: bool
    fingerprint: dict
    population: list[Individual]
    rng_state: tuple


def _write_checkpoint(
    path: str,
    *,
    run_id: str,
    next_generation: int,
    completed: bool,
    fingerprint: dict,
    population: list[Individual],
    rng: random.Random,
) -> None:
    payload = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_id": run_id,
        "next_generation": next_generation,
        # True once the run that produced this checkpoint reached its last
        # generation -- loading a completed checkpoint refuses to silently
        # re-run that generation (see `EvolutionLoop.run`).
        "completed": completed,
        "fingerprint": fingerprint,
        "rng_state": _rng_state_to_str(rng),
        "population": [
            {
                "candidate_id": ind.candidate_id,
                "genome": ind.genome.to_dict(),
                "parent_ids": ind.parent_ids,
                "operator_applied": ind.operator_applied,
            }
            for ind in population
        ],
    }
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)  # atomic on POSIX: readers never see a partial file


def _load_checkpoint(path: str) -> _Checkpoint:
    with open(path) as f:
        payload = json.load(f)
    if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint at {path!r} has schema_version={payload.get('schema_version')!r}, "
            f"expected {CHECKPOINT_SCHEMA_VERSION} -- written by an incompatible optisearch version; "
            "delete it to start a fresh run"
        )
    population = [
        Individual(
            genome=OptimizerGenome.from_dict(item["genome"]),
            parent_ids=item["parent_ids"],
            operator_applied=item["operator_applied"],
            candidate_id=item["candidate_id"],
        )
        for item in payload["population"]
    ]
    return _Checkpoint(
        run_id=payload["run_id"],
        next_generation=payload["next_generation"],
        completed=payload["completed"],
        fingerprint=payload["fingerprint"],
        population=population,
        rng_state=_rng_state_from_str(payload["rng_state"]),
    )


class EvolutionLoop:
    def __init__(
        self,
        task: ProxyTask,
        mutation_op: MutationOperator,
        crossover_op: CrossoverOperator,
        recorder: Recorder,
        config: EvolutionConfig,
        task_spec: tuple[str, dict] | None = None,
    ):
        self.task = task
        self.mutation_op = mutation_op
        self.crossover_op = crossover_op
        self.recorder = recorder
        self.config = config
        self.rng = random.Random(config.rng_seed)
        # Distinguishes this call to `run()` from any other records already
        # sitting in `recorder`'s JSONL path -- `generation` numbering alone
        # restarts at 0 every run and can't be used to isolate "this run"'s
        # results if the same telemetry path is reused across runs. Resuming
        # from a checkpoint overwrites this with the ORIGINAL run's run_id
        # (see `run()`) so a resumed run's records keep counting as the same
        # logical run instead of fragmenting across multiple run_ids.
        self.run_id = uuid.uuid4().hex[:12]
        self._checkpoint_fingerprint = {
            "config_hash": config.config_hash,
            "task_identity": list(task_spec) if task_spec is not None else [type(task).__name__, {}],
            "population_size": config.population_size,
            "lr": config.lr,
            "seeds": list(config.seeds),
            "epochs": config.epochs,
            "max_genome_depth": config.max_genome_depth,
            "mutation_op": f"{type(mutation_op).__module__}:{type(mutation_op).__qualname__}",
            "crossover_op": f"{type(crossover_op).__module__}:{type(crossover_op).__qualname__}",
        }

        self._parallel_evaluator: ParallelEvaluator | None = None
        if config.num_workers > 1:
            if task_spec is None:
                raise ValueError(
                    "num_workers > 1 requires task_spec=(task_type, task_kwargs) -- "
                    "a live ProxyTask can't be sent to worker processes, see fitness/parallel.py"
                )
            task_type, task_kwargs = task_spec
            self._parallel_evaluator = ParallelEvaluator(task_type, task_kwargs, config.num_workers)

    def run(self) -> list[Individual]:
        cfg = self.config
        try:
            start_generation = 0
            if cfg.checkpoint_path and Path(cfg.checkpoint_path).exists():
                checkpoint = _load_checkpoint(cfg.checkpoint_path)
                if checkpoint.completed:
                    raise ValueError(
                        f"checkpoint at {cfg.checkpoint_path!r} already completed run "
                        f"{checkpoint.run_id!r} ({checkpoint.next_generation} generations) -- "
                        "delete it or point checkpoint_path elsewhere to start a new run"
                    )
                if checkpoint.fingerprint != self._checkpoint_fingerprint:
                    mismatch = (
                        f"checkpoint at {cfg.checkpoint_path!r} was written for a different experiment:\n"
                        f"  checkpoint: {checkpoint.fingerprint}\n"
                        f"  this run:   {self._checkpoint_fingerprint}"
                    )
                    if cfg.checkpoint_strict:
                        raise ValueError(f"{mismatch}\n(set checkpoint_strict=False to resume anyway)")
                    print(f"WARNING: {mismatch}\nResuming anyway (checkpoint_strict=False).")
                population = checkpoint.population
                start_generation = checkpoint.next_generation
                self.rng.setstate(checkpoint.rng_state)
                self.run_id = checkpoint.run_id
            else:
                population = [
                    Individual(genome, parent_ids=[], operator_applied="seed")
                    for genome in init_population(
                        self.rng, cfg.population_size, max_depth=cfg.max_genome_depth, lr=cfg.lr
                    )
                ]

            if start_generation >= cfg.generations:
                raise ValueError(
                    f"checkpoint at {cfg.checkpoint_path!r} already completed generation "
                    f"{start_generation - 1}, but config.generations={cfg.generations}"
                )

            scored: list[tuple[Individual, float]] = []
            for generation in range(start_generation, cfg.generations):
                scored = self._evaluate_generation(population, generation)
                is_last_generation = generation == cfg.generations - 1
                if not is_last_generation:
                    population = self._next_generation(scored)
                if cfg.checkpoint_path:
                    _write_checkpoint(
                        cfg.checkpoint_path,
                        run_id=self.run_id,
                        next_generation=generation + 1,
                        completed=is_last_generation,
                        fingerprint=self._checkpoint_fingerprint,
                        population=population,
                        rng=self.rng,
                    )
                if is_last_generation:
                    break

            return [ind for ind, _ in scored]
        finally:
            if self._parallel_evaluator is not None:
                self._parallel_evaluator.close()

    def _evaluate_generation(
        self, population: list[Individual], generation: int
    ) -> list[tuple[Individual, float]]:
        cfg = self.config

        if self._parallel_evaluator is not None:
            all_metrics = self._parallel_evaluator.evaluate_all(
                [ind.genome for ind in population], cfg.lr, cfg.seeds, cfg.epochs, cfg.max_wall_time_s, cfg.device
            )
        else:
            all_metrics = [
                evaluate(ind.genome, self.task, cfg.lr, cfg.seeds, cfg.epochs, cfg.max_wall_time_s, cfg.device)
                for ind in population
            ]

        complexities = [_genome_complexity(ind.genome) for ind in population]
        # Selection still uses the scalarized fitness (tournament/elitism need
        # a single comparable number), but every generation's Pareto ranks are
        # now actually computed and recorded -- previously `pareto_rank()`
        # existed but nothing ever called it, so the telemetry field was
        # always `None` despite the docs describing multi-objective ranking.
        objective_vectors: list[tuple[float, ...]] = [
            objective_vector(metrics, complexity["node_count"])
            for metrics, complexity in zip(all_metrics, complexities)
        ]
        ranks = pareto_rank(objective_vectors)

        scored: list[tuple[Individual, float]] = []
        for ind, metrics, complexity, rank in zip(population, all_metrics, complexities, ranks):
            fitness = scalarize(metrics, complexity["node_count"], cfg.weights)
            scored.append((ind, fitness))

            self.recorder.record(
                build_record(
                    candidate_id=ind.candidate_id,
                    run_id=self.run_id,
                    generation=generation,
                    genome=ind.genome.to_dict(),
                    parent_ids=ind.parent_ids,
                    operator_applied=ind.operator_applied,
                    created_at=datetime.now(timezone.utc).isoformat(),
                    task_tier=cfg.task_tier,
                    config_hash=cfg.config_hash,
                    per_seed_metrics=[s.to_dict() for s in metrics.per_seed],
                    optimizer_memory_bytes=metrics.optimizer_memory_bytes,
                    num_state_tensors=metrics.num_state_tensors,
                    program_complexity=complexity,
                    fitness_scalar=fitness,
                    pareto_rank=rank,
                )
            )
        return scored

    def _next_generation(self, scored: list[tuple[Individual, float]]) -> list[Individual]:
        cfg = self.config
        ind_by_genome_id = {id(ind.genome): ind for ind, _ in scored}
        scored_pairs = [(ind.genome, fit) for ind, fit in scored]

        next_population = [
            Individual(ind.genome.clone(), parent_ids=[ind.candidate_id], operator_applied="elite")
            for ind in elites(scored, cfg.elite_count)
        ]

        immigrant_slots = min(cfg.immigrant_count, cfg.population_size - len(next_population))
        for _ in range(immigrant_slots):
            genome = sample_random_genome(
                self.rng, max_depth=cfg.max_genome_depth, max_attempts=cfg.max_operator_attempts, lr=cfg.lr
            )
            if genome is not None:
                next_population.append(Individual(genome, parent_ids=[], operator_applied="immigrant"))

        while len(next_population) < cfg.population_size:
            next_population.append(self._produce_offspring(scored, scored_pairs, ind_by_genome_id))
        return next_population

    def _produce_offspring(
        self,
        scored: list[tuple[Individual, float]],
        scored_pairs: list[tuple[OptimizerGenome, float]],
        ind_by_genome_id: dict[int, Individual],
    ) -> Individual:
        cfg = self.config
        for _attempt in range(cfg.max_operator_attempts):
            if self.rng.random() < cfg.crossover_prob:
                parent_a = tournament_select(scored_pairs, self.rng, k=cfg.tournament_k)
                parent_b = tournament_select(scored_pairs, self.rng, k=cfg.tournament_k)
                child_genome = self.crossover_op.crossover(parent_a, parent_b, self.rng)
                parent_ids = [
                    ind_by_genome_id[id(parent_a)].candidate_id,
                    ind_by_genome_id[id(parent_b)].candidate_id,
                ]
                operator_name = "crossover"
            else:
                parent = tournament_select(scored_pairs, self.rng, k=cfg.tournament_k)
                child_genome = self.mutation_op.mutate(
                    parent, self.rng, context={"max_genome_depth": cfg.max_genome_depth}
                )
                parent_ids = [ind_by_genome_id[id(parent)].candidate_id]
                operator_name = "mutation"

            # `max_depth=cfg.max_genome_depth`, not validate.py's own
            # DEFAULT_MAX_DEPTH=12 -- without this, the config's depth
            # budget was only ever honored by fresh generation
            # (random_tree/_mutate_grow already respect it at construction
            # time); crossover splices whole subtrees with no depth
            # accounting at all, so validation's hardcoded 12 was the ONLY
            # thing capping a crossover child's depth, silently ignoring
            # whatever max_genome_depth the config actually asked for.
            # Likewise `lr=cfg.lr`, not validate.py's own default: a
            # candidate must pass its dry run at the SAME learning rate the
            # fitness evaluator will actually train it at.
            if validate_genome(child_genome, max_depth=cfg.max_genome_depth, lr=cfg.lr):
                return Individual(child_genome, parent_ids=parent_ids, operator_applied=operator_name)

        fallback = self.rng.choice([ind for ind, _ in scored])
        return Individual(
            fallback.genome.clone(), parent_ids=[fallback.candidate_id], operator_applied="fallback_clone"
        )
