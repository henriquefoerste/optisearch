import dataclasses
import random

import pytest

from optisearch.evolution.crossover import RandomCrossover
from optisearch.evolution.loop import EvolutionConfig, EvolutionLoop, Individual, _write_checkpoint
from optisearch.evolution.mutation import RandomMutation
from optisearch.evolution.population import init_population
from optisearch.fitness.tasks import synthetic_classification_task
from optisearch.telemetry.recorder import Recorder


def test_evolution_loop_smoke_run_completes(tmp_path):
    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=4,
        generations=2,
        lr=0.05,
        seeds=[0],
        epochs=2,
        max_wall_time_s=10.0,
        device="cpu",
        rng_seed=42,
    )
    loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), recorder, config)

    final_population = loop.run()

    assert len(final_population) == config.population_size

    records = recorder.load()
    # one record per candidate evaluated, per generation: 4 + 4 = 8
    assert len(records) == config.population_size * config.generations
    assert {r["generation"] for r in records} == {0, 1}
    assert all("fitness_scalar" in r for r in records)
    assert all(r["task_tier"] == "tier1" for r in records)
    assert all(r["run_id"] == loop.run_id for r in records)
    # pareto_rank is now actually computed every generation, not left None.
    assert all(r["pareto_rank"] is not None for r in records)


def test_evolution_loop_is_deterministic_given_same_seed(tmp_path):
    task = synthetic_classification_task(seed=0)
    config = EvolutionConfig(
        population_size=4, generations=2, lr=0.05, seeds=[0], epochs=1,
        max_wall_time_s=10.0, device="cpu", rng_seed=7,
    )

    def run_once(path):
        recorder = Recorder(path)
        loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), recorder, config)
        loop.run()
        return [r["genome"] for r in recorder.load()]

    genomes_a = run_once(tmp_path / "a.jsonl")
    genomes_b = run_once(tmp_path / "b.jsonl")
    assert genomes_a == genomes_b


def test_immigrants_are_injected_every_generation(tmp_path):
    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=8,
        generations=3,
        lr=0.05,
        seeds=[0],
        epochs=1,
        max_wall_time_s=10.0,
        device="cpu",
        elite_count=1,
        immigrant_count=3,
        # Only ~25% of random_genome()'s own draws at the default
        # max_genome_depth=4 reach Grad() (validate.py's gradient-reachability
        # check, added after a seedless island's top genome after 120
        # generations turned out to be fully gradient-independent) -- at the
        # default max_operator_attempts=5, sample_random_genome() has a ~24%
        # chance of exhausting every attempt and returning None for a given
        # immigrant slot, which this test's exact-count assertion below would
        # then flake on. 30 attempts pushes that down to ~0.02%.
        max_operator_attempts=30,
        rng_seed=1,
    )
    loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), recorder, config)
    loop.run()

    records = recorder.load()
    by_gen: dict[int, list[dict]] = {}
    for r in records:
        by_gen.setdefault(r["generation"], []).append(r)

    # generation 0 is the initial population (seeds/random fill), not immigrants
    assert all(r["operator_applied"] != "immigrant" for r in by_gen[0])
    # every later generation gets exactly `immigrant_count` fresh random genomes
    for gen in (1, 2):
        immigrants = [r for r in by_gen[gen] if r["operator_applied"] == "immigrant"]
        assert len(immigrants) == config.immigrant_count
        assert all(r["parent_ids"] == [] for r in immigrants)
        assert len(by_gen[gen]) == config.population_size


def test_immigrant_count_zero_matches_previous_behavior(tmp_path):
    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=4, generations=2, lr=0.05, seeds=[0], epochs=1,
        max_wall_time_s=10.0, device="cpu", rng_seed=42,
    )
    assert config.immigrant_count == 0
    loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), recorder, config)
    loop.run()
    records = recorder.load()
    assert all(r["operator_applied"] != "immigrant" for r in records)


def test_evolution_loop_requires_task_spec_for_parallel_workers(tmp_path):
    task = synthetic_classification_task(seed=0)
    config = EvolutionConfig(population_size=4, generations=1, device="cpu", num_workers=2)
    with pytest.raises(ValueError, match="task_spec"):
        EvolutionLoop(
            task, RandomMutation(), RandomCrossover(), Recorder(tmp_path / "telemetry.jsonl"), config
        )


def test_evolution_loop_runs_with_parallel_workers(tmp_path):
    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=4,
        generations=2,
        lr=0.05,
        seeds=[0],
        epochs=1,
        max_wall_time_s=10.0,
        device="cpu",
        num_workers=2,
        rng_seed=42,
    )
    loop = EvolutionLoop(
        task,
        RandomMutation(),
        RandomCrossover(),
        recorder,
        config,
        task_spec=("synthetic", {"seed": 0}),
    )

    final_population = loop.run()

    assert len(final_population) == config.population_size
    records = recorder.load()
    assert len(records) == config.population_size * config.generations
    assert all("fitness_scalar" in r for r in records)


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"population_size": 0}, "population_size"),
        ({"generations": 0}, "generations"),
        ({"seeds": []}, "seeds"),
        ({"elite_count": 100, "population_size": 4}, "elite_count"),
        ({"num_workers": 0}, "num_workers"),
        ({"crossover_prob": 1.5}, "crossover_prob"),
        ({"epochs": 0}, "epochs"),
        ({"max_wall_time_s": 0}, "max_wall_time_s"),
    ],
)
def test_evolution_config_rejects_invalid_values(overrides, match):
    with pytest.raises(ValueError, match=match):
        EvolutionConfig(**overrides)


def test_evolution_loop_checkpoint_resume_skips_completed_generations(tmp_path):
    task = synthetic_classification_task(seed=0)
    checkpoint_path = tmp_path / "checkpoint.json"
    config = EvolutionConfig(
        population_size=4, generations=3, lr=0.05, seeds=[0], epochs=1,
        max_wall_time_s=10.0, device="cpu", rng_seed=42, checkpoint_path=str(checkpoint_path),
    )

    # Simulate a crash after generation 0 finishes but before generation 1
    # starts: drive the loop manually (instead of calling `run()`, which
    # would carry the run through to completion) and write the checkpoint
    # exactly the way `run()` does after a non-final generation.
    crashed_loop = EvolutionLoop(
        task, RandomMutation(), RandomCrossover(), Recorder(tmp_path / "crashed.jsonl"), config
    )
    population = [
        Individual(genome, parent_ids=[], operator_applied="seed")
        for genome in init_population(crashed_loop.rng, config.population_size, max_depth=config.max_genome_depth)
    ]
    scored = crashed_loop._evaluate_generation(population, 0)
    next_population = crashed_loop._next_generation(scored)
    _write_checkpoint(
        str(checkpoint_path),
        run_id=crashed_loop.run_id,
        next_generation=1,
        completed=False,
        fingerprint=crashed_loop._checkpoint_fingerprint,
        population=next_population,
        rng=crashed_loop.rng,
    )

    resumed_recorder = Recorder(tmp_path / "resumed.jsonl")
    resumed_loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), resumed_recorder, config)
    resumed_loop.run()

    resumed_records = resumed_recorder.load()
    # Generation 0 was already checkpointed as done -- only 1 and 2 run.
    assert {r["generation"] for r in resumed_records} == {1, 2}
    assert len(resumed_records) == config.population_size * 2
    # The resumed run continues the SAME logical run, not a new one -- its
    # records must carry the crashed run's run_id, not a freshly minted one.
    assert resumed_loop.run_id == crashed_loop.run_id
    assert all(r["run_id"] == crashed_loop.run_id for r in resumed_records)

    # A run() call against the now-fully-completed checkpoint must refuse to
    # silently redo the final generation instead of resuming past the end.
    with pytest.raises(ValueError, match="already completed"):
        EvolutionLoop(
            task, RandomMutation(), RandomCrossover(), Recorder(tmp_path / "third.jsonl"), config
        ).run()


def test_evolution_loop_checkpoint_rejects_fingerprint_mismatch_by_default(tmp_path):
    task = synthetic_classification_task(seed=0)
    checkpoint_path = tmp_path / "checkpoint.json"
    config = EvolutionConfig(
        population_size=4, generations=2, lr=0.05, seeds=[0], epochs=1,
        max_wall_time_s=10.0, device="cpu", rng_seed=42, checkpoint_path=str(checkpoint_path),
    )
    # A checkpoint written for a different experiment (e.g. a different task
    # or population_size) -- constructed directly rather than by running a
    # second config to completion, since the point is to exercise the
    # fingerprint check itself, deterministically.
    mismatched_population = [
        Individual(genome, parent_ids=[], operator_applied="seed")
        for genome in init_population(random.Random(0), config.population_size, max_depth=config.max_genome_depth)
    ]
    _write_checkpoint(
        str(checkpoint_path),
        run_id="other-run-id",
        next_generation=1,
        completed=False,
        fingerprint={"population_size": 999, "task_identity": ["different_task", {}]},
        population=mismatched_population,
        rng=random.Random(0),
    )

    strict_loop = EvolutionLoop(
        task, RandomMutation(), RandomCrossover(), Recorder(tmp_path / "strict.jsonl"), config
    )
    with pytest.raises(ValueError, match="different experiment"):
        strict_loop.run()

    lenient_config = dataclasses.replace(config, checkpoint_strict=False)
    lenient_loop = EvolutionLoop(
        task, RandomMutation(), RandomCrossover(), Recorder(tmp_path / "lenient.jsonl"), lenient_config
    )
    lenient_loop.run()  # must not raise -- checkpoint_strict=False downgrades this to a warning
    assert lenient_loop.run_id == "other-run-id"
