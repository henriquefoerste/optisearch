import dataclasses
import random

import pytest

from optisearch.evolution.crossover import RandomCrossover
from optisearch.evolution.loop import EvolutionConfig, EvolutionLoop, Individual, _write_checkpoint
from optisearch.evolution.mutation import RandomMutation
from optisearch.evolution.population import init_population
from optisearch.fitness.tasks import synthetic_classification_task
from optisearch.library import known_optimizers as lib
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


def test_dry_run_steps_is_threaded_to_every_validate_genome_call(tmp_path, monkeypatch):
    import optisearch.evolution.loop as loop_module
    import optisearch.evolution.population as population_module

    marker = 137  # distinctive value, won't collide with any real default
    seen: list[int | None] = []

    def make_recorder(real_fn):
        def wrapper(*args, **kwargs):
            seen.append(kwargs.get("dry_run_steps"))
            return real_fn(*args, **kwargs)

        return wrapper

    monkeypatch.setattr(loop_module, "validate_genome", make_recorder(loop_module.validate_genome))
    monkeypatch.setattr(population_module, "validate_genome", make_recorder(population_module.validate_genome))

    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=6,
        generations=2,
        lr=0.05,
        seeds=[0],
        epochs=1,
        max_wall_time_s=10.0,
        device="cpu",
        immigrant_count=2,
        dry_run_steps=marker,
        rng_seed=5,
    )
    loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), recorder, config)
    loop.run()

    assert seen, "expected at least one validate_genome call to be observed"
    assert all(v == marker for v in seen)


def test_eval_cache_skips_retraining_cloned_elites(tmp_path, monkeypatch):
    import optisearch.evolution.loop as loop_module

    real_evaluate = loop_module.evaluate
    call_count = 0

    def counting_evaluate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return real_evaluate(*args, **kwargs)

    monkeypatch.setattr(loop_module, "evaluate", counting_evaluate)

    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=4,
        generations=3,
        lr=0.05,
        seeds=[0],
        epochs=1,
        max_wall_time_s=10.0,
        device="cpu",
        elite_count=2,
        rng_seed=3,
    )
    loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), recorder, config)
    loop.run()

    records = recorder.load()
    by_gen: dict[int, list[dict]] = {}
    for r in records:
        by_gen.setdefault(r["generation"], []).append(r)

    # generation 0 is a fresh initial population -- nothing to reuse yet.
    assert all(r["cache_hit"] is False for r in by_gen[0])
    # every later generation's cloned elites (see `_next_generation`) are an
    # exact-genome repeat of something already evaluated -- guaranteed hits.
    for gen in (1, 2):
        assert sum(r["cache_hit"] for r in by_gen[gen]) >= config.elite_count

    # fewer real evaluate() calls than candidates recorded -- the cache is
    # actually avoiding retraining, not just labeling records after the fact.
    assert call_count < len(records)


def test_produce_offspring_never_crosses_identical_parents(tmp_path):
    # A fully converged population -- every individual the exact same
    # genome -- is the worst case this session's telemetry actually showed
    # (one signsgd variant with `occurrences=30`). With crossover_prob=1.0
    # forcing every attempt to START as a crossover attempt, every one of
    # them should still fall through to mutation instead, since there is
    # never a fingerprint-DIFFERENT parent_b to pair with.
    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=4,
        generations=1,
        lr=0.05,
        seeds=[0],
        epochs=1,
        max_wall_time_s=10.0,
        device="cpu",
        crossover_prob=1.0,
        rng_seed=11,
    )
    loop = EvolutionLoop(task, RandomMutation(), RandomCrossover(), recorder, config)

    base = lib.signsgd()
    population = [Individual(base.clone(), parent_ids=[], operator_applied="seed") for _ in range(4)]
    scored = loop._evaluate_generation(population, 0)
    scored_pairs = [(ind.genome, fit) for ind, fit in scored]
    ind_by_genome_id = {id(ind.genome): ind for ind, _ in scored}

    offspring = [loop._produce_offspring(scored, scored_pairs, ind_by_genome_id) for _ in range(20)]
    assert all(o.operator_applied != "crossover" for o in offspring)


def test_produce_offspring_rejects_a_crossover_child_identical_to_a_parent(tmp_path):
    # White-box regression test for the post-hoc clone-rejection check:
    # a crossover operator that always hands back an exact copy of parent A
    # (standing in for RandomCrossover's own same-topology escape hatch
    # missing a case, or an LLM operator reproducing a parent verbatim)
    # must never have its output accepted as a real "crossover" result --
    # `_produce_offspring` should retry instead every single time.
    class AlwaysCloneParentA:
        def crossover(self, a, b, rng, context=None):
            return a.clone()

    task = synthetic_classification_task(seed=0)
    recorder = Recorder(tmp_path / "telemetry.jsonl")
    config = EvolutionConfig(
        population_size=4,
        generations=1,
        lr=0.05,
        seeds=[0],
        epochs=1,
        max_wall_time_s=10.0,
        device="cpu",
        crossover_prob=1.0,
        max_operator_attempts=5,
        rng_seed=13,
    )
    loop = EvolutionLoop(task, RandomMutation(), AlwaysCloneParentA(), recorder, config)

    population = [
        Individual(lib.adam(), parent_ids=[], operator_applied="seed"),
        Individual(lib.lion(), parent_ids=[], operator_applied="seed"),
        Individual(lib.adam(), parent_ids=[], operator_applied="seed"),
        Individual(lib.lion(), parent_ids=[], operator_applied="seed"),
    ]
    scored = loop._evaluate_generation(population, 0)
    scored_pairs = [(ind.genome, fit) for ind, fit in scored]
    ind_by_genome_id = {id(ind.genome): ind for ind, _ in scored}

    offspring = [loop._produce_offspring(scored, scored_pairs, ind_by_genome_id) for _ in range(20)]
    assert all(o.operator_applied != "crossover" for o in offspring)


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
