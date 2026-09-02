import json

from optisearch.viz.run_data import build_plan, load_generations, survival_stats


def _record(
    candidate_id, generation, name, fitness, parent_ids, operator_applied, run_id="run1", task_tier="tier1", metadata=None
):
    return {
        "candidate_id": candidate_id,
        "generation": generation,
        "run_id": run_id,
        "task_tier": task_tier,
        "genome": {"name": name, "metadata": metadata or {}},
        "parent_ids": parent_ids,
        "operator_applied": operator_applied,
        "fitness_scalar": fitness,
    }


def _write_jsonl(path, records):
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _toy_run(path):
    # generation 0: three seeds from different families
    # generation 1: a=elite(p0), b=crossover(p0,p1), c=immigrant
    #   -- p2 dies (never referenced as a parent in generation 1)
    records = [
        _record("p0", 0, "adam", 0.2, [], "seed"),
        _record("p1", 0, "lion", 0.1, [], "seed"),
        _record("p2", 0, "sgd", 0.01, [], "seed"),
        _record("a", 1, "adam", 0.25, ["p0"], "elite"),
        _record("b", 1, "cross(adam,lion)", 0.3, ["p0", "p1"], "crossover"),
        _record("c", 1, "radam", 0.05, [], "immigrant"),
    ]
    _write_jsonl(path, records)
    return records


def test_load_generations_groups_and_preserves_file_order(tmp_path):
    path = tmp_path / "run.jsonl"
    _toy_run(path)

    generations = load_generations(path)

    assert len(generations) == 2
    assert [r.candidate_id for r in generations[0]] == ["p0", "p1", "p2"]
    assert [r.candidate_id for r in generations[1]] == ["a", "b", "c"]


def test_load_generations_respects_start_and_end_gen(tmp_path):
    path = tmp_path / "run.jsonl"
    _toy_run(path)

    only_gen0 = load_generations(path, start_gen=0, end_gen=0)
    assert len(only_gen0) == 1
    assert [r.candidate_id for r in only_gen0[0]] == ["p0", "p1", "p2"]


def test_build_plan_transitions_capture_crossover_death_and_immigrant(tmp_path):
    path = tmp_path / "run.jsonl"
    _toy_run(path)

    plan = build_plan(path)

    assert plan.run_id == "run1"
    assert plan.task_tier == "tier1"
    assert len(plan.transitions) == 1
    t = plan.transitions[0]

    # p0 (slot 0) x p1 (slot 1) -> b (slot 1 in generation 1)
    assert t.crossovers == [(0, 1, 1)]
    # a (slot 0) is p0's elite clone
    assert t.single_parent == [(0, 0, "elite")]
    # c has no parent -> immigrant
    assert t.immigrants == [2]
    # p2 (slot 2) never appears as a parent in generation 1 -> died
    assert t.deaths == [2]


def test_assign_colors_blends_crossover_and_inherits_single_parent(tmp_path):
    path = tmp_path / "run.jsonl"
    _toy_run(path)

    plan = build_plan(path)

    color_p0 = plan.colors["p0"]
    color_p1 = plan.colors["p1"]
    color_a = plan.colors["a"]
    color_b = plan.colors["b"]

    assert color_a == color_p0  # elite: inherits parent's color exactly
    expected_blend = tuple((x + y) / 2 for x, y in zip(color_p0, color_p1))
    assert color_b == expected_blend
    # every color channel is a valid 0..1 float
    for color in (color_p0, color_p1, color_a, color_b, plan.colors["c"]):
        assert all(0.0 <= c <= 1.0 for c in color)


def test_build_plan_on_real_run_file_does_not_raise():
    # Smoke test against a real (small) telemetry file already in the repo,
    # to catch schema drift between `telemetry/recorder.py` and this loader.
    plan = build_plan("experiments/runs/tier1_mnist.jsonl")

    assert len(plan.generations) == 5
    assert all(len(gen) == 12 for gen in plan.generations)
    assert len(plan.transitions) == 4
    assert len(plan.colors) == sum(len(gen) for gen in plan.generations)


def test_survival_stats(tmp_path):
    path = tmp_path / "run.jsonl"
    _toy_run(path)  # p0=0.2, p1=0.1, p2=0.01 (dies); max=0.2, survivors={p0, p1}

    plan = build_plan(path)

    max_fitness, min_to_survive = survival_stats(plan, 0)
    assert max_fitness == 0.2
    assert min_to_survive == 0.1  # p2 (0.01) died; p0/p1 survived by reproducing

    # last loaded generation has no outgoing transition to compute a threshold from
    max_fitness_last, min_to_survive_last = survival_stats(plan, 1)
    assert max_fitness_last == 0.3  # b's fitness
    assert min_to_survive_last is None


def test_mechanism_detects_llm_variants(tmp_path):
    path = tmp_path / "run.jsonl"
    records = [
        _record("p0", 0, "adam", 0.2, [], "seed"),
        _record("p1", 0, "lion", 0.1, [], "seed"),
        _record("a", 1, "cross(adam,lion)", 0.3, ["p0", "p1"], "crossover"),
        _record(
            "b", 1, "llm-cross(adam,lion)", 0.4, ["p0", "p1"], "crossover", metadata={"llm_crossover": {"model": "x"}}
        ),
        _record("c", 1, "llm-immigrant-0", 0.05, [], "immigrant", metadata={"llm_immigrant": {"model": "x"}}),
    ]
    _write_jsonl(path, records)

    plan = build_plan(path)
    mechanism_by_id = {r.candidate_id: r.mechanism for gen in plan.generations for r in gen}

    assert mechanism_by_id["a"] == "crossover"
    assert mechanism_by_id["b"] == "llm_crossover"
    assert mechanism_by_id["c"] == "llm_immigrant"
