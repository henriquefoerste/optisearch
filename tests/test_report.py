from optisearch.report import best_record, summarize, summarize_unique
from optisearch.telemetry.recorder import Recorder, build_record, new_candidate_id


def _fake_genome(name, hyperparams=None):
    return {
        "name": name,
        "state_defs": {},
        "direction_expr": {"type": "Sign", "x": {"type": "Grad"}},
        "scale_expr": {"type": "Const", "key": "one"},
        "hyperparams": hyperparams or {"one": 1.0},
        "weight_decay_mode": "none",
        "cautious": False,
        "orthogonalize_grad": False,
        "lars_trust_ratio": False,
        "metadata": {},
    }


def _fake_record(
    generation, name, fitness, val_acc=0.5, node_count=5, diverged=False, genome=None, run_id="run-1"
):
    return build_record(
        candidate_id=new_candidate_id(),
        run_id=run_id,
        generation=generation,
        genome=genome or _fake_genome(name),
        parent_ids=[],
        operator_applied="seed",
        created_at="2026-08-16T00:00:00Z",
        task_tier="tier1_test",
        config_hash="abc",
        per_seed_metrics=[{"seed": 0, "val_acc": val_acc, "diverged": diverged, "timed_out": False}],
        optimizer_memory_bytes=1024,
        num_state_tensors=1,
        program_complexity={"node_count": node_count, "tree_depth": 2},
        fitness_scalar=fitness,
    )


def _make_run(tmp_path):
    path = tmp_path / "run.jsonl"
    recorder = Recorder(path)
    recorder.record(_fake_record(0, "adam", 0.5, val_acc=0.7))
    recorder.record(_fake_record(0, "lion", 0.8, val_acc=0.9))
    recorder.record(_fake_record(1, "lion", 0.9, val_acc=0.95))
    recorder.record(_fake_record(1, "sgdw", -10.0, val_acc=0.0, diverged=True))
    return path


def test_summarize_contains_best_per_generation_and_ranking(tmp_path):
    path = _make_run(tmp_path)
    out = summarize(str(path), top=5)
    assert "4 candidates across 2 generations" in out
    assert "gen 0: best=0.8000 (lion, seed)" in out
    assert "gen 1: best=0.9000 (lion, seed)" in out
    assert "diverged=1/2" in out
    assert "lion" in out and "adam" in out


def test_best_record_returns_highest_fitness(tmp_path):
    path = _make_run(tmp_path)
    best = best_record(str(path))
    assert best["fitness_scalar"] == 0.9
    assert best["genome"]["name"] == "lion"


def test_summarize_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    out = summarize(str(path))
    assert "No records" in out


def test_summarize_unique_deduplicates_by_structure_not_name(tmp_path):
    path = tmp_path / "run.jsonl"
    recorder = Recorder(path)
    dominant = _fake_genome("lion", hyperparams={"beta": 0.9})
    # Same structure/hyperparams, different cosmetic name -- elitism carrying
    # a genome forward, or a crossover that happened to reproduce it exactly,
    # both relabel `name` without changing what the genome actually does.
    dominant_relabeled = {**dominant, "name": "cross(lion,lion)"}
    variant = _fake_genome("lion", hyperparams={"beta": 0.5})

    recorder.record(_fake_record(0, "lion", 0.7, genome=dominant))
    recorder.record(_fake_record(1, "lion", 0.9, genome=dominant_relabeled))
    recorder.record(_fake_record(2, "lion", 0.9, genome=dominant))
    recorder.record(_fake_record(0, "lion", 0.6, genome=variant))

    out = summarize_unique(str(path), top=5)
    assert "4 candidates -> 2 structurally distinct genomes" in out
    assert "fit=0.9000" in out
    assert "occurrences=3" in out
    assert "first_gen=0" in out
    assert "'beta': 0.9" in out
    assert "'beta': 0.5" in out


def test_summarize_unique_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"
    out = summarize_unique(str(path))
    assert "No records" in out


def test_summarize_run_id_filters_to_one_run(tmp_path):
    path = tmp_path / "run.jsonl"
    recorder = Recorder(path)
    recorder.record(_fake_record(0, "adam", 0.1, run_id="run-a"))
    recorder.record(_fake_record(0, "lion", 0.9, run_id="run-b"))

    out = summarize(str(path), run_id="run-a")
    assert "1 candidates across 1 generations" in out
    assert "adam" in out
    assert "lion" not in out

    best = best_record(str(path), run_id="run-b")
    assert best["genome"]["name"] == "lion"
