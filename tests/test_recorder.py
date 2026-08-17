from optisearch.library import known_optimizers as lib
from optisearch.telemetry.recorder import Recorder, build_record, new_candidate_id


def test_record_and_load_round_trip(tmp_path):
    path = tmp_path / "telemetry" / "run.jsonl"
    recorder = Recorder(path)
    assert path.parent.exists()

    genome = lib.adam()
    entry = build_record(
        candidate_id=new_candidate_id(),
        run_id="run-abc",
        generation=0,
        genome=genome.to_dict(),
        parent_ids=[],
        operator_applied="seed",
        created_at="2026-08-15T00:00:00Z",
        task_tier="tier1_mnist",
        config_hash="abc123",
        per_seed_metrics=[{"seed": 0, "val_acc": 0.9, "diverged": False}],
        optimizer_memory_bytes=1024,
        num_state_tensors=2,
        program_complexity={"node_count": 5, "tree_depth": 3},
        fitness_scalar=0.9,
    )
    recorder.record(entry)
    recorder.record({**entry, "candidate_id": new_candidate_id(), "generation": 1})

    loaded = recorder.load()
    assert len(loaded) == 2
    assert loaded[0]["task_tier"] == "tier1_mnist"
    assert loaded[0]["genome"]["name"] == "adam"
    assert loaded[1]["generation"] == 1


def test_load_missing_file_returns_empty_list(tmp_path):
    recorder = Recorder(tmp_path / "does_not_exist.jsonl")
    assert recorder.load() == []


def test_candidate_ids_are_unique():
    ids = {new_candidate_id() for _ in range(100)}
    assert len(ids) == 100
