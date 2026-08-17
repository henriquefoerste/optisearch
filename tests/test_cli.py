import json
import re
from pathlib import Path

import pytest
import yaml

from optisearch import cli
from optisearch.telemetry.recorder import Recorder


def test_run_end_to_end_with_synthetic_task(tmp_path, capsys):
    telemetry_path = tmp_path / "run.jsonl"
    config = {
        "task": {"type": "synthetic", "kwargs": {"seed": 0}},
        "evolution": {
            "population_size": 4,
            "generations": 2,
            "lr": 0.05,
            "seeds": [0],
            "epochs": 1,
            "max_wall_time_s": 10.0,
            "device": "cpu",
            "rng_seed": 1,
        },
        "telemetry": {"path": str(telemetry_path)},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    cli.run(str(config_path))

    records = Recorder(telemetry_path).load()
    assert len(records) == 4 * 2
    out = capsys.readouterr().out
    assert "Done." in out
    assert "Best fitness" in out

    meta_path = Path(f"{telemetry_path}.meta.{records[0]['run_id']}.json")
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["run_id"] == records[0]["run_id"]
    assert "torch_version" in meta and "hostname" in meta


def test_reusing_telemetry_path_gives_each_run_its_own_meta_sidecar(tmp_path, capsys):
    # Regression test: a fixed `<telemetry_path>.meta.json` name would let a
    # second run silently overwrite the first run's provenance sidecar.
    telemetry_path = tmp_path / "run.jsonl"
    config = {
        "task": {"type": "synthetic", "kwargs": {"seed": 0}},
        "evolution": {
            "population_size": 4, "generations": 1, "lr": 0.05, "seeds": [0], "epochs": 1,
            "max_wall_time_s": 10.0, "device": "cpu", "rng_seed": 1,
        },
        "telemetry": {"path": str(telemetry_path)},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    cli.run(str(config_path))
    capsys.readouterr()
    config["evolution"]["rng_seed"] = 2
    config_path.write_text(yaml.safe_dump(config))
    cli.run(str(config_path))
    capsys.readouterr()

    meta_files = sorted(tmp_path.glob("run.jsonl.meta.*.json"))
    assert len(meta_files) == 2
    run_ids_in_meta = {json.loads(p.read_text())["run_id"] for p in meta_files}
    run_ids_in_telemetry = {r["run_id"] for r in Recorder(telemetry_path).load()}
    assert run_ids_in_meta == run_ids_in_telemetry


def test_reusing_telemetry_path_with_legacy_records_missing_run_id_does_not_crash(tmp_path, capsys):
    # Regression test: records written before `run_id` existed in the schema
    # must not raise KeyError when the same telemetry path is reused.
    telemetry_path = tmp_path / "run.jsonl"
    recorder = Recorder(telemetry_path)
    recorder.record(
        {
            "candidate_id": "legacy0000001",
            "generation": 0,
            "genome": {"name": "legacy_adam"},
            "parent_ids": [],
            "operator_applied": "seed",
            "created_at": "2026-01-01T00:00:00Z",
            "task_tier": "tier1",
            "config_hash": "legacy",
            "per_seed_metrics": [],
            "optimizer_memory_bytes": 0,
            "num_state_tensors": 0,
            "program_complexity": {"node_count": 0, "tree_depth": 0},
            "fitness_scalar": 999.0,  # would win a naive unfiltered max()
        }
    )

    config = {
        "task": {"type": "synthetic", "kwargs": {"seed": 0}},
        "evolution": {
            "population_size": 4, "generations": 1, "lr": 0.05, "seeds": [0], "epochs": 1,
            "max_wall_time_s": 10.0, "device": "cpu", "rng_seed": 1,
        },
        "telemetry": {"path": str(telemetry_path)},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    cli.run(str(config_path))  # must not raise KeyError

    out = capsys.readouterr().out
    match = re.search(r"Best fitness this run: (-?[\d.]+|-?inf)", out)
    assert match is not None
    assert float(match.group(1)) != 999.0


def test_best_fitness_uses_only_current_run_records_when_path_is_reused(tmp_path, capsys):
    # Regression test: reusing the same telemetry path across two `cli.run()`
    # calls must not let the second run's "Best fitness this run" line pick
    # up a record from the first run -- see cli.run()'s run_id filtering.
    telemetry_path = tmp_path / "run.jsonl"
    base_config = {
        "task": {"type": "synthetic", "kwargs": {"seed": 0}},
        "evolution": {
            "population_size": 4,
            "generations": 2,
            "lr": 0.05,
            "seeds": [0],
            "epochs": 1,
            "max_wall_time_s": 10.0,
            "device": "cpu",
            "rng_seed": 1,
        },
        "telemetry": {"path": str(telemetry_path)},
    }
    config_path = tmp_path / "config.yaml"

    config_path.write_text(yaml.safe_dump(base_config))
    cli.run(str(config_path))
    capsys.readouterr()
    first_run_ids = {r["run_id"] for r in Recorder(telemetry_path).load()}

    base_config["evolution"]["rng_seed"] = 99
    config_path.write_text(yaml.safe_dump(base_config))
    cli.run(str(config_path))
    out = capsys.readouterr().out

    match = re.search(r"Best fitness this run: (-?[\d.]+|-?inf)", out)
    assert match is not None
    printed_best = float(match.group(1))

    all_records = Recorder(telemetry_path).load()
    second_run_records = [r for r in all_records if r["run_id"] not in first_run_ids]
    assert second_run_records  # the second run's records are distinguishable at all
    last_gen = max(r["generation"] for r in second_run_records)
    expected_best = max(r["fitness_scalar"] for r in second_run_records if r["generation"] == last_gen)
    assert printed_best == pytest.approx(expected_best, abs=1e-4)
