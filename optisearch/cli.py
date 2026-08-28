"""Thin entrypoint: `python -m optisearch.cli --config <path.yaml>`.

Loads a YAML config, resolves the mutation/crossover operator classes from
dotted import paths (so a future `LLMMutationOperator` is just a different
string in the YAML, not a code change here), builds an `EvolutionLoop`, and
runs it.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from optisearch.evolution.loop import EvolutionConfig, EvolutionLoop
from optisearch.fitness.objective import ObjectiveWeights
from optisearch.fitness.tasks import TASK_FACTORIES
from optisearch.telemetry.recorder import Recorder

_DEFAULT_MUTATION = "optisearch.evolution.mutation:RandomMutation"
_DEFAULT_CROSSOVER = "optisearch.evolution.crossover:RandomCrossover"
_DEFAULT_IMMIGRANT = "optisearch.evolution.immigrant:RandomImmigrantGenerator"


def _resolve_operator(dotted_path: str):
    module_path, _, class_name = dotted_path.partition(":")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)()


def _build_task(cfg: dict):
    task_cfg = cfg["task"]
    factory = TASK_FACTORIES[task_cfg["type"]]
    return factory(**task_cfg.get("kwargs", {}))


def _config_hash(raw_text: str) -> str:
    return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:12]


def _write_run_meta(
    telemetry_path: str,
    *,
    run_id: str,
    config_hash: str,
    config: dict,
    started_at: str,
    finished_at: str,
    duration_s: float,
) -> Path:
    """Environment/provenance sidecar, one per run: what code/config/hardware
    produced these records, for reproducing or debugging a run after the
    fact -- none of this is otherwise captured anywhere (not in the JSONL,
    which is per-candidate, and not in git since this repo may not even be a
    git checkout). Named `<telemetry_path>.meta.<run_id>.json` -- keyed by
    run_id, not a single fixed `<telemetry_path>.meta.json` -- because a
    telemetry path is expected to accumulate records from multiple runs over
    time (see `run_id` filtering below); a fixed name would let each new run
    silently overwrite the previous run's provenance."""
    meta = {
        "run_id": run_id,
        "config_hash": config_hash,
        "config": config,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_s": duration_s,
        "python_version": sys.version,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    meta_path = Path(f"{telemetry_path}.meta.{run_id}.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta_path


def run(config_path: str) -> None:
    raw_text = Path(config_path).read_text()
    cfg = yaml.safe_load(raw_text)

    task = _build_task(cfg)

    evo_cfg = dict(cfg.get("evolution", {}))
    evo_cfg["config_hash"] = _config_hash(raw_text)
    if "fitness_weights" in cfg:
        evo_cfg["weights"] = ObjectiveWeights(**cfg["fitness_weights"])
    config = EvolutionConfig(**evo_cfg)

    operators_cfg = cfg.get("operators", {})
    mutation_op = _resolve_operator(operators_cfg.get("mutation", _DEFAULT_MUTATION))
    crossover_op = _resolve_operator(operators_cfg.get("crossover", _DEFAULT_CROSSOVER))
    immigrant_op = _resolve_operator(operators_cfg.get("immigrant", _DEFAULT_IMMIGRANT))

    telemetry_path = cfg.get("telemetry", {}).get("path", "experiments/runs/run.jsonl")
    recorder = Recorder(telemetry_path)

    task_spec = (cfg["task"]["type"], cfg["task"].get("kwargs", {}))
    loop = EvolutionLoop(
        task, mutation_op, crossover_op, recorder, config, task_spec=task_spec, immigrant_op=immigrant_op
    )

    started_at = datetime.now(timezone.utc).isoformat()
    start_perf = time.perf_counter()
    final_population = loop.run()
    duration_s = time.perf_counter() - start_perf
    finished_at = datetime.now(timezone.utc).isoformat()

    meta_path = _write_run_meta(
        telemetry_path,
        run_id=loop.run_id,
        config_hash=config.config_hash,
        config=cfg,
        started_at=started_at,
        finished_at=finished_at,
        duration_s=duration_s,
    )

    # Filter to THIS run's records: `telemetry_path` may already contain
    # records from earlier runs (generation numbering alone restarts at 0
    # every run and can't disambiguate), so summarizing over the whole file
    # would silently blend "this run"'s reported best with a stale one.
    # `.get(...)`, not `[...]`: records written before `run_id` existed in
    # the schema don't have the key at all, and reusing an old telemetry
    # path (exactly the scenario this filtering is meant to make safe)
    # would otherwise raise KeyError instead of just excluding them.
    records = [r for r in recorder.load() if r.get("run_id") == loop.run_id]
    last_gen = max(r["generation"] for r in records)
    best_record = max((r for r in records if r["generation"] == last_gen), key=lambda r: r["fitness_scalar"])

    print(f"Done. {len(final_population)} candidates in final population (generation {last_gen}).")
    print(f"Best fitness this run: {best_record['fitness_scalar']:.4f} (genome={best_record['genome']['name']!r})")
    print(f"Telemetry written to {telemetry_path}")
    print(f"Run metadata written to {meta_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an optimizer-discovery evolutionary search")
    parser.add_argument("--config", required=True, help="Path to a YAML experiment config")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
