"""JSONL telemetry: one line per evaluated candidate.

This is the substrate the future "experimental memory" RAG will read from
(see the ChatGPT-conversation design this project is based on) -- kept as a
flat, greppable append log for the MVP rather than a database, since no
retrieval is built yet. Swapping this for SQLite later only requires
changing this module, not any caller, because the public surface is just
`Recorder.record(dict)` / `Recorder.load() -> list[dict]`.

Record schema (each field always present; `None` where not applicable):

- candidate_id: str
- run_id: str                   (one value per `EvolutionLoop` run; the same
                                  JSONL path can accumulate records from
                                  multiple runs over time -- filter by this
                                  field, not just `generation`, before
                                  summarizing "this run"'s results, since
                                  `generation` numbering restarts at 0 every
                                  run and would otherwise silently mix runs)
- generation: int
- genome: dict                  (OptimizerGenome.to_dict())
- parent_ids: list[str]         ([] for an initial-population seed)
- operator_applied: str         ("seed" | "mutation" | "crossover")
- created_at: str               (ISO 8601)
- task_tier: str
- config_hash: str
- per_seed_metrics: list[dict]  (one entry per seed: val_acc, val_loss,
                                  epoch_to_target_loss, wall_time_to_target_s,
                                  wall_time_s, diverged, timed_out,
                                  grad_norm_stats, update_norm_stats)
- optimizer_memory_bytes: int
- num_state_tensors: int
- program_complexity: dict      (node_count, tree_depth)
- fitness_scalar: float
- pareto_rank: int | None       (non-dominated-sort rank within the
                                  candidate's own generation; 0 = Pareto
                                  front, populated every generation by
                                  `EvolutionLoop`, not just available as an
                                  unused utility)
- cache_hit: bool               (True if this candidate's metrics were reused
                                  from `EvolutionLoop`'s in-run eval cache
                                  instead of actually training -- see
                                  `loop.py::_eval_cache_key`. Elites are
                                  cloned byte-identical into the next
                                  generation, so this is at least
                                  `elite_count` per generation after the
                                  first; crossover between near-identical
                                  parents can also reproduce an
                                  already-evaluated genome once a population
                                  converges.)
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any


def new_candidate_id() -> str:
    return uuid.uuid4().hex[:12]


def build_record(
    *,
    candidate_id: str,
    run_id: str,
    generation: int,
    genome: dict,
    parent_ids: list[str],
    operator_applied: str,
    created_at: str,
    task_tier: str,
    config_hash: str,
    per_seed_metrics: list[dict],
    optimizer_memory_bytes: int,
    num_state_tensors: int,
    program_complexity: dict,
    fitness_scalar: float,
    pareto_rank: int | None = None,
    cache_hit: bool = False,
) -> dict[str, Any]:
    return {
        "candidate_id": candidate_id,
        "run_id": run_id,
        "generation": generation,
        "genome": genome,
        "parent_ids": parent_ids,
        "operator_applied": operator_applied,
        "created_at": created_at,
        "task_tier": task_tier,
        "config_hash": config_hash,
        "per_seed_metrics": per_seed_metrics,
        "optimizer_memory_bytes": optimizer_memory_bytes,
        "num_state_tensors": num_state_tensors,
        "program_complexity": program_complexity,
        "fitness_scalar": fitness_scalar,
        "pareto_rank": pareto_rank,
        "cache_hit": cache_hit,
    }


class Recorder:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, entry: dict) -> None:
        # flush + fsync each line so a crash mid-run (long searches are
        # expected to run for hours) loses at most the in-flight record,
        # never silently corrupts or drops already-"written" earlier lines
        # sitting in an OS buffer.
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def load(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]
