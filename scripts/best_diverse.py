"""Best structurally-distinct optimizer architectures across a telemetry
JSONL's ENTIRE generation history (not just the current/last generation).

Unlike `python -m optisearch.report --unique`, which fingerprints a genome
INCLUDING its hyperparameter values, this dedups on tree STRUCTURE ONLY --
direction_expr, scale_expr, state_defs, weight_decay_mode, cautious,
orthogonalize_grad, lars_trust_ratio. `Const`/`BiasCorrect`/etc reference a
hyperparameter by KEY NAME, not by value (see dsl/nodes.py), so the tree
JSON itself is already value-independent: two genomes with the identical
tree and different `beta2` values are the SAME architecture with different
tuning, not two different optimizers. `--unique`'s hyperparameter-inclusive
fingerprint means a run dominated by one family that keeps getting
hyperparameter-mutated (the most common mutation kind, see
evolution/mutation.py's RandomMutation._WEIGHTS) reports hundreds of
"distinct genomes" that are actually all the same idea.

    python scripts/best_diverse.py experiments/runs/<run>.jsonl --top 15
"""

from __future__ import annotations

import argparse
import json

from optisearch.telemetry.recorder import Recorder

_STRUCTURAL_FIELDS = (
    "direction_expr",
    "scale_expr",
    "state_defs",
    "weight_decay_mode",
    "cautious",
    "orthogonalize_grad",
    "lars_trust_ratio",
)


def structural_fingerprint(genome: dict) -> str:
    fields = {k: genome[k] for k in _STRUCTURAL_FIELDS}
    return json.dumps(fields, sort_keys=True)


def best_diverse(path: str, top: int = 15, run_id: str | None = None) -> list[dict]:
    """One entry per structurally distinct architecture seen anywhere in the
    file's generation history (gen 0 through the last one recorded so far --
    this is safe to run against an in-progress run), each the best-fitness
    instance of that architecture, ranked by fitness descending. Each
    returned record carries two extra keys: `_occurrences` (how many
    candidates across all generations share this architecture) and
    `_first_gen` (the earliest generation it appeared in)."""
    records = Recorder(path).load()
    if run_id is not None:
        records = [r for r in records if r.get("run_id") == run_id]

    best_by_fp: dict[str, dict] = {}
    occurrences: dict[str, int] = {}
    first_gen: dict[str, int] = {}
    for r in records:
        fp = structural_fingerprint(r["genome"])
        occurrences[fp] = occurrences.get(fp, 0) + 1
        first_gen[fp] = min(first_gen.get(fp, r["generation"]), r["generation"])
        if fp not in best_by_fp or r["fitness_scalar"] > best_by_fp[fp]["fitness_scalar"]:
            best_by_fp[fp] = r

    ranked = sorted(best_by_fp.items(), key=lambda kv: kv[1]["fitness_scalar"], reverse=True)
    return [{**r, "_occurrences": occurrences[fp], "_first_gen": first_gen[fp]} for fp, r in ranked[:top]]


def _format(records: list[dict], path: str, total_candidates: int, total_architectures: int) -> str:
    if not records:
        return f"No records in {path}"
    lines = [
        f"{total_candidates} candidates -> {total_architectures} structurally distinct ARCHITECTURES "
        "(hyperparameter values ignored)",
        "",
        f"Top {len(records)} by fitness:",
        "",
    ]
    for r in records:
        g = r["genome"]
        lines.append(
            f"fit={r['fitness_scalar']:.4f}  first_gen={r['_first_gen']}  "
            f"occurrences={r['_occurrences']}  nodes={r['program_complexity']['node_count']}  "
            f"name={g['name']!r}"
        )
        lines.append(
            f"  wd_mode={g['weight_decay_mode']}  cautious={g['cautious']}  "
            f"orthograd={g['orthogonalize_grad']}  lars={g['lars_trust_ratio']}"
        )
        lines.append(f"  direction: {json.dumps(g['direction_expr'])}")
        lines.append(f"  scale:     {json.dumps(g['scale_expr'])}")
        lines.append(f"  state:     {json.dumps(g['state_defs'])}")
        lines.append(f"  hyperparams (best instance): {g['hyperparams']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Best structurally distinct optimizer architectures across a telemetry JSONL's full history"
    )
    parser.add_argument("path", help="Path to a telemetry .jsonl file (safe to point at an in-progress run)")
    parser.add_argument("--top", type=int, default=15, help="How many distinct architectures to show")
    parser.add_argument(
        "--run-id", default=None, help="Restrict to one run_id, if the file has records from multiple runs"
    )
    args = parser.parse_args()

    all_records = Recorder(args.path).load()
    if args.run_id is not None:
        all_records = [r for r in all_records if r.get("run_id") == args.run_id]
    total_architectures = len({structural_fingerprint(r["genome"]) for r in all_records})

    results = best_diverse(args.path, top=args.top, run_id=args.run_id)
    print(_format(results, args.path, len(all_records), total_architectures))


if __name__ == "__main__":
    main()
