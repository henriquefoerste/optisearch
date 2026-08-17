"""Human-readable summary of a telemetry JSONL run: best fitness per
generation, top-N ranked candidates, and per-generation genome diversity.

    python -m optisearch.report experiments/runs/tier1_mnist.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from optisearch.telemetry.recorder import Recorder


def _mean_val_acc(record: dict) -> float:
    accs = [s["val_acc"] for s in record["per_seed_metrics"]]
    return sum(accs) / len(accs) if accs else float("nan")


def _filter_run(records: list[dict], run_id: str | None) -> list[dict]:
    if run_id is None:
        return records
    return [r for r in records if r.get("run_id") == run_id]


def summarize(path: str, top: int = 10, run_id: str | None = None) -> str:
    records = _filter_run(Recorder(path).load(), run_id)
    if not records:
        suffix = f" for run_id={run_id!r}" if run_id else ""
        return f"No records in {path}{suffix}"

    by_gen: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_gen[r["generation"]].append(r)

    lines = [f"{len(records)} candidates across {len(by_gen)} generations", ""]

    lines.append("Best fitness per generation:")
    for gen in sorted(by_gen):
        gen_records = by_gen[gen]
        best = max(gen_records, key=lambda r: r["fitness_scalar"])
        fits = [r["fitness_scalar"] for r in gen_records]
        # `diverged` (NaN/Inf) and `timed_out` (numerically fine but slow)
        # are distinct failure modes -- see fitness/evaluator.py -- reported
        # separately so a run full of slow-but-stable candidates doesn't
        # read the same as one full of numerically broken ones.
        diverged = sum(1 for r in gen_records if any(s["diverged"] for s in r["per_seed_metrics"]))
        timed_out = sum(1 for r in gen_records if any(s.get("timed_out") for s in r["per_seed_metrics"]))
        lines.append(
            f"  gen {gen}: best={best['fitness_scalar']:.4f} ({best['genome']['name']}, "
            f"{best['operator_applied']})  mean={sum(fits) / len(fits):.4f}  "
            f"diverged={diverged}/{len(gen_records)}  timed_out={timed_out}/{len(gen_records)}"
        )

    lines.append("")
    lines.append(f"Top {top} candidates overall:")
    ranked = sorted(records, key=lambda r: r["fitness_scalar"], reverse=True)
    for r in ranked[:top]:
        lines.append(
            f"  fit={r['fitness_scalar']:.4f}  acc={_mean_val_acc(r):.3f}  gen={r['generation']}  "
            f"nodes={r['program_complexity']['node_count']}  {r['genome']['name']}  ({r['candidate_id']})"
        )

    lines.append("")
    lines.append("Genome family counts per generation:")
    for gen in sorted(by_gen):
        counts = Counter(r["genome"]["name"] for r in by_gen[gen])
        lines.append(f"  gen {gen}: {dict(counts)}")

    return "\n".join(lines)


def _genome_fingerprint(genome: dict) -> str:
    """Structural identity: same primitive tree + hyperparameters + flags,
    ignoring `name` (cosmetic -- elitism/mutation/crossover can carry the
    exact same genome across many generations under different-looking
    lineage labels) and `metadata`. Two records with the same fingerprint
    are the same individual, however different their `name`/`candidate_id`."""
    fields = {k: v for k, v in genome.items() if k not in ("name", "metadata")}
    return json.dumps(fields, sort_keys=True)


def summarize_unique(path: str, top: int = 10, run_id: str | None = None) -> str:
    """Like `summarize`, but deduplicated to distinct genomes: a genome
    that dominates the population via elitism appears once per generation
    in the raw telemetry, which crowds a plain top-N ranking with N copies
    of the same individual instead of N different ones."""
    records = _filter_run(Recorder(path).load(), run_id)
    if not records:
        suffix = f" for run_id={run_id!r}" if run_id else ""
        return f"No records in {path}{suffix}"

    best_by_fp: dict[str, dict] = {}
    occurrences: dict[str, int] = {}
    first_gen: dict[str, int] = {}
    for r in records:
        fp = _genome_fingerprint(r["genome"])
        occurrences[fp] = occurrences.get(fp, 0) + 1
        first_gen[fp] = min(first_gen.get(fp, r["generation"]), r["generation"])
        if fp not in best_by_fp or r["fitness_scalar"] > best_by_fp[fp]["fitness_scalar"]:
            best_by_fp[fp] = r

    ranked = sorted(best_by_fp.items(), key=lambda kv: kv[1]["fitness_scalar"], reverse=True)

    lines = [
        f"{len(records)} candidates -> {len(best_by_fp)} structurally distinct genomes",
        "",
        f"Top {top} distinct genomes by fitness:",
    ]
    for fp, r in ranked[:top]:
        genome = r["genome"]
        lines.append(
            f"\n  fit={r['fitness_scalar']:.4f}  acc={_mean_val_acc(r):.3f}  "
            f"first_gen={first_gen[fp]}  occurrences={occurrences[fp]}  "
            f"nodes={r['program_complexity']['node_count']}  depth={r['program_complexity']['tree_depth']}"
        )
        lines.append(f"    hyperparams: {genome['hyperparams']}")
        lines.append(
            f"    weight_decay_mode={genome['weight_decay_mode']}  cautious={genome['cautious']}  "
            f"orthogonalize_grad={genome['orthogonalize_grad']}  lars_trust_ratio={genome['lars_trust_ratio']}"
        )
        lines.append(f"    direction_expr: {json.dumps(genome['direction_expr'])}")
        lines.append(f"    scale_expr:     {json.dumps(genome['scale_expr'])}")
        lines.append(f"    state_defs:     {json.dumps(genome['state_defs'])}")

    return "\n".join(lines)


def best_record(path: str, run_id: str | None = None) -> dict:
    records = _filter_run(Recorder(path).load(), run_id)
    return max(records, key=lambda r: r["fitness_scalar"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an optisearch telemetry JSONL run")
    parser.add_argument("path", help="Path to a telemetry .jsonl file")
    parser.add_argument("--top", type=int, default=10, help="How many ranked candidates to list")
    parser.add_argument(
        "--dump-best", action="store_true", help="Print the best candidate's genome as JSON and exit"
    )
    parser.add_argument(
        "--unique",
        action="store_true",
        help="Rank distinct genomes (deduplicated by structure+hyperparameters) instead of raw "
        "candidate rows, which are dominated by copies of the same elite individual",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Restrict the summary to one run_id, since a telemetry path can accumulate "
        "records from multiple runs over time",
    )
    args = parser.parse_args()

    if args.dump_best:
        print(json.dumps(best_record(args.path, run_id=args.run_id)["genome"], indent=2))
        return

    if args.unique:
        print(summarize_unique(args.path, top=args.top, run_id=args.run_id))
        return

    print(summarize(args.path, top=args.top, run_id=args.run_id))


if __name__ == "__main__":
    main()
