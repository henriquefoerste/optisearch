"""Did the canonical-eval-cache safety net (and admission-time canonical
dedup) actually fire on a given run?

`cache_hit` in the telemetry conflates two different things: a normal
exact-fingerprint eval-cache hit, and the narrower canonical-fingerprint
safety net (`EvolutionLoop._canonical_eval_cache`, see
`dsl/canonicalize.py`). This splits them apart by recomputing both
fingerprints from each record's stored genome, and separately checks
whether any two ADMITTED (i.e. present in this file) candidates share a
canonical fingerprint without sharing an exact one -- which should only
ever happen for a same-generation coincidence, since `_is_duplicate`
rejects canonical repeats at admission for everything after gen 0.

    python scripts/check_dedup_stats.py experiments/runs/<run>.jsonl
"""

from __future__ import annotations

import argparse
import sys

from optisearch.dsl.canonicalize import canonical_fingerprint
from optisearch.dsl.genome import OptimizerGenome
from optisearch.telemetry.recorder import Recorder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    args = parser.parse_args()

    records = Recorder(args.path).load()

    seen_exact: set[str] = set()
    seen_canonical: dict[str, str] = {}  # canonical fp -> first candidate_id that had it
    exact_cache_hits = 0
    canonical_only_hits = 0
    canonical_collisions_without_exact_match: list[tuple[str, str]] = []

    for r in records:
        genome = OptimizerGenome.from_dict(r["genome"])
        exact_fp = genome.fingerprint()
        canon_fp = canonical_fingerprint(genome)
        cache_hit = r.get("cache_hit", False)

        if cache_hit:
            if exact_fp in seen_exact:
                exact_cache_hits += 1
            else:
                canonical_only_hits += 1

        if canon_fp in seen_canonical and exact_fp not in seen_exact:
            canonical_collisions_without_exact_match.append((seen_canonical[canon_fp], r["candidate_id"]))

        seen_exact.add(exact_fp)
        seen_canonical.setdefault(canon_fp, r["candidate_id"])

    print(f"{len(records)} records")
    print(f"cache_hit=True total: {exact_cache_hits + canonical_only_hits}")
    print(f"  exact-fingerprint cache hits (normal eval cache): {exact_cache_hits}")
    print(f"  canonical-only cache hits (the safety net actually firing): {canonical_only_hits}")
    print(
        f"admitted pairs sharing a canonical fp but NOT an exact fp: "
        f"{len(canonical_collisions_without_exact_match)}"
    )
    if canonical_collisions_without_exact_match:
        print("  (expected only for same-generation gen-0-style coincidences; inspect these ids:)")
        for a, b in canonical_collisions_without_exact_match[:10]:
            print(f"   {a}  <->  {b}")


if __name__ == "__main__":
    sys.exit(main())
