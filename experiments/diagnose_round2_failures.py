"""Round 3, Part 1: precise diagnosis of the 5 designer_failed cycles from Round 2's
post-correction batch (cycle_index 113, 117, 118, 120, 123) that were never individually
classified. Re-runs each exact logged hypothesis through the CURRENT DesignerAgent
(structured output + numeric-key auto-repair, the real production path) both as a single
fresh attempt (for precise failure classification) and through the full 3-attempt budget
(to see if it's pure sampling variance). Not part of the production package.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optisearch.dsl.genome import OptimizerGenome  # noqa: E402
from optisearch.dsl.validate import validate_genome  # noqa: E402
from optisearch.evolution.agents import DesignerAgent  # noqa: E402
from optisearch.evolution.llm_backend import backend_from_env  # noqa: E402
from optisearch.evolution.llm_prompt import build_designer_prompt, genome_json_schema  # noqa: E402

TARGET_CYCLES = {113, 117, 118, 120, 123}

with open("experiments/runs/agent_tuning_log.jsonl") as f:
    recs = [json.loads(line) for line in f]
targets = [r for r in recs if r["cycle_index"] in TARGET_CYCLES]
print(f"Found {len(targets)} target records: {sorted(r['cycle_index'] for r in targets)}\n")

backend = backend_from_env()
schema = genome_json_schema()
designer = DesignerAgent(backend)

for r in targets:
    idx = r["cycle_index"]
    hyp = r["theorist_hypothesis"]
    print(f"=== cycle {idx} ===")
    print(
        "hypothesis NAME line:",
        next((line for line in hyp.splitlines() if "NAME" in line.upper()), "?")[:100],
    )

    # Single fresh attempt, precise classification
    prompt = build_designer_prompt(hyp, 6)
    raw = backend.generate(prompt, schema=schema)
    try:
        data = json.loads(raw)
        try:
            genome = OptimizerGenome.from_dict(data["genome"])
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            print(f"  single-attempt: SCHEMA_MISMATCH {type(exc).__name__}: {exc}")
            print(f"  raw genome dict: {json.dumps(data.get('genome'), indent=2)[:600]}")
            genome = None
        if genome is not None:
            result = validate_genome(genome, max_depth=6, lr=0.001, dry_run_steps=10)
            print(f"  single-attempt: PARSE_OK, validate={result.valid} reason={result.reason}")
            if not result.valid:
                print(f"  genome dict: {json.dumps(genome.to_dict(), indent=2)[:800]}")
    except json.JSONDecodeError as exc:
        print(f"  single-attempt: JSON_DECODE_FAIL {exc}")
        print(f"  raw (first 400 chars): {raw[:400]!r}")

    # Full production retry budget (max_attempts=3)
    full = designer.design(hyp, max_depth=6, lr=0.001, dry_run_steps=10, max_attempts=3)
    print(f"  full 3-attempt budget: {'SUCCEEDS' if full is not None else 'STILL FAILS'}")
    print()
