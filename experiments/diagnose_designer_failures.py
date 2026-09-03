"""Re-runs every "designer_failed" hypothesis from experiments/runs/agent_tuning_log.jsonl
against the CURRENT Designer prompt/schema for a fresh parse+validate diagnosis. Not part
of the production package -- a throwaway driver script kept for reproducibility; run from
the repo root (`python experiments/diagnose_designer_failures.py`).

Uses the same structured-output (schema-constrained) request DesignerAgent.design() makes
in production -- see optisearch/evolution/agents.py -- so a PARSE_FAIL here reflects the
same code path a real run would hit, not the older unconstrained prose+fence format.
"""
import json
import os
import sys

# `python path/to/script.py` sets sys.path[0] to the script's OWN directory,
# not the CWD -- insert the repo root so `optisearch` resolves to THIS
# checkout regardless of which worktree it's run from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optisearch.dsl.genome import OptimizerGenome  # noqa: E402
from optisearch.dsl.validate import validate_genome  # noqa: E402
from optisearch.evolution.llm_backend import backend_from_env  # noqa: E402
from optisearch.evolution.llm_prompt import build_designer_prompt, genome_json_schema  # noqa: E402

with open("experiments/runs/agent_tuning_log.jsonl") as f:
    recs = [json.loads(line) for line in f]
failed = [r for r in recs if r["stage_reached"] == "designer_failed"]

backend = backend_from_env()
schema = genome_json_schema()
for r in failed:
    hyp = r["theorist_hypothesis"]
    prompt = build_designer_prompt(hyp, 6)
    raw = backend.generate(prompt, schema=schema)
    try:
        data = json.loads(raw)
        genome = OptimizerGenome.from_dict(data["genome"])
        result = validate_genome(genome, max_depth=6, lr=0.001, dry_run_steps=10)
        print(f"cycle {r['cycle_index']}: PARSE_OK, validate={result.valid} reason={result.reason}")
    except Exception as exc:  # noqa: BLE001
        print(f"cycle {r['cycle_index']}: PARSE_FAIL {type(exc).__name__}: {exc}")
