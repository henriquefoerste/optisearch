import json
import sys

sys.path.insert(0, "/mnt/data/optisearch/.claude/worktrees/agent-af5d422e08547804b")
from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.validate import validate_genome
from optisearch.evolution.llm_backend import backend_from_env
from optisearch.evolution.llm_prompt import build_designer_prompt, split_rationale_and_json

recs = [json.loads(l) for l in open("experiments/runs/agent_tuning_log.jsonl")]
failed = [r for r in recs if r["stage_reached"] == "designer_failed"]

backend = backend_from_env()
for r in failed:
    hyp = r["theorist_hypothesis"]
    prompt = build_designer_prompt(hyp, 6)
    raw = backend.generate(prompt)
    try:
        rationale, json_text = split_rationale_and_json(raw)
        data = json.loads(json_text)
        genome = OptimizerGenome.from_dict(data)
        result = validate_genome(genome, max_depth=6, lr=0.001, dry_run_steps=10)
        print(f"cycle {r['cycle_index']}: PARSE_OK, validate={result.valid} reason={result.reason}")
    except Exception as exc:  # noqa: BLE001
        print(f"cycle {r['cycle_index']}: PARSE_FAIL {type(exc).__name__}: {exc}")
