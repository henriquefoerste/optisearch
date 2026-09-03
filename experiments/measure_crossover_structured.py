"""Real-Ollama before/after measurement: unconstrained (prose+fence) vs
structured-output crossover generation, same parent pairs, same model.
Not part of the production package -- throwaway measurement script kept for
reproducibility; run from the repo root."""
import json
import os
import sys
import time

# `python path/to/script.py` sets sys.path[0] to the script's OWN directory,
# not the CWD -- insert the repo root (this file's parent's parent) so
# `optisearch` resolves to THIS checkout regardless of which worktree it's
# run from, instead of falling through to whatever the editable install
# happens to point at.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.validate import validate_genome
from optisearch.evolution.llm_backend import LLMBackendError, backend_from_env
from optisearch.evolution.llm_prompt import build_crossover_prompt, genome_json_schema, split_rationale_and_json
from optisearch.evolution.population import seed_genomes

N_PER_MODE = int(sys.argv[1]) if len(sys.argv) > 1 else 10
seeds = {g.name: g for g in seed_genomes()}
pairs = [
    ("adamw", "lion"), ("yogi", "lars"), ("adamw", "sgd-momentum"), ("radam", "lion"),
    ("adabelief", "novograd"), ("qhadam", "sgdw"), ("adamw", "signsgd"), ("lion", "adan"),
    ("yogi", "adamax"), ("adamw", "adabound"),
] * 3

backend = backend_from_env()
schema = genome_json_schema()


def run_unconstrained(a, b):
    prompt = build_crossover_prompt(a, b, max_depth=6, structured=False)
    t0 = time.time()
    try:
        raw = backend.generate(prompt)
    except LLMBackendError as exc:
        return "backend_error", time.time() - t0, str(exc)
    elapsed = time.time() - t0
    try:
        rationale, json_text = split_rationale_and_json(raw)
        data = json.loads(json_text)
        child = OptimizerGenome.from_dict(data)
    except Exception as exc:  # noqa: BLE001
        return "parse_error", elapsed, f"{type(exc).__name__}: {exc}"
    vr = validate_genome(child, max_depth=6, lr=0.001, dry_run_steps=5)
    return ("success" if vr else "validate_rejected"), elapsed, (None if vr else vr.reason)


def run_structured(a, b):
    prompt = build_crossover_prompt(a, b, max_depth=6, structured=True)
    t0 = time.time()
    try:
        raw = backend.generate(prompt, schema=schema)
    except LLMBackendError as exc:
        return "backend_error", time.time() - t0, str(exc)
    elapsed = time.time() - t0
    try:
        data = json.loads(raw)
        child = OptimizerGenome.from_dict(data["genome"])
    except Exception as exc:  # noqa: BLE001
        return "parse_error", elapsed, f"{type(exc).__name__}: {exc}"
    vr = validate_genome(child, max_depth=6, lr=0.001, dry_run_steps=5)
    return ("success" if vr else "validate_rejected"), elapsed, (None if vr else vr.reason)


for mode_name, run_fn in [("UNCONSTRAINED", run_unconstrained), ("STRUCTURED", run_structured)]:
    print(f"\n=== {mode_name} ({N_PER_MODE} cycles) ===")
    outcomes = []
    for i in range(N_PER_MODE):
        na, nb = pairs[i]
        a, b = seeds[na], seeds[nb]
        outcome, elapsed, detail = run_fn(a, b)
        outcomes.append(outcome)
        print(f"[{i}] {na}x{nb}: {outcome} ({elapsed:.1f}s)" + (f" -- {detail}" if detail else ""))
    from collections import Counter
    counts = Counter(outcomes)
    print(f"{mode_name} summary: {dict(counts)}")
    parse_fail = counts.get("parse_error", 0) + counts.get("backend_error", 0)
    print(f"{mode_name} JSON/backend failure rate: {parse_fail}/{N_PER_MODE} = {100*parse_fail/N_PER_MODE:.0f}%")
    success = counts.get("success", 0)
    print(f"{mode_name} overall success rate: {success}/{N_PER_MODE} = {100*success/N_PER_MODE:.0f}%")
