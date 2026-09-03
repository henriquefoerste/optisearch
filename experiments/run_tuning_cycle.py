"""Runs N raw Theorist->Designer->Engineer->Reviewer cycles and dumps JSON
records for a tuning agent's own critical analysis. Not part of the
production package -- a throwaway driver script kept for reproducibility;
run from the repo root (`python experiments/run_tuning_cycle.py`)."""
import json
import os
import sys
import time

# `python path/to/script.py` sets sys.path[0] to the script's OWN directory,
# not the CWD -- insert the repo root so `optisearch` resolves to THIS
# checkout regardless of which worktree it's run from, instead of falling
# through to whatever the editable install happens to point at.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optisearch.dsl.validate import validate_genome  # noqa: E402
from optisearch.evolution.agents import (  # noqa: E402
    _KNOWN_OPTIMIZER_NAMES,
    DesignerAgent,
    EngineerAgent,
    ReviewerAgent,
    TheoristAgent,
    _complexity,
)
from optisearch.evolution.llm_backend import backend_from_env  # noqa: E402
from optisearch.fitness.tasks import cifar_cnn_task  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
START_INDEX = int(sys.argv[2]) if len(sys.argv) > 2 else 0
LOG_PATH = sys.argv[3] if len(sys.argv) > 3 else "experiments/runs/agent_tuning_log.jsonl"
log_f = open(LOG_PATH, "a")

backend = backend_from_env()
theorist = TheoristAgent(backend)
designer = DesignerAgent(backend)
smoke_task = cifar_cnn_task(data_dir="/mnt/data/optisearch/data", subset_size=512, val_size=128)
engineer = EngineerAgent(backend, task=smoke_task, epochs=1, lr=0.01, max_wall_time_s=30.0, device="cpu", baseline_acc=0.1)
reviewer = ReviewerAgent(backend)

recent_names: list[str] = []
results = []

for i in range(N):
    idx = START_INDEX + i
    rec = {"cycle_index": idx, "timestamp": time.time()}
    t0 = time.time()
    hypothesis = theorist.propose(focus_index=idx, known_names=_KNOWN_OPTIMIZER_NAMES, avoid_titles=tuple(recent_names[-6:]))
    rec["theorist_hypothesis"] = hypothesis
    rec["theorist_s"] = time.time() - t0
    if hypothesis is None:
        rec["stage_reached"] = "theorist_failed"
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        results.append({"cycle_index": idx, "stage_reached": "theorist_failed"})
        continue
    for line in hypothesis.splitlines():
        if "NAME" in line.upper():
            recent_names.append(line.split(":", 1)[-1].strip()[:40])
            break

    t0 = time.time()
    designed = designer.design(hypothesis, max_depth=6, lr=0.001, dry_run_steps=10, max_attempts=3)
    rec["designer_s"] = time.time() - t0
    if designed is None:
        rec["stage_reached"] = "designer_failed"
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        results.append({
            "cycle_index": idx, "stage_reached": "designer_failed",
            "hypothesis_name": recent_names[-1] if recent_names else None,
        })
        continue
    genome, rationale = designed
    rec["designer_rationale"] = rationale
    rec["genome"] = genome.to_dict()
    node_count, depth = _complexity(genome)
    rec["node_count"] = node_count
    rec["tree_depth"] = depth

    t0 = time.time()
    eresult = engineer.run(genome, hypothesis)
    rec["engineer_s"] = time.time() - t0
    rec["engineer_report"] = eresult.report
    rec["effective_lr"] = eresult.effective_lr
    rec["smoke_metrics"] = eresult.metrics.to_dict()

    t0 = time.time()
    verdict = reviewer.review(
        hypothesis=hypothesis, genome=genome, engineer_report=eresult.report, metrics=eresult.metrics,
        task_name=smoke_task.name, epochs=1, lr=eresult.effective_lr, baseline_acc=0.1, max_attempts=1,
    )
    rec["reviewer_s"] = time.time() - t0
    rec["reviewer_accept"] = verdict.accept
    rec["reviewer_reasoning"] = verdict.reasoning
    rec["stage_reached"] = "complete"
    rec["valid"] = bool(validate_genome(genome, max_depth=6, lr=0.001, dry_run_steps=10))
    log_f.write(json.dumps(rec) + "\n")
    log_f.flush()
    summary = {
        "cycle_index": idx, "stage_reached": "complete", "accept": verdict.accept,
        "val_acc": eresult.metrics.val_acc, "diverged": eresult.metrics.diverged,
        "timed_out": eresult.metrics.timed_out, "node_count": node_count, "tree_depth": depth,
        "effective_lr": eresult.effective_lr, "hypothesis_name": recent_names[-1] if recent_names else None,
    }
    results.append(summary)
    print(f"cycle {idx}: complete accept={verdict.accept} val_acc={eresult.metrics.val_acc:.3f} "
          f"diverged={eresult.metrics.diverged} nodes={node_count}", file=sys.stderr, flush=True)

log_f.close()
print(json.dumps(results))
