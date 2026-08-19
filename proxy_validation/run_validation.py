"""Proxy validation: do the optimizers this repo's evolutionary search found
on the TINY `induction_head` proxy task (38k-param, 2-layer, d_model=64
attention-only transformer) still rank the same way on a substantially
BIGGER model of the same task family?

Why this matters: `experiments/runs/tier1_induction_head_diverse.jsonl`'s
top candidates are all descendants of the `tiger` seed
(library/known_optimizers.py) with one specific mutation in common -- their
momentum buffer's update expression collapsed from a real EMA
(`Lerp(beta, m, grad)`, tiger's own definition) down to a bare `Grad()`
(no persistent memory at all, just last step's raw gradient). That is
EXACTLY the kind of shortcut a search on a tiny, few-epoch proxy could
plausibly favor for reasons that don't hold at scale (e.g. momentum simply
has less time to pay off before the training horizon ends), so it's the
single most important thing to check before trusting these results as
"good optimizers" rather than "good at gaming this specific tiny proxy".

Method: pull the 3 structurally distinct architectures from that run's top
20 (see PROXY_VALIDATION_REPORT.md for how they were identified), plus 4
canonical reference genomes (their true ancestor `tiger`, `lion`, and the
standard `adam`/`sgd_momentum` baselines), and train ALL SEVEN, unmodified
(same hyperparameters the search found -- no re-tuning for the bigger
model, since re-tuning would confound "does this genome generalize" with
"did we just find new hyperparameters"), on both the ORIGINAL small task
and a ~29x-larger-parameter-count version of the same task family. Compare
rankings.

Outputs `results.json` (raw per-epoch/per-seed curves) in this directory.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from optisearch.dsl.compiler import compile
from optisearch.dsl.genome import OptimizerGenome
from optisearch.fitness.tasks import induction_head_task
from optisearch.library import known_optimizers as lib

OUT_DIR = Path(__file__).parent
TELEMETRY_PATH = OUT_DIR.parent / "experiments" / "runs" / "tier1_induction_head_diverse.jsonl"

# The 3 structurally distinct architectures from that run's top-20 by
# fitness (see the first analysis in this project's conversation history /
# PROXY_VALIDATION_REPORT.md) -- identified here by their exact
# candidate_id so the genome pulled is byte-identical to what the search
# actually evaluated, not a hand-retyped approximation.
EVOLVED_CANDIDATE_IDS = {
    "evolved_A_dominant": "3adc887d0a82",  # fit=0.9930, 16/20 of the top-20 share this shape
    "evolved_B_nested_sign": "dbfa277700ce",  # fit=0.9868, the one structurally novel entry
    "evolved_C_lagged_sign": "615e13560bee",  # fit=0.9820, direction collapses to sign(previous grad)
}


def _load_evolved_genomes() -> dict[str, OptimizerGenome]:
    by_id = {}
    with open(TELEMETRY_PATH) as f:
        for line in f:
            rec = json.loads(line)
            if rec["candidate_id"] in EVOLVED_CANDIDATE_IDS.values():
                by_id[rec["candidate_id"]] = rec["genome"]
    missing = set(EVOLVED_CANDIDATE_IDS.values()) - set(by_id)
    if missing:
        raise RuntimeError(f"candidate_id(s) {missing} not found in {TELEMETRY_PATH}")
    return {name: OptimizerGenome.from_dict(by_id[cid]) for name, cid in EVOLVED_CANDIDATE_IDS.items()}


def build_candidates() -> dict[str, OptimizerGenome]:
    evolved = _load_evolved_genomes()
    canonical = {
        "canonical_tiger": lib.tiger(),  # the evolved genomes' actual ancestor -- real EMA momentum
        "canonical_lion": lib.lion(),
        "canonical_adam": lib.adam(),
        "canonical_sgd_momentum": lib.sgd_momentum(),
    }
    return {**evolved, **canonical}


# Matches experiments/configs/tier1_induction_head_diverse_v2.yaml exactly
# -- the actual task the search ran on.
SMALL_TASK_KWARGS = dict(
    vocab_size=32, seq_len=16, num_train=2000, num_val=400, batch_size=64, d_model=64, n_layers=2, n_heads=4, seed=0
)
# ~28x the small task's PARAMETER count via wider/deeper (d_model 64->256,
# n_layers 2->4, n_heads 4->8) -- but SAME vocab_size/seq_len, i.e. the same
# task difficulty. This is deliberate: an earlier attempt also scaled
# vocab_size/seq_len up (more key/value pairs to recall = a strictly harder
# task, not just a bigger model) and even canonical `adam` couldn't learn
# it in 40 epochs at this lr -- that conflates "does the optimizer scale to
# a bigger model" with "does the optimizer solve a harder problem". Holding
# task difficulty fixed isolates the question this script actually asks.
# num_train raised (2000->4000) since a much wider model has more capacity
# to overfit the same 2000 examples.
LARGE_TASK_KWARGS = dict(
    vocab_size=32, seq_len=16, num_train=4000, num_val=800, batch_size=64, d_model=256, n_layers=4, n_heads=8, seed=0
)

LR = 0.003  # deliberately unchanged from what the search tuned these genomes at -- see module docstring
EPOCHS = 25
SEEDS = [0, 1]
MAX_WALL_TIME_S = 120.0


def count_params(task) -> int:
    return sum(p.numel() for p in task.model_fn().parameters())


def train_one(genome: OptimizerGenome, task, seed: int) -> dict:
    torch.manual_seed(seed)
    model = task.model_fn()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = compile(genome, model.parameters(), lr=LR)
    loss_fn = torch.nn.CrossEntropyLoss()

    curve = []
    start = time.perf_counter()
    diverged = False
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in task.train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            opt.step()
        if diverged:
            break

        model.eval()
        correct, total, vloss_sum = 0, 0, 0.0
        with torch.no_grad():
            for xb, yb in task.val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                vloss_sum += loss_fn(out, yb).item() * xb.size(0)
                correct += (out.argmax(-1) == yb).sum().item()
                total += xb.size(0)
        val_acc = correct / total
        val_loss = vloss_sum / total
        if not math.isfinite(val_loss):
            diverged = True
            break
        curve.append({"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss})

        if time.perf_counter() - start > MAX_WALL_TIME_S:
            break

    return {
        "seed": seed,
        "diverged": diverged,
        "wall_time_s": time.perf_counter() - start,
        "curve": curve,
        "final_val_acc": curve[-1]["val_acc"] if curve else 0.0,
        "final_val_loss": curve[-1]["val_loss"] if curve else float("inf"),
        "best_val_acc": max((c["val_acc"] for c in curve), default=0.0),
    }


def main() -> None:
    candidates = build_candidates()
    tasks = {
        "small": induction_head_task(**SMALL_TASK_KWARGS),
        "large": induction_head_task(**LARGE_TASK_KWARGS),
    }
    param_counts = {name: count_params(task) for name, task in tasks.items()}
    print(f"param counts: {param_counts}")
    print(f"candidates: {list(candidates)}")
    print(f"device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print()

    results: dict = {
        "meta": {
            "small_task_kwargs": SMALL_TASK_KWARGS,
            "large_task_kwargs": LARGE_TASK_KWARGS,
            "param_counts": param_counts,
            "lr": LR,
            "epochs": EPOCHS,
            "seeds": SEEDS,
            "max_wall_time_s": MAX_WALL_TIME_S,
            "evolved_candidate_ids": EVOLVED_CANDIDATE_IDS,
            "source_telemetry": str(TELEMETRY_PATH),
        },
        "runs": {},
    }

    for task_name, task in tasks.items():
        results["runs"][task_name] = {}
        for cand_name, genome in candidates.items():
            per_seed = []
            for seed in SEEDS:
                r = train_one(genome, task, seed)
                per_seed.append(r)
                status = "DIVERGED" if r["diverged"] else f"final_acc={r['final_val_acc']:.3f}"
                print(f"[{task_name}] {cand_name:24s} seed={seed} {status} ({r['wall_time_s']:.1f}s)")
            results["runs"][task_name][cand_name] = per_seed
            # Flush after every candidate so a crash mid-run doesn't lose
            # everything already computed.
            (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
        print()

    print(f"Done. Results written to {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
