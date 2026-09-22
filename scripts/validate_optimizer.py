"""Validate a discovered optimizer genome (or a literature baseline) by
training a real ResNet-20 on the FULL CIFAR-100 train/test split -- not the
small `subset_size`/`val_size` smoke-test slice the evolutionary search
itself trains on.

Why this exists: every fitness number this project's search / `best_diverse
.py` reports comes from a short (2-5 epoch), small-subset (8000/1000-image)
smoke test, deliberately, so a generation of candidates finishes in minutes.
That is good enough to RANK candidates against each other, but is not
evidence that the winner is a good optimizer for real training -- the smoke
test's learning rate, training length, and data volume are all far from a
real CIFAR-100 run's. This script re-evaluates one chosen genome (or a known
optimizer, for a same-protocol baseline) on the real 50,000-image train set
/ 10,000-image test set, for as many epochs as you like, optionally averaged
over multiple seeds.

Usage:
    # See what's in a run, ranked by fitness (deduped by architecture, same
    # logic as `best_diverse.py`), to pick a --candidate-id:
    python scripts/validate_optimizer.py --run experiments/runs/<run>.jsonl --list

    # Train the single best candidate in a run for real:
    python scripts/validate_optimizer.py --run experiments/runs/<run>.jsonl --best \\
        --epochs 100 --seeds 0 1 2

    # Train one specific candidate by id:
    python scripts/validate_optimizer.py --run experiments/runs/<run>.jsonl \\
        --candidate-id 5cc52efa05c2 --epochs 100 --seeds 0 1 2

    # Train a literature baseline under the EXACT same protocol, for a fair
    # side-by-side comparison against whatever the search found:
    python scripts/validate_optimizer.py --known adamw --epochs 100 --seeds 0 1 2

    # Export a run's top-N candidates (id + full genome) to a small JSON
    # file, then validate ALL of them, each with its own N seeds -- one
    # report file per candidate_id, plus a _comparison.json ranking them all
    # by full-training val_acc (sorted, unlike the smoke-test fitness order):
    python scripts/validate_optimizer.py --run experiments/runs/<run>.jsonl \\
        --list --top 5 --out-json experiments/validation/best_optimizers.json
    python scripts/validate_optimizer.py --batch experiments/validation/best_optimizers.json \\
        --epochs 100 --seeds 0 1 2 --out-dir experiments/validation/batch_run1

Results (per-epoch history for every seed, plus the mean/std summary and the
full genome) are written to --out as JSON in single-genome mode, or as one
file per candidate_id under --out-dir in --batch mode.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must precede any CUDA context, see evaluator.py

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from optisearch.dsl.compiler import compile as compile_optimizer  # noqa: E402
from optisearch.dsl.genome import OptimizerGenome  # noqa: E402
from optisearch.fitness.tasks import _CIFAR100_MEAN, _CIFAR100_STD, _CifarResNet  # noqa: E402
from optisearch.library.known_optimizers import ALL_FACTORIES  # noqa: E402
from optisearch.telemetry.recorder import Recorder  # noqa: E402

# `scripts/` has no __init__.py -- it's a plain directory of standalone
# scripts, not a package -- so this only resolves when run directly
# (`python scripts/validate_optimizer.py`), which puts `scripts/` itself on
# sys.path[0]. Reused rather than duplicated: `best_diverse.py`'s dedup
# logic is what decides which candidate_ids `--list`/`--out-json` show, and
# it must stay the SAME logic in both places -- see that module's docstring
# for why a raw structural fingerprint alone isn't enough (several
# genomes differing only in dead state or a no-op weight_decay_mode compile
# to byte-identical optimizers).
from best_diverse import behavioral_fingerprint  # noqa: E402


# --- Genome selection -------------------------------------------------------


def _list_top(run_path: str, top: int, out_json: str | None = None) -> None:
    """Mirrors `best_diverse.py`'s BEHAVIORAL dedup (best fitness per
    architecture, with dead state and a no-op `weight_decay_mode` collapsed
    -- see that module's docstring) so candidate ids printed/exported here
    are the same ones that script would show, and so `--batch` never ends
    up training the same compiled optimizer under several different
    candidate_ids. With `out_json`, also writes the shown records
    (candidate_id + full genome + smoke-test metadata) as a JSON array -- a
    "best_optimizers.json" that `--batch` can later replay without needing
    the original (often much larger) run file around."""
    records = Recorder(run_path).load()
    if not records:
        print(f"No records in {run_path}")
        return
    best_by_fp: dict[str, dict] = {}
    for r in records:
        fp = behavioral_fingerprint(r["genome"])
        if fp not in best_by_fp or r["fitness_scalar"] > best_by_fp[fp]["fitness_scalar"]:
            best_by_fp[fp] = r
    ranked = sorted(best_by_fp.values(), key=lambda r: r["fitness_scalar"], reverse=True)
    top_records = ranked[:top]
    print(f"{len(records)} candidates -> {len(best_by_fp)} behaviorally distinct architectures\n")
    print(f"Top {len(top_records)} by fitness (smoke-test value, NOT this script's full-training result):\n")
    for r in top_records:
        g = r["genome"]
        print(
            f"candidate_id={r['candidate_id']}  fit={r['fitness_scalar']:.4f}  "
            f"gen={r['generation']}  nodes={r['program_complexity']['node_count']}  name={g['name']!r}"
        )
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(top_records, indent=2))
        print(f"\nWrote {out_path} ({len(top_records)} candidates) -- feed it to --batch to validate all of them")


def _load_genome_by_candidate_id(run_path: str, candidate_id: str) -> tuple[OptimizerGenome, dict]:
    records = Recorder(run_path).load()
    matches = [r for r in records if r["candidate_id"] == candidate_id]
    if not matches:
        raise SystemExit(f"candidate_id {candidate_id!r} not found in {run_path}")
    r = matches[0]
    return OptimizerGenome.from_dict(r["genome"]), r


def _load_best_genome(run_path: str) -> tuple[OptimizerGenome, dict]:
    records = [
        r for r in Recorder(run_path).load()
        if r["fitness_scalar"] is not None and math.isfinite(r["fitness_scalar"])
    ]
    if not records:
        raise SystemExit(f"No finite-fitness records in {run_path}")
    r = max(records, key=lambda r: r["fitness_scalar"])
    return OptimizerGenome.from_dict(r["genome"]), r


def _load_known_genome(name: str) -> OptimizerGenome:
    if name not in ALL_FACTORIES:
        raise SystemExit(f"Unknown optimizer {name!r}. Choices: {sorted(ALL_FACTORIES)}")
    return ALL_FACTORIES[name]()


def _load_batch_entries(path: str) -> list[tuple[OptimizerGenome, dict]]:
    """Reads a "best_optimizers.json" (from `--list --out-json`, or any JSON
    array of records each carrying at least `candidate_id` and `genome`) and
    returns one `(genome, source_record)` pair per entry, in file order."""
    records = json.loads(Path(path).read_text())
    if not isinstance(records, list):
        raise SystemExit(f"{path} must contain a JSON array of candidate records (see --list --out-json)")
    entries: list[tuple[OptimizerGenome, dict]] = []
    for i, r in enumerate(records):
        if "genome" not in r or "candidate_id" not in r:
            raise SystemExit(
                f"Entry {i} in {path} is missing 'candidate_id' or 'genome' (see --list --out-json)"
            )
        entries.append((OptimizerGenome.from_dict(r["genome"]), r))
    return entries


# --- Data / model ------------------------------------------------------------


def _build_full_cifar100(data_dir: str, batch_size: int, augment: bool, num_workers: int):
    from torchvision import datasets, transforms

    normalize = transforms.Normalize(_CIFAR100_MEAN, _CIFAR100_STD)
    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        train_transform = transforms.Compose([transforms.ToTensor(), normalize])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])

    train_set = datasets.CIFAR100(data_dir, train=True, download=True, transform=train_transform)
    test_set = datasets.CIFAR100(data_dir, train=False, download=True, transform=test_transform)
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    return train_loader, test_loader


@torch.no_grad()
def _eval(model: nn.Module, loader: DataLoader, device: str) -> tuple[float, float]:
    model.eval()
    total_loss, total_correct, total_count = 0.0, 0, 0
    loss_fn = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += loss_fn(logits, y).item() * y.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total_count += y.size(0)
    return total_correct / total_count, total_loss / total_count


# --- Training loop ------------------------------------------------------------


def _train_one_seed(
    genome: OptimizerGenome,
    seed: int,
    epochs: int,
    lr: float,
    resnet_n: int,
    base_channels: int,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: str,
    lr_schedule: str,
    max_wall_time_s: float | None,
) -> dict:
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    model = _CifarResNet(num_classes=100, n=resnet_n, base_channels=base_channels).to(device)
    optimizer = compile_optimizer(genome, model.parameters(), lr=lr)
    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    history: list[dict] = []
    start = time.monotonic()
    diverged = False
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, running_correct, running_count = 0.0, 0, 0
        for x, y in train_loader:
            if max_wall_time_s is not None and time.monotonic() - start > max_wall_time_s:
                break
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            if not math.isfinite(loss.item()):
                diverged = True
                break
            optimizer.step()
            running_loss += loss.item() * y.size(0)
            running_correct += int((logits.detach().argmax(dim=1) == y).sum().item())
            running_count += y.size(0)

        if diverged:
            print(f"  [seed {seed}] epoch {epoch}: DIVERGED (non-finite loss), stopping this seed")
            break

        train_loss = running_loss / max(running_count, 1)
        train_acc = running_correct / max(running_count, 1)
        val_acc, val_loss = _eval(model, test_loader, device)
        if not math.isfinite(val_loss):
            diverged = True
            print(f"  [seed {seed}] epoch {epoch}: DIVERGED (non-finite val_loss), stopping this seed")
            break

        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.monotonic() - start
        print(
            f"  [seed {seed}] epoch {epoch:3d}/{epochs}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  lr={current_lr:.6g}  elapsed={elapsed:.1f}s"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "lr": current_lr,
                "elapsed_s": elapsed,
            }
        )
        if scheduler is not None:
            scheduler.step()

        if max_wall_time_s is not None and time.monotonic() - start > max_wall_time_s:
            print(f"  [seed {seed}] hit --max-wall-time-s, stopping this seed")
            break

    final = history[-1] if history else None
    return {
        "seed": seed,
        "diverged": diverged,
        "epochs_completed": len(history),
        "history": history,
        "final_train_acc": final["train_acc"] if final else 0.0,
        "final_train_loss": final["train_loss"] if final else float("inf"),
        "final_val_acc": final["val_acc"] if final else 0.0,
        "final_val_loss": final["val_loss"] if final else float("inf"),
    }


def _epoch_curve(per_seed: list[dict]) -> list[dict]:
    """Per-epoch train/val loss+acc, averaged ACROSS SEEDS at each epoch
    (not just at the end) -- lets you plot one learning curve with error
    bars instead of digging through each seed's own `history` separately. A
    seed that diverges/times out early just drops out of the average from
    that epoch on, so `num_seeds` can shrink as `epoch` grows."""
    by_epoch: dict[int, list[dict]] = {}
    for s in per_seed:
        for row in s["history"]:
            by_epoch.setdefault(row["epoch"], []).append(row)

    def agg(rows: list[dict], key: str) -> dict:
        vals = [r[key] for r in rows]
        return {"mean": statistics.mean(vals), "stdev": statistics.stdev(vals) if len(vals) > 1 else 0.0}

    return [
        {
            "epoch": epoch,
            "num_seeds": len(rows),
            "train_loss": agg(rows, "train_loss"),
            "train_acc": agg(rows, "train_acc"),
            "val_loss": agg(rows, "val_loss"),
            "val_acc": agg(rows, "val_acc"),
        }
        for epoch, rows in sorted(by_epoch.items())
    ]


def _summarize(per_seed: list[dict]) -> dict:
    accs = [s["final_val_acc"] for s in per_seed if not s["diverged"]]
    return {
        "num_seeds": len(per_seed),
        "num_diverged": sum(1 for s in per_seed if s["diverged"]),
        "mean_val_acc": statistics.mean(accs) if accs else 0.0,
        "stdev_val_acc": statistics.stdev(accs) if len(accs) > 1 else 0.0,
        "min_val_acc": min(accs) if accs else 0.0,
        "max_val_acc": max(accs) if accs else 0.0,
    }


def _print_genome_header(genome: OptimizerGenome, label: str, source_record: dict | None) -> None:
    print(f"=== Validating {label} ===")
    print(f"name: {genome.name}")
    print(
        f"wd_mode={genome.weight_decay_mode}  cautious={genome.cautious}  "
        f"orthograd={genome.orthogonalize_grad}  lars={genome.lars_trust_ratio}"
    )
    print(f"direction: {json.dumps(genome.direction_expr.to_dict())}")
    print(f"scale:     {json.dumps(genome.scale_expr.to_dict())}")
    if source_record is not None:
        print(
            f"source: gen={source_record.get('generation')}  "
            f"smoke-test fitness={source_record.get('fitness_scalar', float('nan')):.4f}  "
            f"({len(source_record.get('per_seed_metrics', []))}-seed smoke average, if >1)"
        )


def _validate_genome(
    genome: OptimizerGenome,
    label: str,
    source_record: dict | None,
    args: argparse.Namespace,
    train_loader: DataLoader,
    test_loader: DataLoader,
) -> dict:
    """Runs `args.seeds` full-training seeds for one genome, prints progress
    and a summary, and returns the complete report dict (same shape written
    to disk by both single-candidate mode and `--batch` mode)."""
    if args.lr is not None:
        genome = genome.clone()
        genome.hyperparams["lr"] = args.lr
    effective_lr = genome.hyperparams.get("lr", 1e-3)

    _print_genome_header(genome, label, source_record)
    print(f"hyperparams: {genome.hyperparams}  (effective base lr = {effective_lr:.6g})")
    print(
        f"\nFull CIFAR-100 (50000 train / 10000 test), ResNet-{6 * args.resnet_n + 2}, "
        f"{args.epochs} epochs, augment={args.augment}, lr_schedule={args.lr_schedule}, seeds={args.seeds}\n"
    )

    per_seed = []
    for seed in args.seeds:
        result = _train_one_seed(
            genome=genome,
            seed=seed,
            epochs=args.epochs,
            lr=effective_lr,
            resnet_n=args.resnet_n,
            base_channels=args.base_channels,
            train_loader=train_loader,
            test_loader=test_loader,
            device=args.device,
            lr_schedule=args.lr_schedule,
            max_wall_time_s=args.max_wall_time_s,
        )
        per_seed.append(result)

    summary = _summarize(per_seed)
    print(
        f"--- {label} summary: val_acc mean={summary['mean_val_acc']:.4f}  stdev={summary['stdev_val_acc']:.4f}  "
        f"min={summary['min_val_acc']:.4f}  max={summary['max_val_acc']:.4f}  "
        f"({summary['num_seeds'] - summary['num_diverged']}/{summary['num_seeds']} seeds finished) ---\n"
    )

    return {
        "label": label,
        "genome": genome.to_dict(),
        "source_record": {k: v for k, v in source_record.items() if k != "genome"} if source_record else None,
        "config": {
            "epochs": args.epochs,
            "seeds": args.seeds,
            "batch_size": args.batch_size,
            "resnet_n": args.resnet_n,
            "base_channels": args.base_channels,
            "lr": effective_lr,
            "lr_schedule": args.lr_schedule,
            "augment": args.augment,
            "device": args.device,
        },
        "per_seed": per_seed,
        "curve": _epoch_curve(per_seed),
        "summary": summary,
    }


def _run_batch(args: argparse.Namespace) -> None:
    """Validates every entry in `--batch`'s JSON file, each with its OWN
    `args.seeds`, writing one JSON report per candidate_id (so a crash or a
    Ctrl-C partway through a long batch doesn't lose the candidates already
    finished) plus a `_comparison.json` ranking them all by full-training
    val_acc once done."""
    entries = _load_batch_entries(args.batch)
    print(f"Loaded {len(entries)} optimizers from {args.batch}\n")

    out_dir = Path(args.out_dir) if args.out_dir else Path("experiments/validation") / f"batch_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = _build_full_cifar100(args.data_dir, args.batch_size, args.augment, args.num_workers)

    comparison = []
    for i, (genome, source_record) in enumerate(entries, start=1):
        candidate_id = source_record.get("candidate_id", f"entry{i}")
        label = f"candidate-{candidate_id}"
        print(f"########## [{i}/{len(entries)}] {label} ##########")
        report = _validate_genome(genome, label, source_record, args, train_loader, test_loader)

        candidate_out = out_dir / f"{candidate_id}.json"
        candidate_out.write_text(json.dumps(report, indent=2))
        print(f"Wrote {candidate_out}\n")

        comparison.append(
            {
                "candidate_id": candidate_id,
                "name": report["genome"]["name"],
                "smoke_fitness": source_record.get("fitness_scalar"),
                "full_training_mean_val_acc": report["summary"]["mean_val_acc"],
                "full_training_stdev_val_acc": report["summary"]["stdev_val_acc"],
                "num_diverged": report["summary"]["num_diverged"],
                "report_file": str(candidate_out),
            }
        )

    comparison.sort(key=lambda c: c["full_training_mean_val_acc"], reverse=True)
    comparison_path = out_dir / "_comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2))

    print("=== Batch comparison (sorted by full-training val_acc) ===")
    for c in comparison:
        print(
            f"{c['candidate_id']:16s}  full_val_acc={c['full_training_mean_val_acc']:.4f} "
            f"(stdev {c['full_training_stdev_val_acc']:.4f}, {c['num_diverged']} diverged)  "
            f"smoke_fitness={c['smoke_fitness']}  name={c['name']!r}"
        )
    print(f"\nWrote {comparison_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", help="Telemetry JSONL to pick a discovered genome from")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--list", action="store_true", help="Print top candidates in --run and exit")
    source.add_argument("--candidate-id", help="Validate this specific candidate_id from --run")
    source.add_argument("--best", action="store_true", help="Validate the highest-fitness candidate in --run")
    source.add_argument(
        "--known", metavar="NAME", help=f"Validate a literature optimizer instead. Choices: {sorted(ALL_FACTORIES)}"
    )
    source.add_argument(
        "--batch",
        metavar="PATH",
        help="JSON array of candidate records (e.g. from --list --out-json) to validate ONE BY ONE, each with "
        "its own --seeds, logging one report file per candidate_id plus a _comparison.json ranking them all",
    )
    parser.add_argument("--top", type=int, default=15, help="How many candidates --list shows (default 15)")
    parser.add_argument(
        "--out-json", default=None, help="With --list, also write the shown candidates as JSON (for --batch later)"
    )

    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resnet-n", type=int, default=3, help="depth=6n+2; n=3 -> ResNet-20 (matches the search)")
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override the genome's own lr (if any). If omitted, uses the genome's hyperparams['lr'] "
        "when present, else 1e-3.",
    )
    parser.add_argument("--lr-schedule", choices=["none", "cosine"], default="none")
    parser.add_argument(
        "--augment", dest="augment", action="store_true", default=True,
        help="Standard CIFAR random-crop+flip augmentation (default: on; the search itself trains "
        "without augmentation for comparability, but a full validation run should use it)",
    )
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-wall-time-s", type=float, default=None, help="Optional per-seed wall-clock cap")
    parser.add_argument("--out", default=None, help="Single-genome mode: JSON report path (auto-named if omitted)")
    parser.add_argument(
        "--out-dir", default=None, help="--batch mode: directory for per-candidate reports (auto-named if omitted)"
    )
    args = parser.parse_args()

    if args.list:
        if not args.run:
            raise SystemExit("--list requires --run")
        _list_top(args.run, args.top, args.out_json)
        return

    if args.batch:
        _run_batch(args)
        return

    if not (args.candidate_id or args.best or args.known):
        raise SystemExit("Pick a genome: --candidate-id ID, --best, --known NAME, or --batch PATH")

    source_record = None
    if args.known:
        genome = _load_known_genome(args.known)
        label = f"known-{args.known}"
    elif args.candidate_id:
        if not args.run:
            raise SystemExit("--candidate-id requires --run")
        genome, source_record = _load_genome_by_candidate_id(args.run, args.candidate_id)
        label = f"candidate-{args.candidate_id}"
    else:
        if not args.run:
            raise SystemExit("--best requires --run")
        genome, source_record = _load_best_genome(args.run)
        label = f"candidate-{source_record['candidate_id']}"

    train_loader, test_loader = _build_full_cifar100(
        args.data_dir, args.batch_size, args.augment, args.num_workers
    )
    report = _validate_genome(genome, label, source_record, args, train_loader, test_loader)

    out_path = Path(args.out) if args.out else Path("experiments/validation") / f"{label}_{int(time.time())}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
