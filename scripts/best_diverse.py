"""Best behaviorally-distinct optimizer architectures across a telemetry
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

On top of that, `behavioral_fingerprint` below collapses THREE further kinds
of purely COSMETIC distinctness that raw tree structure still can't see
through -- confirmed to matter in practice: a real 100-epoch validation run
found candidates from one run, with different `candidate_id`s and different
raw trees, that produced BYTE-IDENTICAL training curves, because they
differed only in these ways:

1. Dead `state_defs` entries -- a buffer computed and stored every step but
   never read (directly, or transitively via another live buffer's own
   update expression) by `direction_expr`/`scale_expr`. Left over from
   crossover ancestry; cannot affect the compiled optimizer at all.
2. `weight_decay_mode` differing (`decoupled`/`coupled`/`none`) while this
   genome's own `weight_decay` hyperparam is absent or `0.0`. `compiler.py`
   always reads it via `.get("weight_decay", 0.0)`, so with no actual decay
   configured, all three modes are the identical no-op.
3. The SAME state buffer or the SAME hyperparameter role, just NAMED
   differently by different crossover lineages -- e.g. `m` / `sign_ema` /
   `sign_moving_avg` all holding an identical `Lerp(beta)(self,
   Sign(Grad()))` recurrence, or `eps_key="eps"` vs `eps_key="epsilon"` both
   resolving to this genome's own epsilon value. Nothing ever reads these
   strings except this fingerprint, so two genomes whose state buffers and
   hyperparameter keys are simply relabeled versions of each other are the
   same architecture. This is the same principle `structural_fingerprint`
   already applies to hyperparameter VALUES (a `beta_key` reused across two
   genomes with different values was already treated as the same
   architecture) extended to the KEY/NAME choice itself: buffers and keys
   are renamed to canonical placeholders (`S0`, `S1`, ... / `K0`, `K1`, ...)
   based purely on their first-encountered position in a deterministic
   traversal of `direction_expr` then `scale_expr` then each live buffer's
   own update rule -- never on the original string or on any hyperparameter
   VALUE.

This does NOT (and cannot, from the tree alone) catch a node like `Clamp`
whose bounds simply never bind for one particular task/lr/step-count regime
-- that's a numeric property of a specific training run, not of the
architecture, so a `Clamp`-wrapped scale still counts as distinct here even
if it happened to be a no-op in one validation.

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
    """Raw tree structure, hyperparameter VALUES ignored -- but still
    counts a dead `state_defs` entry or a no-op `weight_decay_mode` as a
    real difference. See `behavioral_fingerprint` for the version that
    doesn't."""
    fields = {k: genome[k] for k in _STRUCTURAL_FIELDS}
    return json.dumps(fields, sort_keys=True)


def _referenced_state_names(node: dict | None) -> set[str]:
    """Names read by a `StateRef` node anywhere in this raw genome-dict
    subtree (the node itself, or nested inside any of its operands)."""
    if not isinstance(node, dict):
        return set()
    names = {node["name"]} if node.get("type") == "StateRef" else set()
    for value in node.values():
        if isinstance(value, dict) and "type" in value:
            names |= _referenced_state_names(value)
    return names


def _live_state_names(genome: dict) -> set[str]:
    """Transitive closure of state buffer names that can actually influence
    an update: read directly by `direction_expr`/`scale_expr`, or read by
    the update expression of another buffer already known to be live."""
    live = _referenced_state_names(genome["direction_expr"]) | _referenced_state_names(genome["scale_expr"])
    changed = True
    while changed:
        changed = False
        for name in list(live):
            new = _referenced_state_names(genome["state_defs"].get(name)) - live
            if new:
                live |= new
                changed = True
    return live


def _canonicalize(genome: dict) -> dict:
    """Rewrites `direction_expr`/`scale_expr`/the live `state_defs` so every
    `StateRef.name` and every `*_key`/`key` hyperparameter reference is
    replaced by a canonical placeholder (`S0`, `S1`, ... / `K0`, `K1`, ...)
    based purely on first-encountered position in a deterministic traversal
    -- never on the original string, never on a hyperparameter VALUE. See
    module docstring point 3. Dead state (unreachable from `direction_expr`/
    `scale_expr`) is dropped as a side effect of only assigning canonical
    names to buffers actually visited."""
    live = _live_state_names(genome)
    state_order: list[str] = []
    key_order: list[str] = []

    def visit(node: dict | None) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") == "StateRef" and node["name"] in live and node["name"] not in state_order:
            state_order.append(node["name"])
        for field, value in node.items():
            if field == "key" or field.endswith("_key"):
                if value not in key_order:
                    key_order.append(value)
            elif isinstance(value, dict) and "type" in value:
                visit(value)

    visit(genome["direction_expr"])
    visit(genome["scale_expr"])
    i = 0
    while i < len(state_order):  # BFS into each newly-discovered live buffer's own update rule
        visit(genome["state_defs"].get(state_order[i]))
        i += 1

    state_map = {name: f"S{i}" for i, name in enumerate(state_order)}
    key_map = {name: f"K{i}" for i, name in enumerate(key_order)}

    def rewrite(node):
        if not isinstance(node, dict):
            return node
        out = {}
        for field, value in node.items():
            if field == "name" and node.get("type") == "StateRef":
                out[field] = state_map.get(value, value)
            elif field == "key" or field.endswith("_key"):
                out[field] = key_map.get(value, value)
            else:
                out[field] = rewrite(value)
        return out

    return {
        "direction_expr": rewrite(genome["direction_expr"]),
        "scale_expr": rewrite(genome["scale_expr"]),
        "state_defs": {state_map[name]: rewrite(genome["state_defs"][name]) for name in state_order},
    }


def behavioral_fingerprint(genome: dict) -> str:
    """`structural_fingerprint`, with dead state, renamed-only state/key
    variants, and a no-op `weight_decay_mode` all collapsed away -- see
    module docstring. Two genomes with the same behavioral fingerprint
    compile to the EXACT SAME optimizer step function for their own
    hyperparams, not just "probably similar"."""
    wd_mode = genome["weight_decay_mode"]
    if wd_mode != "none" and genome["hyperparams"].get("weight_decay", 0.0) == 0.0:
        wd_mode = "none"
    payload = {
        **_canonicalize(genome),
        "weight_decay_mode": wd_mode,
        "cautious": genome["cautious"],
        "orthogonalize_grad": genome["orthogonalize_grad"],
        "lars_trust_ratio": genome["lars_trust_ratio"],
    }
    return json.dumps(payload, sort_keys=True)


def best_diverse(path: str, top: int = 15, run_id: str | None = None) -> list[dict]:
    """One entry per behaviorally distinct architecture seen anywhere in the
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
        fp = behavioral_fingerprint(r["genome"])
        occurrences[fp] = occurrences.get(fp, 0) + 1
        first_gen[fp] = min(first_gen.get(fp, r["generation"]), r["generation"])
        if fp not in best_by_fp or r["fitness_scalar"] > best_by_fp[fp]["fitness_scalar"]:
            best_by_fp[fp] = r

    ranked = sorted(best_by_fp.items(), key=lambda kv: kv[1]["fitness_scalar"], reverse=True)
    return [{**r, "_occurrences": occurrences[fp], "_first_gen": first_gen[fp]} for fp, r in ranked[:top]]


def _format(
    records: list[dict], path: str, total_candidates: int, total_structural: int, total_behavioral: int
) -> str:
    if not records:
        return f"No records in {path}"
    lines = [
        f"{total_candidates} candidates -> {total_structural} structurally distinct trees "
        f"-> {total_behavioral} behaviorally distinct ARCHITECTURES "
        "(hyperparameter values, dead state, and no-op weight_decay_mode ignored)",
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
        description="Best behaviorally distinct optimizer architectures across a telemetry JSONL's full history"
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
    total_structural = len({structural_fingerprint(r["genome"]) for r in all_records})
    total_behavioral = len({behavioral_fingerprint(r["genome"]) for r in all_records})

    results = best_diverse(args.path, top=args.top, run_id=args.run_id)
    print(_format(results, args.path, len(all_records), total_structural, total_behavioral))


if __name__ == "__main__":
    main()
