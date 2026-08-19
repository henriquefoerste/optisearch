"""Static + dry-run validation for `OptimizerGenome`s.

Mutation/crossover operators are allowed to produce invalid genomes (e.g. a
`StateRef` to a buffer that got pruned, or a swapped-in node referencing a
hyperparameter key that doesn't exist); it is `evolution/loop.py`'s job to
call `validate_genome` after every mutation/crossover and retry/fallback
rather than ever handing a broken genome to the (expensive) fitness
evaluator.
"""

from __future__ import annotations

import dataclasses

import torch

from optisearch.dsl.compiler import compile
from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Grad, StateRef, iter_nodes, tree_depth

DEFAULT_MAX_DEPTH = 12
DEFAULT_DRY_RUN_SHAPE = (4, 4)
DEFAULT_DRY_RUN_STEPS = 5
DEFAULT_MAGNITUDE_BOUND = 1e6
DEFAULT_DRY_RUN_LR = 0.01


@dataclasses.dataclass
class ValidationResult:
    valid: bool
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.valid


def _named_trees(genome: OptimizerGenome):
    yield from genome.state_defs.items()
    yield "direction", genome.direction_expr
    yield "scale", genome.scale_expr


def _validate_static(genome: OptimizerGenome, max_depth: int) -> ValidationResult:
    for root_name, root in _named_trees(genome):
        depth = tree_depth(root)
        if depth > max_depth:
            return ValidationResult(
                False, f"{root_name}: tree depth {depth} exceeds max_depth={max_depth}"
            )
        for node in iter_nodes(root):
            if isinstance(node, StateRef):
                if node.name not in genome.state_defs:
                    return ValidationResult(
                        False,
                        f"{root_name}: StateRef({node.name!r}) has no matching state_defs entry",
                    )
                continue
            for f in dataclasses.fields(node):
                if f.name == "key" or f.name.endswith("_key"):
                    key = getattr(node, f.name)
                    if key not in genome.hyperparams:
                        return ValidationResult(
                            False,
                            f"{root_name}: {type(node).__name__} references hyperparam "
                            f"{key!r} not in genome.hyperparams",
                        )
    return ValidationResult(True)


def _reachable_from_update(genome: OptimizerGenome):
    """`direction_expr`/`scale_expr` and everything reachable from them by
    following a `StateRef` into the `state_defs` entry it names,
    transitively. A `state_defs` entry that's never read back from
    `direction`/`scale` -- even indirectly through another state buffer --
    has ZERO effect on the compiled update: `compiler.py` always computes
    and commits every `state_defs` entry every step regardless of whether
    anything reads it, so a buffer nothing points to is dead code, not part
    of "the update" in any behavioral sense. `visited` guards against a
    `state_defs` reference cycle (e.g. "v" referencing "m" which
    references "v")."""
    visited: set[str] = set()

    def walk(node):
        for n in iter_nodes(node):
            yield n
            if isinstance(n, StateRef) and n.name in genome.state_defs and n.name not in visited:
                visited.add(n.name)
                yield from walk(genome.state_defs[n.name])

    yield from walk(genome.direction_expr)
    yield from walk(genome.scale_expr)


def _validate_uses_grad(genome: OptimizerGenome) -> ValidationResult:
    """A genome whose compiled update never actually depends on `Grad()`
    isn't a malformed instance of a working idea (that's what
    `_validate_static`/`_validate_dry_run` catch) -- it isn't gradient-based
    optimization at all, e.g. a genome whose `direction_expr`/`scale_expr`
    reduced (via mutation/crossover, most often in a seedless population
    with no known-optimizer seed to anchor it) to `Const`/`DebiasWeight`/
    `Param`-only expressions with no dependence on the data whatsoever.
    Such a genome can never diverge -- nothing about its update depends on
    the gradient -- so it's immune to every other validation check AND the
    fitness function's divergence penalty alike, letting it quietly
    outcompete genuinely gradient-based candidates (which are simply harder
    to get numerically right) by default rather than on merit. Confirmed in
    practice: a seedless island's top-10-by-fitness genome after 120
    generations was exactly this (`direction_expr=Const("max_norm")`),
    tied in fitness with the best genome that actually reached `Grad()`
    anywhere in 3840 evaluations.

    Deliberately a WEAK/permissive check -- structural reachability only,
    not "how much the gradient actually influences the output" -- so it
    rules out only total gradient-independence; how much a genome should
    lean on the gradient (a tiny vs. large coefficient, e.g.) is a matter
    of quality, left entirely to ordinary fitness-driven selection."""
    if not any(isinstance(n, Grad) for n in _reachable_from_update(genome)):
        return ValidationResult(
            False, "direction_expr/scale_expr never reach a Grad() node (gradient-independent update)"
        )
    return ValidationResult(True)


def _validate_dry_run(
    genome: OptimizerGenome,
    shape: tuple[int, ...],
    steps: int,
    grad_seed: int,
    magnitude_bound: float,
    lr: float,
) -> ValidationResult:
    try:
        # Both the initial parameter values and the per-step gradients are
        # drawn from `grad_seed`-derived generators (not the global RNG) so
        # this dry run is fully deterministic -- a `Param`/`Norm`/`LARS`
        # genome's finite/non-finite outcome must not depend on whatever
        # state the global torch RNG happened to be in when validation ran.
        init_gen = torch.Generator().manual_seed(grad_seed)
        p = torch.nn.Parameter(torch.randn(shape, generator=init_gen))
        opt = compile(genome, [p], lr=lr)
        g_gen = torch.Generator().manual_seed(grad_seed)
        for _ in range(steps):
            p.grad = torch.randn(shape, generator=g_gen)
            opt.step()
            if not torch.isfinite(p).all():
                return ValidationResult(False, "dry-run produced non-finite parameter values (NaN/Inf)")
            if p.abs().max().item() > magnitude_bound:
                return ValidationResult(
                    False, f"dry-run update magnitude exceeded {magnitude_bound:g}"
                )
    except Exception as exc:  # noqa: BLE001 -- any compile/eval failure is a validation failure
        return ValidationResult(False, f"dry-run raised {type(exc).__name__}: {exc}")
    return ValidationResult(True)


def validate_genome(
    genome: OptimizerGenome,
    max_depth: int = DEFAULT_MAX_DEPTH,
    dry_run_shape: tuple[int, ...] = DEFAULT_DRY_RUN_SHAPE,
    dry_run_steps: int = DEFAULT_DRY_RUN_STEPS,
    grad_seed: int = 0,
    magnitude_bound: float = DEFAULT_MAGNITUDE_BOUND,
    lr: float = DEFAULT_DRY_RUN_LR,
) -> ValidationResult:
    """`lr` defaults to `DEFAULT_DRY_RUN_LR` for standalone/test callers, but
    `evolution/loop.py` and `evolution/population.py` always pass the
    experiment's actual `EvolutionConfig.lr` -- a genome that's only stable
    at lr=0.01 but diverges at the experiment's real (e.g. 0.001 or 0.003)
    learning rate must fail here at the SAME lr the fitness evaluator will
    actually train it at, or this dry run accepts/rejects candidates on a
    scale that has nothing to do with the search."""
    static_result = _validate_static(genome, max_depth)
    if not static_result:
        return static_result
    grad_result = _validate_uses_grad(genome)
    if not grad_result:
        return grad_result
    return _validate_dry_run(genome, dry_run_shape, dry_run_steps, grad_seed, magnitude_bound, lr)
