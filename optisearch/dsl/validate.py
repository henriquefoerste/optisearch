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
from optisearch.dsl.nodes import StateRef, iter_nodes, tree_depth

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
    return _validate_dry_run(genome, dry_run_shape, dry_run_steps, grad_seed, magnitude_bound, lr)
