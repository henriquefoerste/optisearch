"""Compiles an `OptimizerGenome` into a real `torch.optim.Optimizer`.

Per step, for each parameter:

1. A snapshot `EvalEnv` is built from the state buffers' values *as of the
   start of this step* (t-1) plus the (possibly weight-decay-adjusted)
   gradient.
2. Every `state_defs` expression AND `direction_expr`/`scale_expr` are
   evaluated once against that single, immutable snapshot -- never against
   each other's freshly computed results. Anything that needs "this step's
   already-updated X" (AdaBelief's belief term, Nesterov's lookahead, Adam's
   bias correction) gets it by re-evaluating the same sub-expression against
   the shared snapshot, not by reading a partially-updated buffer. This is
   what lets a single order-free `eval()` sweep be correct (see
   `dsl/nodes.py` module docstring) instead of needing a dependency graph.
3. Only after all of the above is computed are the state buffers
   overwritten with their new values, and the parameter is updated.
"""

from __future__ import annotations

import torch

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import EvalEnv

_STEP_KEY = "_step_count"  # reserved; must not collide with a state_defs name


def _orthogonalize_grad(grad: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """OrthoGrad (Zhu et al.): replace `grad` with the component orthogonal
    to the current parameter vector, rescaled to preserve `grad`'s original
    norm. A grad-preprocessing step applied once, before anything else --
    matches the reference implementation's "subtract the radial component,
    then rescale" order exactly."""
    w = p.reshape(-1)
    g = grad.reshape(-1)
    proj = torch.dot(w, g) / (torch.dot(w, w) + 1e-30)
    g_ortho = g - proj * w
    g_ortho_scaled = g_ortho * (g.norm(2) / (g_ortho.norm(2) + 1e-30))
    return g_ortho_scaled.view_as(grad)


def _lars_trust_ratio(grad: torch.Tensor, p: torch.Tensor, trust_coeff: float) -> torch.Tensor:
    """LARS (You et al.): `trust_coeff * ||p|| / ||grad||` (1.0 if either
    norm is exactly 0), computed from the PRE-weight-decay gradient (the
    reference implementation measures `||grad||` before folding in weight
    decay, then applies the ratio to the post-decay gradient -- so this must
    be called before decay is added, with the ratio applied after). Skipped
    entirely for 1-D (or 0-D) parameters (biases etc.), matching the
    reference's `p.ndim > 1` guard -- same idiom as `Centralize`. Must run
    BEFORE the gradient enters any momentum buffer -- unlike
    `weight_decay_mode`/`cautious`/`orthogonalize_grad`, this can't be
    expressed as a `scale_expr` multiplier on the *final* direction, because
    the ratio needs to modulate what accumulates into the momentum buffer
    at each step (the two are only equivalent if the ratio never changes
    across steps, which it does)."""
    if p.ndim <= 1:
        return torch.ones((), dtype=grad.dtype, device=grad.device)
    grad_norm = grad.norm()
    param_norm = p.norm()
    if grad_norm == 0 or param_norm == 0:
        return torch.ones((), dtype=grad.dtype, device=grad.device)
    return trust_coeff * param_norm / grad_norm


class CompiledOptimizer(torch.optim.Optimizer):
    def __init__(self, params, genome: OptimizerGenome, lr: float, **hyperparams):
        if _STEP_KEY in genome.state_defs:
            raise ValueError(f"{_STEP_KEY!r} is reserved and cannot be a state buffer name")
        defaults = dict(hyperparams)
        defaults["lr"] = lr
        self.genome = genome
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        genome = self.genome

        for group in self.param_groups:
            lr = group["lr"]
            group_hyperparams = {k: v for k, v in group.items() if k != "params"}

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise NotImplementedError("CompiledOptimizer does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state[_STEP_KEY] = 0
                    for name in genome.state_defs:
                        state[name] = torch.zeros_like(p)
                state[_STEP_KEY] += 1
                step = state[_STEP_KEY]

                grad_eff = grad
                if genome.orthogonalize_grad:
                    grad_eff = _orthogonalize_grad(grad_eff, p)
                if genome.lars_trust_ratio:
                    trust_coeff = group_hyperparams.get("trust_coeff", 0.001)
                    trust_ratio = _lars_trust_ratio(grad_eff, p, trust_coeff)
                if genome.weight_decay_mode == "coupled":
                    wd = group_hyperparams.get("weight_decay", 0.0)
                    grad_eff = grad_eff + wd * p
                if genome.lars_trust_ratio:
                    grad_eff = grad_eff * trust_ratio

                old_state_snapshot = {name: state[name] for name in genome.state_defs}
                env = EvalEnv(
                    grad=grad_eff,
                    state=old_state_snapshot,
                    step=step,
                    hyperparams=group_hyperparams,
                    param=p,
                    lr=lr,
                )

                new_state_values = {
                    name: expr.eval(env) for name, expr in genome.state_defs.items()
                }
                direction = genome.direction_expr.eval(env)
                scale = genome.scale_expr.eval(env)
                update = direction * scale

                if genome.cautious:
                    mask = (update * grad_eff > 0).to(update.dtype)
                    denom = mask.mean().clamp_min(1e-6)
                    update = update * mask / denom

                for name, value in new_state_values.items():
                    state[name].copy_(value)

                if genome.weight_decay_mode == "decoupled":
                    wd = group_hyperparams.get("weight_decay", 0.0)
                    p.mul_(1.0 - lr * wd)

                p.add_(update, alpha=-lr)

        return loss


def compile(genome: OptimizerGenome, params, lr: float, **overrides) -> CompiledOptimizer:
    """Build a `CompiledOptimizer` from a genome. `overrides` take
    precedence over `genome.hyperparams` (e.g. for hyperparameter sweeps
    without touching the genome itself)."""
    hyperparams = dict(genome.hyperparams)
    hyperparams.update(overrides)
    return CompiledOptimizer(params, genome=genome, lr=lr, **hyperparams)
