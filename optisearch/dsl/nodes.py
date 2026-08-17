"""Typed primitive nodes for the optimizer DSL.

An optimizer is expressed as a tree of `Node`s. Each node's `eval` reads from
a single, immutable `EvalEnv` snapshot representing the state *at the start
of the current step* (i.e. `t-1`). Nothing in this module mutates state or
depends on evaluation order between nodes: if two sub-expressions both need
"this step's freshly computed momentum", they simply repeat the same
sub-expression against the shared `t-1` snapshot rather than referencing a
not-yet-committed value. That is what makes a single, order-free `eval()`
sweep sufficient (see `dsl/compiler.py` for how the snapshot is assembled and
committed).

Subclasses are plain dataclasses whose fields are either other `Node`s
(operands) or JSON-primitive keys (`str`) used to look up a value in
`EvalEnv.hyperparams` / `EvalEnv.state`. `to_dict`/`from_dict`/`children` are
implemented once, generically, from those dataclass fields, so adding a new
primitive never requires touching serialization or traversal code.
"""

from __future__ import annotations

import abc
import dataclasses
import math

import torch

_REGISTRY: dict[str, type[Node]] = {}


def _register(cls: type[Node]) -> type[Node]:
    _REGISTRY[cls.__name__] = cls
    return cls


@dataclasses.dataclass
class EvalEnv:
    """Immutable snapshot a genome's expressions are evaluated against."""

    grad: torch.Tensor
    state: dict[str, torch.Tensor]
    step: int
    hyperparams: dict[str, float]
    # Current parameter value, for optimizers whose update depends on the
    # parameter's own magnitude (LARS/LAMB-style trust ratios). Optional so
    # existing EvalEnv construction sites (tests, validate.py's dry run
    # before this was added) keep working; the compiler always sets it.
    param: torch.Tensor | None = None
    # The learning rate this step will be scaled by (the compiler always
    # applies `lr` as an OUTER multiplier via `alpha=-lr`, never inside the
    # tree) -- exposed here, not via `hyperparams`, specifically so a
    # formula that needs `lr` inside a *nonlinear* op (AdaBound's clamp
    # bounds, which don't scale linearly with `lr` the way e.g. AdaMod's
    # EMA-then-min does) can reference it without colliding with
    # `CompiledOptimizer.__init__`'s reserved `lr` keyword argument.
    lr: float = 0.0


class Node(abc.ABC):
    """Base class for DSL expression-tree nodes. See module docstring."""

    @abc.abstractmethod
    def eval(self, env: EvalEnv) -> torch.Tensor:
        ...

    def children(self) -> list[Node]:
        return [
            value
            for f in dataclasses.fields(self)
            if isinstance(value := getattr(self, f.name), Node)
        ]

    def to_dict(self) -> dict:
        d: dict = {"type": type(self).__name__}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            d[f.name] = value.to_dict() if isinstance(value, Node) else value
        return d

    @staticmethod
    def from_dict(d: dict) -> Node:
        d = dict(d)
        node_cls = _REGISTRY[d.pop("type")]
        kwargs = {}
        for f in dataclasses.fields(node_cls):
            raw = d[f.name]
            if isinstance(raw, dict) and "type" in raw:
                kwargs[f.name] = Node.from_dict(raw)
            else:
                kwargs[f.name] = raw
        return node_cls(**kwargs)


def iter_nodes(node: Node):
    """Pre-order traversal of `node` and all its descendants."""
    yield node
    for child in node.children():
        yield from iter_nodes(child)


def count_nodes(node: Node) -> int:
    return sum(1 for _ in iter_nodes(node))


def tree_depth(node: Node) -> int:
    kids = node.children()
    if not kids:
        return 1
    return 1 + max(tree_depth(c) for c in kids)


# --- Leaves -----------------------------------------------------------------


@_register
@dataclasses.dataclass
class Grad(Node):
    def eval(self, env: EvalEnv) -> torch.Tensor:
        return env.grad


@_register
@dataclasses.dataclass
class StateRef(Node):
    name: str

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return env.state[self.name]


@_register
@dataclasses.dataclass
class Param(Node):
    """The current parameter value `p` (as of the start of this step, same
    as everything else -- weight decay's in-place `p.mul_`/`p.add_` in
    `compiler.py` always runs after tree evaluation, so this never sees a
    partially-updated `p`). Needed for magnitude-aware optimizers like
    LARS/LAMB whose scale depends on `‖p‖`, not just the gradient/state."""

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return env.param


@_register
@dataclasses.dataclass
class LR(Node):
    """The current learning rate (`env.lr`), for the rare formula that needs
    it *inside* a nonlinear operation (see `EvalEnv.lr`'s docstring for why
    that's different from the usual case)."""

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.as_tensor(env.lr, dtype=env.grad.dtype, device=env.grad.device)


@_register
@dataclasses.dataclass
class StepValue(Node):
    """The raw step count (1-indexed, same convention as `BiasCorrect`) as
    a broadcastable scalar. Most step-dependence in this DSL goes through
    `BiasCorrect`/`DebiasWeight` (both `beta**step`-shaped); this is for the
    rarer case of *linear* step-dependence, e.g. AdaBound's bound schedule
    `1 - 1/(gamma*step + 1)`, built from this plus existing arithmetic ops."""

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.as_tensor(float(env.step), dtype=env.grad.dtype, device=env.grad.device)


@_register
@dataclasses.dataclass
class Const(Node):
    """A scalar hyperparameter, always looked up by key (never a bare
    literal) so a mutation that perturbs `hyperparams[key]` moves every use
    of it consistently, including duplicated inline sub-expressions."""

    key: str

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.as_tensor(
            env.hyperparams[self.key], dtype=env.grad.dtype, device=env.grad.device
        )


# --- Unary --------------------------------------------------------------


@_register
@dataclasses.dataclass
class Sign(Node):
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.sign(self.x.eval(env))


@_register
@dataclasses.dataclass
class Abs(Node):
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.abs(self.x.eval(env))


@_register
@dataclasses.dataclass
class Sqrt(Node):
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.sqrt(self.x.eval(env).clamp_min(0))


@_register
@dataclasses.dataclass
class Square(Node):
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        return value * value


@_register
@dataclasses.dataclass
class Neg(Node):
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return -self.x.eval(env)


@_register
@dataclasses.dataclass
class Rsqrt(Node):
    """`1 / (sqrt(x) + eps)` -- eps OUTSIDE the sqrt, matching Adam/AdamW's
    `m_hat / (sqrt(v_hat) + eps)`. `1/sqrt(x+eps)` (eps inside) is a
    different, non-equivalent formula and must not be used here."""

    eps_key: str
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env).clamp_min(0)
        eps = env.hyperparams[self.eps_key]
        return 1.0 / (torch.sqrt(value) + eps)


@_register
@dataclasses.dataclass
class Centralize(Node):
    """Gradient centralization: subtract the mean over all dims except dim
    0. No-op for 1-D (or 0-D) tensors, where there is no such reduction."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim <= 1:
            return value
        dims = list(range(1, value.ndim))
        return value - value.mean(dim=dims, keepdim=True)


@_register
@dataclasses.dataclass
class ClipNorm(Node):
    """Per-tensor norm clipping. Global (across-all-params) clipping would
    need a two-pass step (all updates -> global norm -> rescale), which does
    not fit the "compile one tree, apply per-parameter" model; if that is
    ever needed it belongs as an optimizer-level flag applied to `grad`
    before tree evaluation, not as a DSL node."""

    max_norm_key: str
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        max_norm = env.hyperparams[self.max_norm_key]
        norm = value.norm()
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        return value * scale


@_register
@dataclasses.dataclass
class Norm(Node):
    """Whole-tensor L2 norm (`x.norm()`), a 0-dim tensor that broadcasts
    against the rest of the tree. For optimizers whose scale depends on a
    tensor's OVERALL magnitude rather than a per-element quantity --
    LARS/LAMB's trust ratio `‖p‖/‖update‖`, NovoGrad's per-tensor second
    moment (`Square(Norm(x))` gives the sum-of-squares that feeds it)."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return self.x.eval(env).norm()


@_register
@dataclasses.dataclass
class Mean(Node):
    """Whole-tensor mean (`x.mean()`), broadcast scalar."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return self.x.eval(env).mean()


@_register
@dataclasses.dataclass
class Pow(Node):
    """`x ** exponent`, exponent a fixed hyperparameter (looked up by key,
    like `Rsqrt`'s `eps_key`). Base is clamped to >=0 first, the same
    negative-input guard `Sqrt` already uses, since a fractional exponent on
    a negative base is NaN."""

    exponent_key: str
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        exponent = env.hyperparams[self.exponent_key]
        return self.x.eval(env).clamp_min(0) ** exponent


@_register
@dataclasses.dataclass
class Clamp(Node):
    """Elementwise clamp between two sub-expressions `lo`/`hi` (not fixed
    hyperparameter keys, since bounds like AdaBound's are themselves
    step-dependent formulas, not constants)."""

    x: Node
    lo: Node
    hi: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return self.x.eval(env).clamp(min=self.lo.eval(env), max=self.hi.eval(env))


# --- Binary -------------------------------------------------------------


@_register
@dataclasses.dataclass
class Add(Node):
    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return self.a.eval(env) + self.b.eval(env)


@_register
@dataclasses.dataclass
class Sub(Node):
    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return self.a.eval(env) - self.b.eval(env)


@_register
@dataclasses.dataclass
class Mul(Node):
    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return self.a.eval(env) * self.b.eval(env)


@_register
@dataclasses.dataclass
class Div(Node):
    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return self.a.eval(env) / self.b.eval(env)


@_register
@dataclasses.dataclass
class Max(Node):
    """Elementwise max. Needed for AdaMax's infinity-norm second-moment
    buffer (`u_t = max(beta2*u_{t-1}, |g_t|+eps)`); broadcasts like the
    other binary ops, so `Max(a, Const(k))` works for a per-tensor floor/cap."""

    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.maximum(self.a.eval(env), self.b.eval(env))


@_register
@dataclasses.dataclass
class Min(Node):
    """Elementwise min, mirrors `Max`. Needed for AdaMod's EMA-smoothed
    step-size clip (`min(update, smoothed_update)`)."""

    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.minimum(self.a.eval(env), self.b.eval(env))


@_register
@dataclasses.dataclass
class Lerp(Node):
    """`Lerp(beta)(a, b) = beta*a + (1-beta)*b`. Used both for EMA-style
    state updates (`Lerp(beta)(StateRef("m"), Grad())`) and for blended
    directions (e.g. Lion's `beta1`-blend of momentum and gradient)."""

    beta_key: str
    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        beta = env.hyperparams[self.beta_key]
        return beta * self.a.eval(env) + (1.0 - beta) * self.b.eval(env)


# --- Composite ------------------------------------------------------------


@_register
@dataclasses.dataclass
class BiasCorrect(Node):
    """`inner / (1 - beta**step)`, Adam-style bias correction. `env.step`
    must be 1-indexed (first call to `.eval()` uses step=1) so the
    denominator is never zero."""

    beta_key: str
    inner: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        beta = env.hyperparams[self.beta_key]
        value = self.inner.eval(env)
        denom = 1.0 - beta**env.step
        return value / denom


@_register
@dataclasses.dataclass
class DebiasWeight(Node):
    """`1 - beta**step` as a standalone value -- the same denominator
    `BiasCorrect` divides by internally, exposed here so it can be combined
    with other primitives (e.g. `Sqrt(DebiasWeight("beta2"))`, needed by
    AdaMod's step-size smoothing) instead of only being usable as
    `BiasCorrect`'s fixed divide-by-this-denominator composite."""

    beta_key: str

    def eval(self, env: EvalEnv) -> torch.Tensor:
        beta = env.hyperparams[self.beta_key]
        return torch.as_tensor(1.0 - beta**env.step, dtype=env.grad.dtype, device=env.grad.device)


@_register
@dataclasses.dataclass
class Rectify(Node):
    """RAdam's variance-rectification term `r_t`: a pure step/beta2 scalar
    (no tensor dependency at all), computed exactly as in the paper --
    returns `0.0` (i.e. "skip this step's update", since it multiplies into
    `scale_expr`) below `threshold_key` (`n_sma_threshold`, typically 5),
    otherwise the rectification ratio. Pairs with a *non*-bias-corrected
    `Rsqrt(eps_key, v_expr)` for `scale_expr` -- RAdam's `v` is used raw,
    since this term substitutes for what would otherwise be `v`'s bias
    correction."""

    beta2_key: str
    threshold_key: str

    def eval(self, env: EvalEnv) -> torch.Tensor:
        beta2 = env.hyperparams[self.beta2_key]
        threshold = env.hyperparams[self.threshold_key]
        step = env.step

        rho_inf = 2.0 / (1.0 - beta2) - 1.0
        bias_correction2 = 1.0 - beta2**step
        rho_t = rho_inf - 2.0 * step * (beta2**step) / bias_correction2

        if rho_t >= threshold:
            rt = math.sqrt(
                bias_correction2
                * (rho_t - 4)
                * (rho_t - 2)
                * rho_inf
                / ((rho_inf - 4) * (rho_inf - 2) * rho_t)
            )
        else:
            rt = 0.0

        return torch.as_tensor(rt, dtype=env.grad.dtype, device=env.grad.device)
