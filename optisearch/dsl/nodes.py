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
class Sigmoid(Node):
    """Elementwise logistic sigmoid. Needed for soft-gating mechanisms
    (MAGMA-style blockwise gates, RS-MR's alignment gates) that scale an
    update by `sigmoid(some alignment/magnitude signal)` rather than a hard
    threshold."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        return torch.sigmoid(self.x.eval(env))


@_register
@dataclasses.dataclass
class Transpose(Node):
    """Swaps the last two dimensions (`.transpose(-2, -1)`, torch's `.mT`
    convention) -- e.g. a building block for Gram-style `x @ x.T` terms
    (Newton-Schulz/polar orthogonalization). No-op for `ndim < 2` (a vector
    has no second dimension to swap), same guard idiom as `Centralize`.

    ALSO a no-op whenever swapping would actually change the shape (any
    non-square last two dimensions) -- confirmed live: this DSL applies one
    genome across every parameter regardless of shape (`dsl/compiler.py`),
    and most real `nn.Linear` weights are NOT square, so a bare
    `Transpose(x)` reachable as a state/direction/scale expression silently
    turned a `(64, 32)` parameter's update into shape `(32, 64)` -- which
    crashes the compiler's in-place `p.add_`/`state[name].copy_` the moment
    a non-square parameter hits it (validate.py's dry run alone never
    catches this: its fixed `(4, 4)` shape is square). Without static
    tensor-kind typing (Appendix B.5 in the OPTScientist paper; not yet
    implemented here), the only way to keep every node safely
    same-shape-in-same-shape-out is to check the actual invariant at eval
    time rather than assume the caller only ever composes this into a
    square-producing context."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim < 2:
            return value
        transposed = value.transpose(-2, -1)
        if transposed.shape != value.shape:
            return value
        return transposed


@_register
@dataclasses.dataclass
class Diag(Node):
    """Zeroes every off-diagonal element of `x`, keeping `x`'s own shape
    (rectangular tensors use the `min(rows, cols)`-length diagonal, matching
    `torch.diagonal`'s default) -- a shape-PRESERVING diagonal mask, not the
    shape-changing "vector -> diagonal matrix" reading of `diag`, so it
    composes with every other node here (all same-shape-in-same-shape-out).
    Useful for a `P_t = diag(p_t)` diagonal-preconditioning mask (Appendix
    A.4). No-op for `ndim < 2`, same guard idiom as `Transpose`."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim < 2:
            return value
        rows, cols = value.shape[-2], value.shape[-1]
        n = min(rows, cols)
        idx = torch.arange(n, device=value.device)
        mask = torch.zeros_like(value)
        mask[..., idx, idx] = 1.0
        return value * mask


@_register
@dataclasses.dataclass
class Outer(Node):
    """Rank-1 outer contraction of `a` and `b`. `RowMean`/`ColMean` already
    keep their input's rank (`keepdim=True`), so `Outer(RowMean(x),
    ColMean(x))` needs no special handling at all: `(rows, 1) * (1, cols)`
    broadcasts straight into the `(rows, cols)` rank-1 reconstruction of
    `x`, the same shape as `x` itself.

    A bare 1-D operand (`ndim <= 1`) is a DIFFERENT, unsafe case: promoting
    it to an explicit row/column vector unconditionally (an earlier version
    of this node did exactly that) silently turns a 1-D parameter's own
    gradient into a 2-D output -- e.g. `Outer(Grad(), Grad())` on a 1-D bias
    parameter produced a `(n, n)` matrix where the compiler needs shape
    `(n,)`, which crashes `p.add_` (this DSL applies one genome across every
    parameter regardless of shape -- see `dsl/compiler.py` -- so a node
    cannot assume it will only ever run against 2-D matrices). The promotion
    is therefore only ever attempted when `env.param` is itself >= 2-D
    (a real matrix parameter) AND the operand's element count matches the
    corresponding side of `env.param`'s shape -- the one case where "this
    1-D vector is meant to broadcast as a row/column of THIS matrix" is
    actually unambiguous. Anything else (including every currently-existing
    1-D primitive fed straight in) falls through to a plain elementwise
    product, identical to `Mul` -- safe, never rank-changing, by
    construction."""

    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        av = self.a.eval(env)
        bv = self.b.eval(env)
        if env.param is not None and env.param.ndim >= 2:
            rows, cols = env.param.shape[-2], env.param.shape[-1]
            if av.ndim <= 1 and av.numel() == rows:
                av = av.reshape(-1, 1)
            if bv.ndim <= 1 and bv.numel() == cols:
                bv = bv.reshape(1, -1)
        return av * bv


@_register
@dataclasses.dataclass
class RowMean(Node):
    """Per-row mean: reduces over the LAST dimension, keepdim=True, so the
    result broadcasts back against the full tensor -- for a 2-D `(rows,
    cols)` matrix this is one value per row (`(rows, 1)`), the "row
    statistic" the OPTScientist DSL calls `row_mean`. Well-defined for any
    rank >= 1 by construction (`dim=-1` always exists); a 1-D tensor
    degenerates to a single whole-tensor scalar, since there is no row/
    column distinction left to make. No-op for `ndim == 0` (nothing to
    reduce)."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim == 0:
            return value
        return value.mean(dim=-1, keepdim=True)


@_register
@dataclasses.dataclass
class ColMean(Node):
    """Per-column mean: reduces over the FIRST dimension, keepdim=True --
    mirrors `RowMean` (`dim=0` instead of `dim=-1`); for a 2-D matrix this
    is one value per column (`(1, cols)`)."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim == 0:
            return value
        return value.mean(dim=0, keepdim=True)


@_register
@dataclasses.dataclass
class RowRMS(Node):
    """Per-row RMS magnitude (`sqrt(mean(x^2))` over the last dimension,
    keepdim=True) -- the row-statistic counterpart of `Norm`'s whole-tensor
    magnitude, e.g. the denominator in Muon-style row-normalization
    (`x / RowRMS(x)`). Same `dim=-1`/no-op-for-0-d convention as
    `RowMean`."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim == 0:
            return value.abs()
        return torch.sqrt((value * value).mean(dim=-1, keepdim=True).clamp_min(0))


@_register
@dataclasses.dataclass
class ColRMS(Node):
    """Per-column RMS magnitude, mirrors `RowRMS` (`dim=0` instead of
    `dim=-1`)."""

    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim == 0:
            return value.abs()
        return torch.sqrt((value * value).mean(dim=0, keepdim=True).clamp_min(0))


def _block_view(x: torch.Tensor) -> tuple[torch.Tensor, torch.Size]:
    """Reshapes any-rank `x` (`ndim >= 1`) into a 2-D `(dim0, rest)` view for
    block statistics -- dim 0 stays the "row" axis (same convention
    `Centralize` already uses), every other dimension flattens into a single
    "column" axis. The caller reshapes the (same-shape) result back with
    `.reshape(shape)`."""
    shape = x.shape
    return x.reshape(shape[0], -1), shape


def _block_stat(x2d: torch.Tensor, block_size: int, squared: bool) -> torch.Tensor:
    """Per-block mean (or mean-of-squares, if `squared`) of `x2d`, broadcast
    back to `x2d`'s own shape. Each dimension's block size is independently
    clamped to that dimension's actual extent (`min(block_size, rows)` /
    `min(block_size, cols)`) so a skinny `(n, 1)` view (e.g. a 1-D tensor
    routed through `_block_view`) blocks only along the axis that actually
    has more than one element, instead of diluting the single real column
    with padding. Zero-pads up to a whole number of blocks before
    reshaping -- a documented approximation when a dimension isn't evenly
    divisible: the last, partial block is averaged together with zero
    padding, which slightly UNDERSTATES that block's true magnitude; exact
    whenever `block_size` divides the (clamped) dimension."""
    rows, cols = x2d.shape
    bs_r = max(1, min(block_size, rows))
    bs_c = max(1, min(block_size, cols))
    pad_r = (-rows) % bs_r
    pad_c = (-cols) % bs_c
    padded = torch.nn.functional.pad(x2d, (0, pad_c, 0, pad_r)) if (pad_r or pad_c) else x2d
    padded_rows, padded_cols = padded.shape
    blocks = padded.reshape(padded_rows // bs_r, bs_r, padded_cols // bs_c, bs_c)
    values = blocks * blocks if squared else blocks
    block_val = values.mean(dim=(1, 3))
    full = block_val.repeat_interleave(bs_r, dim=0).repeat_interleave(bs_c, dim=1)
    return full[:rows, :cols]


@_register
@dataclasses.dataclass
class BlockRMS(Node):
    """Per-block RMS magnitude of `x`, broadcast back to `x`'s full shape --
    the block-granularity counterpart of `RowRMS`/`Norm`, e.g. the "compact
    block-level state" damping term MAGMA-style gates use. `x` is first
    reshaped to a `(dim0, rest)` 2-D view (see `_block_view`), so this is
    well-defined for any tensor rank, then split into `block_size x
    block_size` tiles by `_block_stat`."""

    block_size_key: str
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim == 0:
            return value.abs()
        x2d, shape = _block_view(value)
        block_size = max(1, int(round(env.hyperparams[self.block_size_key])))
        rms = torch.sqrt(_block_stat(x2d, block_size, squared=True).clamp_min(0))
        return rms.reshape(shape)


@_register
@dataclasses.dataclass
class BlockMask(Node):
    """Zeroes every block of `x` whose block-level RMS falls below
    `threshold_key` (compared blockwise, then broadcast back), keeping the
    rest of `x` unchanged -- a block-granularity structured mask (Appendix
    A.5: "structured masks can further suppress unreliable ... blocks"),
    mirroring `ClipNorm`'s keyed-threshold convention."""

    threshold_key: str
    block_size_key: str
    x: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        value = self.x.eval(env)
        if value.ndim == 0:
            return value
        x2d, shape = _block_view(value)
        block_size = max(1, int(round(env.hyperparams[self.block_size_key])))
        threshold = env.hyperparams[self.threshold_key]
        rms = torch.sqrt(_block_stat(x2d, block_size, squared=True).clamp_min(0))
        mask = (rms >= threshold).to(x2d.dtype)
        return (x2d * mask).reshape(shape)


@_register
@dataclasses.dataclass
class BlockCosSim(Node):
    """Per-block cosine similarity between `a` and `b`
    (`mean(a*b) / (sqrt(mean(a^2)) * sqrt(mean(b^2)) + eps)` inside each
    block, broadcast back to full shape -- the per-block `N` in the classic
    `sum`-based cosine-similarity formula cancels between numerator and
    denominator, so block MEANS give the identical ratio without needing
    the block's element count at all). This is the mechanism behind RS-MR's
    momentum/gradient alignment gates (`block_cossim(m_t, g_t)`). Both
    operands are reshaped through the same `(dim0, rest)` 2-D view (see
    `_block_view`); `a` and `b` must already share a shape (typically both
    are `Grad()`/`StateRef()` reads of the same parameter)."""

    block_size_key: str
    a: Node
    b: Node

    def eval(self, env: EvalEnv) -> torch.Tensor:
        av = self.a.eval(env)
        bv = self.b.eval(env)
        if av.ndim == 0:
            denom = av.abs() * bv.abs() + 1e-8
            return (av * bv) / denom
        a2d, shape = _block_view(av)
        b2d, _ = _block_view(bv)
        block_size = max(1, int(round(env.hyperparams[self.block_size_key])))
        mean_ab = _block_stat(a2d * b2d, block_size, squared=False)
        rms_a = torch.sqrt(_block_stat(a2d, block_size, squared=True).clamp_min(0))
        rms_b = torch.sqrt(_block_stat(b2d, block_size, squared=True).clamp_min(0))
        cossim = mean_ab / (rms_a * rms_b + 1e-8)
        return cossim.reshape(shape)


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
