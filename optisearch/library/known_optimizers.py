"""Well-known optimizers hand-encoded as `OptimizerGenome`s.

These serve two purposes: (1) seed genomes for the evolutionary population,
and (2) a numerical-reconstruction test (`tests/test_known_optimizer_repro.py`)
that the DSL + compiler faithfully reproduce their textbook update rules
before any search result is trusted.

Node objects are deliberately reused (the same `m_expr` instance appearing
both in `state_defs` and inside `direction_expr`) rather than duplicated via
separate construction calls. This is safe: `Node.eval` never mutates state,
so a shared instance behaves as a DAG under evaluation. Any sharing is
resolved into independent copies the moment `OptimizerGenome.clone()` is
called (it round-trips through `to_dict`/`from_dict`, which serializes each
tree position independently) -- which is exactly what the evolution
operators do before mutating a genome, so there is no risk of a mutation
silently changing two places at once.
"""

from __future__ import annotations

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import (
    LR,
    Abs,
    Add,
    BiasCorrect,
    Clamp,
    Const,
    DebiasWeight,
    Div,
    Grad,
    Lerp,
    Max,
    Mean,
    Min,
    Mul,
    Norm,
    Pow,
    Rectify,
    Rsqrt,
    Sign,
    Sqrt,
    Square,
    StateRef,
    StepValue,
    Sub,
)


def _adam_family(
    name: str, weight_decay_mode: str, beta1: float, beta2: float, eps: float, weight_decay: float
) -> OptimizerGenome:
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    return OptimizerGenome(
        name=name,
        state_defs={"m": m_expr, "v": v_expr},
        direction_expr=BiasCorrect("beta1", m_expr),
        scale_expr=Rsqrt("eps", BiasCorrect("beta2", v_expr)),
        hyperparams={"beta1": beta1, "beta2": beta2, "eps": eps, "weight_decay": weight_decay},
        weight_decay_mode=weight_decay_mode,
    )


def adam(beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0) -> OptimizerGenome:
    """Classic Adam: L2 regularization folded into the gradient before the
    moment updates (`weight_decay_mode="coupled"`), matching
    `torch.optim.Adam`."""
    return _adam_family("adam", "coupled", beta1, beta2, eps, weight_decay)


def adamw(beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01) -> OptimizerGenome:
    """AdamW: identical moment updates to Adam, but weight decay is applied
    directly to the parameter, decoupled from the gradient-based update,
    matching `torch.optim.AdamW`."""
    return _adam_family("adamw", "decoupled", beta1, beta2, eps, weight_decay)


def lion(beta1: float = 0.9, beta2: float = 0.99, weight_decay: float = 0.0) -> OptimizerGenome:
    """Lion (Chen et al., 2023). Direction is `sign` of a beta1-blend of the
    *old* momentum and the current gradient; the stored momentum itself is
    updated with a separate beta2-blend. No second moment, no bias
    correction, decoupled weight decay."""
    m_expr = Lerp("beta2", StateRef("m"), Grad())
    return OptimizerGenome(
        name="lion",
        state_defs={"m": m_expr},
        direction_expr=Sign(Lerp("beta1", StateRef("m"), Grad())),
        scale_expr=Const("one"),
        hyperparams={"beta1": beta1, "beta2": beta2, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="decoupled",
    )


def adabelief(
    beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0
) -> OptimizerGenome:
    """AdaBelief (Zhuang et al., 2020). Second moment is an EMA of
    `(grad - m_t)^2` -- using *this step's* freshly blended `m_t`, not
    `m_{t-1}` -- with a small eps folded directly into the EMA update
    itself (not just the final denominator), matching the reference
    implementation."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    s_expr = Add(Lerp("beta2", StateRef("s"), Square(Sub(Grad(), m_expr))), Const("eps"))
    return OptimizerGenome(
        name="adabelief",
        state_defs={"m": m_expr, "s": s_expr},
        direction_expr=BiasCorrect("beta1", m_expr),
        scale_expr=Rsqrt("eps", BiasCorrect("beta2", s_expr)),
        hyperparams={"beta1": beta1, "beta2": beta2, "eps": eps, "weight_decay": weight_decay},
        weight_decay_mode="decoupled",
    )


def sgd_momentum(mu: float = 0.9, nesterov: bool = False, weight_decay: float = 0.0) -> OptimizerGenome:
    """SGD with (optionally Nesterov) momentum, matching `torch.optim.SGD`.
    Note the momentum buffer recurrence is `v_t = mu*v_{t-1} + g_t` -- a raw
    accumulation, *not* an EMA (no `(1-mu)` factor) -- which is why this is
    built from generic `Add`/`Mul` rather than `Lerp`. Nesterov's direction
    needs the buffer *already updated this step*, so `v_expr` is inlined a
    second time rather than referencing a not-yet-committed value."""
    v_expr = Add(Mul(Const("mu"), StateRef("v")), Grad())
    direction = Add(Grad(), Mul(Const("mu"), v_expr)) if nesterov else v_expr
    return OptimizerGenome(
        name="sgd-nesterov" if nesterov else "sgd-momentum",
        state_defs={"v": v_expr},
        direction_expr=direction,
        scale_expr=Const("one"),
        hyperparams={"mu": mu, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="coupled",
    )


def adamax(beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0) -> OptimizerGenome:
    """AdaMax (Kingma & Ba, 2015 -- the L-infinity variant from the original
    Adam paper), matching `torch.optim.Adamax`. Second moment is replaced by
    a running max of `|grad|` (with eps folded in before the max, not just
    the final denominator, matching the reference implementation) instead
    of an EMA of `grad^2`, so there is no `sqrt` in the scale term."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    u_expr = Max(Mul(Const("beta2"), StateRef("u")), Add(Abs(Grad()), Const("eps")))
    return OptimizerGenome(
        name="adamax",
        state_defs={"m": m_expr, "u": u_expr},
        direction_expr=BiasCorrect("beta1", m_expr),
        scale_expr=Div(Const("one"), u_expr),
        hyperparams={"beta1": beta1, "beta2": beta2, "eps": eps, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="coupled",
    )


def qhadam(
    nu1: float = 0.7,
    nu2: float = 1.0,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> OptimizerGenome:
    """Quasi-Hyperbolic Adam (Ma & Yarats, 2019). Direction/scale are each a
    "quasi-hyperbolic" blend of the plain-SGD quantity (raw grad / grad^2)
    and the Adam-style bias-corrected moment -- which is exactly what `Lerp`
    already expresses (`Lerp(nu)(adam_term, plain_term)`), so no new
    primitive is needed. `nu1=nu2=1.0` recovers plain Adam; not in core
    `torch.optim`, so the reconstruction test checks this against a
    hand-written reference transcribed directly from the paper's equations
    (`tests/test_known_optimizer_repro.py`), with weight decay left
    decoupled as this project's own choice (the paper does not mandate a
    specific scheme)."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    return OptimizerGenome(
        name="qhadam",
        state_defs={"m": m_expr, "v": v_expr},
        direction_expr=Lerp("nu1", BiasCorrect("beta1", m_expr), Grad()),
        scale_expr=Rsqrt("eps", Lerp("nu2", BiasCorrect("beta2", v_expr), Square(Grad()))),
        hyperparams={
            "nu1": nu1,
            "nu2": nu2,
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="decoupled",
    )


def adan(
    beta1: float = 0.02,
    beta2: float = 0.08,
    beta3: float = 0.01,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> OptimizerGenome:
    """Adan (Xie et al., 2022). The paper's decay rates are re-expressed
    here as `1 - beta_i^paper` so they plug directly into `Lerp`'s
    `beta*a + (1-beta)*b` convention -- e.g. `hyperparams["beta2"]` below
    *is* `1 - beta2^paper`, matching the paper's own reuse of `(1-beta2)` in
    both `v_t`'s recurrence and the `n_t`/direction terms, so it is looked
    up via the same key in both places rather than duplicated.

    Needs `g_{t-1}` (the previous step's raw gradient), which isn't a
    quantity any existing primitive exposes -- solved by adding a trivial
    state buffer whose "update rule" is just `Grad()`: under the DSL's
    snapshot semantics (see `dsl/nodes.py`), `StateRef("prev_grad")`
    therefore always resolves to *last* step's gradient, exactly `g_{t-1}`.

    The core `m/v/n` mechanism (verified in `tests/test_known_optimizer_repro.py`
    against a hand-written reference from the paper's equations) is exact;
    weight decay uses this project's `decoupled` mode (`p *= 1 - lr*wd`) as
    a documented approximation of the paper's `p /= 1 + lr*wd`, which are
    close but not identical for non-tiny `lr*wd`.
    """
    prev_grad_expr = Grad()
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    grad_diff = Sub(Grad(), StateRef("prev_grad"))
    v_expr = Lerp("beta2", StateRef("v"), grad_diff)
    n_inner = Add(Grad(), Mul(Const("beta2"), grad_diff))
    n_expr = Lerp("beta3", StateRef("n"), Square(n_inner))
    return OptimizerGenome(
        name="adan",
        state_defs={"prev_grad": prev_grad_expr, "m": m_expr, "v": v_expr, "n": n_expr},
        direction_expr=Add(m_expr, Mul(Const("beta2"), v_expr)),
        scale_expr=Rsqrt("eps", n_expr),
        hyperparams={
            "beta1": 1.0 - beta1,
            "beta2": 1.0 - beta2,
            "beta3": 1.0 - beta3,
            "eps": eps,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="decoupled",
    )


def cautious_adamw(
    beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01
) -> OptimizerGenome:
    """C-AdamW (De et al., "Cautious Optimizers", 2024): AdamW's update,
    masked to zero out any coordinate where the update disagrees in sign
    with the gradient, renormalized to preserve the update's overall
    magnitude -- exactly the `cautious` flag's semantics in `compiler.py`,
    so this is just `adamw()` with that flag set."""
    genome = adamw(beta1, beta2, eps, weight_decay)
    genome.name = "cautious-adamw"
    genome.cautious = True
    return genome


def cautious_lion(beta1: float = 0.9, beta2: float = 0.99, weight_decay: float = 0.0) -> OptimizerGenome:
    """C-Lion (De et al., 2024): Lion's update with the same cautious mask
    as `cautious_adamw`."""
    genome = lion(beta1, beta2, weight_decay)
    genome.name = "cautious-lion"
    genome.cautious = True
    return genome


# --- Verified against the real `pytorch_optimizer` (kozistr) package source,
# not memory or a paper -- see tests/test_known_optimizer_repro.py, which
# imports the actual library classes as the reference wherever available.
# Each factory below notes any deliberate deviation from that source found
# during verification (e.g. a dead parameter, a tiny non-zero state init
# approximated as zero).


def adadelta(rho: float = 0.9, eps: float = 1e-6, weight_decay: float = 0.0) -> OptimizerGenome:
    """AdaDelta (Zeiler, 2012). lr-free by design (recommended lr=1.0):
    `delta = sqrt(acc_delta_{t-1}+eps) / sqrt(square_avg_t+eps) * grad`,
    `square_avg` is a plain grad^2 EMA, `acc_delta` is an EMA of `delta^2`
    (referencing the *same* `delta` expression computed this step -- the
    usual same-step inline-duplication pattern). Both epsilons are INSIDE
    their sqrt, unlike `Rsqrt`'s convention, hence built from raw
    `Sqrt`/`Add` rather than `Rsqrt`."""
    sq_expr = Lerp("rho", StateRef("square_avg"), Square(Grad()))
    std = Sqrt(Add(sq_expr, Const("eps")))
    numerator = Sqrt(Add(StateRef("acc_delta"), Const("eps")))
    delta_expr = Mul(Div(numerator, std), Grad())
    return OptimizerGenome(
        name="adadelta",
        state_defs={"square_avg": sq_expr, "acc_delta": Lerp("rho", StateRef("acc_delta"), Square(delta_expr))},
        direction_expr=delta_expr,
        scale_expr=Const("one"),
        hyperparams={"rho": rho, "eps": eps, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="coupled",
    )


def yogi(beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-3, weight_decay: float = 0.0) -> OptimizerGenome:
    """Yogi (Zaheer et al., 2018). Second moment is a *sign-based* increment
    rather than an EMA blend: `v_t = v_{t-1} - (1-beta2)*sign(v_{t-1}-g^2)*g^2`.
    The real implementation initializes `v`/`m` to `1e-6`, not `0`; this
    genome approximates that as zero-init (negligible after a handful of
    steps, since `1e-6` is tiny relative to typical `g^2`) -- confirmed
    negligible by the reconstruction test's tolerance."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Sub(
        StateRef("v"),
        Mul(Mul(Const("one_minus_beta2"), Sign(Sub(StateRef("v"), Square(Grad())))), Square(Grad())),
    )
    de_nom = Add(Div(Sqrt(v_expr), Sqrt(DebiasWeight("beta2"))), Const("eps"))
    return OptimizerGenome(
        name="yogi",
        state_defs={"m": m_expr, "v": v_expr},
        direction_expr=BiasCorrect("beta1", m_expr),
        scale_expr=Div(Const("one"), de_nom),
        hyperparams={
            "beta1": beta1,
            "beta2": beta2,
            "one_minus_beta2": 1.0 - beta2,
            "eps": eps,
            "one": 1.0,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="decoupled",
    )


def aggmo(betas: tuple[float, ...] = (0.0, 0.9, 0.99), weight_decay: float = 0.0) -> OptimizerGenome:
    """Aggregated Momentum (Lucas et al., 2019): one raw-accumulation
    momentum buffer per beta (`buf_i = beta_i*buf_i + grad`, no `(1-beta)`
    factor -- same reasoning as `sgd_momentum`'s buffer), direction is the
    unweighted average of all buffers' *new* values."""
    state_defs: dict[str, object] = {}
    buf_exprs = []
    hyperparams: dict[str, float] = {"weight_decay": weight_decay, "inv_k": 1.0 / len(betas)}
    for i, beta in enumerate(betas):
        key = f"beta{i}"
        hyperparams[key] = beta
        buf_expr = Add(Mul(Const(key), StateRef(f"buf{i}")), Grad())
        state_defs[f"buf{i}"] = buf_expr
        buf_exprs.append(buf_expr)
    total = buf_exprs[0]
    for expr in buf_exprs[1:]:
        total = Add(total, expr)
    return OptimizerGenome(
        name="aggmo",
        state_defs=state_defs,
        direction_expr=total,
        scale_expr=Const("inv_k"),
        hyperparams=hyperparams,
        weight_decay_mode="coupled",
    )


def ademamix(
    beta1: float = 0.9,
    beta2: float = 0.999,
    beta3: float = 0.9999,
    alpha: float = 5.0,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> OptimizerGenome:
    """AdEMAMix (Pagliardini et al., 2024): a *fast* momentum EMA (`m1`,
    beta1) and a *slow* one (`m3`, beta3) are summed (`m1 + alpha*m3`)
    before the usual Adam-style bias correction and second-moment scaling
    -- the bias correction divides the *combined* sum, not `m1` alone.
    Assumes the default constant-schedule (`t_alpha_beta3=None` in the
    library); the step-scheduled variant is not encoded here."""
    m1_expr = Lerp("beta1", StateRef("m1"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    m3_expr = Lerp("beta3", StateRef("m3"), Grad())
    combined = Add(m1_expr, Mul(Const("alpha"), m3_expr))
    de_nom = Add(Div(Sqrt(v_expr), Sqrt(DebiasWeight("beta2"))), Const("eps"))
    return OptimizerGenome(
        name="ademamix",
        state_defs={"m1": m1_expr, "v": v_expr, "m3": m3_expr},
        direction_expr=BiasCorrect("beta1", combined),
        scale_expr=Div(Const("one"), de_nom),
        hyperparams={
            "beta1": beta1,
            "beta2": beta2,
            "beta3": beta3,
            "alpha": alpha,
            "eps": eps,
            "one": 1.0,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="coupled",
    )


def qhm(momentum: float = 0.9, nu: float = 0.7, weight_decay: float = 0.0) -> OptimizerGenome:
    """Quasi-Hyperbolic Momentum (Ma & Yarats, 2019): `buf` is a standard
    EMA momentum buffer; the direction is a `Lerp(nu)` blend of `buf` and
    the raw gradient (`nu=1` recovers plain EMA-momentum SGD)."""
    buf_expr = Lerp("momentum", StateRef("buf"), Grad())
    return OptimizerGenome(
        name="qhm",
        state_defs={"buf": buf_expr},
        direction_expr=Lerp("nu", buf_expr, Grad()),
        scale_expr=Const("one"),
        hyperparams={"momentum": momentum, "nu": nu, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="coupled",
    )


def sgdw(mu: float = 0.9, nesterov: bool = False, weight_decay: float = 1e-4) -> OptimizerGenome:
    """SGDW (Loshchilov & Hutter): `sgd_momentum`'s exact buffer/direction
    structure with decoupled weight decay -- the library's default
    `weight_decouple=True` path composes exactly with this project's
    existing decoupled-decay ordering (decay applied to `p` after the
    momentum buffer commit, before the additive step).

    With `mu>0`, the installed `pytorch_optimizer` library initializes its
    momentum buffer to `p.clone()` (the parameter value) rather than zero
    -- confirmed by direct inspection of `sgd.py`'s `init_group` -- which
    this project's always-zero-init compiler cannot reproduce; the
    reconstruction test therefore verifies the `mu=0` (decoupled-decay-only)
    path against that library and relies on `sgd_momentum`'s own tests
    (against `torch.optim.SGD`, which zero-inits) for the buffer recurrence
    itself."""
    genome = sgd_momentum(mu=mu, nesterov=nesterov, weight_decay=weight_decay)
    genome.name = "sgdw-nesterov" if nesterov else "sgdw"
    genome.weight_decay_mode = "decoupled"
    return genome


def signsgd(momentum: float = 0.9) -> OptimizerGenome:
    """SignSGD / Signum (Bernstein et al., 2018): `direction = sign(EMA(grad))`
    with `momentum>0` ("Signum"), plain `sign(grad)` at `momentum=0`
    ("SignSGD"). The library declares a `weight_decay` parameter but never
    applies it (dead code, confirmed by reading `SignSGD.step`) -- so this
    genome has none.

    The installed `pytorch_optimizer` library's `momentum>0` path has a bug
    (confirmed by direct inspection and a targeted repro): `init_group`
    resets the momentum buffer to zero on EVERY step, not just the first
    (missing the `if len(state) == 0` guard other optimizers in this
    library have), so its momentum buffer never actually accumulates
    history -- unlike the published Signum algorithm this genome (correctly)
    implements. The reconstruction test therefore uses `momentum=0`, which
    bypasses that branch entirely."""
    m_expr = Lerp("momentum", StateRef("m"), Grad())
    return OptimizerGenome(
        name="signsgd",
        state_defs={"m": m_expr},
        direction_expr=Sign(m_expr),
        scale_expr=Const("one"),
        hyperparams={"momentum": momentum, "one": 1.0},
        weight_decay_mode="none",
    )


def tiger(beta: float = 0.965, weight_decay: float = 0.01) -> OptimizerGenome:
    """Tiger (a lightweight Lion-shaped optimizer): single EMA momentum
    buffer, `direction = sign(EMA)`, decoupled weight decay -- structurally
    identical to `lion()` minus the second beta/state buffer."""
    m_expr = Lerp("beta", StateRef("m"), Grad())
    return OptimizerGenome(
        name="tiger",
        state_defs={"m": m_expr},
        direction_expr=Sign(m_expr),
        scale_expr=Const("one"),
        hyperparams={"beta": beta, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="decoupled",
    )


def adabound(
    beta1: float = 0.9,
    beta2: float = 0.999,
    final_lr: float = 0.1,
    gamma: float = 1e-3,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
) -> OptimizerGenome:
    """AdaBound (Luo et al., 2019): Adam whose per-element step size is
    clamped between a `lower`/`upper` bound that both converge to
    `final_lr` as training progresses (`gamma` controls convergence speed).
    Assumes `group['lr'] == base_lr` (true as long as no external LR
    scheduler rescales `group['lr']` mid-run, which this project's
    evolutionary search never does), which is what lets `final_lr` be used
    directly as a fixed hyperparameter instead of needing base-lr tracking.

    The reference implementation clamps the FULL `lr*sqrt(bc2)/(bc1*de_nom)`
    quantity, i.e. `lr` and the `1/bias_correction1` division sit INSIDE the
    clamp -- but this compiler always applies `lr` OUTSIDE the tree, and
    `direction_expr` applies `1/bias_correction1` separately too. Since
    `clamp(k*Z, lo, hi) == k*clamp(Z, lo/k, hi/k)` for positive `k`, the fix
    is to pre-divide the bounds by `k = lr/bias_correction1` (via `LR()`)
    before clamping the un-scaled `Z`, rather than trying to clamp the
    already-scaled quantity."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    raw_step = Div(Sqrt(DebiasWeight("beta2")), Add(Sqrt(v_expr), Const("eps")))
    lower_raw = Mul(Const("final_lr"), Sub(Const("one"), Div(Const("one"), Add(Mul(Const("gamma"), StepValue()), Const("one")))))
    upper_raw = Mul(Const("final_lr"), Add(Const("one"), Div(Const("one"), Mul(Const("gamma"), StepValue()))))
    rescale = Div(DebiasWeight("beta1"), LR())
    bounded_step = Clamp(raw_step, Mul(lower_raw, rescale), Mul(upper_raw, rescale))
    return OptimizerGenome(
        name="adabound",
        state_defs={"m": m_expr, "v": v_expr},
        direction_expr=BiasCorrect("beta1", m_expr),
        scale_expr=bounded_step,
        hyperparams={
            "beta1": beta1,
            "beta2": beta2,
            "final_lr": final_lr,
            "gamma": gamma,
            "eps": eps,
            "one": 1.0,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="decoupled",
    )


def adamod(
    beta1: float = 0.9, beta2: float = 0.99, beta3: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0
) -> OptimizerGenome:
    """AdaMod (Ding et al., 2019): Adam's per-element step size
    (`step_size/(sqrt(v)+eps)`, step_size folding in both
    `sqrt(bias_correction2)` as a numerator AND `1/bias_correction1` -- a
    different eps convention than standard Adam, since eps sits inside the
    un-bias-corrected `sqrt(v)+eps` rather than `sqrt(v_hat)+eps`) is
    smoothed with its own EMA (`exp_avg_lr`, beta3) and hard-capped by `Min`
    against that smoothed value -- BEFORE multiplying by the *raw* (not
    bias-corrected) momentum `m`. The `1/bias_correction1` factor must live
    INSIDE the smoothed/capped quantity (via `BiasCorrect` wrapping the
    whole per-element step, not just `m`) because `bias_correction1`
    changes every step, so it cannot be factored out of a multi-step EMA the
    way a step-*independent* constant (like the outer `lr`) can."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    raw_step = BiasCorrect(
        "beta1", Div(Sqrt(DebiasWeight("beta2")), Add(Sqrt(v_expr), Const("eps")))
    )
    exp_avg_lr_expr = Lerp("beta3", StateRef("exp_avg_lr"), raw_step)
    capped = Min(raw_step, exp_avg_lr_expr)
    return OptimizerGenome(
        name="adamod",
        state_defs={"m": m_expr, "v": v_expr, "exp_avg_lr": exp_avg_lr_expr},
        direction_expr=m_expr,
        scale_expr=capped,
        hyperparams={"beta1": beta1, "beta2": beta2, "beta3": beta3, "eps": eps, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="decoupled",
    )


def lars(mu: float = 0.9, trust_coeff: float = 0.001, weight_decay: float = 0.0) -> OptimizerGenome:
    """LARS (You et al., 2017): plain SGD+momentum, but the gradient is
    rescaled by the "trust ratio" `trust_coeff * ||p|| / ||grad||` (1.0 if
    either norm is exactly 0, skipped for 1-D params) BEFORE it enters the
    momentum buffer -- which is why this is `lars_trust_ratio=True` (a
    compiler-level grad-preprocessing flag, see `compiler.py`'s
    `_lars_trust_ratio`) rather than a `scale_expr` multiplier on the final
    direction. A `scale_expr` multiplier would apply the *current* step's
    ratio to the *accumulated* (multi-step) momentum output, which is a
    different, wrong computation whenever the ratio changes across steps --
    and `||p||`/`||grad||` change every step. The ratio itself is measured
    from the gradient BEFORE weight decay is folded in, then applied to the
    gradient AFTER decay (verified from `lars.py`'s source, not assumed).

    With `mu>0`, the installed library initializes its momentum buffer to
    the RAW first gradient (pre-trust-ratio, pre-decay) rather than zero --
    confirmed by direct inspection -- which this project's always-zero-init
    compiler cannot reproduce; the reconstruction test uses `mu=0` to
    isolate the trust-ratio mechanism from that init difference."""
    v_expr = Add(Mul(Const("mu"), StateRef("v")), Grad())
    return OptimizerGenome(
        name="lars",
        state_defs={"v": v_expr},
        direction_expr=v_expr,
        scale_expr=Const("one"),
        hyperparams={"mu": mu, "trust_coeff": trust_coeff, "one": 1.0, "weight_decay": weight_decay},
        weight_decay_mode="coupled",
        lars_trust_ratio=True,
    )


def novograd(
    beta1: float = 0.95, beta2: float = 0.98, eps: float = 1e-8, weight_decay: float = 0.0
) -> OptimizerGenome:
    """NovoGrad (Ginsburg et al., 2019): second moment is a *per-tensor
    scalar* EMA of `sum(g^2)` (`Square(Norm(x))`, not an elementwise `v`),
    the gradient is normalized by it and then folded into a momentum
    buffer via RAW accumulation (`m = beta1*m + normalized_grad`, no
    `(1-beta1)` factor on the new term -- the library's default
    `grad_averaging=False` path; same reasoning as `sgd_momentum`'s buffer,
    hence `Add`/`Mul` rather than `Lerp` here). Only the library's
    `weight_decouple=True` (decoupled) path is encoded -- the library's
    coupled variant adds weight decay to the *already-normalized* gradient,
    an ordering this project's fold-into-grad-before-the-tree coupled mode
    cannot reproduce.

    Verified against a hand-written reference with zero-initialized state,
    not the installed `pytorch_optimizer` library directly: that library
    initializes both state buffers to non-trivial, self-referential
    first-step values (e.g. `grads_ema = sum(g_1^2)` directly, not a blend
    toward it) rather than zero, which this project's always-zero-init
    compiler cannot reproduce -- confirmed by direct inspection of
    `novograd.py`'s `init_group`. The core mechanism above is exact; only
    that library's particular first-step init differs."""
    v_expr = Lerp("beta2", StateRef("v"), Square(Norm(Grad())))
    normalized_grad = Div(Grad(), Add(Sqrt(v_expr), Const("eps")))
    m_expr = Add(Mul(Const("beta1"), StateRef("m")), normalized_grad)
    return OptimizerGenome(
        name="novograd",
        state_defs={"v": v_expr, "m": m_expr},
        direction_expr=m_expr,
        scale_expr=Div(Sqrt(DebiasWeight("beta2")), DebiasWeight("beta1")),
        hyperparams={"beta1": beta1, "beta2": beta2, "eps": eps, "weight_decay": weight_decay},
        weight_decay_mode="decoupled",
    )


def orthograd_adamw(
    beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.01
) -> OptimizerGenome:
    """OrthoGrad (Zhu et al., 2025) wrapping AdamW: the gradient is
    replaced by its component orthogonal to the current parameter vector
    (rescaled to preserve the original grad norm) *before* anything else
    runs -- a genome-level preprocessing flag (`orthogonalize_grad`,
    applied in `compiler.py`) rather than a DSL node, since the mechanism
    is defined as "wrap any base optimizer" and composes with whatever
    direction/scale tree follows. Composes here with plain AdamW; any other
    genome could set the same flag."""
    genome = adamw(beta1, beta2, eps, weight_decay)
    genome.name = "orthograd-adamw"
    genome.orthogonalize_grad = True
    return genome


def padam(
    beta1: float = 0.9, beta2: float = 0.999, partial: float = 0.25, eps: float = 1e-8, weight_decay: float = 0.0
) -> OptimizerGenome:
    """PAdam (Chen & Gu, 2018): Adam with a tunable power `p` (`partial`)
    on the denominator: `de_nom = (sqrt(v)+eps) ** (2*partial)` -- note the
    exponent applies *after* the sqrt+eps, not to `v` directly, so this is
    `Pow(2*partial, Sqrt(v)+eps)`, not `Pow(partial, v)+eps`. `partial=0.5`
    recovers standard Adam's `sqrt`."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    de_nom = Pow("two_partial", Add(Sqrt(v_expr), Const("eps")))
    step_size = Div(Sqrt(DebiasWeight("beta2")), DebiasWeight("beta1"))
    return OptimizerGenome(
        name="padam",
        state_defs={"m": m_expr, "v": v_expr},
        direction_expr=Mul(m_expr, step_size),
        scale_expr=Div(Const("one"), de_nom),
        hyperparams={
            "beta1": beta1,
            "beta2": beta2,
            "two_partial": 2.0 * partial,
            "eps": eps,
            "one": 1.0,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="coupled",
    )


def radam(
    beta1: float = 0.9, beta2: float = 0.999, n_sma_threshold: float = 5.0, eps: float = 1e-8, weight_decay: float = 0.0
) -> OptimizerGenome:
    """RAdam (Liu et al., 2019): identical moment updates to Adam, but the
    second moment `v` is used *raw* (not bias-corrected) in the
    denominator; a step/beta2-only scalar rectification term `Rectify`
    (see `dsl/nodes.py`) substitutes for that correction, and evaluates to
    `0.0` (no update at all) for the first several steps, matching the
    reference implementation's behavior below `n_sma_threshold`."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    scale = Mul(Rectify("beta2", "n_sma_threshold"), Rsqrt("eps", v_expr))
    return OptimizerGenome(
        name="radam",
        state_defs={"m": m_expr, "v": v_expr},
        direction_expr=BiasCorrect("beta1", m_expr),
        scale_expr=scale,
        hyperparams={
            "beta1": beta1,
            "beta2": beta2,
            "n_sma_threshold": n_sma_threshold,
            "eps": eps,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="coupled",
    )


def stable_adamw(
    beta1: float = 0.9, beta2: float = 0.99, eps: float = 1e-8, weight_decay: float = 1e-2
) -> OptimizerGenome:
    """StableAdamW (Wortsman et al., 2023): Adam's usual `m`/`v` EMAs, but
    the effective per-tensor learning rate is divided by
    `clamp(sqrt(mean(g^2 / clamp(v_hat, min=eps^2))), min=1.0)` -- a
    whole-tensor RMS statistic (`Mean`), not a per-element one, folded into
    `scale_expr` as a broadcast multiplier alongside the usual
    `Rsqrt(eps, v_hat)`. The reference implementation achieves bias
    correction via a debiased-beta EMA trick where `exp_avg`/`exp_avg_sq`
    *are already* `m_hat`/`v_hat` directly (algebraically identical to this
    project's fixed-beta EMA + separate `BiasCorrect`, confirmed by
    induction) -- so every place the reference reads `exp_avg_sq` (both the
    RMS floor and the final denominator) must use `BiasCorrect("beta2",
    v_expr)`, not raw `v_expr`."""
    m_expr = Lerp("beta1", StateRef("m"), Grad())
    v_expr = Lerp("beta2", StateRef("v"), Square(Grad()))
    v_hat = BiasCorrect("beta2", v_expr)
    v_floor = Clamp(v_hat, Mul(Const("eps"), Const("eps")), Const("large"))
    rms = Clamp(Sqrt(Mean(Div(Square(Grad()), v_floor))), Const("min_rms"), Const("large"))
    return OptimizerGenome(
        name="stable-adamw",
        state_defs={"m": m_expr, "v": v_expr},
        direction_expr=BiasCorrect("beta1", m_expr),
        scale_expr=Div(Rsqrt("eps", v_hat), rms),
        hyperparams={
            "beta1": beta1,
            "beta2": beta2,
            "eps": eps,
            "large": 1e30,
            "min_rms": 1.0,
            "weight_decay": weight_decay,
        },
        weight_decay_mode="decoupled",
    )


ALL_FACTORIES = {
    "adam": adam,
    "adamw": adamw,
    "lion": lion,
    "adabelief": adabelief,
    "sgd_momentum": sgd_momentum,
    "adamax": adamax,
    "qhadam": qhadam,
    "adan": adan,
    "cautious_adamw": cautious_adamw,
    "cautious_lion": cautious_lion,
    "adadelta": adadelta,
    "yogi": yogi,
    "aggmo": aggmo,
    "ademamix": ademamix,
    "qhm": qhm,
    "sgdw": sgdw,
    "signsgd": signsgd,
    "tiger": tiger,
    "adabound": adabound,
    "adamod": adamod,
    "lars": lars,
    "novograd": novograd,
    "orthograd_adamw": orthograd_adamw,
    "padam": padam,
    "radam": radam,
    "stable_adamw": stable_adamw,
}
