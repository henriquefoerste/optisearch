"""Numerical reconstruction test: this is the safety net for the whole DSL.

Every hand-encoded genome in `optisearch.library.known_optimizers` is run
for many steps against identical synthetic gradients and compared to either
a `torch.optim` reference (Adam/AdamW/SGD) or a small inline reference
implementation written directly from the published update rules
(Lion/AdaBelief, since torch.optim has no built-in for those). A mismatch
here means the DSL's snapshot semantics, a primitive's formula (e.g. `Rsqrt`
eps placement), or a genome's composition of primitives is wrong.
"""

import pytest
import torch

from optisearch.dsl.compiler import compile
from optisearch.library import known_optimizers as lib

SHAPE = (5, 3)
NUM_STEPS = 30
TOL = dict(atol=1e-5, rtol=1e-5)


def _grad_sequence(num_steps=NUM_STEPS, shape=SHAPE, seed=42):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=g) for _ in range(num_steps)]


def _init_param(shape=SHAPE, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g)


def _run_dsl(genome, lr, grads, **overrides):
    p = torch.nn.Parameter(_init_param())
    opt = compile(genome, [p], lr=lr, **overrides)
    for g in grads:
        p.grad = g.clone()
        opt.step()
    return p.detach()


def _run_torch(optimizer_cls, lr, grads, **kwargs):
    p = torch.nn.Parameter(_init_param())
    opt = optimizer_cls([p], lr=lr, **kwargs)
    for g in grads:
        p.grad = g.clone()
        opt.step()
    return p.detach()


def test_adam_matches_torch_optim_adam():
    grads = _grad_sequence()
    genome = lib.adam(beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(torch.optim.Adam, lr=0.01, grads=grads, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_adamw_matches_torch_optim_adamw_and_differs_from_adam():
    grads = _grad_sequence()
    genome = lib.adamw(beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(torch.optim.AdamW, lr=0.01, grads=grads, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    assert torch.allclose(p_dsl, p_ref, **TOL)

    p_adam = _run_dsl(lib.adam(weight_decay=0.1), lr=0.01, grads=grads)
    assert not torch.allclose(p_dsl, p_adam, atol=1e-4)


def test_sgd_momentum_matches_torch_optim_sgd():
    grads = _grad_sequence()
    genome = lib.sgd_momentum(mu=0.9, nesterov=False, weight_decay=0.05)
    p_dsl = _run_dsl(genome, lr=0.05, grads=grads)
    p_ref = _run_torch(torch.optim.SGD, lr=0.05, grads=grads, momentum=0.9, weight_decay=0.05)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_sgd_nesterov_matches_torch_optim_sgd_nesterov():
    grads = _grad_sequence()
    genome = lib.sgd_momentum(mu=0.9, nesterov=True, weight_decay=0.0)
    p_dsl = _run_dsl(genome, lr=0.05, grads=grads)
    p_ref = _run_torch(torch.optim.SGD, lr=0.05, grads=grads, momentum=0.9, nesterov=True, weight_decay=0.0)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def _reference_lion(lr, grads, beta1, beta2, weight_decay):
    p = _init_param()
    m = torch.zeros_like(p)
    for g in grads:
        update = torch.sign(beta1 * m + (1 - beta1) * g)
        p = p * (1 - lr * weight_decay) - lr * update
        m = beta2 * m + (1 - beta2) * g
    return p


def test_lion_matches_reference_implementation():
    grads = _grad_sequence()
    genome = lib.lion(beta1=0.9, beta2=0.99, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _reference_lion(lr=0.01, grads=grads, beta1=0.9, beta2=0.99, weight_decay=0.1)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def _reference_adabelief(lr, grads, beta1, beta2, eps, weight_decay):
    p = _init_param()
    m = torch.zeros_like(p)
    s = torch.zeros_like(p)
    for step, g in enumerate(grads, start=1):
        m_new = beta1 * m + (1 - beta1) * g
        residual = g - m_new
        s_new = beta2 * s + (1 - beta2) * residual * residual + eps
        m_hat = m_new / (1 - beta1**step)
        s_hat = s_new / (1 - beta2**step)
        denom = s_hat.sqrt() + eps
        p = p * (1 - lr * weight_decay) - lr * (m_hat / denom)
        m, s = m_new, s_new
    return p


def test_adabelief_matches_reference_implementation():
    grads = _grad_sequence()
    genome = lib.adabelief(beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _reference_adabelief(lr=0.01, grads=grads, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_adamax_matches_torch_optim_adamax():
    grads = _grad_sequence()
    genome = lib.adamax(beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(torch.optim.Adamax, lr=0.01, grads=grads, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def _reference_qhadam(lr, grads, nu1, nu2, beta1, beta2, eps, weight_decay):
    p = _init_param()
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    for step, g in enumerate(grads, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1**step)
        v_hat = v / (1 - beta2**step)
        numerator = nu1 * m_hat + (1 - nu1) * g
        denom = torch.sqrt(nu2 * v_hat + (1 - nu2) * g * g) + eps
        p = p * (1 - lr * weight_decay) - lr * (numerator / denom)
    return p


def test_qhadam_matches_reference_implementation():
    grads = _grad_sequence()
    genome = lib.qhadam(nu1=0.7, nu2=1.0, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _reference_qhadam(
        lr=0.01, grads=grads, nu1=0.7, nu2=1.0, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)

    # nu1=nu2=1.0 should recover plain Adam exactly.
    p_qh_as_adam = _run_dsl(
        lib.qhadam(nu1=1.0, nu2=1.0, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0), lr=0.01, grads=grads
    )
    p_adam = _run_dsl(lib.adam(beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0), lr=0.01, grads=grads)
    assert torch.allclose(p_qh_as_adam, p_adam, **TOL)


def _reference_adan(lr, grads, beta1, beta2, beta3, eps, weight_decay):
    # Uses the paper's own beta_i (not the DSL genome's internal 1-beta_i
    # reparameterization) as an independent check of the same math.
    p = _init_param()
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    n = torch.zeros_like(p)
    prev_grad = torch.zeros_like(p)
    for g in grads:
        m = (1 - beta1) * m + beta1 * g
        grad_diff = g - prev_grad
        v = (1 - beta2) * v + beta2 * grad_diff
        n_inner = g + (1 - beta2) * grad_diff
        n = (1 - beta3) * n + beta3 * n_inner * n_inner
        direction = m + (1 - beta2) * v
        scale = 1.0 / (torch.sqrt(n) + eps)
        p = p * (1 - lr * weight_decay) - lr * (direction * scale)
        prev_grad = g
    return p


def test_adan_matches_reference_implementation():
    grads = _grad_sequence()
    genome = lib.adan(beta1=0.02, beta2=0.08, beta3=0.01, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _reference_adan(lr=0.01, grads=grads, beta1=0.02, beta2=0.08, beta3=0.01, eps=1e-8, weight_decay=0.1)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_cautious_adamw_matches_adamw_masked_by_hand():
    # Cross-check against compiler.py's own cautious branch applied by hand
    # on top of the (already-verified) AdamW math, rather than re-deriving
    # AdamW again -- this isolates "does the cautious flag compose
    # correctly with a real optimizer" from "is AdamW's math right".
    grads = _grad_sequence()
    genome = lib.cautious_adamw(beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    assert genome.cautious is True
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)

    p = _init_param()
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    beta1, beta2, eps, wd, lr = 0.9, 0.999, 1e-8, 0.1, 0.01
    for step, g in enumerate(grads, start=1):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1**step)
        v_hat = v / (1 - beta2**step)
        update = m_hat / (v_hat.sqrt() + eps)
        mask = (update * g > 0).to(update.dtype)
        update = update * mask / mask.mean().clamp_min(1e-6)
        p = p * (1 - lr * wd) - lr * update
    assert torch.allclose(p_dsl, p, **TOL)


def test_cautious_lion_matches_lion_masked_by_hand():
    # Same cross-check as test_cautious_adamw_matches_adamw_masked_by_hand,
    # built on top of the already-verified `_reference_lion` math instead of
    # re-deriving Lion -- isolates "does the cautious flag compose correctly
    # with Lion" from "is Lion's math right".
    grads = _grad_sequence()
    genome = lib.cautious_lion(beta1=0.9, beta2=0.99, weight_decay=0.1)
    assert genome.cautious is True
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)

    p = _init_param()
    m = torch.zeros_like(p)
    beta1, beta2, wd, lr = 0.9, 0.99, 0.1, 0.01
    for g in grads:
        update = torch.sign(beta1 * m + (1 - beta1) * g)
        mask = (update * g > 0).to(update.dtype)
        update = update * mask / mask.mean().clamp_min(1e-6)
        p = p * (1 - lr * wd) - lr * update
        m = beta2 * m + (1 - beta2) * g
    assert torch.allclose(p_dsl, p, **TOL)


# --- Verified directly against the real `pytorch_optimizer` (kozistr)
# package -- much stronger than a hand-written reference, since it's an
# independent implementation, not our own re-derivation of the paper. Skips
# gracefully if the package isn't installed (it's a dev/verification-only
# dependency, not a runtime dependency of optisearch itself).

pytest_optimizer = pytest.importorskip("pytorch_optimizer")


def test_adadelta_matches_real_library():
    grads = _grad_sequence()
    genome = lib.adadelta(rho=0.9, eps=1e-6, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=1.0, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.AdaDelta, lr=1.0, grads=grads, rho=0.9, eps=1e-6, weight_decay=0.1, weight_decouple=False
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_yogi_matches_real_library_with_zero_initial_accumulator():
    # Passing initial_accumulator=0.0 to the real optimizer removes the one
    # documented approximation (our compiler always zero-inits state), so
    # this compares exactly rather than "negligibly close".
    grads = _grad_sequence()
    genome = lib.yogi(beta1=0.9, beta2=0.999, eps=1e-3, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.Yogi,
        lr=0.01,
        grads=grads,
        betas=(0.9, 0.999),
        eps=1e-3,
        weight_decay=0.1,
        weight_decouple=True,
        initial_accumulator=0.0,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_aggmo_matches_real_library():
    grads = _grad_sequence()
    genome = lib.aggmo(betas=(0.0, 0.9, 0.99), weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.AggMo,
        lr=0.01,
        grads=grads,
        betas=(0.0, 0.9, 0.99),
        weight_decay=0.1,
        weight_decouple=False,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_ademamix_matches_real_library():
    grads = _grad_sequence()
    genome = lib.ademamix(beta1=0.9, beta2=0.999, beta3=0.9999, alpha=5.0, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.AdEMAMix,
        lr=0.01,
        grads=grads,
        betas=(0.9, 0.999, 0.9999),
        alpha=5.0,
        eps=1e-8,
        weight_decay=0.1,
        weight_decouple=False,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_qhm_matches_real_library():
    grads = _grad_sequence()
    genome = lib.qhm(momentum=0.9, nu=0.7, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.05, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.QHM, lr=0.05, grads=grads, momentum=0.9, nu=0.7, weight_decay=0.1, weight_decouple=False
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_sgdw_matches_real_library():
    # momentum=0: the installed library's SGDW initializes its momentum
    # buffer to p.clone() (the PARAMETER value) rather than zero -- verified
    # by direct inspection of sgd.py's init_group -- which this project's
    # always-zero-init compiler cannot reproduce. momentum=0 skips that
    # buffer entirely, isolating the actually-novel part of SGDW (decoupled
    # decay's ordering, via the shared `sgd_momentum` buffer/direction
    # structure already verified elsewhere against torch.optim.SGD).
    grads = _grad_sequence()
    genome = lib.sgdw(mu=0.0, nesterov=False, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.05, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.SGDW, lr=0.05, grads=grads, momentum=0.0, weight_decay=0.1, weight_decouple=True, foreach=False
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_signsgd_matches_real_library():
    # momentum=0: verified by direct inspection that the installed library's
    # SignSGD.init_group resets `state['momentum_buffer']` to zero on EVERY
    # step (missing an `if len(state) == 0` guard other optimizers in this
    # library have), not just the first -- so with momentum>0 its momentum
    # buffer never actually accumulates history, unlike the published
    # Signum algorithm this project's genome (correctly) implements.
    # momentum=0 bypasses that branch entirely and tests plain sign(grad).
    grads = _grad_sequence()
    genome = lib.signsgd(momentum=0.0)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(pytest_optimizer.SignSGD, lr=0.01, grads=grads, momentum=0.0, foreach=False)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_tiger_matches_real_library():
    grads = _grad_sequence()
    genome = lib.tiger(beta=0.965, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.Tiger, lr=0.01, grads=grads, beta=0.965, weight_decay=0.1, weight_decouple=True
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_adabound_matches_real_library():
    grads = _grad_sequence()
    genome = lib.adabound(beta1=0.9, beta2=0.999, final_lr=0.1, gamma=1e-3, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.001, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.AdaBound,
        lr=0.001,
        grads=grads,
        betas=(0.9, 0.999),
        final_lr=0.1,
        gamma=1e-3,
        eps=1e-8,
        weight_decay=0.1,
        weight_decouple=True,
        ams_bound=False,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_adamod_matches_real_library():
    grads = _grad_sequence()
    genome = lib.adamod(beta1=0.9, beta2=0.99, beta3=0.999, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.AdaMod,
        lr=0.01,
        grads=grads,
        betas=(0.9, 0.99, 0.999),
        eps=1e-8,
        weight_decay=0.1,
        weight_decouple=True,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_lars_matches_real_library():
    # momentum=0: the installed library initializes LARS's momentum buffer
    # to the RAW (pre-trust-ratio, pre-decay) first gradient rather than
    # zero -- verified by direct inspection of lars.py's init_group -- which
    # this project's always-zero-init compiler cannot reproduce. momentum=0
    # skips that buffer entirely, isolating the trust-ratio mechanism itself
    # (computed from the pre-weight-decay gradient norm, then applied to the
    # post-decay gradient -- see `compiler.py`'s `_lars_trust_ratio`).
    grads = _grad_sequence()
    genome = lib.lars(mu=0.0, trust_coeff=0.001, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.LARS, lr=0.01, grads=grads, momentum=0.0, trust_coefficient=0.001, weight_decay=0.1, foreach=False
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def _reference_novograd(lr, grads, beta1, beta2, eps, weight_decay):
    p = _init_param()
    v = torch.zeros(())
    m = torch.zeros_like(p)
    for step, g in enumerate(grads, start=1):
        v = beta2 * v + (1 - beta2) * g.pow(2).sum()
        normalized_grad = g / (v.sqrt() + eps)
        m = beta1 * m + normalized_grad
        step_size = (1 - beta2**step) ** 0.5 / (1 - beta1**step)
        p = p * (1 - lr * weight_decay) - lr * step_size * m
    return p


def test_novograd_matches_reference_implementation():
    # Verified against a hand-written reference (zero state init), NOT the
    # installed pytorch_optimizer library directly: that library's NovoGrad
    # initializes both state buffers to non-trivial, self-referential
    # first-step values (`grads_ema = sum(g_1^2)` directly, not an EMA blend
    # toward it -- confirmed by direct inspection of novograd.py's
    # init_group) rather than zero, which this project's always-zero-init
    # compiler architecture cannot reproduce. The core per-tensor-EMA +
    # normalized-momentum mechanism itself is exact; only the first-step
    # initialization differs from that specific implementation.
    grads = _grad_sequence()
    genome = lib.novograd(beta1=0.95, beta2=0.98, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _reference_novograd(lr=0.01, grads=grads, beta1=0.95, beta2=0.98, eps=1e-8, weight_decay=0.1)
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_orthograd_adamw_matches_real_library():
    grads = _grad_sequence()
    genome = lib.orthograd_adamw(beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)

    p_ref = torch.nn.Parameter(_init_param())
    base = torch.optim.AdamW([p_ref], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
    wrapped = pytest_optimizer.OrthoGrad(base)
    for g in grads:
        p_ref.grad = g.clone()
        wrapped.step()
    assert torch.allclose(p_dsl, p_ref.detach(), **TOL)


def test_padam_matches_real_library():
    grads = _grad_sequence()
    genome = lib.padam(beta1=0.9, beta2=0.999, partial=0.25, eps=1e-8, weight_decay=0.1)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.PAdam,
        lr=0.01,
        grads=grads,
        betas=(0.9, 0.999),
        partial=0.25,
        eps=1e-8,
        weight_decay=0.1,
        weight_decouple=False,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_radam_matches_real_library():
    # weight_decay=0: the reference skips weight decay entirely during the
    # early "no-op" steps (rho_t below threshold), which this project's
    # always-applied weight decay cannot reproduce -- documented in
    # known_optimizers.py. NUM_STEPS=30 with the default beta2=0.999
    # naturally crosses the n_sma_threshold=5 rectification threshold
    # around step 3, so this exercises both the no-op and active regimes.
    grads = _grad_sequence()
    genome = lib.radam(beta1=0.9, beta2=0.999, n_sma_threshold=5.0, eps=1e-8, weight_decay=0.0)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.RAdam,
        lr=0.01,
        grads=grads,
        betas=(0.9, 0.999),
        n_sma_threshold=5,
        eps=1e-8,
        weight_decay=0.0,
        degenerated_to_sgd=False,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)


def test_stable_adamw_matches_real_library():
    # weight_decay=0: the reference's decoupled decay uses a per-tensor
    # RMS-adjusted effective_lr, not the raw lr this project's compiler
    # always uses for decoupled decay -- documented in known_optimizers.py.
    grads = _grad_sequence()
    genome = lib.stable_adamw(beta1=0.9, beta2=0.99, eps=1e-8, weight_decay=0.0)
    p_dsl = _run_dsl(genome, lr=0.01, grads=grads)
    p_ref = _run_torch(
        pytest_optimizer.StableAdamW,
        lr=0.01,
        grads=grads,
        betas=(0.9, 0.99),
        eps=1e-8,
        weight_decay=0.0,
        weight_decouple=True,
        kahan_sum=False,
        foreach=False,
    )
    assert torch.allclose(p_dsl, p_ref, **TOL)
