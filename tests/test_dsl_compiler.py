import torch

from optisearch.dsl.compiler import compile
from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Const, Grad, Lerp, StateRef


def _trivial_sgd_genome() -> OptimizerGenome:
    return OptimizerGenome(
        name="plain-sgd",
        state_defs={},
        direction_expr=Grad(),
        scale_expr=Const("one"),
        hyperparams={"one": 1.0},
    )


def test_trivial_genome_matches_plain_sgd_on_a_quadratic():
    def run(optimizer_factory):
        torch.manual_seed(0)
        p = torch.nn.Parameter(torch.tensor([10.0]))
        opt = optimizer_factory([p])
        for _ in range(20):
            opt.zero_grad()
            loss = (p - 3.0) ** 2
            loss.backward()
            opt.step()
        return p.detach().clone()

    genome = _trivial_sgd_genome()
    p_dsl = run(lambda params: compile(genome, params, lr=0.1))
    p_ref = run(lambda params: torch.optim.SGD(params, lr=0.1))
    assert torch.allclose(p_dsl, p_ref, atol=1e-6)


def test_state_buffer_lags_by_one_step_under_snapshot_semantics():
    # direction_expr=StateRef("m") reads the buffer as of the START of the
    # step (t-1), not the value just committed this step -- that's the
    # snapshot rule the whole compiler is built around (see compiler.py's
    # module docstring). This test locks that behavior in.
    genome = OptimizerGenome(
        name="momentum-only",
        state_defs={"m": Lerp("beta1", StateRef("m"), Grad())},
        direction_expr=StateRef("m"),
        scale_expr=Const("one"),
        hyperparams={"beta1": 0.9, "one": 1.0},
    )
    p = torch.nn.Parameter(torch.tensor([0.0]))
    opt = compile(genome, [p], lr=0.1)

    p.grad = torch.tensor([2.0])
    opt.step()
    state = opt.state[p]
    # m_1 = 0.9*0 + 0.1*2.0 = 0.2, committed AFTER this step.
    assert torch.allclose(state["m"], torch.tensor([0.2]))
    # But direction used THIS step read the pre-step snapshot (m_0 = 0), so p is unchanged.
    assert torch.allclose(p.detach(), torch.tensor([0.0]))

    p.grad = torch.tensor([2.0])
    opt.step()
    # direction this step reads m_1 = 0.2 (the snapshot from the start of step 2).
    assert torch.allclose(p.detach(), torch.tensor([-0.02]))
    # m_2 = 0.9*0.2 + 0.1*2.0 = 0.38
    assert torch.allclose(state["m"], torch.tensor([0.38]))


def test_decoupled_weight_decay_shrinks_param_with_zero_direction():
    genome = OptimizerGenome(
        name="decay-only",
        state_defs={},
        direction_expr=Const("zero"),
        scale_expr=Const("zero"),
        hyperparams={"zero": 0.0, "weight_decay": 0.1},
        weight_decay_mode="decoupled",
    )
    p = torch.nn.Parameter(torch.tensor([2.0]))
    opt = compile(genome, [p], lr=1.0)
    p.grad = torch.zeros_like(p)
    opt.step()
    # p <- p * (1 - lr*wd) = 2.0 * 0.9
    assert torch.allclose(p.detach(), torch.tensor([1.8]))


def test_genome_own_lr_hyperparam_overrides_the_caller_lr():
    # hyperparams["lr"] is read directly by compile() (same pattern as
    # weight_decay/trust_coeff) as this genome's OWN base lr -- it should
    # win over whatever lr the caller passes in.
    genome = OptimizerGenome(
        name="own-lr",
        state_defs={},
        direction_expr=Grad(),
        scale_expr=Const("one"),
        hyperparams={"one": 1.0, "lr": 0.5},
    )
    p_dsl = torch.nn.Parameter(torch.tensor([10.0]))
    opt = compile(genome, [p_dsl], lr=0.001)  # caller passes a tiny lr...
    p_dsl.grad = torch.tensor([2.0])
    opt.step()

    p_ref = torch.nn.Parameter(torch.tensor([10.0]))
    ref = torch.optim.SGD([p_ref], lr=0.5)  # ...but the genome's own lr=0.5 should be what actually ran
    p_ref.grad = torch.tensor([2.0])
    ref.step()

    assert torch.allclose(p_dsl.detach(), p_ref.detach())
    assert not torch.allclose(p_dsl.detach(), torch.tensor([10.0 - 0.001 * 2.0]))


def test_overrides_still_take_precedence_for_non_lr_keys_when_genome_has_its_own_lr():
    genome = OptimizerGenome(
        name="own-lr",
        state_defs={},
        direction_expr=Grad(),
        scale_expr=Const("scale_key"),
        hyperparams={"scale_key": 1.0, "lr": 0.5},
    )
    p = torch.nn.Parameter(torch.tensor([10.0]))
    # genome's own lr=0.5 still wins for lr, but an explicit override for a
    # DIFFERENT hyperparameter key is unaffected -- overrides["scale_key"]
    # replaces the genome's own 1.0.
    opt = compile(genome, [p], lr=0.001, scale_key=3.0)
    p.grad = torch.tensor([2.0])
    opt.step()
    assert torch.allclose(p.detach(), torch.tensor([10.0 - 0.5 * (2.0 * 3.0)]))


def test_genome_without_own_lr_falls_back_to_caller_lr_unchanged():
    genome = _trivial_sgd_genome()
    assert "lr" not in genome.hyperparams
    p = torch.nn.Parameter(torch.tensor([10.0]))
    opt = compile(genome, [p], lr=0.1)
    p.grad = torch.tensor([2.0])
    opt.step()
    assert torch.allclose(p.detach(), torch.tensor([10.0 - 0.1 * 2.0]))


def test_cautious_masks_updates_disagreeing_with_gradient_sign():
    genome = OptimizerGenome(
        name="cautious-const",
        state_defs={},
        direction_expr=Const("neg_one"),
        scale_expr=Const("one"),
        hyperparams={"neg_one": -1.0, "one": 1.0},
        cautious=True,
    )
    p = torch.nn.Parameter(torch.tensor([5.0, 5.0]))
    opt = compile(genome, [p], lr=0.1)
    # unmasked update is constant -1 everywhere; update*grad is -1*1=-1
    # (disagrees) at index 0 and -1*-1=+1 (agrees) at index 1, so index 0
    # is masked out (unchanged) and index 1 moves (renormalized by 1/mean(mask)).
    p.grad = torch.tensor([1.0, -1.0])
    opt.step()
    assert p[0].item() == 5.0
    assert p[1].item() != 5.0
