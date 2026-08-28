import pytest

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Add, Const, DebiasWeight, Grad, Lerp, Mul, Param, Pow, StateRef, StepValue
from optisearch.dsl.validate import validate_genome
from optisearch.library import known_optimizers as lib


@pytest.mark.parametrize(
    "genome",
    [factory() for factory in lib.ALL_FACTORIES.values()] + [lib.sgd_momentum(nesterov=True)],
    ids=[*lib.ALL_FACTORIES.keys(), "sgd_momentum_nesterov"],
)
def test_known_genomes_are_valid(genome):
    result = validate_genome(genome)
    assert result.valid, result.reason


def test_undefined_state_ref_is_invalid():
    genome = OptimizerGenome(
        name="broken",
        state_defs={},
        direction_expr=StateRef("does_not_exist"),
        scale_expr=Const("one"),
        hyperparams={"one": 1.0},
    )
    result = validate_genome(genome)
    assert not result.valid
    assert "does_not_exist" in result.reason


def test_undefined_hyperparam_key_is_invalid():
    genome = OptimizerGenome(
        name="broken",
        state_defs={},
        direction_expr=Grad(),
        scale_expr=Const("missing_key"),
        hyperparams={},
    )
    result = validate_genome(genome)
    assert not result.valid
    assert "missing_key" in result.reason


def test_gradient_independent_update_is_invalid():
    # Regression test: a seedless island's top-fitness genome after 120
    # generations was exactly this shape -- direction_expr a bare Const,
    # scale_expr a step-only DebiasWeight, an unread state buffer -- and it
    # tied the best genome that actually reached Grad() in 3840 evaluations,
    # because an update that never depends on the gradient can never
    # diverge and so is immune to the fitness function's divergence penalty.
    genome = OptimizerGenome(
        name="gradient-blind",
        state_defs={"m": Const("exponent")},
        direction_expr=Const("max_norm"),
        scale_expr=DebiasWeight("beta1"),
        hyperparams={"max_norm": 1.3, "beta1": 0.9999, "exponent": 1.0},
    )
    result = validate_genome(genome)
    assert not result.valid
    assert "Grad" in result.reason


def test_dead_state_buffer_referencing_grad_is_still_gradient_independent():
    # A state_defs entry that computes something from Grad() but is never
    # read back from direction_expr/scale_expr (even transitively through
    # another state buffer) has zero effect on the compiled update --
    # compiler.py commits every state_defs entry every step regardless of
    # whether anything reads it. This must be rejected exactly like the
    # no-Grad-anywhere case above, not treated as "uses the gradient" just
    # because the token appears somewhere in the genome.
    genome = OptimizerGenome(
        name="dead-grad-state",
        state_defs={"m": Grad()},  # never referenced by direction/scale below
        direction_expr=Param(),
        scale_expr=Const("one"),
        hyperparams={"one": 1.0},
    )
    result = validate_genome(genome)
    assert not result.valid
    assert "Grad" in result.reason


def test_gradient_reachable_through_state_ref_chain_is_valid():
    # The inverse of the dead-state-buffer case: Grad() sits inside "v",
    # reached only by direction_expr -> StateRef("m") -> state_defs["m"] ->
    # StateRef("v") -> state_defs["v"]. Must NOT be rejected -- the
    # reachability walk has to follow StateRef transitively, not just one
    # hop deep.
    genome = OptimizerGenome(
        name="grad-two-hops-deep",
        state_defs={"m": StateRef("v"), "v": Lerp("beta", StateRef("v"), Grad())},
        direction_expr=StateRef("m"),
        scale_expr=Const("one"),
        hyperparams={"beta": 0.9, "one": 1.0},
    )
    result = validate_genome(genome)
    assert result.valid, result.reason


def test_excessive_depth_is_invalid():
    node = Grad()
    for _ in range(20):
        node = Lerp("beta", StateRef("m"), node)
    genome = OptimizerGenome(
        name="too-deep",
        state_defs={"m": Grad()},
        direction_expr=node,
        scale_expr=Const("one"),
        hyperparams={"beta": 0.9, "one": 1.0},
    )
    result = validate_genome(genome, max_depth=12)
    assert not result.valid
    assert "depth" in result.reason


def test_dry_run_steps_catches_divergence_the_default_misses():
    # A deliberately deterministic step**3 growth (StepValue -- see its own
    # docstring -- doesn't depend on the dry run's random gradients at all),
    # plus a numerically negligible Grad() term only so `_validate_uses_grad`
    # doesn't reject it as gradient-independent. Passes comfortably at the
    # module default (5 steps) and stays valid well past it, but the update
    # magnitude eventually exceeds `DEFAULT_MAGNITUDE_BOUND` -- a genome the
    # default dry run would happily hand to the (expensive) fitness
    # evaluator. Regression test for the `dry_run_steps` param this session
    # added to `validate_genome`'s callers -- see `EvolutionConfig.dry_run_steps`.
    direction = Add(Mul(Const("tiny"), Grad()), Pow(exponent_key="exponent", x=StepValue()))
    genome = OptimizerGenome(
        name="step-growth",
        state_defs={},
        direction_expr=direction,
        scale_expr=Const("one"),
        hyperparams={"tiny": 1e-6, "exponent": 3.0, "one": 1.0},
    )
    short = validate_genome(genome, dry_run_steps=5)
    assert short.valid, short.reason

    long = validate_genome(genome, dry_run_steps=200)
    assert not long.valid
    assert "magnitude" in long.reason
