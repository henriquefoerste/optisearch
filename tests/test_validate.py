import pytest

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Const, Grad, Lerp, StateRef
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
