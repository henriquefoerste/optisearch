from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Const, Grad, Lerp, StateRef


def make_genome() -> OptimizerGenome:
    return OptimizerGenome(
        name="toy",
        state_defs={"m": Lerp("beta1", StateRef("m"), Grad())},
        direction_expr=StateRef("m"),
        scale_expr=Const("one"),
        hyperparams={"beta1": 0.9, "one": 1.0},
        weight_decay_mode="decoupled",
        cautious=True,
        metadata={"source": "unit-test"},
    )


def test_round_trip_equality():
    genome = make_genome()
    restored = OptimizerGenome.from_dict(genome.to_dict())
    assert restored == genome


def test_clone_is_deep_and_independent():
    genome = make_genome()
    clone = genome.clone()
    assert clone == genome
    assert clone is not genome
    assert clone.state_defs is not genome.state_defs
    assert clone.direction_expr is not genome.direction_expr

    # Mutating the clone's containers must not affect the original.
    clone.hyperparams["beta1"] = 0.5
    clone.state_defs["extra"] = Const("one")
    assert genome.hyperparams["beta1"] == 0.9
    assert "extra" not in genome.state_defs
