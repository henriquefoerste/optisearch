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


def test_fingerprint_ignores_name_and_metadata():
    genome = make_genome()
    renamed = genome.clone()
    renamed.name = "totally different lineage label"
    renamed.metadata["note"] = "some crossover rationale text"
    assert renamed.fingerprint() == genome.fingerprint()
    assert renamed.structural_fingerprint() == genome.structural_fingerprint()


def test_fingerprint_ignores_inert_hyperparams_but_not_used_ones():
    genome = make_genome()
    with_inert_noise = genome.clone()
    with_inert_noise.hyperparams["never_referenced_anywhere"] = 12345.0
    assert with_inert_noise.fingerprint() == genome.fingerprint()

    retuned = genome.clone()
    retuned.hyperparams["beta1"] = 0.5  # beta1 IS referenced by direction_expr's Lerp
    assert retuned.fingerprint() != genome.fingerprint()
    # ...but the architecture itself is unchanged, so the structural fingerprint still matches.
    assert retuned.structural_fingerprint() == genome.structural_fingerprint()


def test_lr_hyperparam_is_used_not_inert_when_present():
    genome = make_genome()
    assert "lr" not in genome.hyperparams
    assert "lr" not in genome.used_hyperparam_keys()

    with_own_lr = genome.clone()
    with_own_lr.hyperparams["lr"] = 0.01
    assert "lr" in with_own_lr.used_hyperparam_keys()

    retuned_lr = with_own_lr.clone()
    retuned_lr.hyperparams["lr"] = 0.02
    assert retuned_lr.fingerprint() != with_own_lr.fingerprint()
    # same architecture either way -- only the lr tuning differs.
    assert retuned_lr.structural_fingerprint() == with_own_lr.structural_fingerprint()


def test_structural_fingerprint_differs_for_different_architectures():
    genome = make_genome()
    different_direction = genome.clone()
    different_direction.direction_expr = Grad()
    assert different_direction.structural_fingerprint() != genome.structural_fingerprint()
    assert different_direction.fingerprint() != genome.fingerprint()
