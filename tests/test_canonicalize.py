"""Tests for `dsl/canonicalize.py`'s degenerate-`Lerp`/`Clamp` collapses and
the canonical fingerprint they feed into `EvolutionLoop`'s dedup archive."""

from optisearch.dsl.canonicalize import canonical_fingerprint, simplify
from optisearch.dsl.nodes import Abs, BiasCorrect, Clamp, Const, Grad, Lerp, Square, StateRef
from optisearch.library import known_optimizers as lib


def test_simplify_collapses_lerp_at_beta_one_to_first_operand():
    tree = Lerp("beta", StateRef("m"), Grad())
    simplified = simplify(tree, {"beta": 1.0})
    assert simplified == StateRef("m")


def test_simplify_collapses_lerp_at_beta_zero_to_second_operand():
    tree = Lerp("beta", StateRef("m"), Grad())
    simplified = simplify(tree, {"beta": 0.0})
    assert simplified == Grad()


def test_simplify_leaves_non_boundary_lerp_untouched():
    tree = Lerp("beta", StateRef("m"), Grad())
    simplified = simplify(tree, {"beta": 0.7})
    assert simplified == tree


def test_simplify_collapses_nested_lerp_and_exposes_parent():
    # BiasCorrect(k, Lerp(1.0, a, b)) -> BiasCorrect(k, a): the collapse of
    # the inner Lerp must be visible to (not just hidden inside) the parent.
    tree = BiasCorrect("beta1", Lerp("nu", StateRef("m"), Square(Grad())))
    simplified = simplify(tree, {"nu": 1.0})
    assert simplified == BiasCorrect("beta1", StateRef("m"))


def test_simplify_collapses_clamp_to_const_when_lo_and_hi_share_key():
    # Real tuning-cycle immigrant (cycle 153): Clamp(Abs(Grad()), threshold,
    # threshold) -- lo==hi by construction (same key), so the output is
    # ALWAYS that constant, regardless of the gradient magnitude.
    tree = Clamp(Abs(Grad()), Const("threshold"), Const("threshold"))
    simplified = simplify(tree, {"threshold": 0.5})
    assert simplified == Const("threshold")


def test_simplify_leaves_clamp_with_distinct_lo_hi_keys_untouched():
    tree = Clamp(Grad(), Const("lo"), Const("hi"))
    simplified = simplify(tree, {"lo": -1.0, "hi": 1.0})
    assert simplified == tree


def test_canonical_fingerprint_matches_qhadam_degenerate_case_to_adamw():
    # This project's own qhadam() docstring: "nu1=nu2=1.0 recovers plain
    # Adam" -- the exact failure mode this module exists to catch. Weight
    # decay held equal (0.0) so the ONLY difference under test is the
    # Lerp-collapse, not a genuinely different weight_decay value.
    adamw = lib.adamw(weight_decay=0.0)
    qhadam_degenerate = lib.qhadam(nu1=1.0, nu2=1.0, weight_decay=0.0)
    assert canonical_fingerprint(adamw) == canonical_fingerprint(qhadam_degenerate)
    # Raw fingerprint must NOT consider them equal -- canonicalization is
    # doing genuinely new work here, not duplicating fingerprint().
    assert adamw.fingerprint() != qhadam_degenerate.fingerprint()


def test_canonical_fingerprint_does_not_conflate_real_qhadam_with_adamw():
    # nu1=0.7 (QHAdam's real published default) is a genuine quasi-hyperbolic
    # blend, not a boundary collapse -- must stay distinct from adamw.
    adamw = lib.adamw(weight_decay=0.0)
    qhadam_real = lib.qhadam(nu1=0.7, nu2=1.0, weight_decay=0.0)
    assert canonical_fingerprint(adamw) != canonical_fingerprint(qhadam_real)


def test_canonical_fingerprint_drops_hyperparams_only_reachable_through_collapsed_branch():
    # nu2=1.0 collapses scale_expr's Lerp to its `a` operand, pruning the
    # `Square(Grad())` `b` branch entirely -- no hyperparam key lives there
    # in this genome, but this guards the general mechanism `used_hyperparam_
    # keys`-style filtering depends on: the canonical fingerprint's
    # `hyperparams` payload must reflect the SIMPLIFIED tree's reachable
    # keys, not the original tree's.
    qhadam_degenerate = lib.qhadam(nu1=1.0, nu2=1.0)
    fp = canonical_fingerprint(qhadam_degenerate)
    assert '"nu1"' not in fp
    assert '"nu2"' not in fp
