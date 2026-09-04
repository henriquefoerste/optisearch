"""Behavioral (not just structural) equality for `OptimizerGenome`s.

`OptimizerGenome.fingerprint()` (see `genome.py`) treats two genomes as
different whenever their tree JSON or hyperparameter values differ at all --
correct for the eval cache (anything different must be retrained), but blind
to specific failure modes this project has actually hit, where a tree that
LOOKS like a novel combination of mechanisms is, under some hyperparameter
assignment, an exact identity for a simpler expression -- not an
approximation, so numerically indistinguishable from something already in
the library:

- a `Lerp` mixing node whose `beta_key` hyperparameter sits exactly at an
  interpolation boundary (0 or 1) doesn't blend two mechanisms, it collapses
  to ONE of its operands outright (`Lerp.eval` is literally
  `beta*a + (1-beta)*b`) -- confirmed directly against this project's own
  `qhadam()` seed (`library/known_optimizers.py`), whose own docstring says
  "nu1=nu2=1.0 recovers plain Adam".
- a `Clamp(x, lo, hi)` whose `lo`/`hi` are both bare `Const` nodes naming the
  SAME hyperparameter key forces `x.clamp(min=v, max=v)` to that constant
  `v` regardless of `x` -- an apparently input-dependent "clip" mechanism
  that is actually a fixed constant -- confirmed against a real
  tuning-cycle immigrant that did exactly this.

`canonical_fingerprint()` simplifies away exactly those failure modes (and
nothing else -- see `simplify()`'s docstring for why other primitives like
`Pow` are deliberately NOT included) before fingerprinting, so
`evolution/loop.py` can recognize an immigrant/crossover child as a
degenerate restatement of a genome already evaluated this run, even when its
raw tree looks different. Two uses in `EvolutionLoop`: `_is_duplicate`
rejects such a child at admission (a canonical duplicate would occupy a
population/tournament-pool slot with a fitness tied to whatever it collapsed
to -- exactly the "population re-converges on the already-winning family"
failure mode `RandomCrossover`'s own docstring documents), and
`_canonical_eval_cache` avoids paying to retrain one in the one path
admission-time rejection can't cover (two members of the randomly-sampled
generation-0 population coincidentally colliding, before any archive exists
to check against).
"""

from __future__ import annotations

import dataclasses
import json

from optisearch.dsl.genome import OptimizerGenome
from optisearch.dsl.nodes import Clamp, Const, Lerp, Node, iter_nodes

_BOUNDARY_EPS = 1e-9


def simplify(node: Node, hyperparams: dict[str, float], eps: float = _BOUNDARY_EPS) -> Node:
    """Recursively collapse `Lerp(beta_key, a, b)` to `a` (beta_key==1) or
    `b` (beta_key==0) wherever the referenced hyperparameter sits at that
    boundary, bottom-up so a collapse can expose a parent that becomes
    simplifiable in turn (e.g. `BiasCorrect(k, Lerp(1.0, a, b))` first
    reduces its `Lerp` child to `a`, giving `BiasCorrect(k, a)`).

    Also collapses `Clamp(x, lo, hi)` to `lo` (equivalently `hi`) whenever
    `lo` and `hi` are both bare `Const` nodes naming the SAME hyperparameter
    key -- `Clamp.eval` is `x.clamp(min=lo_val, max=hi_val)`, so `lo_val ==
    hi_val` forces the output to that constant for every possible `x`, again
    an exact identity rather than an approximation (confirmed against a real
    tuning-cycle immigrant that used `Clamp(Abs(Grad()), Const("threshold"),
    Const("threshold"))` as its scale expression -- a "clip" mechanism that
    was actually a fixed constant regardless of the gradient).

    Deliberately narrow otherwise: `Lerp` and this `Clamp` case are the only
    primitives with an input configuration that is an EXACT identity for
    every possible tensor input. `Pow`'s `exponent_key==1` looks similar but
    isn't -- `Pow.eval` clamps its base to >=0 before exponentiating, so
    `Pow(1, x)` still zeroes out negative `x`, not a true no-op. No other
    primitive here can be forced into pure passthrough this way.
    """
    kwargs = {}
    for f in dataclasses.fields(node):
        value = getattr(node, f.name)
        kwargs[f.name] = simplify(value, hyperparams, eps) if isinstance(value, Node) else value
    simplified = type(node)(**kwargs)
    if isinstance(simplified, Lerp):
        beta = hyperparams.get(simplified.beta_key)
        if beta is not None:
            if abs(beta - 1.0) < eps:
                return simplified.a
            if abs(beta) < eps:
                return simplified.b
    if isinstance(simplified, Clamp):
        lo, hi = simplified.lo, simplified.hi
        if isinstance(lo, Const) and isinstance(hi, Const) and lo.key == hi.key:
            return lo
    return simplified


def _referenced_keys(trees) -> set[str]:
    keys: set[str] = set()
    for tree in trees:
        for node in iter_nodes(tree):
            for f in dataclasses.fields(node):
                if f.name == "key" or f.name.endswith("_key"):
                    keys.add(getattr(node, f.name))
    return keys


def canonical_fingerprint(genome: OptimizerGenome) -> str:
    """Same shape as `OptimizerGenome.fingerprint()` (structural fields +
    only the hyperparameter keys the tree actually reaches), but computed
    against `simplify()`'d trees instead of the raw ones -- two genomes that
    train identically because their only difference is a collapsed `Lerp`
    (e.g. this project's `qhadam` at `nu1=nu2=1.0` vs. its own `adam` seed)
    produce the SAME canonical fingerprint even though `fingerprint()` treats
    them as unrelated.

    NOT a replacement for `fingerprint()` -- still blind to dead `state_defs`
    entries unreachable from `direction_expr`/`scale_expr` (see
    `dsl/validate.py::_reachable_from_update` for that separate, narrower
    concern) and to any non-`Lerp` route to behavioral equivalence. A
    superset check, not a complete one; see module docstring for why the
    scope stops at `Lerp`.
    """
    hp = genome.hyperparams
    simplified_state = {k: simplify(v, hp) for k, v in genome.state_defs.items()}
    simplified_direction = simplify(genome.direction_expr, hp)
    simplified_scale = simplify(genome.scale_expr, hp)

    used = _referenced_keys([simplified_direction, simplified_scale, *simplified_state.values()])
    if genome.weight_decay_mode != "none":
        used.add("weight_decay")
    if genome.lars_trust_ratio:
        used.add("trust_coeff")
    used &= set(hp)

    payload = {
        "state_defs": {k: v.to_dict() for k, v in simplified_state.items()},
        "direction_expr": simplified_direction.to_dict(),
        "scale_expr": simplified_scale.to_dict(),
        "weight_decay_mode": genome.weight_decay_mode,
        "cautious": genome.cautious,
        "orthogonalize_grad": genome.orthogonalize_grad,
        "lars_trust_ratio": genome.lars_trust_ratio,
        "hyperparams": {k: v for k, v in hp.items() if k in used},
    }
    return json.dumps(payload, sort_keys=True)
