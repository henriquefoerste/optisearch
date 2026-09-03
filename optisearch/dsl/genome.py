"""`OptimizerGenome`: the top-level, serializable representation of an
optimizer that the evolutionary loop mutates/crosses over and the compiler
turns into a real `torch.optim.Optimizer`.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Literal

from optisearch.dsl.nodes import Node, iter_nodes

WeightDecayMode = Literal["none", "coupled", "decoupled"]


@dataclasses.dataclass
class OptimizerGenome:
    name: str
    # buffer name -> update expression (evaluated each step against the
    # t-1 snapshot; buffers start at zero and are committed after eval).
    state_defs: dict[str, Node]
    direction_expr: Node
    scale_expr: Node
    hyperparams: dict[str, float]
    weight_decay_mode: WeightDecayMode = "none"
    # Cautious Optimizers-style masking of the final (direction*scale)
    # update against sign(grad). A genome-level flag rather than a DSL node
    # keeps the tree primitives orthogonal while still being mutable.
    cautious: bool = False
    # OrthoGrad-style gradient preprocessing: replace grad with its
    # component orthogonal to the parameter vector (rescaled to preserve
    # the original grad norm) before anything else runs. Like `cautious`,
    # this is a genome-level flag, not a DSL node -- OrthoGrad's mechanism
    # is defined as "wrap any base optimizer", i.e. it composes with
    # whatever direction/scale tree the rest of the genome specifies,
    # exactly like `weight_decay_mode`'s `grad_eff` trick.
    orthogonalize_grad: bool = False
    # LARS-style trust-ratio grad scaling (see `compiler.py`'s
    # `_lars_trust_ratio_scale`). Must run before any momentum buffer
    # accumulates the gradient, so -- like `orthogonalize_grad` -- this is a
    # grad-preprocessing flag, not a `scale_expr` multiplier on the final
    # direction; `hyperparams["trust_coeff"]` controls its magnitude.
    lars_trust_ratio: bool = False
    metadata: dict = dataclasses.field(default_factory=dict)

    # Not a dataclass field (no type annotation) -- just the subset of
    # `to_dict()`'s keys that define the ARCHITECTURE, shared by
    # `structural_fingerprint`/`fingerprint` below.
    _STRUCTURAL_FIELDS = (
        "state_defs",
        "direction_expr",
        "scale_expr",
        "weight_decay_mode",
        "cautious",
        "orthogonalize_grad",
        "lars_trust_ratio",
    )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "state_defs": {k: v.to_dict() for k, v in self.state_defs.items()},
            "direction_expr": self.direction_expr.to_dict(),
            "scale_expr": self.scale_expr.to_dict(),
            "hyperparams": dict(self.hyperparams),
            "weight_decay_mode": self.weight_decay_mode,
            "cautious": self.cautious,
            "orthogonalize_grad": self.orthogonalize_grad,
            "lars_trust_ratio": self.lars_trust_ratio,
            "metadata": dict(self.metadata),
        }

    @staticmethod
    def from_dict(d: dict) -> OptimizerGenome:
        return OptimizerGenome(
            name=d["name"],
            state_defs={k: Node.from_dict(v) for k, v in d["state_defs"].items()},
            direction_expr=Node.from_dict(d["direction_expr"]),
            scale_expr=Node.from_dict(d["scale_expr"]),
            hyperparams=dict(d["hyperparams"]),
            weight_decay_mode=d.get("weight_decay_mode", "none"),
            cautious=d.get("cautious", False),
            orthogonalize_grad=d.get("orthogonalize_grad", False),
            lars_trust_ratio=d.get("lars_trust_ratio", False),
            metadata=dict(d.get("metadata", {})),
        )

    def clone(self) -> OptimizerGenome:
        """Deep, alias-free copy (round-trips through dict serialization,
        the simplest way to guarantee mutation/crossover never share Node
        objects between parent and child genomes)."""
        return OptimizerGenome.from_dict(self.to_dict())

    def structural_fingerprint(self) -> str:
        """Same architecture, hyperparameter VALUES ignored -- two genomes
        with identical trees and different `momentum` values are one
        architecture tuned two ways, not two different optimizers (`Const`/
        `BiasCorrect`/etc reference a hyperparameter by KEY, not value, so
        the tree JSON itself is already value-independent). Used to keep the
        elite pool (`selection.py::elites`) from being `elite_count` near-
        copies of whatever architecture the population has converged on --
        see that function's docstring."""
        d = self.to_dict()
        return json.dumps({k: d[k] for k in self._STRUCTURAL_FIELDS}, sort_keys=True)

    def fingerprint(self) -> str:
        """Same architecture AND same effective hyperparameter values --
        what actually determines whether this genome trains identically to
        another. Deliberately excludes `name`/`metadata` (lineage labels
        `dsl/compiler.py` never reads) and any hyperparameter key NOT in
        `used_hyperparam_keys()` (every genome carries the full
        `population.py::STANDARD_HYPERPARAMS` regardless of which its own
        tree actually reaches, so an inert key's value is noise, not a real
        behavioral difference). Used both to skip retraining an exact repeat
        (`EvolutionLoop`'s in-run eval cache) and to detect a
        crossover/mutation child that degenerated into a clone of one of its
        parents (`EvolutionLoop._produce_offspring`)."""
        d = self.to_dict()
        used = self.used_hyperparam_keys()
        payload = {k: d[k] for k in self._STRUCTURAL_FIELDS}
        payload["hyperparams"] = {k: v for k, v in d["hyperparams"].items() if k in used}
        return json.dumps(payload, sort_keys=True)

    def used_hyperparam_keys(self) -> set[str]:
        """Hyperparam keys that can actually change this genome's compiled
        behavior: keys referenced by a `Const`/keyed node somewhere in
        `direction_expr`/`scale_expr`/`state_defs`, plus `weight_decay`
        (applied directly by `dsl/compiler.py` based on
        `weight_decay_mode`, never via a tree node) when weight decay is
        enabled, plus `trust_coeff` (same story, gated on
        `lars_trust_ratio`), plus `lr` (same story again, but gated simply
        on being PRESENT -- see `dsl/compiler.py::compile()`'s docstring:
        an optional per-genome override of the caller's base learning
        rate). Every other key present in `hyperparams` is
        inert -- e.g. a freshly sampled genome carries all of
        `population.py::STANDARD_HYPERPARAMS` regardless of which ones its
        particular tree actually reaches, so `threshold` sitting unused in
        `hyperparams` doesn't mean this genome has a `Rectify` node."""
        keys: set[str] = set()
        for tree in (self.direction_expr, self.scale_expr, *self.state_defs.values()):
            for node in iter_nodes(tree):
                for f in dataclasses.fields(node):
                    if f.name == "key" or f.name.endswith("_key"):
                        keys.add(getattr(node, f.name))
        if self.weight_decay_mode != "none":
            keys.add("weight_decay")
        if self.lars_trust_ratio:
            keys.add("trust_coeff")
        # "lr", when present, is read directly off hyperparams by
        # `dsl/compiler.py::compile()` (same pattern as weight_decay/
        # trust_coeff above) as this genome's OWN base learning rate,
        # overriding whatever lr the caller would otherwise use -- so it is
        # never inert when present, unlike an ordinary unreferenced key.
        if "lr" in self.hyperparams:
            keys.add("lr")
        return keys & set(self.hyperparams)
