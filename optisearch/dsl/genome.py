"""`OptimizerGenome`: the top-level, serializable representation of an
optimizer that the evolutionary loop mutates/crosses over and the compiler
turns into a real `torch.optim.Optimizer`.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

from optisearch.dsl.nodes import Node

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
