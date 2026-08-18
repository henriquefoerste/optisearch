"""Shared tree-rewrite mechanics used by both `mutation.py` and
`crossover.py`. Node objects are treated as immutable: every rewrite
produces new node instances rather than mutating existing ones, keeping the
DAG-sharing behavior documented in `library/known_optimizers.py` safe.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

from optisearch.dsl.nodes import Node, count_nodes, iter_nodes  # noqa: F401 -- re-exported

__all__ = ["iter_nodes", "count_nodes", "rebuild_with_children", "replace_nth_node", "node_depth_at_index"]


def rebuild_with_children(node: Node, new_children: list[Node]) -> Node:
    """A new instance of `type(node)`, same non-Node fields, Node-typed
    fields replaced positionally (in `children()` order) by `new_children`."""
    kwargs = {}
    child_iter = iter(new_children)
    for f in dataclasses.fields(node):
        value = getattr(node, f.name)
        kwargs[f.name] = next(child_iter) if isinstance(value, Node) else value
    return type(node)(**kwargs)


def replace_nth_node(
    node: Node, target_index: int, counter: list[int], replacer: Callable[[Node], Node]
) -> Node:
    """Pre-order traversal that rebuilds the tree with the node at
    `target_index` (0-based, pre-order over the ORIGINAL tree) replaced by
    `replacer(node)`. `counter` is a 1-element list used as a mutable
    int cell across the recursion."""
    idx = counter[0]
    counter[0] += 1
    if idx == target_index:
        return replacer(node)
    new_children = [replace_nth_node(c, target_index, counter, replacer) for c in node.children()]
    return rebuild_with_children(node, new_children) if new_children else node


def node_depth_at_index(node: Node, target_index: int, counter: list[int] | None = None, depth: int = 0) -> int:
    """How deep (root = 0) the node at `target_index` (same pre-order
    indexing as `replace_nth_node`) sits in `node`'s tree. Used by subtree
    mutation (`evolution/mutation.py::_mutate_grow`) to compute how much
    depth budget is left at a given position -- `max_genome_depth` bounds
    the WHOLE tree, not each subtree independently, so regrowing a subtree
    near the bottom must get a smaller depth allowance than regrowing one
    near the root."""
    if counter is None:
        counter = [0]
    idx = counter[0]
    counter[0] += 1
    if idx == target_index:
        return depth
    for child in node.children():
        found = node_depth_at_index(child, target_index, counter, depth + 1)
        if found is not None:
            return found
    return None  # unreachable if target_index < count_nodes(node), as callers guarantee
