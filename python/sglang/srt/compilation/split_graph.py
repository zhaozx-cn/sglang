# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/compilation/backends.py
"""FX graph splitting for piecewise compilation.

Kept apart from ``backend.py`` so the split logic (and its tests) do not pull
in device-specific capture backends.
"""

from __future__ import annotations

import dataclasses
import operator
from typing import Any

import torch
import torch.fx as fx


@dataclasses.dataclass
class SplitItem:
    submod_name: str
    graph_id: int
    is_splitting_graph: bool
    graph: fx.GraphModule


def _split_target_names(target: Any) -> tuple[str, ...]:
    """Every name a split-op registry may use for an FX call target.

    Dynamo turns a ``torch.ops.sglang.foo`` call into an ``OpOverload`` whose
    string form is ``sglang.foo.default`` and whose schema name is
    ``sglang::foo``. Piecewise registries use the dotted, unqualified form
    (``sglang.foo``), so all spellings must match or the op is silently traced
    into a captured segment instead of becoming a split boundary.
    """
    if isinstance(target, torch._ops.OpOverloadPacket):
        qualified = target._qualified_op_name
        return (qualified, qualified.replace("::", "."), str(target))
    if isinstance(target, torch._ops.OpOverload):
        packet = target.name()  # "sglang::foo"
        overload = f"{packet}.{target._overloadname}"
        return (
            packet,
            packet.replace("::", "."),
            overload,
            overload.replace("::", "."),
            str(target),
        )
    name = getattr(target, "__name__", None)
    return (str(target), f"sglang.{name}" if name else str(target))


def _should_split(node: fx.Node, ops: set[str]) -> bool:
    if node.op != "call_function":
        return False
    return any(name in ops for name in _split_target_names(node.target))


def collect_split_ops(graph: fx.GraphModule, ops: list[str]) -> set[str]:
    """Registry names of the split ops actually present in ``graph``."""
    wanted = set(ops)
    found: set[str] = set()
    for node in graph.graph.nodes:
        if _should_split(node, wanted):
            found.update(
                name for name in _split_target_names(node.target) if name in wanted
            )
    return found


def split_graph(
    graph: fx.GraphModule, ops: list[str]
) -> tuple[fx.GraphModule, list[SplitItem]]:
    """FX-split ``graph`` at the registered custom ops (vLLM semantics).

    A split op becomes its own submodule that runs eagerly between captured
    pieces. Consecutive split ops stay in one submodule so each boundary costs
    one eager region, and a ``getitem`` on an earlier submodule's tuple output
    stays with its producer so that tuple is not threaded through the graph.
    """
    ops = set(ops)
    # split graph by ops
    subgraph_id = 0
    node_to_subgraph_id = {}
    split_op_graphs = []
    for node in graph.graph.nodes:
        if node.op in ("output", "placeholder"):
            continue
        if node.op == "call_function" and node.target == operator.getitem:
            input_node = node.args[0]
            if (
                isinstance(input_node, fx.Node)
                and input_node.op != "placeholder"
                and input_node in node_to_subgraph_id
            ):
                node_to_subgraph_id[node] = node_to_subgraph_id[input_node]
                continue
        if _should_split(node, ops):
            subgraph_id += 1
            node_to_subgraph_id[node] = subgraph_id
            split_op_graphs.append(subgraph_id)
            # Keep consecutive splitting ops in the same submodule; the next
            # node reuses this id instead of opening another eager region.
            next_node = node.next
            if next_node is not None and _should_split(next_node, ops):
                subgraph_id -= 1
            else:
                subgraph_id += 1
        else:
            node_to_subgraph_id[node] = subgraph_id

    # `keep_original_order` is important!
    # otherwise pytorch might reorder the nodes and
    # the semantics of the graph will change when we
    # have mutations in the graph
    split_gm = torch.fx.passes.split_module.split_module(
        graph, None, lambda node: node_to_subgraph_id[node], keep_original_order=True
    )

    outputs = []

    names = [name for (name, module) in split_gm.named_modules()]

    for name in names:
        if "." in name or name == "":
            # recursive child module or the root module
            continue

        module = getattr(split_gm, name)

        graph_id = int(name.replace("submod_", ""))
        outputs.append(SplitItem(name, graph_id, (graph_id in split_op_graphs), module))

    # sort by integer graph_id, rather than string name
    outputs.sort(key=lambda x: x.graph_id)

    return split_gm, outputs
