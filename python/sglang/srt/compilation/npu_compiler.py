"""npugraph_ex FX compiler for SGLang's NPU piecewise prefill graphs.

vLLM-ascend's PIECEWISE path runs ``npugraph_ex`` in ``force_eager=True``
mode and captures the resulting callable with ``torch.npu.graph`` itself.
This adaptor provides the same split: compile the FX subgraph that sits
between two eager attention breaks, then let ``NPUPiecewiseBackend`` own
capture and replay.

If npugraph_ex rejects a piece (unsupported op / shape), fall back to the
eager FX graph so the surrounding capture path still works.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import torch.fx as fx

from sglang.srt.compilation.compiler_interface import CompilerInterface

logger = logging.getLogger(__name__)


class NPUGraphExAdaptor(CompilerInterface):
    """Compile one piece with npugraph_ex, without capturing an ACL graph."""

    name = "npugraph_ex"

    def compute_hash(self) -> str:
        return self.name

    def compile(
        self,
        graph: fx.GraphModule,
        example_inputs: list[Any],
        compiler_config: dict[str, Any],
        runtime_shape: Optional[int] = None,
        key: Optional[str] = None,
    ) -> tuple[Optional[Callable], Optional[Any]]:
        from torch._inductor.compile_fx import (
            graph_returns_tuple,
            make_graph_return_tuple,
        )

        from sglang.srt.hardware_backend.npu.compile_backend import (
            get_npugraph_ex_backend,
        )

        try:
            backend = get_npugraph_ex_backend()
            if graph_returns_tuple(graph):
                compiled = backend(graph, example_inputs)
            else:
                compiled = make_graph_return_tuple(graph, example_inputs, backend)
            return compiled, None
        except Exception:
            # A single unsupported piece must not fail startup. The caller
            # still captures this FX graph as an eager segment.
            logger.warning(
                "npugraph_ex failed to compile an NPU prefill piece; "
                "falling back to eager for this piece.",
                exc_info=True,
            )
            return graph, None
