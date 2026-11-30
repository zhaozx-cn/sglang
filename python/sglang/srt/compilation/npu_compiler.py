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

import torch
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
                # npugraph_ex's compiler requires a tuple-returning graph. The
                # wrapper must be unwrapped again for SGLang's single-output
                # pieces, otherwise a tensor crosses the graph-break boundary
                # as ``(tensor,)`` / ``[tensor]`` and reaches eager consumer
                # code (e.g. GDN/MoE) with the wrong type.
                tuple_compiled = make_graph_return_tuple(
                    graph, example_inputs, backend
                )

                def compiled(*args, **kwargs):
                    out = tuple_compiled(*args, **kwargs)
                    if (
                        isinstance(out, (tuple, list))
                        and len(out) == 1
                        and isinstance(out[0], torch.Tensor)
                    ):
                        return out[0]
                    return out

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
