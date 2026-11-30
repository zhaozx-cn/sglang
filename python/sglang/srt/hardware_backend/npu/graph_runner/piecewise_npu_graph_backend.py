# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""torch.compile-driven prefill graphs for Qwen3.5 on Ascend NPU.

The split points are the eager attention modules (``RadixAttention`` /
``RadixLinearAttention``), which take a Dynamo graph break. The tensor work
between them is traced, compiled by npugraph_ex and captured into one
``torch.npu.NPUGraph`` per token bucket. This is the same shape as
vLLM-ascend's PIECEWISE mode: attention reads the live ``ForwardBatch``,
everything else replays from a captured ACL graph.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from sglang.srt.compilation.compile import install_torch_compiled
from sglang.srt.compilation.compile_phase import set_pcg_capture_stream
from sglang.srt.configs.model_config import is_qwen3_5
from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_ascend_ops_config
from sglang.srt.layers.moe.utils import is_tbo_enabled
from sglang.srt.model_executor.runner_backend.tc_piecewise_cuda_graph_backend import (
    TcPiecewiseCudaGraphBackend,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

class PiecewiseNPUGraphBackend(TcPiecewiseCudaGraphBackend):
    """NPU Qwen3.5 prefill: compile between attention breaks, capture pieces."""

    def __init__(self, cuda_graph_runner: BaseCudaGraphRunner) -> None:
        model_runner = cuda_graph_runner.model_runner
        self._validate_scope(model_runner)
        super().__init__(cuda_graph_runner)

    @staticmethod
    def _validate_scope(model_runner: Any) -> None:
        if not is_qwen3_5(model_runner.model_config.hf_config):
            raise ValueError(
                "NPU tc_piecewise prefill graph is only wired for Qwen3.5; "
                "use --cuda-graph-backend-prefill=breakable or disabled."
            )
        parallel = get_parallel()
        if parallel.attn_cp_size != 1 or parallel.attn_dcp_size != 1:
            raise ValueError(
                "NPU tc_piecewise prefill graph requires CP/DCP=1; "
                "use --cuda-graph-backend-prefill=breakable or disabled."
            )
        if parallel.pp_size != 1:
            raise ValueError(
                "NPU tc_piecewise prefill graph does not support pipeline "
                "parallelism; use --cuda-graph-backend-prefill=breakable or disabled."
            )
        if parallel.attn_dp_enabled:
            raise ValueError(
                "NPU tc_piecewise prefill graph does not support DP attention; "
                "use --cuda-graph-backend-prefill=breakable or disabled."
            )
        if model_runner.is_draft_worker:
            raise ValueError(
                "NPU tc_piecewise prefill graph does not support draft workers"
            )
        if model_runner.model_config.is_multimodal:
            raise ValueError(
                "NPU tc_piecewise prefill graph is only wired for text-only Qwen3.5"
            )
        if model_runner.spec_algorithm.is_speculative():
            raise ValueError(
                "NPU tc_piecewise prefill graph does not support speculative decoding"
            )
        if getattr(model_runner, "lora_manager", None) is not None:
            raise ValueError("NPU tc_piecewise prefill graph does not support LoRA")
        if is_tbo_enabled():
            raise ValueError(
                "NPU tc_piecewise prefill graph does not support two-batch overlap"
            )
        if (
            get_moe_a2a_backend().is_ascend_ops()
            and get_moe_ascend_ops_config().prefill != "allgather"
        ):
            raise ValueError(
                "NPU tc_piecewise prefill graph requires ascend_ops "
                "prefill=allgather; AllToAllV reads live expert counts from "
                "the host, which capture cannot do"
            )

    @staticmethod
    def build_compilation_config(server_args) -> Any:
        # Base resolves the bucket list and the legacy compiler selector. This
        # path always specializes each bucket with npugraph_ex.
        config = TcPiecewiseCudaGraphBackend.build_compilation_config(server_args)
        config.compiler = "npugraph_ex"
        config.compile_sizes = list(config.capture_sizes)
        return config

    @staticmethod
    def install_compile(
        language_model: Any,
        *,
        compile_config: Any,
        graph_pool: Any,
        fullgraph: bool = True,
        dynamic_arg_dims: Optional[Any] = None,
    ) -> None:
        # Attention stays eager: fullgraph must allow the graph break inserted
        # at RadixAttention / RadixLinearAttention.
        install_torch_compiled(
            language_model,
            fullgraph=False,
            dynamic_arg_dims=dynamic_arg_dims,
            compile_config=compile_config,
            graph_pool=graph_pool,
        )

    @contextmanager
    def capture_session(self, stream):
        # PrefillCudaGraphRunner's capture-stream helper is CUDA-only on NPU.
        if not isinstance(stream, torch.npu.Stream):
            stream = torch.npu.Stream()
        self._capture_stream = stream
        try:
            with set_pcg_capture_stream(stream), self.replay_session():
                yield
        finally:
            self._capture_stream = None

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        # ascend_ops allgather sizes its buffers from the live row count. A
        # captured segment cannot read it, so publish the bucket width for the
        # warmup and capture calls, exactly as BreakableNPUGraphBackend does.
        from sglang.srt.runtime_context import get_forward

        with get_forward().scoped(
            ascend_allgather_row_sizes=[shape_key.size] * self._tp_group.world_size
        ):
            super().capture_one(
                shape_key,
                forward_fn,
                capture_inputs=capture_inputs,
                post_warmup_hook=post_warmup_hook,
            )
