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

This is the SGLang equivalent of vLLM-ascend's PIECEWISE graph mode. The FX
graph is split at two custom ops (``sglang.unified_attention_with_output`` and
``sglang.qwen_gdn_attention_core``, see ``prefill_piecewise_ops``): the tensor
work between them is traced, optionally compiled by ``npugraph_ex``, and
captured into one ``torch.npu.NPUGraph`` per token bucket. Attention itself
runs eagerly at replay and reads the live ``ForwardBatch``, so prefix cache,
chunked prefill and multi-request batches only change eager metadata.

The previous attempt cut the graph with Dynamo graph breaks and
``torch.compiler.disable``; that shape is gone. Attention is opaque to Dynamo
now, so the compile pass can run with ``fullgraph=True`` and the only eager
seams are the registered split ops.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from sglang.srt.compilation.compilation_config import CompilationConfig
from sglang.srt.compilation.compile import install_torch_compiled
from sglang.srt.compilation.compile_phase import set_pcg_capture_stream
from sglang.srt.configs.model_config import is_qwen3_5
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.prefill_piecewise_ops import (
    PREFILL_PIECEWISE_SPLIT_OPS,
)
from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_ascend_ops_config
from sglang.srt.layers.moe.utils import is_tbo_enabled
from sglang.srt.model_executor.runner_backend.tc_piecewise_cuda_graph_backend import (
    TcPiecewiseCudaGraphBackend,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_schedule,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey

logger = logging.getLogger(__name__)

_NPU_PIECEWISE_COMPILERS = ("eager", "npugraph_ex")

# torch_npu's transfer_to_npu wraps these with a Python shim that rewrites
# "cuda" device arguments. The shim itself is fine, but it calls
# ``_replace_cuda_to_npu_in_list``, which torch_npu marks with
# ``@torch._dynamo.disable`` so Dynamo cannot trace any of these calls
# (``Unsupported: Skip calling torch.compiler.disable()d function``). SGLang
# always passes explicit npu devices/dtypes, so during the trace windows we
# temporarily use the original torch functions (available as ``__wrapped__``).
_UNWRAP_TORCH_ALLOCATORS = (
    "empty",
    "empty_like",
    "empty_strided",
    "zeros",
    "zeros_like",
    "ones",
    "ones_like",
    "full",
    "full_like",
    "tensor",
    "arange",
    "range",
    "rand",
    "randn",
    "randint",
    "rand_like",
    "randn_like",
    "randint_like",
    "scalar_tensor",
    "as_tensor",
    "eye",
    "linspace",
    "logspace",
    "normal",
    "randperm",
)
_UNWRAP_TENSOR_ALLOCATORS = (
    "new_empty",
    "new_empty_strided",
    "new_full",
    "new_ones",
    "new_tensor",
    "new_zeros",
    "to",
    "pin_memory",
)


@contextmanager
def _unwrap_transfer_to_npu_allocators():
    """Expose the original torch allocators while Dynamo traces model code."""
    saved: list[tuple[Any, str, Any]] = []

    def _unwrap(owner: Any, names: tuple[str, ...]) -> None:
        for name in names:
            fn = getattr(owner, name, None)
            original = getattr(fn, "__wrapped__", None)
            if original is None:
                continue
            saved.append((owner, name, fn))
            setattr(owner, name, original)

    try:
        _unwrap(torch, _UNWRAP_TORCH_ALLOCATORS)
        _unwrap(torch.Tensor, _UNWRAP_TENSOR_ALLOCATORS)
        yield
    finally:
        for owner, name, fn in reversed(saved):
            setattr(owner, name, fn)


def _is_transfer_to_npu_active() -> bool:
    return getattr(torch.empty, "__wrapped__", None) is not None


class PiecewiseNPUGraphBackend(TcPiecewiseCudaGraphBackend):
    """NPU Qwen3.5 prefill: capture between attention custom-op split points."""

    def __init__(self, cuda_graph_runner: BaseCudaGraphRunner) -> None:
        self._validate_scope(cuda_graph_runner.model_runner)
        # The runner aligns capture buckets to the attention-TP width before
        # resolving the backend; compile sizes must match those buckets.
        self._cuda_graph_runner = cuda_graph_runner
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
        if model_runner.is_draft_worker:
            raise ValueError(
                "NPU tc_piecewise prefill graph does not support draft workers"
            )
        if parallel.pp_size > 1:
            raise ValueError(
                "NPU tc_piecewise prefill graph requires PP=1; the captured "
                "graph is per-stage and PP is not wired."
            )
        if model_runner.model_config.is_multimodal:
            # Qwen3.5 checkpoints are usually Qwen3_5*ForConditionalGeneration
            # (a VL wrapper). The piecewise path captures the text decoder
            # (`model.model`), so the vision tower and the multimodal embedding
            # merge stay eager and are not part of any captured segment. Image
            # batches that add tensor inputs to the decoder (mrope positions,
            # deepstack embeds) miss the captured guards and fall back to eager
            # through NPUPiecewiseBackend; that is correct but slower, so log it.
            logger.info(
                "NPU tc_piecewise prefill graph: multimodal Qwen3.5 (%s); only "
                "the text decoder is compiled/captured. Vision and multimodal "
                "embedding run eagerly. Text-only batches use the captured "
                "graph; image batches pass a fresh deepstack tensor into the "
                "decoder, miss the capture guards and recompile to eager.",
                (model_runner.model_config.hf_config.architectures or ["?"])[0],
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
        if get_schedule().enable_mixed_chunk:
            # Mixed chunk requires the padded prefill-graph backends, which
            # capture a fixed request-slot layout; the tc path has no such axis.
            raise ValueError(
                "NPU tc_piecewise prefill graph does not support mixed chunk; "
                "disable --enable-mixed-chunk"
            )
        if (
            get_moe_a2a_backend().is_ascend_ops()
            and get_moe_ascend_ops_config().prefill != "allgather"
        ):
            # AllToAllV sizes buffers from live per-expert counts, a host read
            # a captured segment cannot perform.
            raise ValueError(
                "NPU tc_piecewise prefill graph requires ascend_ops "
                "prefill=allgather; AllToAllV reads live expert counts from "
                "the host, which capture cannot do"
            )

    def _run_compile_pass(self, cuda_graph_runner) -> None:
        # The whole compile pass traces model code; the transfer_to_npu shims
        # must be out of the way for every Dynamo/graph call inside it.
        if not _is_transfer_to_npu_active():
            super()._run_compile_pass(cuda_graph_runner)
            return
        with _unwrap_transfer_to_npu_allocators():
            super()._run_compile_pass(cuda_graph_runner)

    def replay(self, shape_key, static_forward_batch, **kwargs):
        # A guard miss recompiles a graph during replay; keep the traceable
        # allocators visible for that call too.
        if not _is_transfer_to_npu_active():
            return super().replay(shape_key, static_forward_batch, **kwargs)
        with _unwrap_transfer_to_npu_allocators():
            return super().replay(shape_key, static_forward_batch, **kwargs)

    def build_compilation_config(self, server_args) -> CompilationConfig:
        prefill = get_exec().graph.cuda_graph_config.prefill
        num_tokens = prefill.bs
        assert num_tokens is not None, "cuda_graph_config[prefill].bs is not set"
        # Use the runner's resolved buckets (aligned to attention TP), not the
        # raw CLI list, or every capture lookup misses.
        capture_sizes = list(self._cuda_graph_runner.capture_num_tokens)
        assert capture_sizes, "prefill CUDA graph capture buckets are empty"

        compiler = envs.SGLANG_NPU_PREFILL_PIECEWISE_COMPILER.get()
        if compiler not in _NPU_PIECEWISE_COMPILERS:
            raise ValueError(
                "SGLANG_NPU_PREFILL_PIECEWISE_COMPILER must be one of "
                f"{_NPU_PIECEWISE_COMPILERS}, got '{compiler}'"
            )

        config = CompilationConfig(
            capture_sizes,
            compiler,
            get_exec().graph.enable_torch_compile_debug_mode,
        )
        for op_name in PREFILL_PIECEWISE_SPLIT_OPS:
            config.add_split_op(op_name)
        # Qwen3.5 interleaves full attention and GDN, so both boundaries must
        # show up or one kind of layer was captured into the graph.
        config.required_split_ops = list(PREFILL_PIECEWISE_SPLIT_OPS)
        # Pieces are interpreted with fake inputs while the FX graph is split;
        # npugraph_ex needs real device tensors, so compile on first real call.
        config.defer_general_compile = True
        if compiler == "npugraph_ex":
            # npugraph_ex specializes on static shapes; compile each bucket.
            config.compile_sizes = list(config.capture_sizes)
        # Replay owns the per-shape cache (each piece replays its own NPUGraph),
        # so call the stitched split graph directly instead of re-entering
        # torch.compile's Dynamo guard/cache lookup on every prefill.
        config.direct_replay = True
        return config

    @staticmethod
    def install_compile(
        language_model: Any,
        *,
        compile_config: CompilationConfig,
        graph_pool: Any,
        fullgraph: bool = True,
        dynamic_arg_dims: Optional[Any] = None,
    ) -> None:
        # Attention is opaque (custom ops), so the whole transformer body can
        # be traced as one graph and split only at the registered boundaries.
        install_torch_compiled(
            language_model,
            fullgraph=fullgraph,
            dynamic_arg_dims=dynamic_arg_dims,
            compile_config=compile_config,
            graph_pool=graph_pool,
        )

    @contextmanager
    def compile_pass_scope(self, num_tokens: int):
        # ascend_ops allgather otherwise exchanges live row counts on the host
        # while Dynamo traces, which fullgraph cannot contain.
        with get_forward().scoped(
            ascend_allgather_row_sizes=[num_tokens] * self._tp_group.world_size
        ):
            yield

    @contextmanager
    def capture_session(self, stream):
        # The NPU runner may not supply the shared CUDA capture stream.
        if stream is None:
            stream = self._device_module.Stream()
        self._capture_stream = stream
        try:
            with self.replay_session(), set_pcg_capture_stream(stream):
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
        # ascend_ops allgather sizes its buffers from the live row count, which
        # a captured segment cannot read. Publish the bucket width for warmup
        # and capture, exactly as BreakableNPUGraphBackend does.
        with (
            get_forward().scoped(
                ascend_allgather_row_sizes=[shape_key.size] * self._tp_group.world_size
            ),
            _unwrap_transfer_to_npu_allocators(),
        ):
            super().capture_one(
                shape_key,
                forward_fn,
                capture_inputs=capture_inputs,
                post_warmup_hook=post_warmup_hook,
            )
