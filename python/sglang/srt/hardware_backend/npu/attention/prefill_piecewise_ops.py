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
"""Attention kernels as custom-op split points for NPU prefill piecewise graphs.

vLLM-ascend's PIECEWISE mode registers ``unified_attention_with_output`` and
``qwen_gdn_attention_core`` in ``CompilationConfig.splitting_ops``: the op node
becomes a hard boundary in the FX graph, the surrounding tensor regions are
compiled/captured per token bucket, and attention itself runs eagerly against
the live ``ForwardBatch``.

This module is the SGLang equivalent for Qwen3.5. The call sites
(``RadixAttention`` / ``RadixLinearAttention``) allocate the output buffer
before invoking the op, so the buffer belongs to the preceding compiled
region and its address stays stable across replay. The op body only *writes*
it, exactly like vLLM's ``*_with_output`` ops.

The custom op schema cannot carry a module or a ``ForwardBatch``. The live
per-forward objects therefore come from ``TcPiecewiseForwardContext``, which
the prefill runner publishes for both capture and replay (vLLM resolves them
from ``ForwardContext`` by layer name in the same way).
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.utils.custom_op import register_custom_op

# Names consumed by CompilationConfig.split_ops. Keep them next to the op
# definitions so the backend and the graph splitter cannot drift apart.
UNIFIED_ATTENTION_SPLIT_OP = "sglang.unified_attention_with_output"
GDN_ATTENTION_SPLIT_OP = "sglang.qwen_gdn_attention_core"
PREFILL_PIECEWISE_SPLIT_OPS = (
    UNIFIED_ATTENTION_SPLIT_OP,
    GDN_ATTENTION_SPLIT_OP,
)


def _attention_context(layer_id: int):
    context = get_tc_piecewise_forward_context()
    if context is None:
        raise RuntimeError(
            "Qwen3.5 prefill piecewise attention ran outside the tc_piecewise "
            "forward context. This op is only valid while the NPU prefill "
            "piecewise graph backend owns the forward."
        )
    return context, context.attention_layers[layer_id]


def _inplace_fake(*args, **kwargs) -> None:
    """Meta/fake implementation: the op only writes a preallocated buffer."""
    return None


def _has_fake_tensor(*tensors) -> bool:
    """Whether a tensor argument is fake.

    The registered fake kernel normally handles this, but AOT's fake
    propagation can still reach the real implementation when another library
    owns the op registration. Executing the AscendC/GDN kernels on fake tensors
    fails inside their meta kernels, so short-circuit instead.
    """
    from torch._subclasses.fake_tensor import is_fake

    return any(
        isinstance(t, torch.Tensor) and is_fake(t) for t in tensors if t is not None
    )


def _compile_time_call(*tensors) -> bool:
    """Whether this op invocation belongs to tracing/compilation, not execution.

    vLLM-ascend's ``qwen_gdn_attention_core`` returns early when
    ``forward_context.attn_metadata`` is None (profile/V1 path), so its Python
    body never reaches FLA during compile. SGLang's equivalent body has no such
    state; a compile-time call must short-circuit here. The device kernels run
    only during the real eager capture/replay forwards (and the pre-install
    warmup), where ``is_compiling()`` is False.
    """
    return torch.compiler.is_compiling() or _has_fake_tensor(*tensors)


@register_custom_op(mutates_args=["output"], fake_impl=_inplace_fake)
@register_split_op()
def unified_attention_with_output(
    q: torch.Tensor,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    output: torch.Tensor,
    layer_id: int,
    save_kv_cache: bool = True,
    key_value_num_tokens: Optional[int] = None,
) -> None:
    """Full-attention core, eager between two captured prefill pieces."""
    if _compile_time_call(q, k, v, output):
        return
    _, attention_layer = _attention_context(layer_id)
    attention_layer.run_prefill_piecewise_attention(
        q,
        k,
        v,
        output,
        save_kv_cache=save_kv_cache,
        key_value_num_tokens=key_value_num_tokens,
    )


@register_custom_op(mutates_args=["output"], fake_impl=_inplace_fake)
def qwen_moe_forward_with_output(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    layer_id: int,
) -> None:
    """Run one whole MoE block as an opaque node inside a captured piece.

    The MoE body must run as Python at capture time: its shared-expert dual
    stream uses ``torch.npu.stream``/``Event``, which is host-side scheduling
    and cannot be traced into the FX graph. As an opaque op the body executes
    during capture (where ``torch.compiler.is_compiling()`` is False, so the
    dual-stream branch is taken) and the launches land in the NPUGraph.
    """
    if _has_fake_tensor(hidden_states, output):
        return
    context = get_tc_piecewise_forward_context()
    if context is None or context.moe_fusions is None:
        raise RuntimeError(
            "qwen_moe_forward_with_output ran outside the tc_piecewise forward "
            "context"
        )
    moe = context.moe_fusions[layer_id]
    if moe is None:
        raise RuntimeError(f"no MoE block registered for layer {layer_id}")
    result = moe.forward_impl(
        hidden_states, forward_batch=context.forward_batch
    )
    output.copy_(result)


@register_custom_op(mutates_args=["output"], fake_impl=_inplace_fake)
@register_split_op()
def qwen_gdn_attention_core(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    layer_id: int,
) -> None:
    """GatedDeltaNet conv1d + recurrence, eager between captured pieces."""
    if _compile_time_call(mixed_qkv, a, b, output):
        return
    _, attention_layer = _attention_context(layer_id)
    attention_layer.run_prefill_piecewise_attention(mixed_qkv, a, b, output)
