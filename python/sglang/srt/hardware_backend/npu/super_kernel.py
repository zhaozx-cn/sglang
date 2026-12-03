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
"""Super Kernel fusion for Ascend NPU decode graphs.

vLLM-ascend enables this through ``ascend_compilation_config``::

    {"enable_npugraph_ex": true,
     "enable_static_kernel": true,
     "enable_super_kernel": true}

The same feature needs two pieces in SGLang:

1. ``npugraph_ex`` compiles the decode FX graph and, with
   ``static_kernel_compile``, emits a static-shape kernel for every eligible
   aclnn op.
2. After ``torch.npu.graph`` capture, ``NPUGraph.super_kernel_optimize``
   rewrites the captured tasks: eligible static kernels become sub-functions
   of one Super Kernel, which removes per-task scheduling overhead.

Super Kernel is decode-only in this integration. SGLang compiles and captures
only the decode forward here, so prefill keeps its existing path.

The fusion range can be restricted with scope markers. vLLM-ascend marks the
whole captured model; for Qwen3.5 on SGLang the useful scopes are the MoE
block and the attention block because the Triton kernels used by GDN split the
fusion range anyway. A named scope excludes every op outside it, so a scoped
run fuses only the marked module; ``full_model`` keeps vLLM-ascend's behavior.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Iterator, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)

SCOPE_FULL_MODEL = "full_model"
SCOPE_ATTENTION = "attention"
SCOPE_MOE = "moe"
SCOPE_DECODER = "decoder"

SUPER_KERNEL_SCOPES = (
    SCOPE_FULL_MODEL,
    SCOPE_ATTENTION,
    SCOPE_MOE,
    SCOPE_DECODER,
)

# vLLM-ascend refreshes the whole data cache after every fused sub-kernel.
# Generic Ascend kernels may read/write GlobalTensor through GetValue/SetValue,
# so keep the conservative configuration until a model proves it can relax it.
SUPER_KERNEL_OPTIMIZE_OPTIONS = {"dcci_after_kernel_end": [".*"]}

_FULL_MODEL_SCOPE_NAME = "sglang_decode_full_model"


def super_kernel_enabled() -> bool:
    return envs.SGLANG_NPU_ENABLE_SUPER_KERNEL.get()


def selected_super_kernel_scope() -> str:
    """Return the validated scope name from the environment."""
    scope = envs.SGLANG_NPU_SUPER_KERNEL_SCOPE.get()
    if scope not in SUPER_KERNEL_SCOPES:
        raise ValueError(
            "SGLANG_NPU_SUPER_KERNEL_SCOPE must be one of "
            f"{SUPER_KERNEL_SCOPES}, got {scope!r}"
        )
    return scope


def super_kernel_compile_options() -> dict:
    """Options to merge into the npugraph_ex compiler configuration."""
    if not super_kernel_enabled():
        return {}
    if not envs.SGLANG_NPU_ENABLE_STATIC_KERNEL.get():
        # validate_super_kernel_config rejects this combination at startup;
        # stay inert if a caller reaches the compiler without that check.
        return {}
    return {
        "super_kernel_optimize": True,
        "super_kernel_optimize_options": dict(SUPER_KERNEL_OPTIMIZE_OPTIONS),
    }


def active_super_kernel_scope() -> Optional[str]:
    """The scope a model should mark, or ``None`` when the feature is off.

    Layers resolve this once at construction time so their forward path only
    compares strings. ``selected_super_kernel_scope`` validates the value even
    when the feature is disabled through the argument hook.
    """
    if not super_kernel_enabled():
        return None
    return selected_super_kernel_scope()


def validate_super_kernel_config(
    *,
    enable_compile: bool,
    graph_enabled: bool,
    world_size: int,
    moe_a2a_backend: str = "none",
) -> None:
    """Reject configurations the Super Kernel path cannot support."""
    if not super_kernel_enabled():
        return
    if not envs.SGLANG_NPU_ENABLE_STATIC_KERNEL.get():
        raise ValueError(
            "SGLANG_NPU_ENABLE_SUPER_KERNEL=1 requires "
            "SGLANG_NPU_ENABLE_STATIC_KERNEL=1: Super Kernel fuses compiled "
            "static kernels, it cannot run without them"
        )
    # Validate the value even though only capture reads it.
    selected_super_kernel_scope()
    if not enable_compile:
        raise ValueError("superkernel requires --enable-torch-compile")
    if not graph_enabled:
        raise ValueError("superkernel requires decode NPU graph capture")
    if world_size > 1 and "LOCAL_WORLD_SIZE" not in os.environ:
        raise ValueError(
            "superkernel on more than one rank requires LOCAL_WORLD_SIZE in "
            "the environment; set it to the number of ranks this node launches."
        )
    if moe_a2a_backend != "none":
        # All-to-all dispatch inserts communication tasks whose shapes and
        # host-side counts are not part of the static kernel scope. Qwen3.5
        # with --moe-a2a-backend none is the validated configuration.
        raise ValueError(
            "superkernel is only supported with --moe-a2a-backend none, got "
            f"{moe_a2a_backend!r}"
        )


def _is_capturing() -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    is_capturing = getattr(npu, "is_current_stream_capturing", None)
    if is_capturing is None:
        return False
    try:
        return is_capturing()
    except RuntimeError:
        return False


@torch._dynamo.disable
def _scope_begin(name: str) -> None:
    if _is_capturing():
        torch.npu.super_kernel_scope_begin(name)


@torch._dynamo.disable
def _scope_end(name: str) -> None:
    if _is_capturing():
        torch.npu.super_kernel_scope_end(name)


def _scope_name(target: str, layer_id: Optional[int]) -> str:
    suffix = "" if layer_id is None else f"_l{layer_id}"
    return f"sglang_{target}{suffix}"


def super_kernel_scope_begin(
    active_scope: Optional[str], target: str, layer_id: Optional[int] = None
) -> None:
    """Open ``target``'s fusion scope when it is the configured scope.

    Model code calls this with the scope selected at construction time so the
    disabled path is a plain string comparison. When the scope matches, the
    call below is a Dynamo graph break: the marker is emitted at capture time,
    between the compiled subgraphs, instead of being frozen into one of them.
    """
    if active_scope != target:
        return
    _scope_begin(_scope_name(target, layer_id))


def super_kernel_scope_end(
    active_scope: Optional[str], target: str, layer_id: Optional[int] = None
) -> None:
    if active_scope != target:
        return
    _scope_end(_scope_name(target, layer_id))


@contextmanager
def super_kernel_capture_scope() -> Iterator[None]:
    """Mark the whole captured decode graph when the scope is ``full_model``.

    Called inside ``torch.npu.graph``; the marker tasks are recorded into the
    graph and only matter to the post-capture ``super_kernel_optimize`` pass.
    """
    if (
        is_npu()
        and super_kernel_enabled()
        and selected_super_kernel_scope() == SCOPE_FULL_MODEL
    ):
        torch.npu.super_kernel_scope_begin(_FULL_MODEL_SCOPE_NAME)
        try:
            yield
        finally:
            torch.npu.super_kernel_scope_end(_FULL_MODEL_SCOPE_NAME)
    else:
        yield


def optimize_super_kernel(graph) -> bool:
    """Fuse the captured graph's static kernels into Super Kernels."""
    if not super_kernel_enabled():
        return False
    if not envs.SGLANG_NPU_ENABLE_STATIC_KERNEL.get():
        return False
    optimize = getattr(graph, "super_kernel_optimize", None)
    if optimize is None:
        logger.warning(
            "SGLANG_NPU_ENABLE_SUPER_KERNEL is set but the captured graph has "
            "no super_kernel_optimize(); the installed torch_npu does not "
            "support Super Kernel"
        )
        return False
    optimize(optimize_options=dict(SUPER_KERNEL_OPTIMIZE_OPTIONS))
    return True
