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
"""Opaque custom-op wrappers for NPU Triton kernels used in Qwen3.5 forward.

Dynamo cannot trace triton-ascend kernel launches: ``triton.runtime.jit`` calls
``driver.active.get_current_device()`` from ``triton/backends/ascend/driver.py``,
which is on Dynamo's skip list, and ``fullgraph=True`` then aborts with
"Attempted to inline function marked as skipped".

Every Triton wrapper that runs between two attention split points therefore has
to be one opaque node. The original Python/Triton implementation still runs at
capture time (its launches are recorded into the piece's NPUGraph); only
Dynamo's view of it changes.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators.activation import (
        fused_sigmoid_mul as _fused_sigmoid_mul,
    )
    from sgl_kernel_npu.operators.activation import (
        fused_sigmoid_mul_broadcast as _fused_sigmoid_mul_broadcast,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_qkvzba_split_reshape_cat_contiguous as _fused_qkvzba_split,
    )
    from sgl_kernel_npu.operators.norm import l1_norm as _l1_norm
    from sgl_kernel_npu.operators.norm import (
        split_qkv_rmsnorm_mrope as _split_qkv_rmsnorm_mrope,
    )
    from sgl_kernel_npu.operators.norm import (
        split_qkvgate_gemma_rmsnorm_rope as _split_qkvgate_gemma_rmsnorm_rope,
    )

    from sgl_kernel_npu.implementation.triton.utils.triton_utils import (
        get_device_properties,
    )

    @triton.jit
    def _fused_sigmoid_mul_with_inactive_rows_kernel(
        x_ptr,
        gate_ptr,
        inactive_rows_ptr,
        out_ptr,
        num_tiles,
        WIDTH: tl.constexpr,
        TILES_PER_ROW: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        for tile in tl.range(pid, num_tiles, tl.num_programs(0)):
            row = tile // TILES_PER_ROW
            col = tile % TILES_PER_ROW * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            offset = row * WIDTH + col
            active_col = col < WIDTH
            inactive = tl.load(inactive_rows_ptr + row) != 0
            x = tl.load(x_ptr + offset, mask=active_col, other=0.0).to(tl.float32)
            gate = tl.load(gate_ptr + offset, mask=active_col, other=0.0).to(tl.float32)
            # Preserve the order of the unfused path, including on masked rows.
            x = tl.where(inactive, 0.0, x)
            tl.store(out_ptr + offset, x * tl.sigmoid(gate), mask=active_col)

    def _fake_sigmoid_mul_with_inactive_rows(
        x: torch.Tensor, gate: torch.Tensor, inactive_rows: torch.Tensor
    ) -> torch.Tensor:
        return x.new_empty(x.shape)

    @register_custom_op(fake_impl=_fake_sigmoid_mul_with_inactive_rows)
    def fused_sigmoid_mul_with_inactive_rows(
        x: torch.Tensor, gate: torch.Tensor, inactive_rows: torch.Tensor
    ) -> torch.Tensor:
        x = x.contiguous()
        gate = gate.contiguous()
        out = torch.empty_like(x)
        rows, width = x.shape
        block_size = 2048
        tiles_per_row = triton.cdiv(width, block_size)
        num_tiles = rows * tiles_per_row
        if num_tiles == 0:
            return out
        _, num_vector_cores = get_device_properties()
        _fused_sigmoid_mul_with_inactive_rows_kernel[(min(num_tiles, num_vector_cores),)](
            x, gate, inactive_rows, out, num_tiles, width, tiles_per_row, block_size
        )
        return out

    def _fake_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return x.new_empty(x.shape)

    @register_custom_op(fake_impl=_fake_sigmoid_mul)
    def fused_sigmoid_mul(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return _fused_sigmoid_mul(x, gate)

    @register_custom_op(fake_impl=_fake_sigmoid_mul)
    def fused_sigmoid_mul_broadcast(
        x: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        return _fused_sigmoid_mul_broadcast(x, gate)

    def _fake_l1_norm(x: torch.Tensor) -> torch.Tensor:
        return x.new_empty(x.shape)

    @register_custom_op(fake_impl=_fake_l1_norm)
    def l1_norm(x: torch.Tensor) -> torch.Tensor:
        return _l1_norm(x)

    def _fake_qkvzba_split(
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
        num_heads_qk: int,
        num_heads_v: int,
        head_qk: int,
        head_v: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = mixed_qkvz.shape[0]
        mixed_qkv = mixed_qkvz.new_empty(
            (rows, num_heads_qk * head_qk * 2 + num_heads_v * head_v)
        )
        z = mixed_qkvz.new_empty((rows, num_heads_v, head_v))
        b = mixed_ba.new_empty((rows, num_heads_v))
        return mixed_qkv, z, b, b.new_empty(b.shape)

    @register_custom_op(fake_impl=_fake_qkvzba_split)
    def fused_qkvzba_split_reshape_cat_contiguous(
        mixed_qkvz: torch.Tensor,
        mixed_ba: torch.Tensor,
        num_heads_qk: int,
        num_heads_v: int,
        head_qk: int,
        head_v: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _fused_qkvzba_split(
            mixed_qkvz, mixed_ba, num_heads_qk, num_heads_v, head_qk, head_v
        )

    def _fake_split_qkv_rmsnorm_mrope(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_size: int,
        eps: float,
        mrope_section: List[int],
        is_interleaved: bool,
        rope_dim: Optional[int],
        has_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = qkv.shape[0]
        q_width = num_q_heads * head_size
        kv_width = num_kv_heads * head_size
        gate = qkv.new_empty((rows, q_width if has_gate else 0))
        return (
            qkv.new_empty((rows, q_width)),
            qkv.new_empty((rows, kv_width)),
            qkv.new_empty((rows, kv_width)),
            gate,
        )

    @register_custom_op(fake_impl=_fake_split_qkv_rmsnorm_mrope)
    def split_qkv_rmsnorm_mrope(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_size: int,
        eps: float,
        mrope_section: List[int],
        is_interleaved: bool,
        rope_dim: Optional[int],
        has_gate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _split_qkv_rmsnorm_mrope(
            qkv,
            q_weight,
            k_weight,
            cos_sin,
            num_q_heads,
            num_kv_heads,
            head_size,
            eps,
            mrope_section,
            is_interleaved,
            rope_dim,
            None,
            None,
            has_gate,
        )

    def _fake_split_qkvgate_gemma_rmsnorm_rope(
        qkv: torch.Tensor,
        position_sin: torch.Tensor,
        position_cos: torch.Tensor,
        q_size: int,
        kv_size: int,
        head_dim: int,
        rope_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = qkv.shape[0]
        return (
            qkv.new_empty((rows, q_size)),
            qkv.new_empty((rows, kv_size)),
            qkv.new_empty((rows, kv_size)),
            qkv.new_empty((rows, q_size)),
        )

    @register_custom_op(fake_impl=_fake_split_qkvgate_gemma_rmsnorm_rope)
    def split_qkvgate_gemma_rmsnorm_rope(
        qkv: torch.Tensor,
        position_sin: torch.Tensor,
        position_cos: torch.Tensor,
        q_size: int,
        kv_size: int,
        head_dim: int,
        rope_dim: int,
        eps: float,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _split_qkvgate_gemma_rmsnorm_rope(
            qkv,
            position_sin,
            position_cos,
            q_size,
            kv_size,
            head_dim,
            rope_dim,
            eps,
            q_weight,
            k_weight,
        )
