# SPDX-License-Identifier: Apache-2.0
"""SGLang wrapper for the reusable NPU FLA prepare kernel."""
from __future__ import annotations
import torch
from sgl_kernel_npu.fla.fused_gdn_prepare import fused_gdn_prepare as _impl
from sglang.srt.utils.custom_op import register_custom_op

def _fake(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    tokens = mixed_qkvz.shape[0]
    return (mixed_qkvz.new_empty((tokens, qkv_width)), mixed_qkvz.new_empty((tokens, num_v_heads, head_v_dim)), mixed_ba.new_empty((tokens, num_v_heads)), mixed_ba.new_empty((tokens, num_v_heads)), mixed_qkvz.new_empty((tokens, num_v_heads, head_v_dim)))

@register_custom_op(fake_impl=_fake)
def fused_gdn_prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _impl(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim)
