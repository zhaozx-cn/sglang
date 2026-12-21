# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is adapted for SGLang from vLLM-Ascend's fused GDN prepare kernel.

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from sglang.srt.utils.custom_op import register_custom_op

_BLOCK_SIZE = 1024
# Bound the full-row tile to the measured A3 UB budget. Wider/FP32
# projections keep the bounded column tile; thresholds are documented with
# the baseline comparison in docs/fused_gdn_prepare.md.
_MAX_FULL_ROW_WIDTH = 8192
_MIN_MULTI_ROW_TOKENS = 16
_NARROW_MULTI_ROW_TOKENS = 1024
_LONG_PREFILL_TOKENS = 8192
_LONG_PREFILL_WIDTH = 2048


@triton.jit(do_not_specialize=["num_tokens"])
def fused_gdn_prepare_kernel(
    mixed_qkv_ptr,
    b_ptr,
    a_ptr,
    core_attn_out_ptr,
    mixed_qkvz_ptr,
    mixed_ba_ptr,
    num_tokens,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    BLOCK_CORE: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    MAX_INT32: tl.constexpr = 2**31 - 1
    row_start = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
    local_rows = tl.arange(0, BLOCK_ROWS)
    if BLOCK_ROWS * max(QKVZ_ROW_STRIDE, BA_ROW_STRIDE, QKV_WIDTH, CORE_WIDTH, 2 * BA_WIDTH) > MAX_INT32:
        local_rows = local_rows.to(tl.int64)
    block = tl.program_id(1)
    cols = block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    # Reuse the int64 row base so the tail mask cannot wrap at 2**31.
    valid_rows = local_rows[:, None] < num_tokens - row_start
    qkv_mask = valid_rows & (cols[None, :] < QKV_WIDTH)
    qkv = tl.load(
        mixed_qkvz_ptr + row_start * QKVZ_ROW_STRIDE + local_rows[:, None] * QKVZ_ROW_STRIDE + cols[None, :],
        qkv_mask,
    )
    tl.store(mixed_qkv_ptr + row_start * QKV_WIDTH + local_rows[:, None] * QKV_WIDTH + cols[None, :], qkv, qkv_mask)
    core_cols = block * BLOCK_COLS + tl.arange(0, BLOCK_CORE)
    core_mask = valid_rows & (core_cols[None, :] < CORE_WIDTH)
    tl.store(
        core_attn_out_ptr + row_start * CORE_WIDTH + local_rows[:, None] * CORE_WIDTH + core_cols[None, :],
        0.0,
        core_mask,
    )
    heads = tl.arange(0, BLOCK_HEADS)
    ba_mask = valid_rows & (heads[None, :] < BA_WIDTH) & (block == 0)
    b_data = tl.load(
        mixed_ba_ptr + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + heads[None, :], ba_mask
    )
    tl.store(b_ptr + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], b_data, ba_mask)
    a_data = tl.load(
        mixed_ba_ptr + row_start * BA_ROW_STRIDE + local_rows[:, None] * BA_ROW_STRIDE + BA_WIDTH + heads[None, :],
        ba_mask,
    )
    tl.store(a_ptr + row_start * BA_WIDTH + local_rows[:, None] * BA_WIDTH + heads[None, :], a_data, ba_mask)


def _prepare_config(tokens, width, core_width, dtype):
    # Full rows avoid redundant BA work and improve intermediate-batch packing.
    # Keep wide / FP32 inputs on the bounded original column tiling.
    tile_width = max(width, core_width)
    if tile_width <= _MAX_FULL_ROW_WIDTH and dtype in (torch.float16, torch.bfloat16):
        rows = (
            1
            if tokens < _MIN_MULTI_ROW_TOKENS or (tile_width <= _BLOCK_SIZE and tokens < _NARROW_MULTI_ROW_TOKENS)
            else 2
        )
        # Measured long, narrow prefills regress with two-row tiles;
        # retain four-row packing in this regime.
        if tokens >= _LONG_PREFILL_TOKENS and tile_width <= _LONG_PREFILL_WIDTH:
            rows = 4
        return rows, 1 << (tile_width - 1).bit_length()
    return 1, _BLOCK_SIZE


@dataclass(frozen=True)
class GdnPrepareWarmupDescriptor:
    """Model-provided metadata for dense, packed GDN projection warmup."""

    width: int
    heads: int
    dim: int
    dtype: torch.dtype
    ba_dtype: torch.dtype
    max_tokens: int




def _prepare_fake(mixed_qkvz: torch.Tensor, mixed_ba: torch.Tensor, qkv_width: int, num_v_heads: int, head_v_dim: int):
    tokens = mixed_qkvz.shape[0]
    return (
        mixed_qkvz.new_empty((tokens, qkv_width)),
        mixed_qkvz.new_empty((tokens, num_v_heads, head_v_dim)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_ba.new_empty((tokens, num_v_heads)),
        mixed_qkvz.new_empty((tokens, num_v_heads, head_v_dim)),
    )


def _supports(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
    return (
        mixed_qkvz.ndim == 2
        and mixed_ba.ndim == 2
        and mixed_qkvz.shape[0] == mixed_ba.shape[0]
        and mixed_qkvz.device == mixed_ba.device
        and mixed_qkvz.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_ba.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and mixed_qkvz.stride(1) == mixed_ba.stride(1) == 1
        and qkv_width > 0
        and head_v_dim > 0
        and 0 < num_v_heads <= _BLOCK_SIZE
        and mixed_qkvz.shape[1] == qkv_width + num_v_heads * head_v_dim
        and mixed_ba.shape[1] == 2 * num_v_heads
    )


@register_custom_op(fake_impl=_prepare_fake)
def fused_gdn_prepare(mixed_qkvz: torch.Tensor, mixed_ba: torch.Tensor, qkv_width: int, num_v_heads: int, head_v_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack QKVZ/BA preparation into one Triton launch.

    This mirrors vLLM-Ascend's fused_gdn_prepare kernel. Z remains a view of
    packed QKVZ. The fifth return value is a zero-initialized core buffer for
    callers that can provide an output buffer to the recurrent GDN operator.
    """
    if not _supports(mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim):
        raise ValueError("Unsupported packed GDN projection shape, dtype or stride")
    mixed_qkv, z, b, a, core = _prepare_fake(
        mixed_qkvz, mixed_ba, qkv_width, num_v_heads, head_v_dim
    )
    tokens = mixed_qkvz.shape[0]
    if tokens == 0:
        return mixed_qkv, z, b, a, core
    core_width = num_v_heads * head_v_dim
    rows, cols = _prepare_config(tokens, qkv_width, core_width, mixed_qkvz.dtype)
    grid = (
        (tokens + rows - 1) // rows,
        (max(qkv_width, core_width) + cols - 1) // cols,
    )
    fused_gdn_prepare_kernel[grid](
        mixed_qkv,
        b,
        a,
        core,
        mixed_qkvz,
        mixed_ba,
        tokens,
        mixed_qkvz.stride(0),
        mixed_ba.stride(0),
        qkv_width,
        num_v_heads,
        core_width,
        BLOCK_ROWS=rows,
        BLOCK_COLS=cols,
        BLOCK_CORE=min(cols, 1 << (core_width - 1).bit_length()),
        BLOCK_HEADS=1 << (num_v_heads - 1).bit_length(),
    )
    z = mixed_qkvz[:, qkv_width:].reshape(tokens, num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core

