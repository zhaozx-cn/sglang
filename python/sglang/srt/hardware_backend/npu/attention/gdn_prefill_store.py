import torch
import triton
import triton.language as tl


@triton.jit
def _store_gdn_prefill_states(
    pool,
    final_state,
    h,
    working_slots,
    h_rows,
    h_slots,
    final_rows,
    final_slots,
    num_working: tl.constexpr,
    num_h: tl.constexpr,
    tile: tl.constexpr,
    row_size: tl.constexpr,
):
    tiles_per_row = tl.cdiv(row_size, tile)
    job = tl.program_id(0)
    row = job // tiles_per_row
    offsets = (job % tiles_per_row) * tile + tl.arange(0, tile)
    valid = offsets < row_size

    if row < num_working:
        dst = tl.load(working_slots + row).to(tl.int64)
        value = tl.load(
            final_state + row.to(tl.int64) * row_size + offsets, valid
        ).to(pool.dtype.element_ty)
    elif row < num_working + num_h:
        idx = row - num_working
        src = tl.load(h_rows + idx).to(tl.int64)
        dst = tl.load(h_slots + idx).to(tl.int64)
        value = tl.load(h + src * row_size + offsets, valid).to(pool.dtype.element_ty)
    else:
        idx = row - num_working - num_h
        src = tl.load(final_rows + idx).to(tl.int64)
        dst = tl.load(final_slots + idx).to(tl.int64)
        value = tl.load(final_state + src * row_size + offsets, valid).to(
            pool.dtype.element_ty
        )
    tl.store(pool + dst * row_size + offsets, value, valid)


def store_gdn_prefill_states(
    pool: torch.Tensor,
    final_state: torch.Tensor,
    h: torch.Tensor,
    working_slots: torch.Tensor,
    h_rows: torch.Tensor,
    h_slots: torch.Tensor,
    final_rows: torch.Tensor,
    final_slots: torch.Tensor,
) -> None:
    """Scatter final states and prefix checkpoints into disjoint pool slots."""
    row_size = pool.stride(0)
    tile = 8192
    rows = working_slots.numel() + h_rows.numel() + final_rows.numel()
    _store_gdn_prefill_states[(rows * triton.cdiv(row_size, tile),)](
        pool,
        final_state,
        h,
        working_slots,
        h_rows,
        h_slots,
        final_rows,
        final_slots,
        working_slots.numel(),
        h_rows.numel(),
        tile,
        row_size,
    )
