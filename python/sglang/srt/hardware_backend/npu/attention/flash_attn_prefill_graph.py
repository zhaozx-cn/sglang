"""Fixed-capacity metadata for ops-transformer flash_attn prefill attention.

When the attention launch is recorded into a breakable prefill graph, every
tensor the launch reads by address must live in a capacity-sized buffer that is
allocated once (during capture prep) and refreshed in place before each replay.
This module holds those buffers, mirroring the DSV4 / GDN precedent
(``dsv4_prefill_graph.py``, ``gdn_prefill_graph.py``).

Layout notes
------------
A captured prefill graph always runs the token bucket's rows, while a replay
carries fewer real tokens. ``cu_seqlens_q`` must therefore end at the captured
row count (the operator requires ``cu_seqlens_q[-1] == Q_T``), so the batch's
padding rows are assigned to one dedicated **sink slot** at the end of the
capacity:

* slots ``[0, bs)``: the live requests, physical length == valid length;
* slots ``[bs, slots - 1)``: zero-length request slots;
* slot ``slots - 1``: the sink, physical length == padded rows, ``seqused_q`` 0.

``seqused_q`` truncates the sink (and any zero-length slot), so the operator
computes exactly the real rows; the attention epilogue zeroes the rows at and
past ``sum(seqused_q)`` because the captured launch writes the whole bucket.

The scheduling plan is *not* recorded: ``flash_attn_metadata`` runs eagerly
before every replay over the refreshed capacity lengths and its result is copied
into the captured per-geometry buffer, so the recorded launch always reads a
plan that matches the current batch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# (q heads, kv heads, qk head dim, v head dim)
PlanKey = Tuple[int, int, int, int]


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


class FlashAttnPrefillGraphMetadata:
    """Capacity-sized tensors one captured prefill bucket reads by address."""

    def __init__(self) -> None:
        self.bucket_tokens = 0
        self.slots = 0
        self.max_pages = 0
        self.page_size = 0
        # The captured launch is only used for layers whose capabilities hold;
        # set False when this bucket cannot represent the captured batch (SP).
        self.captures = True
        self.cu_seqlens_q: Optional[torch.Tensor] = None  # int32 [slots + 1]
        self.seqused_q: Optional[torch.Tensor] = None  # int32 [slots]
        self.seqused_kv: Optional[torch.Tensor] = None  # int32 [slots]
        self.block_table: Optional[torch.Tensor] = None  # int32 [slots, max_pages]
        self.row_ids: Optional[torch.Tensor] = None  # int32 [bucket_tokens]
        self.plans: Dict[PlanKey, torch.Tensor] = {}

    @classmethod
    def allocate(
        cls,
        *,
        backend,
        forward_batch: ForwardBatch,
        slots: int,
        seq_len_cap: int,
    ) -> FlashAttnPrefillGraphMetadata:
        state = cls()
        state.bucket_tokens = int(forward_batch.positions.shape[0])
        state.slots = max(2, int(slots))
        state.page_size = int(backend.page_size)
        state.max_pages = max(1, _ceil_div(int(seq_len_cap), state.page_size))
        device = backend.device
        int32 = {"dtype": torch.int32, "device": device}
        state.cu_seqlens_q = torch.zeros(state.slots + 1, **int32)
        state.seqused_q = torch.zeros(state.slots, **int32)
        state.seqused_kv = torch.zeros(state.slots, **int32)
        state.block_table = torch.zeros((state.slots, state.max_pages), **int32)
        state.row_ids = torch.arange(state.bucket_tokens, **int32)
        state.fill(backend=backend, forward_batch=forward_batch)
        return state

    def fill(self, *, backend, forward_batch: ForwardBatch) -> None:
        """Refresh every table from the live batch.

        The device length tensors are authoritative and need no host read, so a
        mirrorless backend (``SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0``)
        works too. Host lists are still accepted for CPU-only tests and for
        batches that publish them.
        """
        bs = forward_batch._original_batch_size or forward_batch.batch_size
        bs = min(int(bs), self.slots - 1)
        extend_device = getattr(forward_batch, "extend_seq_lens", None)
        seq_device = getattr(forward_batch, "seq_lens", None)
        if extend_device is not None and seq_device is not None:
            self._fill_from_device(
                backend, forward_batch, bs, extend_device, seq_device
            )
        else:
            self._fill_from_host(backend, forward_batch, bs)
        self._fill_block_table(backend, forward_batch, bs)

    def _fill_from_device(
        self,
        backend,
        forward_batch: ForwardBatch,
        bs: int,
        extend_device: torch.Tensor,
        seq_device: torch.Tensor,
    ) -> None:
        """Build the tables with device ops only (no device-to-host read)."""
        extend_lens = extend_device[:bs].to(torch.int32)
        kv_lens = seq_device[:bs].to(torch.int32)
        # ``cu_seqlens_q[-1]`` must equal the captured row count, so the batch's
        # padding rows land on the trailing sink slot.
        self.cu_seqlens_q.zero_()
        if bs:
            torch.cumsum(
                extend_lens,
                dim=0,
                dtype=torch.int32,
                out=self.cu_seqlens_q[1 : bs + 1],
            )
        if bs + 1 < self.slots:
            self.cu_seqlens_q[bs + 1 : self.slots].copy_(self.cu_seqlens_q[bs])
        self.cu_seqlens_q[self.slots] = self.bucket_tokens
        self.seqused_q.zero_()
        self.seqused_q[:bs].copy_(extend_lens)
        self.seqused_kv.zero_()
        self.seqused_kv[:bs].copy_(kv_lens)

    def _fill_from_host(self, backend, forward_batch: ForwardBatch, bs: int) -> None:
        """Build the tables from the CPU mirror (legacy / CPU test path)."""
        extend_cpu = forward_batch.extend_seq_lens_cpu
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if extend_cpu is None or seq_lens_cpu is None:
            raise RuntimeError(
                "flash_attn prefill graph replay needs device length tensors or "
                "extend_seq_lens_cpu/seq_lens_cpu; disable the prefill graph "
                "for this model."
            )
        extend_lens = [int(length) for length in extend_cpu[:bs]]
        seq_lens = [int(length) for length in seq_lens_cpu[:bs]]
        device = backend.device

        total = sum(extend_lens)
        if total > self.bucket_tokens:
            raise RuntimeError(
                "flash_attn prefill graph batch overflows its bucket: "
                f"{total} > {self.bucket_tokens} tokens"
            )
        padded_rows = self.bucket_tokens - total
        cu = [0] * (self.slots + 1)
        running = 0
        for index, length in enumerate(extend_lens):
            running += length
            cu[index + 1] = running
        # Padded/zero-length slots keep cu flat; the sink absorbs the bucket tail.
        for index in range(len(extend_lens), self.slots):
            cu[index + 1] = running
        cu[self.slots] = running + padded_rows
        self.cu_seqlens_q.copy_(torch.tensor(cu, dtype=torch.int32, device=device))
        self.seqused_q.copy_(
            torch.tensor(
                extend_lens + [0] * (self.slots - bs),
                dtype=torch.int32,
                device=device,
            )
        )
        self.seqused_kv.copy_(
            torch.tensor(
                seq_lens + [0] * (self.slots - bs),
                dtype=torch.int32,
                device=device,
            )
        )

    def _fill_block_table(self, backend, forward_batch: ForwardBatch, bs: int) -> None:
        """Block table: live request rows, zeroed tail.

        A zero-length slot never reads its row (``seqused_kv`` is 0), so zeros
        are safe for the padding sink.
        """
        width = min(
            self.max_pages,
            _ceil_div(backend.req_to_token.shape[1], self.page_size),
        )
        req_pool_indices = forward_batch.req_pool_indices[:bs]
        rows = backend.req_to_token[
            req_pool_indices, : width * self.page_size : self.page_size
        ]
        self.block_table.zero_()
        if bs:
            self.block_table[:bs, : rows.shape[1]].copy_(
                (rows // self.page_size).to(torch.int32)
            )

    def refresh(self, *, backend, forward_batch: ForwardBatch) -> None:
        """Refresh the tables and the eager scheduling plans before a replay."""
        self.fill(backend=backend, forward_batch=forward_batch)
        if not self.captures:
            return
        for key, buffer in self.plans.items():
            schedule = self._build_plan(backend, key)
            if schedule.shape != buffer.shape:
                raise RuntimeError(
                    "flash_attn prefill graph metadata shape drifted: "
                    f"captured={tuple(buffer.shape)} live={tuple(schedule.shape)}"
                )
            buffer.copy_(schedule)

    def plan(self, backend, layer) -> torch.Tensor:
        """The captured plan buffer for this layer geometry (allocate on first use).

        Called from the capture/warmup forwards only: the buffer is created at
        warmup (outside capture) so the recorded launch keeps its address.
        """
        key: PlanKey = (
            layer.tp_q_head_num,
            layer.tp_k_head_num,
            layer.qk_head_dim,
            layer.v_head_dim,
        )
        buffer = self.plans.get(key)
        if buffer is None:
            buffer = self._build_plan(backend, key).clone()
            self.plans[key] = buffer
        return buffer

    def _build_plan(self, backend, key: PlanKey) -> torch.Tensor:
        q_heads, kv_heads, head_dim, head_dim_v = key
        extra = {}
        if head_dim != head_dim_v:
            # The metadata op cannot infer V's head dim from tensors.
            extra["head_dim_v"] = head_dim_v
        return backend.flash_attn_metadata(
            q_heads,
            kv_heads,
            head_dim,
            batch_size=self.slots,
            cu_seqlens_q=self.cu_seqlens_q,
            seqused_q=self.seqused_q,
            seqused_kv=self.seqused_kv,
            max_seqlen_q=-1,
            max_seqlen_kv=-1,
            mask_mode=3,
            win_left=-1,
            win_right=-1,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_out="TND",
            **extra,
        )

    def real_rows(self) -> torch.Tensor:
        """Device scalar: valid query rows (rows at/after it are padding)."""
        return self.seqused_q.sum()

    def bind(self, metadata) -> None:
        """Point the backend metadata at this bucket's captured buffers."""
        metadata.flash_attn_cu_seqlens_q = self.cu_seqlens_q
        metadata.flash_attn_seqused_q = self.seqused_q
        metadata.flash_attn_seqused_kv = self.seqused_kv
        metadata.flash_attn_block_table = self.block_table
        metadata.flash_attn_plan = None
        metadata.flash_attn_plan_key = None
        metadata.flash_attn_prefill_graph_state = self
