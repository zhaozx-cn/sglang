import os
from dataclasses import replace
from functools import cache
from inspect import signature
from typing import Optional, Tuple, Union

import torch
from sgl_kernel_npu.operators.attention.gdn import (
    fused_gdn_gating,
    fused_gdn_gating_without_sigmoid,
    recurrent_gated_delta_rule,
)

# vLLM-Ascend uses the FLA AscendC entry points for the decode convolution and
# recurrent update.  Keep these imports optional so an older sgl-kernel-npu
# installation still has the existing fallback path.
try:
    from fla_npu.ops.ascendc import (
        causal_conv1d_update as _fla_causal_conv1d_update,
        recurrent_gated_delta_rule as _fla_recurrent_gated_delta_rule,
    )
except (ImportError, AttributeError, RuntimeError, OSError):  # pragma: no cover - optional runtime
    _fla_causal_conv1d_update = None
    _fla_recurrent_gated_delta_rule = None

try:
    # Only newer sgl-kernel-npu wheels carry the fused decode operator. Keep the
    # rest of the backend importable with an older wheel installed.
    from sgl_kernel_npu.operators.attention.gdn import (
        mega_gdn_decode,
        mega_gdn_decode_state_ok,
    )
except ImportError:  # pragma: no cover - depends on the installed wheel
    mega_gdn_decode = None
    mega_gdn_decode_state_ok = None

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
    AscendMambaAttnBackendBase,
)
from sglang.srt.hardware_backend.npu.attention.gdn_prefill_gates import (
    prepare_gdn_head_major_gates,
)
from sglang.srt.hardware_backend.npu.attention.gdn_prefill_store import (
    store_gdn_prefill_states,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput

# Geometry accepted by the fused MegaGdnDecode operator. It packs Q, K and V
# into one padded width, runs a four-tap causal convolution over it and normalizes
# every 128-wide value head, so all three head widths must be 128.
MEGA_GDN_HEAD_DIM = 128
MEGA_GDN_CONV_STATE_LEN = 3
MEGA_GDN_CONV_TAPS = MEGA_GDN_CONV_STATE_LEN + 1
MEGA_GDN_MAX_BATCH = 32
MEGA_GDN_MAX_V_HEADS_PER_K = 4
MEGA_GDN_NORM_EPS = 1e-6
MEGA_GDN_ACTIVATIONS = ("silu", "swish")

# Temporary diagnostics for the fused MegaGdnDecode path: each distinct skip
# reason and the first successful use are printed once per process.
_MEGA_GDN_REPORTED = set()


@cache
def _fla_recurrent_decode_supports_fusion() -> bool:
    """Whether FLA exposes vLLM-Ascend's fused decode arguments.

    The older wrapper has the same function name but only accepts preprocessed
    Q/K/g/beta.  Checking the signature once lets us select the operator that
    produces the vLLM sequence without breaking older wheels.
    """
    if _fla_recurrent_gated_delta_rule is None:
        return False
    required = {
        "use_qk_l2norm_in_kernel",
        "use_gate_in_kernel",
        "use_beta_sigmoid_in_kernel",
        "A_log",
        "dt_bias",
    }
    try:
        candidate = _fla_recurrent_gated_delta_rule
        # Hybrid FLA wheels expose a thin ``*args, **kwargs`` wrapper and keep
        # the real signature on the direct AscendC resolver.
        try:
            from fla_npu.ops import ascendc

            resolver = getattr(ascendc, "_get_direct_op", None)
            if resolver is not None:
                candidate = resolver("npu_recurrent_gated_delta_rule")
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
            pass
        return required.issubset(signature(candidate).parameters)
    except (TypeError, ValueError):
        return False


def _decode_cache_indices(cache_indices: torch.Tensor, batch: int) -> torch.Tensor:
    """Return one contiguous state slot per decode row."""
    if cache_indices.ndim == 1:
        return cache_indices[:batch].to(torch.int32).contiguous()
    return cache_indices.reshape(-1)[:batch].to(torch.int32).contiguous()


@cache
def _fla_chunk_gdn_options():
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

    return signature(npu_chunk_gated_delta_rule_fwd).parameters.keys()


class AscendGDNAttnBackend(AscendMambaAttnBackendBase):
    """Gated-delta-net linear attention on Ascend NPU.

    Breakable prefill graphs (``--cuda-graph-backend-prefill=breakable``) keep
    the GDN extend out of the captured segments. The FLA chunk launcher reads
    ``cu_seqlens`` / ``chunk_indices`` as host int arrays, which an NPU graph
    segment cannot consume, so ``supports_prefill_graph_extend`` stays False and
    ``RadixLinearAttention`` calls back into this backend through its
    ``@eager_on_graph`` break: the surrounding segments replay from graph-pool
    buffers while the GDN body re-runs eagerly against the live batch metadata
    that ``init_forward_metadata`` rebuilt for this replay.
    """

    def __init__(self, model_runner: ModelRunner):
        # Set to 0 before graph capture for older contiguous-only FLA wheels.
        self._fla_strided_decode = os.getenv("SGLANG_NPU_GDN_STRIDED_DECODE", "1") != "0"
        super().__init__(model_runner)
        self.conv_states_shape = torch.Size(
            (
                *model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape[
                    :-2
                ],
                model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape[-1],
                model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape[-2],
            )
        )
        backends = model_runner.linear_attn_backends
        decode_backend = backends.decode
        prefill_backend = backends.prefill
        self.kernel_dispatcher = GDNKernelDispatcher(decode_backend, prefill_backend)
        self.fla_prefill_chunk32 = (
            envs.SGLANG_NPU_GDN_PREFILL_CHUNK32.get() and is_npu_arch35()
        )
        self._prefill_state_views: dict[
            int, tuple[MambaPool.State, int, MambaPool.State]
        ] = {}
        if not envs.SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS.get():
            # GDN reads only device-resident lengths. Opt out so a hybrid
            # Qwen3.5 model can run mirrorless once the full-attention backend
            # also consumes device lengths only (flash_attn prefill + decode);
            # HybridLinearAttnBackend ORs both children.
            self.needs_cpu_seq_lens = False

    def supports_prefill_graph_extend(self) -> bool:
        # FLA needs host-side varlen tables; capturing the extend would freeze
        # the capture bucket's sequence layout. Keep the per-layer eager break.
        return False

    def _prepare_mamba_track_metadata(self, forward_batch: ForwardBatch):
        self.fla_chunk32_track_metadata = None
        self.fla_chunk32_store_final_rows = None
        if self.forward_metadata.has_mamba_track_mask:
            mamba_track_mask_indices = forward_batch.mamba_track_mask.nonzero(
                as_tuple=True
            )[0]
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[mamba_track_mask_indices]
            )
            metadata = self.forward_metadata
            if self.fla_chunk32_indices is not None:
                src = metadata.track_ssm_h_src
                if src.numel():
                    # Checkpoints stay on the scheduler's 64-token grid.
                    # Each packed sequence starts its own 32-token grid.
                    checkpoint_rows = src.new_tensor(self.fla_chunk32_checkpoint_rows)
                    src = checkpoint_rows.index_select(0, src)
                self.fla_chunk32_track_metadata = replace(
                    metadata, track_ssm_h_src=src
                )
                # Parallel stores must have distinct destinations. Resolve
                # sequence-end checkpoint sources against the new final state
                # rather than reading a working slot written by the same launch.
                working = metadata.mamba_cache_indices
                h_dst = metadata.track_ssm_h_dst
                final_dst = metadata.track_ssm_final_dst
                final_src = metadata.track_ssm_final_src
                slots = torch.cat((working, h_dst, final_dst, final_src)).tolist()
                dst_count = len(slots) - final_src.numel()
                destinations = slots[:dst_count]
                working_rows = {
                    slot: row for row, slot in enumerate(slots[: working.numel()])
                }
                sources = slots[dst_count:]
                if (
                    len(set(destinations)) == dst_count
                    and min(destinations, default=-1) >= 0
                    and all(slot in working_rows for slot in sources)
                ):
                    self.fla_chunk32_store_final_rows = final_src.new_tensor(
                        [working_rows[slot] for slot in sources]
                    )

    def prepare_gdn_inputs(
        self,
        bs: int,
        forward_mode: ForwardMode,
        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],
    ):
        cache_indices = self.forward_metadata.mamba_cache_indices
        self.num_accept_tokens = torch.ones(
            [bs], dtype=torch.int32, device=cache_indices.device
        )
        self.actual_seq_lengths = torch.ones(
            [bs], dtype=torch.int32, device=cache_indices.device
        )
        if forward_mode.is_target_verify():
            seq_len = spec_info.draft_token_num
            self.actual_seq_lengths = self.actual_seq_lengths * seq_len
            # indices
            self.ssm_state_indices = torch.arange(
                cache_indices.shape[0] * seq_len,
                dtype=torch.int32,
                device=cache_indices.device,
            )
        else:
            self.ssm_state_indices = cache_indices
        if forward_mode.is_prefill():
            self.actual_seq_lengths = torch.diff(
                self.forward_metadata.query_start_loc
            ).to(torch.int32)

        # FLA's recurrent AscendC ABI uses a cu-seqlens-compatible vector with
        # a leading zero followed by one length per request: [0, L_0, ...].
        # SGLang's ``actual_seq_lengths`` is intentionally kept as the legacy
        # B-element length vector for the other GDN kernels, so keep a separate
        # buffer for the FLA call and build it once per forward.
        self.fla_actual_seq_lengths = torch.empty(
            [bs + 1], dtype=torch.int32, device=cache_indices.device
        )
        self.fla_actual_seq_lengths[0].zero_()
        self.fla_actual_seq_lengths[1:].copy_(self.actual_seq_lengths)
        # Reset even when a different graph bucket or pipeline stage is captured.
        self._fla_decode_first_layer = None

        # The FLA launcher consumes host int arrays. Prepare them once per
        # forward, rather than synchronizing the same sequence boundaries in
        # every GDN layer. Decode and target verify keep their existing paths.
        # Breakable prefill graphs never reach this at capture time: metadata
        # init runs outside the segments and the GDN body itself replays as an
        # eager break, so these tables always describe the live batch.
        self.fla_cu_seqlens = None
        self.fla_chunk_indices = None
        self.fla_empty_seq_indices = None
        self.fla_chunk32_indices = None
        self.fla_chunk32_checkpoint_rows = None
        if forward_mode.is_prefill() and not forward_mode.is_target_verify():
            self.fla_cu_seqlens = self.forward_metadata.query_start_loc.to(
                device="cpu", dtype=torch.int64
            ).tolist()
            self.fla_chunk_indices = [
                index
                for seq, (begin, end) in enumerate(
                    zip(self.fla_cu_seqlens, self.fla_cu_seqlens[1:])
                )
                for chunk in range((end - begin + 63) // 64)
                for index in (seq, chunk)
            ]
            if self.fla_prefill_chunk32:
                self.fla_chunk32_indices = []
                self.fla_chunk32_checkpoint_rows = []
                for seq, (begin, end) in enumerate(
                    zip(self.fla_cu_seqlens, self.fla_cu_seqlens[1:])
                ):
                    first_row = len(self.fla_chunk32_indices) // 2
                    num_chunks = (end - begin + 31) // 32
                    self.fla_chunk32_indices.extend(
                        index for chunk in range(num_chunks) for index in (seq, chunk)
                    )
                    self.fla_chunk32_checkpoint_rows.extend(
                        range(first_row, first_row + num_chunks, 2)
                    )
            empty_sequences = [
                seq
                for seq, (begin, end) in enumerate(
                    zip(self.fla_cu_seqlens, self.fla_cu_seqlens[1:])
                )
                if begin == end
            ]
            if empty_sequences:
                self.fla_empty_seq_indices = torch.tensor(
                    empty_sequences, dtype=torch.int64, device=cache_indices.device
                )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self.prepare_gdn_inputs(
            forward_batch.batch_size,
            forward_batch.forward_mode,
            forward_batch.spec_info,
        )
        self._prepare_mamba_track_metadata(forward_batch)
        self.graph_mode = True

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata(forward_batch)
        self.prepare_gdn_inputs(
            forward_batch.batch_size,
            forward_batch.forward_mode,
            forward_batch.spec_info,
        )
        self._prepare_mamba_track_metadata(forward_batch)
        self.graph_mode = False

    def _get_conv_weights_t(self, layer: RadixLinearAttention) -> torch.Tensor:
        w = getattr(layer, "_conv_weights_t", None)
        if w is None:
            w = layer.conv_weights.transpose(0, 1).contiguous()
            layer._conv_weights_t = w
        return w

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        output_norm: Optional[torch.nn.Module] = None,
        **kwargs,
    ):
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        assert isinstance(mixed_qkv, torch.Tensor)
        # The fused step applies the gated output norm itself, so the model layer
        # must know whether this call already normalized its result. Reset first:
        # every path that does not set it back to True leaves the norm outside.
        layer.output_norm_fused = False
        # When the recurrent compatibility path is selected, keep the
        # convolution and recurrent update as separate FLA operators.  Mega
        # decode has a different fused sequence and would hide the operators
        # that vLLM-Ascend profiles, so it is deliberately bypassed here.
        if (
            z is not None
            and output_norm is not None
            and not envs.SGLANG_NPU_GDN_DECODE_RECURRENT_KERNEL.get()
        ):
            fused_out = self._mega_gdn_decode(
                layer=layer,
                mixed_qkv=mixed_qkv,
                z=z,
                a=a,
                b=b,
                output_norm=output_norm,
                conv_states=conv_states,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
            )
            if fused_out is not None:
                self._track_mamba_state_decode(
                    forward_batch,
                    conv_states,
                    ssm_states,
                    cache_indices,
                    layer_id=layer.layer_id,
                )
                return fused_out
        elif (
            (z is None or output_norm is None)
            and "no_z_or_norm" not in _MEGA_GDN_REPORTED
        ):
            _MEGA_GDN_REPORTED.add("no_z_or_norm")
            print(
                f"[MEGA_GDN] layer {layer.layer_id}: z/output_norm not provided "
                f"(z is None: {z is None}, output_norm is None: {output_norm is None}); "
                "the model layer is not passing the gate to the NPU backend",
                flush=True,
            )

        # vLLM-Ascend's decode path uses fla_npu's ``CausalConv1d`` entry
        # point.  The NPU state allocator already converts the SGLang
        # ``(channels, width)`` config into the native ``[slot, width,
        # channels]`` layout.  Do not transpose it here: FLA validates the
        # last dimension against the packed QKV width.  Keep the existing
        # custom op as a fallback for wheels that do not ship the FLA update
        # kernel.
        if (
            envs.SGLANG_NPU_GDN_DECODE_RECURRENT_KERNEL.get()
            and _fla_causal_conv1d_update is not None
        ):
            try:
                mixed_qkv = _fla_causal_conv1d_update(
                    mixed_qkv,
                    conv_states,
                    self._get_conv_weights_t(layer),
                    bias=layer.bias,
                    activation="silu" if layer.activation else None,
                    conv_state_indices=_decode_cache_indices(
                        cache_indices, mixed_qkv.shape[0]
                    ),
                    query_start_loc=query_start_loc.to(torch.int32),
                    max_query_len=1,
                    null_block_id=0,
                    out=torch.empty_like(mixed_qkv),
                )
            except (TypeError, ValueError, RuntimeError):
                # Older FLA wheels fall back to the installed SGLang operator.
                mixed_qkv = torch.ops.npu.causal_conv1d(
                    mixed_qkv,
                    self._get_conv_weights_t(layer),
                    conv_states=conv_states,
                    bias=layer.bias,
                    query_start_loc=query_start_loc,
                    cache_indices=cache_indices,
                    activation_mode=1,
                    pad_slot_id=-1,
                    run_mode=1,
                )
        else:
            mixed_qkv = torch.ops.npu.causal_conv1d(
                mixed_qkv,
                self._get_conv_weights_t(layer),
                conv_states=conv_states,
                bias=layer.bias,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=1,
            )

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        bs = forward_batch.batch_size
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        if (
            envs.SGLANG_NPU_GDN_DECODE_RECURRENT_KERNEL.get()
            and mixed_qkv.dtype == torch.bfloat16
            and _fla_recurrent_gated_delta_rule is not None
        ):
            core_attn_out = self._decode_recurrent_kernel(
                layer=layer,
                query=query,
                key=key,
                value=value,
                a=a,
                b=b,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
            )
        else:
            core_attn_out = self.kernel_dispatcher.decode(
                q=query,
                k=key,
                v=value,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
            )

        # A layer may fall back while Mega decode is enabled. Keep it in
        # the same tracking scheme so a fallback at the last layer still
        # copies all finalized states.
        self._track_mamba_state_decode(
            forward_batch,
            conv_states,
            ssm_states,
            cache_indices,
            layer_id=(
                layer.layer_id if envs.SGLANG_NPU_GDN_MEGA_DECODE.get() else None
            ),
        )
        return core_attn_out

    def _get_mega_gdn_fp32_param(
        self, layer: RadixLinearAttention, name: str
    ) -> torch.Tensor:
        """Return an FP32 view of a per-head decay parameter for the fused op.

        The model keeps ``dt_bias`` in the activation dtype (BF16 for a BF16
        checkpoint) while the operator runs its decay math in FP32. BF16 -> FP32
        is exact, so pass a cached copy instead of loosening the operator
        contract. Rebuild the copy if the parameter is reloaded in place.
        """
        param = getattr(layer, name)
        if param.dtype == torch.float32:
            return param
        cache_attr = f"_mega_gdn_{name}_fp32"
        key_attr = f"_mega_gdn_{name}_fp32_key"
        key = (id(param), param._version)
        cached = getattr(layer, cache_attr, None)
        if cached is None or getattr(layer, key_attr, None) != key:
            cached = param.detach().to(torch.float32).contiguous()
            setattr(layer, cache_attr, cached)
            setattr(layer, key_attr, key)
        return cached

    def _mega_gdn_decode(
        self,
        *,
        layer: RadixLinearAttention,
        mixed_qkv: torch.Tensor,
        z: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        output_norm: torch.nn.Module,
        conv_states: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Run the fused decode step, or return None to take the unfused path.

        Only host metadata is inspected, so the decision never synchronizes a
        device tensor. The operator fuses the causal convolution, the gating, the
        recurrent update and the gated output norm, which is why the caller must
        skip its own ``output_norm`` when this returns a tensor.
        """

        # Temporary diagnostics: report each distinct reason once, so a debug
        # run does not flood the log from every layer and every decode step.
        def _skip(reason):
            if reason not in _MEGA_GDN_REPORTED:
                _MEGA_GDN_REPORTED.add(reason)
                print(
                    f"[MEGA_GDN] layer {layer.layer_id} skipped: {reason}",
                    flush=True,
                )
            return None

        def _has_native(name):
            try:
                return hasattr(torch.ops.npu, name)
            except Exception:
                return False

        if not envs.SGLANG_NPU_GDN_MEGA_DECODE.get():
            return _skip(
                "SGLANG_NPU_GDN_MEGA_DECODE is not enabled "
                f"(os.environ={os.environ.get('SGLANG_NPU_GDN_MEGA_DECODE')!r})"
            )
        if mega_gdn_decode is None or mega_gdn_decode_state_ok is None:
            return _skip(
                "installed sgl_kernel_npu has no mega_gdn_decode operator "
                "(rebuild/reinstall the sgl-kernel-npu wheel with --ops mega_gdn_decode)"
            )
        batch, channels = mixed_qkv.shape
        num_k_heads, num_v_heads = layer.num_k_heads, layer.num_v_heads
        if not 1 <= batch <= MEGA_GDN_MAX_BATCH:
            return _skip(f"batch {batch} outside 1..{MEGA_GDN_MAX_BATCH}")
        if layer.num_q_heads != num_k_heads:
            return _skip(
                f"num_q_heads {layer.num_q_heads} != num_k_heads {num_k_heads}"
            )
        if layer.head_q_dim != MEGA_GDN_HEAD_DIM:
            return _skip(f"head_q_dim {layer.head_q_dim} != {MEGA_GDN_HEAD_DIM}")
        if layer.head_k_dim != MEGA_GDN_HEAD_DIM:
            return _skip(f"head_k_dim {layer.head_k_dim} != {MEGA_GDN_HEAD_DIM}")
        if layer.head_v_dim != MEGA_GDN_HEAD_DIM:
            return _skip(f"head_v_dim {layer.head_v_dim} != {MEGA_GDN_HEAD_DIM}")
        if num_k_heads not in (1, 2, 4, 8, 16):
            return _skip(f"num_k_heads {num_k_heads} not in (1, 2, 4, 8, 16)")
        if num_v_heads % num_k_heads != 0:
            return _skip(
                f"num_v_heads {num_v_heads} is not a multiple of num_k_heads {num_k_heads}"
            )
        if not 1 <= num_v_heads // num_k_heads <= MEGA_GDN_MAX_V_HEADS_PER_K:
            return _skip(
                f"value heads per key head {num_v_heads // num_k_heads} outside 1.."
                f"{MEGA_GDN_MAX_V_HEADS_PER_K}"
            )
        expected_channels = (2 * num_k_heads + num_v_heads) * MEGA_GDN_HEAD_DIM
        if channels != expected_channels:
            return _skip(f"packed width {channels} != expected {expected_channels}")
        if layer.bias is not None:
            return _skip("conv1d bias is not None")
        if layer.activation not in MEGA_GDN_ACTIVATIONS:
            return _skip(
                f"activation {layer.activation!r} not in {MEGA_GDN_ACTIVATIONS}"
            )
        # The operator always applies a gated RMSNorm with weight 1e-6 epsilon
        # applied before the gate, so anything else must stay on the unfused path.
        if output_norm.weight.shape != (MEGA_GDN_HEAD_DIM,):
            return _skip(f"norm weight shape {tuple(output_norm.weight.shape)}")
        if output_norm.eps != MEGA_GDN_NORM_EPS:
            return _skip(f"norm eps {output_norm.eps} != {MEGA_GDN_NORM_EPS}")
        if not output_norm.norm_before_gate:
            return _skip("norm is not norm_before_gate")
        if output_norm.group_size is not None:
            return _skip(f"norm group_size {output_norm.group_size} is not None")
        norm_activation = getattr(output_norm, "activation", "silu")
        if norm_activation not in MEGA_GDN_ACTIVATIONS:
            return _skip(f"norm activation {norm_activation!r}")
        if z.shape != (batch, num_v_heads, MEGA_GDN_HEAD_DIM):
            return _skip(f"z shape {tuple(z.shape)}")
        if b.shape != (batch, num_v_heads):
            return _skip(f"b shape {tuple(b.shape)}")
        if a.shape != b.shape:
            return _skip(f"a shape {tuple(a.shape)} != b shape {tuple(b.shape)}")
        conv_weights = self._get_conv_weights_t(layer)
        if conv_weights.shape != (MEGA_GDN_CONV_TAPS, channels):
            return _skip(f"conv_weights shape {tuple(conv_weights.shape)}")
        if conv_states.dim() != 3:
            return _skip(f"conv_states dim {conv_states.dim()} != 3")
        if conv_states.shape[1] != MEGA_GDN_CONV_STATE_LEN:
            return _skip(
                f"conv window {conv_states.shape[1]} != {MEGA_GDN_CONV_STATE_LEN}"
            )
        if conv_states.shape[2] != channels:
            return _skip(f"conv_states width {conv_states.shape[2]} != {channels}")
        expected_ssm = (
            conv_states.shape[0],
            num_v_heads,
            MEGA_GDN_HEAD_DIM,
            MEGA_GDN_HEAD_DIM,
        )
        if ssm_states.shape != expected_ssm:
            return _skip(
                f"ssm_states shape {tuple(ssm_states.shape)} != {expected_ssm}"
            )
        if conv_states.dtype != torch.bfloat16:
            return _skip(f"conv_states dtype {conv_states.dtype}")
        if ssm_states.dtype != torch.float32:
            return _skip(f"ssm_states dtype {ssm_states.dtype}")
        names_and_tensors = (
            ("mixed_qkv", mixed_qkv),
            ("z", z),
            ("a", a),
            ("b", b),
            ("conv_weights", conv_weights),
            ("norm_weight", output_norm.weight),
        )
        for name, tensor in names_and_tensors:
            if tensor.dtype != torch.bfloat16:
                return _skip(f"{name} dtype {tensor.dtype}")
        for name, param in (("A_log", layer.A_log), ("dt_bias", layer.dt_bias)):
            if param.dtype not in (torch.float32, torch.bfloat16, torch.float16):
                return _skip(f"{name} dtype {param.dtype} is not a float type")
            if param.shape != (num_v_heads,):
                return _skip(f"{name} shape {tuple(param.shape)}")
        # dt_bias is kept in the activation dtype by the model; the operator's
        # decay math is FP32. Cast an exact FP32 copy instead of changing the
        # operator contract.
        a_log = self._get_mega_gdn_fp32_param(layer, "A_log")
        dt_bias = self._get_mega_gdn_fp32_param(layer, "dt_bias")
        # The plain entry gathers state through the tensor itself, so it needs
        # dense inputs; the strided entries walk slot rows instead.
        for name, tensor in names_and_tensors:
            if not tensor.is_contiguous():
                return _skip(f"{name} is not contiguous")
        device = mixed_qkv.device
        for name, tensor in (
            *names_and_tensors,
            ("A_log", a_log),
            ("dt_bias", dt_bias),
            ("conv_states", conv_states),
            ("ssm_states", ssm_states),
            ("cache_indices", cache_indices),
        ):
            if tensor.device != device:
                return _skip(f"{name} device {tensor.device} != {device}")
        if not mega_gdn_decode_state_ok(batch, conv_states, ssm_states):
            return _skip(
                "state layout unsupported: "
                f"conv_states shape={tuple(conv_states.shape)} "
                f"stride0={conv_states.stride(0)} "
                f"contiguous={conv_states.is_contiguous()}; "
                f"ssm_states shape={tuple(ssm_states.shape)} "
                f"stride0={ssm_states.stride(0)} "
                f"contiguous={ssm_states.is_contiguous()}; "
                f"strided_batch={_has_native('mega_gdn_decode_strided_batch')}; "
                f"strided={_has_native('mega_gdn_decode_strided')}"
            )
        state_indices = cache_indices.reshape(-1)[:batch].to(torch.int32).contiguous()
        if state_indices.numel() < batch:
            return _skip(
                f"cache_indices has {state_indices.numel()} slots < batch {batch}"
            )

        _, core_attn_out = mega_gdn_decode(
            mixed_qkv,
            z,
            b,
            a,
            conv_weights,
            conv_states,
            a_log,
            dt_bias,
            ssm_states,
            state_indices,
            state_indices,
            output_norm.weight,
            # The mamba pool keeps the recurrent state as [slot, nv, value, key].
            fla_ssm_state_layout=False,
        )
        layer.output_norm_fused = True
        if "used" not in _MEGA_GDN_REPORTED:
            _MEGA_GDN_REPORTED.add("used")
            print(
                f"[MEGA_GDN] using fused mega_gdn_decode on layer {layer.layer_id}, "
                f"batch={batch}, nk={num_k_heads}, nv={num_v_heads}",
                flush=True,
            )
        # Match the shape every other decode path returns: [1, tokens, nv, dv].
        return core_attn_out.unsqueeze(0)

    def _decode_fla_metadata(self, layer_id, batch, cache_indices, query_start_loc):
        """Record one metadata update inside each captured decode graph."""
        # Capture can follow warmup without another prepare_gdn_inputs call.
        # Always record tensor operations on the first participating layer.
        # Replay then reads the live offsets and slots, never warmup values.
        first = self._fla_decode_first_layer
        if first is None or first == layer_id:
            self._fla_decode_first_layer = layer_id
            lengths = self.fla_actual_seq_lengths
            lengths[0].zero_()
            torch.sub(
                query_start_loc[1 : batch + 1],
                query_start_loc[:batch],
                out=lengths[1:],
            )
            slots = _decode_cache_indices(cache_indices, batch)
            # Repeated boundaries encode padding. Keep the sentinel out of
            # recurrent state addressing without modifying convolution slots.
            self._fla_decode_safe_slots = torch.where(
                lengths[1:].gt(0), slots, torch.zeros_like(slots)
            )
        return self.fla_actual_seq_lengths, self._fla_decode_safe_slots

    def _decode_recurrent_kernel(
        self,
        *,
        layer: RadixLinearAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor:
        """Use the FLA decode ABI, retaining the legacy gate fallback."""
        actual_seq_lengths, state_indices = self._decode_fla_metadata(
            layer.layer_id, query.shape[1], cache_indices, query_start_loc
        )

        if _fla_recurrent_decode_supports_fusion():
            # FLA main accepts offset views into packed [T, Q+K+V].
            # Keep each tensor's row stride and storage offset intact.
            q, k, v = query.squeeze(0), key.squeeze(0), value.squeeze(0)
            if not self._fla_strided_decode or any(
                x.shape[-1] != 128 or x.stride(-1) != 1 or x.stride(-2) != 128
                for x in (q, k, v)
            ):
                q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            out = _fla_recurrent_gated_delta_rule(
                q,
                k,
                v,
                ssm_states,
                beta=b.to(v.dtype).contiguous(),
                scale=layer.head_k_dim**-0.5,
                actual_seq_lengths=actual_seq_lengths,
                ssm_state_indices=state_indices,
                g=a.contiguous(),
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                A_log=layer.A_log,
                # The fused FLA ABI requires the decay bias in FP32 even when
                # the checkpoint stores it as BF16. Reuse the cached conversion
                # used by Mega GDN so graph capture does not allocate/cast on
                # every decode step.
                dt_bias=self._get_mega_gdn_fp32_param(layer, "dt_bias"),
            )
            return out.unsqueeze(0)

        # fla_npu's recurrent operator applies sigmoid(beta) internally.  The
        # SGLang gate helper returns sigmoid(beta) as its second output, so use
        # only its decay output and forward the raw B projection unchanged.
        g, _ = fused_gdn_gating_without_sigmoid(layer.A_log, a, b, layer.dt_bias)
        g = g.reshape(-1, layer.num_v_heads).contiguous()
        beta = b.reshape(-1, layer.num_v_heads).to(query.dtype).contiguous()

        # The FLA AscendC recurrent op already performs Q/K L2 normalization
        # and sigmoid(beta) internally.  Passing pre-normalized Q/K or a
        # sigmoid beta here would duplicate those transforms and change the
        # result, while also reintroducing the extra kernels we are removing.
        q = query.squeeze(0).contiguous()
        k = key.squeeze(0).contiguous()
        v = value.squeeze(0).contiguous()

        out = _fla_recurrent_gated_delta_rule(
            q,
            k,
            v,
            ssm_states,
            beta=beta,
            scale=layer.head_k_dim**-0.5,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=state_indices,
            g=g,
        )
        # [tokens, Hv, Dv] -> [1, tokens, Hv, Dv]
        return out.unsqueeze(0)

    def _get_piecewise_prefill_state(self, layer_id: int) -> MambaPool.State:
        # Route each call so layer-wise state transfers still finish before use.
        state = self.state_layer(layer_id)
        pool_state = state.view.mamba_cache
        view_layer_id = state.view_layer_id
        cached = self._prefill_state_views.get(layer_id)
        if cached is not None:
            cached_pool_state, cached_layer_id, layer_state = cached
            if cached_pool_state is pool_state and cached_layer_id == view_layer_id:
                return layer_state

        # The views alias the pool tensors and see subsequent in-place writes.
        layer_state = state.view.mamba2_layer_cache(view_layer_id)
        self._prefill_state_views[layer_id] = (pool_state, view_layer_id, layer_state)
        return layer_state

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        output_norm: Optional[torch.nn.Module] = None,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        # Only the decode path fuses the gated output norm. Extend always hands
        # back an unnormalized core output, so clear any flag a decode left.
        layer.output_norm_fused = False
        seq_len = mixed_qkv.shape[0]
        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        if not is_target_verify and is_in_tc_piecewise_cuda_graph():
            mamba_cache_params = self._get_piecewise_prefill_state(layer.layer_id)
        else:
            mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            has_initial_states = torch.ones(
                seq_len // forward_batch.spec_info.draft_token_num,
                dtype=torch.bool,
                device=forward_batch.input_ids.device,
            )
        else:
            has_initial_states = forward_batch.extend_prefix_lens > 0
        if is_target_verify:
            num_token_padding = mixed_qkv.shape[0]
            if (
                not self.graph_mode
                and forward_batch.global_num_token_non_padded_cpu != num_token_padding
            ):
                mixed_qkv = mixed_qkv[: forward_batch.global_num_token_non_padded_cpu]
                a = a[: forward_batch.global_num_token_non_padded_cpu]
                b = b[: forward_batch.global_num_token_non_padded_cpu]
                seq_len = forward_batch.global_num_token_non_padded_cpu

            batch_size = cache_indices.shape[0]
            draft_token_num = forward_batch.spec_info.draft_token_num
            num_accepted_tokens = torch.full(
                (batch_size,),
                draft_token_num,
                dtype=torch.int32,
                device=mixed_qkv.device,
            )
            mixed_qkv = torch.ops.npu.causal_conv1d(
                mixed_qkv,
                self._get_conv_weights_t(layer),
                conv_states=conv_states,
                bias=layer.bias,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                num_accepted_tokens=num_accepted_tokens,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=1,
            )
        else:
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[forward_metadata.track_conv_indices]
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )
            kernel_size = layer.conv_weights.shape[-1]
            conv_states_for_prefill = conv_states[
                :, -(kernel_size - 1) :, :
            ].contiguous()

            # A single head-first output can pack Q/K/V when their head
            # dimensions match. Keep token-first output for unequal widths.
            conv_head_num = (
                layer.num_q_heads + layer.num_k_heads + layer.num_v_heads
                if layer.head_q_dim == layer.head_k_dim == layer.head_v_dim
                else 0
            )
            qkv_layout = "BNSD" if conv_head_num else "BSND"
            mixed_qkv = torch.ops.npu.causal_conv1d(
                mixed_qkv,
                self._get_conv_weights_t(layer),
                bias=layer.bias,
                conv_states=conv_states_for_prefill,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                has_initial_state=has_initial_states,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=0,
                output_layout="HEAD_FIRST" if conv_head_num else "TOKEN_FIRST",
                head_num=conv_head_num,
            )
            conv_states[:, -(kernel_size - 1) :, :] = conv_states_for_prefill
        if is_target_verify:
            g, beta = fused_gdn_gating_without_sigmoid(layer.A_log, a, b, layer.dt_bias)
            beta = beta.unsqueeze(0)
            num_heads, head_k_dim = layer.num_q_heads, layer.head_q_dim
            num_value_heads, head_v_dim = layer.num_v_heads, layer.head_v_dim

            mixed_qkv_last_dim = mixed_qkv.shape[-1]

            mixed_qkv = mixed_qkv.view(batch_size, -1, mixed_qkv_last_dim)
            beta = beta.view(batch_size, -1, num_value_heads)
            g = g.view(batch_size, -1, num_value_heads)

            core_attn_out = self.fused_recurrent_gated_delta_rule_update(
                mixed_qkv,
                num_heads,
                num_value_heads,
                head_k_dim,
                head_v_dim,
                recurrent_state=ssm_states,
                beta=beta,
                g=g,
                cache_indices=cache_indices,
                intermediate_state=intermediate_state_cache,
            )
            core_attn_out = core_attn_out.view(-1, num_value_heads, head_v_dim)
            if (not self.graph_mode) and core_attn_out.shape[0] < num_token_padding:
                core_attn_out = torch.cat(
                    [
                        core_attn_out,
                        core_attn_out.new_zeros(
                            num_token_padding - core_attn_out.shape[0],
                            *core_attn_out.shape[1:],
                        ),
                    ],
                    dim=0,
                )
        else:
            if qkv_layout == "BNSD":
                query, key, value = mixed_qkv.split(
                    [layer.num_q_heads, layer.num_k_heads, layer.num_v_heads], dim=0
                )
            else:
                query, key, value = torch.split(
                    mixed_qkv,
                    [layer.q_dim, layer.k_dim, layer.v_dim],
                    dim=-1,
                )

                actual_seq_len = query.shape[0]
                query = query.view(
                    actual_seq_len, layer.num_q_heads, layer.head_q_dim
                ).contiguous()
                key = key.view(
                    actual_seq_len, layer.num_k_heads, layer.head_k_dim
                ).contiguous()
                value = value.view(
                    actual_seq_len, layer.num_v_heads, layer.head_v_dim
                ).contiguous()
            use_chunk32 = (
                self.fla_chunk32_indices is not None
                and query.dtype == torch.bfloat16
                and query.shape[-1] == key.shape[-1] == value.shape[-1] == 128
                and ssm_states.dtype in (torch.bfloat16, torch.float32)
            )
            use_chunk64 = (
                not use_chunk32
                and self.fla_chunk_indices is not None
                and query.dtype == torch.bfloat16
                and query.shape[-1] == key.shape[-1] == value.shape[-1] == 128
                and ssm_states.dtype in (torch.bfloat16, torch.float32)
            )
            head_major_gates = (
                (use_chunk32 or use_chunk64)
                and qkv_layout == "BNSD"
                and "gate_layout" in _fla_chunk_gdn_options()
            )
            if head_major_gates:
                g, beta = prepare_gdn_head_major_gates(layer.A_log, a, b, layer.dt_bias)
            elif use_chunk32:
                g, beta = fused_gdn_gating_without_sigmoid(
                    layer.A_log, a, b, layer.dt_bias
                )
                g = g.squeeze(0)
                beta = beta.to(value.dtype).contiguous()
            else:
                g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)

            core_attn_out, last_recurrent_state, h = self.chunk_gdn(
                query,
                key,
                value,
                g,
                beta,
                ssm_states[cache_indices],
                return_intermediate_states=forward_metadata.has_mamba_track_mask,
                qkv_layout=qkv_layout,
                use_chunk32=use_chunk32,
                head_major_gates=head_major_gates,
            )

            if (
                use_chunk32
                and forward_metadata.has_mamba_track_mask
                and self.fla_chunk32_store_final_rows is not None
                and last_recurrent_state is not None
                and h is not None
                and ssm_states.is_contiguous()
                and last_recurrent_state.is_contiguous()
            ):
                track_metadata = self.fla_chunk32_track_metadata
                store_gdn_prefill_states(
                    ssm_states,
                    last_recurrent_state,
                    h,
                    cache_indices,
                    track_metadata.track_ssm_h_src,
                    track_metadata.track_ssm_h_dst,
                    self.fla_chunk32_store_final_rows,
                    track_metadata.track_ssm_final_dst,
                )
                return core_attn_out

            if last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                ssm_states[cache_indices] = last_recurrent_state
            if forward_metadata.has_mamba_track_mask:
                track_metadata = (
                    self.fla_chunk32_track_metadata if use_chunk32 else forward_metadata
                )
                self._track_mamba_state_extend(
                    forward_batch,
                    h.unsqueeze(0) if h is not None else None,
                    ssm_states,
                    track_metadata,
                )

        return core_attn_out

    def chunk_gdn(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        *,
        return_intermediate_states=True,
        qkv_layout="BSND",
        use_chunk32=False,
        head_major_gates=False,
    ):
        from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

        # Both kernels normalize raw Q/K. Decay g is in the natural-log
        # domain; CHUNK32 also applies sigmoid to raw beta in the kernel.
        g = g.to(torch.float32)
        optional = {}
        if use_chunk32 and "export_beta_eff" in _fla_chunk_gdn_options():
            optional["export_beta_eff"] = False
        if head_major_gates:
            optional["gate_layout"] = "BNS"

        # Variable-length requests share physical B=1. SGL Conv1D already
        # writes head-first Q/K/V when their head widths match.
        outputs = npu_chunk_gated_delta_rule_fwd(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            g.unsqueeze(0),
            beta.unsqueeze(0),
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=32 if use_chunk32 else 64,
            cu_seqlens=self.fla_cu_seqlens,
            chunk_indices=(
                self.fla_chunk32_indices if use_chunk32 else self.fla_chunk_indices
            ),
            scale=k.shape[-1] ** -0.5,
            use_exp2=not use_chunk32,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=use_chunk32,
            allow_neg_eigval=False,
            # FLA keeps fused QK normalization but omits backward-only
            # g_cumsum/A/QK auxiliary outputs when recomputation is allowed.
            # Prefix snapshots are controlled independently below.
            disable_recompute=False,
            return_intermediate_states=return_intermediate_states,
            state_v_first=True,
            layout=qkv_layout,
            **optional,
        )
        core_attn_out, last_recurrent_state = outputs[:2]
        if self.fla_empty_seq_indices is not None:
            # FLA does not write final-state rows for zero-length sequences.
            # Such requests must retain their incoming state in the pool.
            last_recurrent_state.index_copy_(
                0,
                self.fla_empty_seq_indices,
                initial_state.index_select(0, self.fla_empty_seq_indices),
            )
        h = outputs[5]
        if h is not None:
            # FLA 26.10: [1, NT, Hv, V, K]; prefix tracking: [NT, Hv, V, K].
            # FLA stores snapshots in the activation dtype; the existing
            # tracking code converts selected snapshots to the state dtype.
            h = h.squeeze(0).contiguous()
        return core_attn_out.squeeze(0), last_recurrent_state, h

    def fused_recurrent_gated_delta_rule_update(
        self,
        mix_qkv: torch.Tensor,
        num_heads,
        num_value_heads,
        head_k_dim,
        head_v_dim,
        recurrent_state: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
        cache_indices: torch.Tensor,
        intermediate_state: Optional[torch.Tensor] = None,
    ):
        beta = beta.to(torch.bfloat16)
        g = g.to(torch.float32)
        batch_size = mix_qkv.shape[0]
        seq_len = mix_qkv.shape[1]
        scale = 1 / (head_k_dim**0.5)

        if intermediate_state is not None:
            intermediate_state = intermediate_state.view(
                -1, num_value_heads, head_k_dim, head_v_dim
            )

        if self.graph_mode:
            num_accept_tokens = torch.full(
                [batch_size], 1, dtype=torch.int32, device=cache_indices.device
            )
            actual_seq_lengths = torch.full(
                [batch_size], seq_len, dtype=torch.int32, device=cache_indices.device
            )
            # `mamba_cache_indices_gdn` is populated only for speculative
            # verify. Decode graph replay uses the regular one-token state
            # slots; the GDN list is still filled with the pad sentinel (-1),
            # which makes RecurrentGatedDeltaRule access an invalid address.
            ssm_state_indices = (
                self.forward_metadata.mamba_cache_indices_gdn
                if intermediate_state is not None
                else self.forward_metadata.mamba_cache_indices
            )
        else:
            num_accept_tokens = self.num_accept_tokens
            actual_seq_lengths = self.actual_seq_lengths
            ssm_state_indices = self.ssm_state_indices

        attn_core_out = recurrent_gated_delta_rule(
            mix_qkv,
            recurrent_state,
            beta=beta,
            scale=scale,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=ssm_state_indices.view(batch_size, seq_len),
            nk=num_heads,
            nv=num_value_heads,
            intermediate_state=intermediate_state,
            cache_indices=cache_indices,
            num_accepted_tokens=num_accept_tokens,
            g=g,
        )

        if intermediate_state is not None:
            intermediate_state = intermediate_state.view(
                -1, seq_len, num_value_heads, head_k_dim, head_v_dim
            )
        return attn_core_out
