from contextlib import ExitStack
from typing import Any, Callable
from unittest.mock import patch

import torch
import torch.fx as fx

from sglang.srt.compilation.compilation_config import CompilationConfig
from sglang.srt.compilation.compilation_counter import compilation_counter
from sglang.srt.compilation.compile_phase import (
    get_pcg_capture_stream,
    is_in_torch_compile_warmup,
)
from sglang.srt.compilation.cuda_piecewise_backend import CUDAPiecewiseBackend
from sglang.srt.model_executor.runner_backend_utils.weak_ref_tensor import (
    weak_ref_tensors,
)
from sglang.srt.model_executor.runner_utils.pool import (
    graph_pool_capture_scope,
    graph_pool_replay_scope,
)
from sglang.srt.utils.log_utils import print_warning_once


def _weak_ref_outputs(value: Any) -> Any:
    """Weak-ref every tensor leaf of a piece output, keeping scalar leaves.

    split_module threads a piece's used values to the next piece, and those can
    include a SymInt value (the token count) next to tensors. torch_npu's
    ``_weak_ref_tensor`` only accepts tensors, so recurse instead of handing the
    whole container to ``weak_ref_tensors``.
    """
    if isinstance(value, torch.Tensor):
        return weak_ref_tensors(value)
    if isinstance(value, tuple):
        return tuple(_weak_ref_outputs(item) for item in value)
    if isinstance(value, list):
        return [_weak_ref_outputs(item) for item in value]
    if isinstance(value, dict):
        return {key: _weak_ref_outputs(item) for key, item in value.items()}
    return value


class NPUPiecewiseBackend(CUDAPiecewiseBackend):
    """Capture one FX piece into a ``torch.npu.NPUGraph`` per token bucket.

    Differences from the CUDA backend:
      - per-bucket compilation comes from ``CompilationConfig.compile_sizes``
        (npugraph_ex specializes on static shapes);
      - the capture stream and replay scope follow the NPU graph runner;
      - a piece whose runtime shape cannot be resolved from its SymInt
        arguments falls back to the dynamic-shape callable instead of
        indexing a missing bucket.
    """

    @staticmethod
    def _input_addresses(args) -> list[int]:
        return [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]

    def __init__(
        self,
        graph: fx.GraphModule,
        compile_config: CompilationConfig,
        inductor_config: dict[str, Any],
        graph_pool: Any,
        piecewise_compile_index: int,
        total_piecewise_compiles: int,
        sym_shape_indices: list[int],
        compiled_graph_for_general_shape: Callable,
        sglang_backend,
    ):
        super().__init__(
            graph,
            compile_config,
            inductor_config,
            graph_pool,
            piecewise_compile_index,
            total_piecewise_compiles,
            sym_shape_indices,
            compiled_graph_for_general_shape,
            sglang_backend,
        )

    def __call__(self, *args):
        if not self.first_run_finished:
            self.first_run_finished = True
            self.check_for_ending_compilation()
            return self.compiled_graph_for_general_shape(*args)

        if len(self.sym_shape_indices) == 0:
            return self.compiled_graph_for_general_shape(*args)

        # Like the CUDA backend, the first symbolic argument is the token
        # count; a later SymInt (seq_len, max_seq_len) must not select a
        # bucket.
        runtime_shape = int(args[self.sym_shape_indices[0]])
        if runtime_shape not in self.concrete_size_entries:
            # Not a captured bucket: keep the dynamic-shape compiled callable.
            return self.compiled_graph_for_general_shape(*args)

        entry = self.concrete_size_entries[runtime_shape]

        if entry.runnable is None:
            entry.runnable = self.compiled_graph_for_general_shape

        # npugraph_ex specializes on static shapes, so the NPU backend fills
        # compile_sizes with the capture buckets. CUDA leaves it empty.
        if entry.need_to_compile and not entry.compiled:
            entry.compiled = True
            self.to_be_compiled_sizes.remove(runtime_shape)
            entry.runnable = self.sglang_backend.compiler_manager.compile(
                self.graph,
                args,
                self.inductor_config,
                graph_index=self.piecewise_compile_index,
                num_graphs=self.total_piecewise_compiles,
                runtime_shape=runtime_shape,
            )
            if self.is_last_graph and not self.to_be_compiled_sizes:
                self.check_for_ending_compilation()

        if is_in_torch_compile_warmup():
            return entry.runnable(*args)

        if entry.cudagraph is None:
            if entry.num_finished_warmup < 1:  # noqa
                entry.num_finished_warmup += 1
                return entry.runnable(*args)

            stream = get_pcg_capture_stream()
            if stream is None:
                # A Dynamo recompile for a batch that was not warmed up has no
                # capture stream. Run eagerly instead of crashing.
                print_warning_once(
                    "NPU piecewise capture stream is not set; running an "
                    "unwarmed prefill piece eagerly."
                )
                return entry.runnable(*args)

            # Attention allocates its output before the split op, so every
            # piece input should still live at this address on replay. Record
            # raw addresses (ints) instead of weak tensors: a weak tensor can
            # be freed while its data_ptr is still comparable.
            entry.input_addresses = self._input_addresses(args)
            npugraph = torch.npu.NPUGraph()

            with ExitStack() as stack:
                if not self.is_first_graph:
                    # During one forward we capture a graph per layer. Running
                    # gc/empty_cache each time makes capture very slow, so only
                    # the first graph pays for it.
                    stack.enter_context(patch("gc.collect", lambda: None))
                    stack.enter_context(patch("torch.npu.empty_cache", lambda: None))

                with (
                    graph_pool_capture_scope(),
                    torch.npu.graph(
                        npugraph,
                        pool=self.graph_pool,
                        stream=stream,
                        auto_dispatch_capture=True,
                    ),
                ):
                    # `output` is managed by torch_npu's graph pool.
                    output = entry.runnable(*args)

            # Store weak tensor refs, keeping scalar (SymInt) leaves as-is.
            entry.output = _weak_ref_outputs(output)
            entry.cudagraph = npugraph

            compilation_counter.num_cudagraph_captured += 1

            # Return the strong output so PyTorch can manage its lifetime
            # during capture.
            return output

        live_addresses = self._input_addresses(args)
        if live_addresses != entry.input_addresses:
            print_warning_once(
                "NPU piecewise replay input storage changed; running this "
                "piece eagerly instead of replaying its captured graph."
            )
            return entry.runnable(*args)
        with graph_pool_replay_scope():
            entry.cudagraph.replay()
        return entry.output
