from collections.abc import Sequence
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
from sglang.srt.model_executor.runner_utils.pool import graph_pool_replay_scope
from sglang.srt.utils.log_utils import print_warning_once


def _unwrap_single_tensor(value):
    """Return a lone tensor from a graph-output list/tuple.

    A piece that originally produced one tensor may come back as ``(t,)`` or
    ``[t]`` after the npugraph_ex tuple wrapper. The Dynamo resume frame and
    eager consumers expect the tensor itself.
    """
    # torch.fx's immutable_list is a Sequence but not a list/tuple subclass.
    while (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, torch.Tensor))
        and len(value) > 0
        and isinstance(value[0], torch.Tensor)
    ):
        value = value[0]
    return value


class NPUPiecewiseBackend(CUDAPiecewiseBackend):
    @staticmethod
    def _rebind_live_inputs(entry, args) -> bool:
        """Copy a live boundary tensor into capture-time storage if needed.

        The attention breaks preallocate their output, so normally the address
        already matches. A Python graph break outside those points can still
        produce a fresh eager tensor; copy it into the captured buffer, or fall
        back to eager if the capture-time storage is gone or the shape changed.
        """
        if entry.input_tensors is None:
            return True
        try:
            for index, buffer in zip(entry.input_tensor_indices, entry.input_tensors):
                live = args[index]
                if (
                    buffer is None
                    or not isinstance(live, torch.Tensor)
                    or not isinstance(buffer, torch.Tensor)
                    or buffer.shape != live.shape
                    or buffer.dtype != live.dtype
                    or buffer.device != live.device
                ):
                    return False
                if live.data_ptr() != buffer.data_ptr():
                    buffer.copy_(live)
        except (AttributeError, IndexError, TypeError, RuntimeError):
            return False
        return True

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

        runtime_shape = next(
            (
                int(args[index])
                for index in self.sym_shape_indices
                if int(args[index]) in self.concrete_size_entries
            ),
            None,
        )
        if runtime_shape is None:
            # Not a captured bucket: keep the dynamic-shape compiled callable.
            return self.compiled_graph_for_general_shape(*args)

        entry = self.concrete_size_entries[runtime_shape]

        if entry.runnable is None:
            entry.runnable = self.compiled_graph_for_general_shape

        # npugraph_ex specializes on static shapes, so NPU fills compile_sizes
        # with the capture buckets. CUDA leaves it empty (one dynamic compile).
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
                # A Dynamo recompile triggered by a batch that was not warmed
                # up has no capture stream. Run eagerly instead of crashing.
                print_warning_once(
                    "NPU piecewise capture stream is not set; running an "
                    "unwarmed prefill piece eagerly."
                )
                return entry.runnable(*args)

            if self.compile_config.get_enable_debug_mode():
                input_addresses = [
                    x.data_ptr() for x in args if isinstance(x, torch.Tensor)
                ]
                entry.input_addresses = input_addresses
            entry.input_tensor_indices = tuple(
                i for i, x in enumerate(args) if isinstance(x, torch.Tensor)
            )
            entry.input_tensors = [
                weak_ref_tensors(args[i]) for i in entry.input_tensor_indices
            ]
            npugraph = torch.npu.NPUGraph()

            with ExitStack() as stack:
                if not self.is_first_graph:
                    # during every model forward, we will capture
                    # many pieces of cudagraphs (roughly one per layer).
                    # running gc again and again across layers will
                    # make the cudagraph capture very slow.
                    # therefore, we only run gc for the first graph,
                    # and disable gc for the rest of the graphs.
                    stack.enter_context(patch("gc.collect", lambda: None))
                    stack.enter_context(patch("torch.npu.empty_cache", lambda: None))

                # mind-exploding: carefully manage the reference and memory.
                with torch.npu.graph(
                    npugraph,
                    pool=self.graph_pool,
                    stream=stream,
                    auto_dispatch_capture=True,
                ):
                    # `output` is managed by pytorch's cudagraph pool
                    output = _unwrap_single_tensor(entry.runnable(*args))
                    if self.is_last_graph:
                        # by converting it to weak ref,
                        # the original `output` will immediately be released
                        # to save memory. It is only safe to do this for
                        # the last graph, because the output of the last graph
                        # will not be used by any other cuda graph.
                        output = weak_ref_tensors(output)

            # here we always use weak ref for the output
            # to save memory
            entry.output = weak_ref_tensors(output)
            entry.cudagraph = npugraph

            compilation_counter.num_cudagraph_captured += 1

            # important: we need to return the output, rather than
            # the weak ref of the output, so that pytorch can correctly
            # manage the memory during cuda graph capture
            return output

        if self.compile_config.get_enable_debug_mode():
            # Addresses may be rebound below when an eager boundary allocated
            # a new tensor; the rebind path validates shapes instead.
            if entry.input_tensors is None:
                new_input_addresses = [
                    x.data_ptr() for x in args if isinstance(x, torch.Tensor)
                ]
                assert new_input_addresses == entry.input_addresses, (
                    "Input addresses for cudagraphs are different during replay."
                    f" Expected {entry.input_addresses}, got {new_input_addresses}"
                )
        if not self._rebind_live_inputs(entry, args):
            print_warning_once(
                "NPU piecewise replay input storage changed; running this "
                "piece eagerly instead of replaying its captured graph."
            )
            return entry.runnable(*args)
        with graph_pool_replay_scope():
            entry.cudagraph.replay()
        return entry.output
