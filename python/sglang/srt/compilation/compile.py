import inspect
import logging
import os
import sys
import types
from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

import torch

from sglang.srt.compilation.compilation_config import CompilationConfig
from sglang.srt.compilation.compile_phase import (
    get_pcg_capture_stream,
    is_in_torch_compile_warmup,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)

logger = logging.getLogger(__name__)


@dataclass
class IntermediateTensors:
    """For all pipeline stages except the last, we need to return the hidden
    states and residuals to be sent to the next stage. This data structure
    contains the hidden states and residuals for a request.

    Each stage also needs to handle its own finished_sending and
    finished_recving in case of kv transfer.
    """

    tensors: dict[str, torch.Tensor]
    # [req_ids]
    finished_sending: Optional[set[str]] = None
    finished_recving: Optional[set[str]] = None

    def __init__(self, tensors):
        # manually define this function, so that
        # Dynamo knows `IntermediateTensors()` comes from this file.
        # Otherwise, dataclass will generate this function by evaluating
        # a string, and we will lose the information about the source file.
        self.tensors = tensors

    def __getitem__(self, key: Union[str, slice]):
        if isinstance(key, str):
            return self.tensors[key]
        elif isinstance(key, slice):
            return self.__class__({k: v[key] for k, v in self.tensors.items()})

    def __setitem__(self, key: str, value: torch.Tensor):
        self.tensors[key] = value

    def items(self):
        return self.tensors.items()

    def __len__(self):
        return len(self.tensors)

    def __eq__(self, other: object):
        return isinstance(other, self.__class__) and self

    def __repr__(self) -> str:
        return f"IntermediateTensors(tensors={self.tensors})"


def _normalize_dims(dims, ndim: int):
    dims = [dims] if isinstance(dims, int) else list(dims)
    return [d if d >= 0 else ndim + d for d in dims]


class _MaybeIntermediateTensors:
    """Duck-typed check to support your IntermediateTensors without importing."""

    def __init__(self, obj):
        self.is_intermediate = hasattr(obj, "tensors") and isinstance(
            getattr(obj, "tensors"), dict
        )
        self.obj = obj


def _mark_dynamic_on_value(val, dims):
    if isinstance(val, torch.Tensor):
        torch._dynamo.maybe_mark_dynamic(val, _normalize_dims(dims, val.ndim))
    else:
        mit = _MaybeIntermediateTensors(val)
        if mit.is_intermediate:
            for t in mit.obj.tensors.values():
                torch._dynamo.maybe_mark_dynamic(t, _normalize_dims(dims, t.ndim))
        # else: ignore (None or non-tensor)


_MROPE_TOKEN_AXIS_ARGUMENTS = frozenset(
    {"positions", "position_ids", "mrope_positions"}
)


def _runtime_dynamic_dim_for_argument(name: str) -> int:
    """Return the runtime-sized tensor dimension for a compiled argument.

    Most compiler-facing tensors are batch/token-major and vary on dim 0.
    mRoPE positions instead have shape ``[rope_axis, token]``; their runtime
    token length is therefore the final dimension. ``maybe_mark_dynamic``
    accepts ``-1`` for that final dimension irrespective of tensor rank.
    """
    return -1 if name in _MROPE_TOKEN_AXIS_ARGUMENTS else 0


def _infer_dynamic_arg_dims_from_annotations(forward_fn):
    sig = inspect.signature(forward_fn)
    dyn = {}
    for name, p in sig.parameters.items():
        ann = p.annotation
        # Accept torch.Tensor / Optional[torch.Tensor] / your IntermediateTensors types by name
        if (
            ann is torch.Tensor
            or getattr(getattr(ann, "__args__", [None])[0], "__name__", "") == "Tensor"
        ):
            dyn[name] = _runtime_dynamic_dim_for_argument(name)
        elif getattr(ann, "__name__", "") in ("IntermediateTensors",) or any(
            getattr(a, "__name__", "") == "IntermediateTensors"
            for a in getattr(ann, "__args__", [])
        ):
            dyn[name] = 0
        elif ann == "torch.Tensor" or ann == "Optional[torch.Tensor]":
            # For future import annotations (e.g. from __future__ import annotations), the annotation is a string
            dyn[name] = _runtime_dynamic_dim_for_argument(name)
    if not dyn:
        raise ValueError("No dynamic dims inferred; pass dynamic_arg_dims explicitly.")
    return dyn


def _mark_dynamic_forward_batch(forward_batch) -> None:
    """Mark runtime-sized ForwardBatch tensors before the first PCG trace.

    ``ForwardBatch`` is deliberately not annotated as a Tensor, so the
    annotation-based argument inference above cannot see its tensor fields.
    PCG nevertheless reads sequence- and token-sized metadata from it in
    attention layers. Leaving those dimensions static gives Dynamo a guard on
    the dummy capture shape and silently creates a new backend for a real VLM
    request. All direct tensor fields are batch-major except mRoPE positions,
    whose token axis is the final dimension.
    """
    if forward_batch is None:
        return

    for name, value in vars(forward_batch).items():
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            continue
        dims = _runtime_dynamic_dim_for_argument(name)
        _mark_dynamic_on_value(value, dims)


def _build_direct_replay(graph, graph_inputs, forward_inputs, module):
    """Bind a split graph's lifted inputs using the real warmup invocation."""
    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    if len(placeholders) != len(graph_inputs):
        return None

    forward_tensors = {
        id(value): name
        for name, value in forward_inputs.items()
        if isinstance(value, torch.Tensor)
    }
    model_tensors = {id(value) for value in (*module.parameters(), *module.buffers())}
    bound_inputs = list(graph_inputs)
    live_inputs = {}
    symbol_positions = {}
    symbol_sources = {}

    def symbol(value):
        return value.node.expr if isinstance(value, torch.SymInt) else None

    for index, (node, value) in enumerate(zip(placeholders, graph_inputs)):
        fake = node.meta.get("example_value", node.meta.get("val"))
        if isinstance(fake, torch.SymInt):
            symbol_positions[index] = symbol(fake)
        elif isinstance(value, torch.Tensor) and id(value) in forward_tensors:
            if not isinstance(fake, torch.Tensor) or fake.ndim != value.ndim:
                return None
            dynamic_dims = {
                dim: symbol(size)
                for dim, size in enumerate(fake.shape)
                if isinstance(size, torch.SymInt)
            }
            for dim, expr in dynamic_dims.items():
                symbol_sources.setdefault(expr, (index, dim, False))
            for dim, stride in enumerate(fake.stride()):
                if isinstance(stride, torch.SymInt):
                    symbol_sources.setdefault(symbol(stride), (index, dim, True))
            bound_inputs[index] = None
            live_inputs[index] = (
                forward_tensors[id(value)],
                value.shape,
                value.stride(),
                value.is_contiguous(),
                value.dtype,
                value.device,
                value.requires_grad,
                dynamic_dims,
            )
        elif not isinstance(value, torch.Tensor) or id(value) not in model_tensors:
            logger.warning("Direct replay cannot bind FX input %s", node.name)
            return None

    if not set(symbol_positions.values()) <= symbol_sources.keys():
        logger.warning(
            "Direct replay has symbolic inputs with no live tensor dimension"
        )
        return None

    def bind_inputs(arguments):
        args = bound_inputs.copy()
        for index, spec in live_inputs.items():
            name, shape, stride, contiguous, dtype, device, grad, dynamic_dims = spec
            value = arguments[name]
            if (
                not isinstance(value, torch.Tensor)
                or value.dtype != dtype
                or value.device != device
                or value.ndim != len(shape)
                or value.requires_grad != grad
                or (
                    not value.is_contiguous()
                    if contiguous
                    else value.stride() != stride
                )
                or any(
                    actual != expected
                    for dim, (actual, expected) in enumerate(zip(value.shape, shape))
                    if dim not in dynamic_dims
                )
            ):
                return None
            args[index] = value

        sizes = {
            expr: args[index].stride(dim) if is_stride else args[index].shape[dim]
            for expr, (index, dim, is_stride) in symbol_sources.items()
        }
        for index, spec in live_inputs.items():
            if any(
                args[index].shape[dim] != sizes[expr] for dim, expr in spec[-1].items()
            ):
                return None
        for index, expr in symbol_positions.items():
            args[index] = sizes[expr]
        return args

    return bind_inputs


def _direct_replay_output(graph, graph_output, forward_output):
    if graph_output is forward_output:
        return graph
    if (
        isinstance(graph_output, tuple)
        and len(graph_output) == 1
        and graph_output[0] is forward_output
    ):
        # Dynamo flattens backend outputs and unwraps a single model result.
        def replay(*args):
            (output,) = graph(*args)
            return output

        return replay
    return None


def install_torch_compiled(
    module: torch.nn.Module,
    *,
    dynamic_arg_dims: dict[str, Union[int, list[int]]] | None = None,
    backend_factory: Optional[Callable[[torch.fx.GraphModule, list], Callable]] = None,
    compile_config: CompilationConfig = None,
    fullgraph: bool = True,
    graph_pool: Any = None,
):
    unbound_fwd = module.__class__.forward
    if not callable(unbound_fwd):
        raise TypeError("module.__class__.forward must be callable")
    original_code = unbound_fwd.__code__
    forward_signature = inspect.signature(unbound_fwd)

    dyn_map = dynamic_arg_dims or _infer_dynamic_arg_dims_from_annotations(unbound_fwd)

    if backend_factory is None:
        from sglang.srt.compilation.backend import SGLangBackend

        def backend_factory(gm, ex):
            return SGLangBackend(compile_config, graph_pool)(gm, ex)

    compiled_codes: list[type(original_code)] = []
    state = {
        "compiled": False,
        "compiled_callable": None,
        "trace_none": None,
    }
    direct_replays = {}

    def _none_form(bound) -> dict:
        """Which parameters were None at trace time.

        torch.compile specializes None/non-None argument shapes (an optional
        tensor that was None during the trace may be baked into the graph as a
        constant). Direct replay only reuses the graph while that form is
        unchanged; a different form falls back to torch.compile so Dynamo can
        retrace or pick the right cached graph.
        """
        return {
            name: value is None
            for name, value in bound.arguments.items()
            if name != "self"
        }

    def bytecode_hook(old_code, new_code):
        if old_code is not original_code:
            return
        frame = sys._getframe()
        while frame and frame.f_back:
            frame = frame.f_back
            if (
                frame.f_code.co_name == "_compile"
                and os.path.basename(frame.f_code.co_filename) == "convert_frame.py"
            ):
                break
        try:
            dynamo_frame = frame.f_locals["frame"]
        except Exception:
            return
        if dynamo_frame.f_code is not old_code:
            return
        if dynamo_frame.f_locals.get("self") is not module:
            return
        compiled_codes.append(new_code)

    torch._dynamo.convert_frame.register_bytecode_hook(bytecode_hook)

    def _ensure_compiled(self, *args, **kwargs):
        """Compile on first use (with flag ON)."""
        if state["compiled"]:
            return
        # Mark dynamic dims only when we are about to compile
        ba = forward_signature.bind(self, *args, **kwargs)
        ba.apply_defaults()
        for name, dims in (dyn_map or {}).items():
            if name in ba.arguments:
                val = ba.arguments[name]
                if val is not None:
                    _mark_dynamic_on_value(val, dims)
        _mark_dynamic_forward_batch(ba.arguments.get("forward_batch"))

        # Avoid cross-instance cache reuse
        torch._dynamo.eval_frame.remove_from_cache(unbound_fwd.__code__)

        bound = types.MethodType(unbound_fwd, self)
        compiled_callable = torch.compile(
            bound,
            fullgraph=fullgraph,
            backend=backend_factory,
        )

        # Trigger Dynamo so the bytecode hook can capture.
        compiled_callable(*args, **kwargs)
        state["compiled"] = True
        state["compiled_callable"] = compiled_callable
        state["trace_none"] = _none_form(ba)

    def _run_and_bind_replay(compiled_callable, arguments, args, kwargs, bucket):
        capture = []
        compile_config.direct_callable_inputs = capture
        try:
            result = compiled_callable(*args, **kwargs)
        finally:
            compile_config.direct_callable_inputs = None

        if capture:
            graph, graph_inputs, graph_output = capture[0]
            replay = _direct_replay_output(graph, graph_output, result)
            if replay is not None:
                bind_inputs = _build_direct_replay(
                    graph, graph_inputs, arguments, module
                )
                if bind_inputs is not None:
                    direct_replays[bucket] = (replay, bind_inputs)
                    logger.info(
                        "Installed direct piecewise graph replay for %s at %d tokens",
                        type(module).__name__,
                        bucket[0],
                    )
                    return result

        # An unsupported graph keeps using Dynamo for this bucket.
        direct_replays[bucket] = None
        logger.warning(
            "Could not install direct piecewise graph replay for %s at %d tokens",
            type(module).__name__,
            bucket[0],
        )
        return result

    def trampoline(self, *args, **kwargs):
        if not is_in_tc_piecewise_cuda_graph():
            return unbound_fwd(self, *args, **kwargs)

        if not state["compiled"]:
            _ensure_compiled(self, *args, **kwargs)
        compiled_callable = state["compiled_callable"]

        # Let Dynamo select the graph throughout warmup and capture. Build a
        # replay binding from the graph it chooses for the first real request
        # in each bucket, whose input strides can differ from dummy inputs.
        if (
            compile_config is None
            or not compile_config.direct_replay
            or is_in_torch_compile_warmup()
            or get_pcg_capture_stream() is not None
        ):
            return compiled_callable(*args, **kwargs)

        bound = forward_signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        arguments = bound.arguments
        if _none_form(bound) != state["trace_none"]:
            return compiled_callable(*args, **kwargs)

        token_input = arguments.get("input_embeds")
        if token_input is None:
            token_input = arguments.get("input_ids")
        if not isinstance(token_input, torch.Tensor):
            return compiled_callable(*args, **kwargs)
        num_tokens = token_input.shape[0]
        if num_tokens not in compile_config.capture_sizes:
            return compiled_callable(*args, **kwargs)

        forward_batch = arguments.get("forward_batch")
        bucket = (num_tokens, getattr(forward_batch, "forward_mode", None))
        if bucket not in direct_replays:
            return _run_and_bind_replay(
                compiled_callable, arguments, args, kwargs, bucket
            )
        entry = direct_replays[bucket]
        if entry is not None:
            replay, bind_inputs = entry
            graph_inputs = bind_inputs(arguments)
            if graph_inputs is not None:
                return replay(*graph_inputs)
        return compiled_callable(*args, **kwargs)

    module.forward = types.MethodType(trampoline, module)
    return module
