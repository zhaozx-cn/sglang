# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.10.0/vllm/compilation/compilation_config.py

from typing import Callable, List, Optional

SPLIT_OPS = []


def register_split_op(op_name: Optional[str] = None):
    def decorator(op_func: Callable):
        name = op_name or op_func.__name__
        SPLIT_OPS.append(f"sglang.{name}")
        return op_func

    return decorator


# TODO(Yuwei): support better compile config support
class CompilationConfig:
    def __init__(
        self,
        capture_sizes: List[int],
        compiler: str = "eager",
        enable_debug_mode: bool = False,
    ):
        self.traced_files = set()
        self.capture_sizes = capture_sizes
        # Shapes the FX compiler specializes on. Empty means one dynamic-shape
        # compile; the NPU npugraph_ex path fills this with the capture buckets.
        self.compile_sizes = []
        # Split ops that must be present in the traced graph. A missing one
        # means attention would be captured inside the graph, which must fail
        # loudly instead of silently losing an eager seam.
        self.required_split_ops = []
        # When True, do not compile each piece for the dynamic shape while the
        # FX graph is interpreted with fake inputs. The piecewise backend
        # compiles it on the first real call instead (NPU npugraph_ex needs
        # real device tensors).
        self.defer_general_compile = False
        # Skip torch.compile's per-call Dynamo guard/cache lookup on replay by
        # calling the stitched split FX graph directly. Only backends that own
        # their per-shape cache (NPU tc_piecewise) opt in; the FX graph itself
        # is still produced by torch.compile during the compile pass.
        self.direct_replay = False
        self.direct_callable_inputs = None
        self.compiler = compiler
        self.enable_debug_mode = enable_debug_mode
        self.split_ops = []
        self.split_ops.extend(SPLIT_OPS)
        self.configure_inductor()

    def add_split_op(self, op: str):
        self.split_ops.append(op)

    def add_traced_file(self, file_path: str):
        self.traced_files.add(file_path)

    def get_traced_files(self):
        return self.traced_files

    def get_capture_sizes(self):
        return self.capture_sizes

    def get_enable_debug_mode(self):
        return self.enable_debug_mode

    def configure_inductor(self):
        """Apply inductor-specific optimizations when using inductor compiler."""
        if self.compiler != "inductor":
            return

        import torch._inductor.config as inductor_config

        # Horizontal fusion for sibling ops with different shapes,
        # e.g. fusing q_norm + k_norm into a single triton kernel.
        if hasattr(inductor_config, "combo_kernels"):
            inductor_config.combo_kernels = True
            inductor_config.benchmark_combo_kernel = True
