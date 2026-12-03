"""npugraph_ex compilation inside SGLang-owned NPU graph capture."""

import os
from importlib import import_module

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.super_kernel import (
    super_kernel_compile_options,
    validate_super_kernel_config,
)


def validate_npugraph_ex_config(
    *, enable_compile, graph_enabled, world_size, moe_a2a_backend="none"
):
    validate_super_kernel_config(
        enable_compile=enable_compile,
        graph_enabled=graph_enabled,
        world_size=world_size,
        moe_a2a_backend=moe_a2a_backend,
    )

    if not envs.SGLANG_NPU_ENABLE_STATIC_KERNEL.get():
        return
    if not enable_compile:
        raise ValueError("statickernel requires --enable-torch-compile")
    if not graph_enabled:
        raise ValueError("statickernel requires decode NPU graph capture")
    if world_size > 1 and "LOCAL_WORLD_SIZE" not in os.environ:
        # torch_npu installs the compiled run packages once per node and reads
        # the node grouping from LOCAL_WORLD_SIZE; without it static_kernel.py
        # turns the feature off behind a warning. SGLang does not launch through
        # torchrun, so nothing sets the variable on its own.
        raise ValueError(
            "statickernel on more than one rank requires LOCAL_WORLD_SIZE in "
            "the environment; set it to the number of ranks this node launches."
        )


def get_npugraph_ex_backend(*, decode: bool = True):
    import npugraph_ex

    # torch_npu distributions ship either the standalone config or the older
    # torchair-compatible layout. Do not hide a missing dependency inside either.
    module_name = "npugraph_ex.configs.compiler_config"
    try:
        config_module = import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        config_module = None

    process_options = getattr(config_module, "_process_kwargs_options", None)
    if process_options is None:
        # Some legacy packages also contain compiler_config, but keep the
        # flat-option translator only in npugraphex_config.
        config_module = import_module("npugraph_ex.configs.npugraphex_config")
        process_options = config_module._process_kwargs_options

    config = npugraph_ex.CompilerConfig()
    # Static kernels and Super Kernel are decode-only in SGLang: prefill pieces
    # and prefill captures keep their eager kernels.
    static_kernel = decode and envs.SGLANG_NPU_ENABLE_STATIC_KERNEL.get()
    options = {
        # NPUGraphRunner owns capture/replay; nested backend replay is invalid.
        "force_eager": True,
        "inplace_pass": False,
        "clone_input": False,
        "clone_output": False,
        "static_kernel_compile": static_kernel,
    }
    # Super Kernel is a property of the static-kernel binaries. Passing the
    # option here keeps the static-kernel cache key aligned with the fusion
    # configuration; the actual fusion runs on the captured NPUGraph.
    if decode:
        options.update(super_kernel_compile_options())
    process_options(config, {"options": options})
    torch.npu.set_compile_mode(jit_compile=False)
    return npugraph_ex.get_npu_backend(compiler_config=config)
