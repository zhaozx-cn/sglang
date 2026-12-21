"""Benchmark the FLA A5 Chunk GDN operator without a model server.

Source the CANN environment, select an idle A5 with ASCEND_RT_VISIBLE_DEVICES,
then run this file. For packed input, pass lengths as separate arguments.
"""

import argparse
import inspect
import json
import statistics
from itertools import accumulate

import torch
import torch_npu  # noqa: F401

from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1324])
    parser.add_argument("--mode", choices=("both", "32", "64"), default="both")
    parser.add_argument("--key-heads", type=int, default=16)
    parser.add_argument("--value-heads", type=int, default=32)
    parser.add_argument("--state-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--checkpoints", choices=("both", "on", "off"), default="both")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--no-beta-export", action="store_true")
    parser.add_argument("--head-major-gates", action="store_true")
    parser.add_argument("--profile-dir")
    args = parser.parse_args()
    if min(args.lengths) < 1 or min(args.key_heads, args.value_heads) < 1:
        parser.error("lengths and head counts must be positive")
    if args.value_heads % args.key_heads:
        parser.error("value heads must be a multiple of key heads")
    if args.iterations < 1 or args.warmup < 1:
        parser.error("warmup and iterations must be positive")
    return args


def time_on_npu(fn, warmup, iterations):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    events = [
        (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
        for _ in range(iterations)
    ]
    for start, stop in events:
        start.record()
        fn()
        stop.record()
    torch.npu.synchronize()
    samples = sorted(start.elapsed_time(stop) * 1000 for start, stop in events)
    return {
        "mean_us": statistics.mean(samples),
        "median_us": statistics.median(samples),
        "p95_us": samples[(95 * len(samples) + 99) // 100 - 1],
    }


def check_pair(a, b, label):
    a, b = a.float(), b.float()
    torch.testing.assert_close(a, b, rtol=0.02, atol=0.02)
    relative_l2 = (a - b).norm() / b.norm().clamp_min(1e-12)
    if relative_l2.item() >= 0.015:
        raise AssertionError(f"{label}: relative L2 error {relative_l2.item():.6g}")
    return relative_l2.item()


@torch.inference_mode()
def main():
    args = parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(20261221)
    tokens = sum(args.lengths)
    state_dtype = torch.float32 if args.state_dtype == "fp32" else torch.bfloat16
    modes = (64, 32) if args.mode == "both" else (int(args.mode),)
    want_h = (False, True) if args.checkpoints == "both" else (args.checkpoints == "on",)
    flags = inspect.signature(npu_chunk_gated_delta_rule_fwd).parameters
    if args.no_beta_export and "export_beta_eff" not in flags:
        raise RuntimeError("This FLA adapter does not expose export_beta_eff")
    if args.head_major_gates and "gate_layout" not in flags:
        raise RuntimeError("This FLA adapter does not expose gate_layout")

    q = torch.randn(1, args.key_heads, tokens, 128, dtype=torch.bfloat16, device="npu")
    k = torch.randn_like(q)
    v = torch.randn(1, args.value_heads, tokens, 128, dtype=q.dtype, device=q.device)
    g = -torch.rand(1, tokens, args.value_heads, device=q.device) * 0.2
    raw_beta = torch.randn(1, tokens, args.value_heads, dtype=q.dtype, device=q.device)
    beta = raw_beta.float().sigmoid().to(q.dtype)
    state = torch.randn(
        len(args.lengths), args.value_heads, 128, 128, dtype=state_dtype, device=q.device
    ) * 0.1
    cu = [0, *accumulate(args.lengths)]

    def make_call(chunk, checkpoints):
        indices = [
            index
            for seq, length in enumerate(args.lengths)
            for block in range((length + chunk - 1) // chunk)
            for index in (seq, block)
        ]
        gates = (g, raw_beta if chunk == 32 else beta)
        kwargs = {}
        if chunk in (32, 64) and args.no_beta_export:
            kwargs["export_beta_eff"] = False
        if chunk in (32, 64) and args.head_major_gates:
            gates = tuple(x.transpose(1, 2).contiguous() for x in gates)
            kwargs["gate_layout"] = "BNS"

        def launch():
            return npu_chunk_gated_delta_rule_fwd(
                q, k, v, *gates, initial_state=state, output_final_state=True,
                chunk_size=chunk, cu_seqlens=cu, chunk_indices=indices,
                scale=128**-0.5, use_exp2=chunk == 64, use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=chunk == 32, disable_recompute=False,
                return_intermediate_states=checkpoints, state_v_first=True,
                layout="BNSD", **kwargs,
            )

        return launch

    for checkpoints in want_h:
        reference = None
        for chunk in modes:
            launch = make_call(chunk, checkpoints)
            output, final, _, _, beta_eff, h, *_ = launch()
            assert output.shape == (1, tokens, args.value_heads, 128)
            assert final.dtype == state_dtype
            if checkpoints:
                assert h.shape[1] == sum((n + chunk - 1) // chunk for n in args.lengths)
            else:
                assert h is None
            if chunk in (32, 64) and args.no_beta_export:
                assert beta_eff is None
            error = None
            if reference is None:
                reference = (output, final)
            else:
                error = {
                    "output_relative_l2": check_pair(output, reference[0], "output"),
                    "state_relative_l2": check_pair(final, reference[1], "final state"),
                }
            result = {
                "chunk": chunk, "lengths": args.lengths, "state_dtype": args.state_dtype,
                "checkpoints": checkpoints, "iterations": args.iterations,
                "parity_vs_chunk64": error,
                **time_on_npu(launch, args.warmup, args.iterations),
            }
            print(json.dumps(result), flush=True)
            if args.profile_dir:
                path = f"{args.profile_dir}/chunk{chunk}-checkpoints-{int(checkpoints)}"
                with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.NPU],
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(path),
                ):
                    for _ in range(5):
                        launch()
                    torch.npu.synchronize()


if __name__ == "__main__":
    main()
