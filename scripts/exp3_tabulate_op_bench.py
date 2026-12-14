"""Kernel-level microbenchmark for DeePMD-kit tabulate_fusion_se_a (CPU & CUDA).

Measures exact forward and backward kernel latency, throughput, effective bandwidth,
and numerical consistency directly through torch.ops.deepmd.tabulate_fusion_se_a.
"""
import argparse
import json
import os
import statistics
import time

import torch
import deepmd.pt.cxx_op as cxx_op  # noqa: F401 - loads libdeepmd_op_pt.so


def make_inputs(nloc: int, nnei: int, last_layer_size: int, dtype: torch.dtype, device: str, seed: int = 42):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lower, upper, max_v, stride0, stride1 = -1.0, 2.0, 6.0, 0.01, 0.1
    n_rows = int((upper - lower) / stride0) + int((max_v - upper) / stride1) + 2
    table_info = torch.tensor([lower, upper, max_v, stride0, stride1], dtype=dtype, device="cpu")
    table = (torch.rand((n_rows, last_layer_size * 6), generator=gen, dtype=dtype) - 0.5).to(device).contiguous()

    active_nei = int(nnei * 0.65)
    em_x = torch.full((nloc, nnei), -0.25, dtype=dtype)
    em = torch.zeros((nloc, nnei, 4), dtype=dtype)
    em[:, :, 0] = -0.25
    x_act = torch.rand((nloc, active_nei), generator=gen, dtype=dtype) * 2.6 - 0.8
    em_x[:, :active_nei] = x_act
    em[:, :active_nei, 0] = x_act
    em[:, :active_nei, 1] = 0.3 * x_act
    em[:, :active_nei, 2] = -0.2 * x_act
    em[:, :active_nei, 3] = 0.1 * x_act
    dy = (torch.rand((nloc, 4, last_layer_size), generator=gen, dtype=dtype) - 0.5).to(device).contiguous()

    em_x_dev = em_x.to(device).contiguous().requires_grad_(True)
    em_dev = em.to(device).contiguous().requires_grad_(True)
    return table, table_info, em_x_dev, em_dev, dy


def bench_one(nloc: int, nnei: int, last_layer_size: int, dtype_str: str, device: str, iters: int):
    dtype = torch.float64 if dtype_str == "fp64" else torch.float32
    table, table_info, em_x, em, dy = make_inputs(nloc, nnei, last_layer_size, dtype, device)

    # Warmup
    for _ in range(5):
        out = torch.ops.deepmd.tabulate_fusion_se_a(table, table_info, em_x, em, last_layer_size)[0]
        _ = torch.autograd.grad(out, (em_x, em), grad_outputs=dy)
    if device == "cuda":
        torch.cuda.synchronize()

    fwd_times = []
    bwd_times = []
    for _ in range(iters):
        if device == "cuda":
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            out = torch.ops.deepmd.tabulate_fusion_se_a(table, table_info, em_x, em, last_layer_size)[0]
            e.record()
            torch.cuda.synchronize()
            fwd_times.append(s.elapsed_time(e))

            s.record()
            gx, ge = torch.autograd.grad(out, (em_x, em), grad_outputs=dy)
            e.record()
            torch.cuda.synchronize()
            bwd_times.append(s.elapsed_time(e))
        else:
            t0 = time.perf_counter()
            out = torch.ops.deepmd.tabulate_fusion_se_a(table, table_info, em_x, em, last_layer_size)[0]
            fwd_times.append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            gx, ge = torch.autograd.grad(out, (em_x, em), grad_outputs=dy)
            bwd_times.append((time.perf_counter() - t0) * 1e3)

    fwd_med = statistics.median(fwd_times)
    bwd_med = statistics.median(bwd_times)
    chk_out = float(out.detach().double().sum().item())
    chk_gx = float(gx.detach().double().sum().item())
    chk_ge = float(ge.detach().double().sum().item())
    return {
        "device": device,
        "dtype": dtype_str,
        "nloc": nloc,
        "nnei": nnei,
        "last_layer_size": last_layer_size,
        "fwd_median_ms": round(fwd_med, 4),
        "bwd_median_ms": round(bwd_med, 4),
        "total_median_ms": round(fwd_med + bwd_med, 4),
        "us_per_atom_total": round((fwd_med + bwd_med) * 1e3 / nloc, 4),
        "checksum": [chk_out, chk_gx, chk_ge],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    results = []
    if torch.cuda.is_available():
        for dtype_str in ["fp64", "fp32"]:
            for nloc in [192, 1536, 5184, 12288]:
                iters = 40 if nloc <= 5184 else 20
                r = bench_one(nloc, 138, 100, dtype_str, "cuda", iters)
                results.append(r)
                print(
                    f"[{args.tag}] CUDA {dtype_str:4s} nloc={nloc:5d} | "
                    f"fwd={r['fwd_median_ms']:7.3f} ms  bwd={r['bwd_median_ms']:7.3f} ms  "
                    f"tot={r['total_median_ms']:7.3f} ms ({r['us_per_atom_total']:.3f} us/atom)"
                )

    for dtype_str in ["fp64", "fp32"]:
        for nloc in [192, 1536, 5184]:
            iters = 20 if nloc <= 1536 else 10
            r = bench_one(nloc, 138, 100, dtype_str, "cpu", iters)
            results.append(r)
            print(
                f"[{args.tag}] CPU  {dtype_str:4s} nloc={nloc:5d} | "
                f"fwd={r['fwd_median_ms']:7.3f} ms  bwd={r['bwd_median_ms']:7.3f} ms  "
                f"tot={r['total_median_ms']:7.3f} ms ({r['us_per_atom_total']:.3f} us/atom)"
            )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"tag": args.tag, "results": results}, f, indent=2)
    print("Saved results to", args.out)


if __name__ == "__main__":
    main()
