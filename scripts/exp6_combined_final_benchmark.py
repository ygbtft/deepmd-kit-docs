"""Final combined end-to-end benchmark, profiler breakdown, and accuracy parity check
on the merged `course-project` branch (Opt1 + Opt2 + Opt3).

Captures:
1. GPU supercell scaling (192 -> 24,000 atoms) across FP64/Mixed/FP32/TF32 + native/vesin.
2. CPU thread scaling (1, 2, 4, 8, 16, 32t + close/spread affinity) on 1,536 atoms (Opt1+Opt2+Opt3).
3. Final torch.profiler Top-15 operator breakdown at 5,184 atoms (FP64 & FP32 compressed).
4. Numerical parity check vs upstream baseline models (max |dE|, max |dF|, max |dV|).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

from deepmd.infer import DeepPot


def make_water_supercell(rep: tuple[int, int, int]):
    data_dir = "/home/zhq/deepmd-project/deepmd-kit/examples/water/data/data_3"
    coord0 = np.load(os.path.join(data_dir, "set.000/coord.npy"))[0].reshape(-1, 3)
    box0 = np.load(os.path.join(data_dir, "set.000/box.npy"))[0].reshape(3, 3)
    atype0 = np.loadtxt(os.path.join(data_dir, "type.raw"), dtype=np.int64)
    rx, ry, rz = rep
    coords, atypes = [], []
    for ix in range(rx):
        for iy in range(ry):
            for iz in range(rz):
                shift = ix * box0[0] + iy * box0[1] + iz * box0[2]
                coords.append(coord0 + shift)
                atypes.append(atype0)
    coord = np.concatenate(coords, axis=0)[None, :, :]
    atype = np.concatenate(atypes, axis=0)[None, :]
    box = np.array([rx * box0[0], ry * box0[1], rz * box0[2]], dtype=np.float64)
    return coord, atype, box.reshape(1, 9)


def bench_gpu_model(model_path: str, reps, label: str, tf32: bool = False, extra_kwargs=None):
    extra_kwargs = extra_kwargs or {}
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    dp = DeepPot(model_path, **extra_kwargs)
    rows = []
    for rep in reps:
        coord, atype, box = make_water_supercell(rep)
        nloc = atype.shape[1]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(3):
                e, f, v = dp.eval(coord, box, atype[0])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            iters = 15 if nloc <= 5184 else 8
            times = []
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                e, f, v = dp.eval(coord, box, atype[0])
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            med = statistics.median(times)
            p95 = sorted(times)[int(0.95 * (len(times) - 1))]
            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
            row = {
                "label": label,
                "nloc": nloc,
                "median_ms": round(med, 4),
                "p95_ms": round(p95, 4),
                "us_per_atom": round(med * 1e3 / nloc, 4),
                "katom_step_s": round(nloc / med, 2),
                "peak_vram_mb": round(peak_mb, 2),
                "energy_per_atom": round(float(e.ravel()[0]) / nloc, 8),
                "force_l2": round(float(np.linalg.norm(f)), 6),
            }
            print(
                f"[GPU {label:22s}] nloc={nloc:5d} | {med:7.2f} ms ({row['us_per_atom']:6.3f} us/at, "
                f"{row['katom_step_s']:6.1f} kat/s) | VRAM={peak_mb:7.1f} MB"
            )
        except Exception as exc:
            row = {"label": label, "nloc": nloc, "error": str(exc)[:200]}
            print(f"[GPU {label:22s}] nloc={nloc:5d} | ERROR: {row['error']}")
            rows.append(row)
            break
        rows.append(row)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return rows


def profile_model(model_path: str, rep=(3, 3, 3), label: str = "fp32_comp", extra_kwargs=None):
    extra_kwargs = extra_kwargs or {}
    dp = DeepPot(model_path, **extra_kwargs)
    coord, atype, box = make_water_supercell(rep)
    for _ in range(3):
        dp.eval(coord, box, atype[0])
    torch.cuda.synchronize()

    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
    ) as prof:
        for _ in range(5):
            dp.eval(coord, box, atype[0])
        torch.cuda.synchronize()

    rows = []
    for evt in prof.key_averages():
        cuda_us = getattr(evt, "self_device_time_total", 0.0)
        cpu_us = getattr(evt, "self_cpu_time_total", 0.0)
        rows.append({
            "name": evt.key,
            "count": int(evt.count),
            "self_cuda_ms_per_step": round(cuda_us / 5000.0, 4),
            "self_cpu_ms_per_step": round(cpu_us / 5000.0, 4),
        })
    top_cuda = sorted(rows, key=lambda r: r["self_cuda_ms_per_step"], reverse=True)[:15]
    top_cpu = sorted(rows, key=lambda r: r["self_cpu_ms_per_step"], reverse=True)[:15]
    print(f"\n[Profiler Top-8 CUDA: {label} @ nloc={atype.shape[1]}]")
    for r in top_cuda[:8]:
        print(f"  {r['name'][:52]:52s} | CUDA={r['self_cuda_ms_per_step']:7.3f} ms | CPU={r['self_cpu_ms_per_step']:7.3f} ms | n={r['count']}")
    return {"label": label, "nloc": int(atype.shape[1]), "top_cuda": top_cuda, "top_cpu": top_cpu}


def bench_cpu_worker(model_path: str, rep_str: str, iters: int):
    rep = tuple(int(x) for x in rep_str.split(","))
    coord, atype, box = make_water_supercell(rep)
    nloc = atype.shape[1]
    dp = DeepPot(model_path)
    for _ in range(2):
        dp.eval(coord, box, atype[0])
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        e, f, v = dp.eval(coord, box, atype[0])
        times.append((time.perf_counter() - t0) * 1e3)
    med = statistics.median(times)
    print(json.dumps({
        "nloc": nloc,
        "median_ms": round(med, 4),
        "us_per_atom": round(med * 1e3 / nloc, 4),
        "katom_step_s": round(nloc / med, 3),
        "energy_per_atom": round(float(e.ravel()[0]) / nloc, 8),
    }))


def run_cpu_scaling(runs: str):
    configs = [
        ("fp64_comp_opt123", f"{runs}/se_e2_a_fp64/compressed_opt1_s0.01.pth"),
        ("fp32_comp_opt123", f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth"),
    ]
    thread_grid = [
        (1, "close"),
        (2, "close"),
        (4, "close"),
        (8, "close"),
        (16, "close"),
        (16, "spread"),
        (32, "close"),
    ]
    results = []
    script_path = os.path.abspath(__file__)
    for label, mpath in configs:
        for nth, bind in thread_grid:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = str(nth)
            env["DP_INTRA_OP_PARALLELISM_THREADS"] = str(nth)
            env["DP_INTER_OP_PARALLELISM_THREADS"] = "1"
            env["OMP_PROC_BIND"] = bind
            env["OMP_PLACES"] = "cores" if nth <= 16 else "threads"
            iters = 5 if nth <= 2 else 8
            proc = subprocess.run(
                [sys.executable, script_path, "--cpu-worker", mpath, "--rep", "2,2,2", "--iters", str(iters)],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
            data = json.loads(lines[-1])
            data.update({"label": label, "threads": nth, "bind": bind})
            results.append(data)
            print(
                f"[CPU {label:18s}] t={nth:2d} ({bind:6s}) | nloc={data['nloc']} | "
                f"{data['median_ms']:7.2f} ms ({data['us_per_atom']:7.2f} us/at)"
            )
    return results


def check_parity(runs: str):
    """Exact numerical parity: upstream frozen/compressed vs Opt1+Opt2+Opt3 on 1,536 atoms."""
    coord, atype, box = make_water_supercell((2, 2, 2))
    pairs = [
        ("fp64_comp", f"{runs}/se_e2_a_fp64/compressed_s0.01.pth", f"{runs}/se_e2_a_fp64/compressed_opt1_s0.01.pth"),
        ("mixed_uncomp", f"{runs}/se_e2_a_mixed/frozen_model.pth", f"{runs}/se_e2_a_mixed/frozen_opt1.pth"),
        ("fp32_comp", f"{runs}/se_e2_a_fp32/compressed_s0.01.pth", f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth"),
    ]
    out = []
    for name, m_base, m_opt in pairs:
        dp_b = DeepPot(m_base)
        dp_o_nat = DeepPot(m_opt, nlist_backend="native")
        dp_o_ves = DeepPot(m_opt, nlist_backend="vesin")
        eb, fb, vb = dp_b.eval(coord, box, atype[0])
        en, fn, vn = dp_o_nat.eval(coord, box, atype[0])
        ev, fv, vv = dp_o_ves.eval(coord, box, atype[0])
        rec = {
            "model": name,
            "nloc": int(atype.shape[1]),
            "native_vs_base_dE_per_atom": float(abs(en.ravel()[0] - eb.ravel()[0]) / atype.shape[1]),
            "native_vs_base_max_dF": float(np.max(np.abs(fn - fb))),
            "native_vs_base_max_dV": float(np.max(np.abs(vn - vb))),
            "vesin_vs_base_dE_per_atom": float(abs(ev.ravel()[0] - eb.ravel()[0]) / atype.shape[1]),
            "vesin_vs_base_max_dF": float(np.max(np.abs(fv - fb))),
            "vesin_vs_base_max_dV": float(np.max(np.abs(vv - vb))),
        }
        out.append(rec)
        print(
            f"[Parity {name:10s}] native: |dE/at|={rec['native_vs_base_dE_per_atom']:.2e}, max|dF|={rec['native_vs_base_max_dF']:.2e} | "
            f"vesin: |dE/at|={rec['vesin_vs_base_dE_per_atom']:.2e}, max|dF|={rec['vesin_vs_base_max_dF']:.2e}"
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    parser.add_argument("--cpu-worker", default="")
    parser.add_argument("--rep", default="2,2,2")
    parser.add_argument("--iters", type=int, default=8)
    args = parser.parse_args()

    if args.cpu_worker:
        bench_cpu_worker(args.cpu_worker, args.rep, args.iters)
        return

    runs = "/home/zhq/deepmd-project/runs"
    reps_full = [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5)]
    reps_native = [(1, 1, 1), (2, 2, 2)]

    report = {"tag": "combined_opt1_opt2_opt3"}
    report["gpu_scaling"] = []
    gpu_configs = [
        ("fp64_uncomp_opt123", f"{runs}/se_e2_a_fp64/frozen_opt1.pth", False, {"nlist_backend": "vesin"}, reps_full),
        ("fp64_comp_opt123_nat", f"{runs}/se_e2_a_fp64/compressed_opt1_s0.01.pth", False, {"nlist_backend": "native"}, reps_native),
        ("fp64_comp_opt123_ves", f"{runs}/se_e2_a_fp64/compressed_opt1_s0.01.pth", False, {"nlist_backend": "vesin"}, reps_full),
        ("mixed_comp_opt123", f"{runs}/se_e2_a_mixed/compressed_opt1_s0.01.pth", False, {"nlist_backend": "vesin"}, reps_full),
        ("fp32_uncomp_opt123", f"{runs}/se_e2_a_fp32/frozen_opt1.pth", False, {"nlist_backend": "vesin"}, reps_full),
        ("fp32_comp_opt123_nat", f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth", False, {"nlist_backend": "native"}, reps_native),
        ("fp32_comp_opt123_ves", f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth", False, {"nlist_backend": "vesin"}, reps_full),
        ("fp32_comp_opt123_tf32", f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth", True, {"nlist_backend": "vesin"}, reps_full),
    ]
    for label, mpath, tf32, kw, rlist in gpu_configs:
        report["gpu_scaling"].extend(bench_gpu_model(mpath, rlist, label, tf32=tf32, extra_kwargs=kw))

    report["profiler"] = [
        profile_model(f"{runs}/se_e2_a_fp64/compressed_opt1_s0.01.pth", (3, 3, 3), "fp64_comp_opt123_ves", {"nlist_backend": "vesin"}),
        profile_model(f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth", (3, 3, 3), "fp32_comp_opt123_ves", {"nlist_backend": "vesin"}),
        profile_model(f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth", (4, 4, 4), "fp32_comp_opt123_ves_12k", {"nlist_backend": "vesin"}),
    ]
    report["parity"] = check_parity(runs)
    report["cpu_scaling"] = run_cpu_scaling(runs)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved combined final benchmark to", args.out)


if __name__ == "__main__":
    main()
