"""Stage 0-4 Unified Inference, Scaling, Precision, Compression & Profiling Benchmark.

Uses models trained by exp1_train_and_accuracy.py and official water/data_3 frame 0
(plus deterministic periodic supercells 1^3..5^3 = 192..24,000 atoms).
"""
import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


REPO_DIR = Path.home() / "deepmd-project" / "deepmd-kit"
RUN_ROOT = Path.home() / "deepmd-project" / "runs"
DATA_DIR = REPO_DIR / "examples" / "water" / "data" / "data_3"


def load_water_supercell(rep: int = 1, nframes: int = 1):
    coord0 = np.load(DATA_DIR / "set.000" / "coord.npy")[0].reshape(-1, 3)
    box0 = np.load(DATA_DIR / "set.000" / "box.npy")[0].reshape(3, 3)
    atype0 = np.loadtxt(DATA_DIR / "type.raw", dtype=np.int64)

    if rep == 1:
        coords_1 = coord0
        box_1 = box0
        atype = atype0
    else:
        coords_list = []
        atype_list = []
        for ix in range(rep):
            for iy in range(rep):
                for iz in range(rep):
                    shift = ix * box0[0] + iy * box0[1] + iz * box0[2]
                    coords_list.append(coord0 + shift)
                    atype_list.append(atype0)
        coords_1 = np.concatenate(coords_list, axis=0)
        atype = np.concatenate(atype_list, axis=0)
        box_1 = box0 * rep

    coords = np.repeat(coords_1.reshape(1, -1), nframes, axis=0).astype(np.float64)
    cells = np.repeat(box_1.reshape(1, 9), nframes, axis=0).astype(np.float64)
    return coords, cells, atype.astype(np.int64)


def bench_model_inproc(
    model_path: str,
    rep: int,
    nframes: int,
    device: str,
    allow_tf32: bool = False,
    warmup: int = 5,
    iters: int = 15,
    do_profile: bool = False,
):
    from deepmd.infer import DeepPot

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    coords, cells, atype = load_water_supercell(rep=rep, nframes=nframes)
    natoms = len(atype)
    dp = DeepPot(model_path)

    for _ in range(warmup):
        e, f, v = dp.eval(coords, cells, atype)
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    times_ms = []
    for _ in range(iters):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        e, f, v = dp.eval(coords, cells, atype)
        if device == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1e3)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / 1024**2, 2)
        if device == "cuda"
        else None
    )

    prof_ops = None
    if do_profile and device == "cuda":
        from torch.profiler import ProfilerActivity, profile

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            for _ in range(5):
                dp.eval(coords, cells, atype)
            torch.cuda.synchronize()
        rows = []
        for evt in prof.key_averages():
            cuda_us = getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0)
            cpu_us = getattr(evt, "self_cpu_time_total", 0.0)
            rows.append({
                "name": evt.key[:80],
                "calls": evt.count,
                "self_cuda_ms": round(cuda_us / 1e3, 3),
                "self_cpu_ms": round(cpu_us / 1e3, 3),
            })
        rows.sort(key=lambda r: r["self_cuda_ms"], reverse=True)
        prof_ops = rows[:15]

    med_ms = statistics.median(times_ms)
    mean_ms = statistics.mean(times_ms)
    std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0
    total_atoms = natoms * nframes
    us_per_atom = med_ms * 1e3 / total_atoms
    katom_step_s = total_atoms / (med_ms * 1e-3) / 1e3

    res = {
        "model": str(model_path),
        "device": device,
        "allow_tf32": allow_tf32,
        "rep": rep,
        "natoms": natoms,
        "nframes": nframes,
        "median_ms": round(med_ms, 4),
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(std_ms, 4),
        "us_per_atom": round(us_per_atom, 4),
        "katom_step_s": round(katom_step_s, 3),
        "peak_vram_mb": peak_vram_mb,
        "energy_frame0": float(np.asarray(e).reshape(-1)[0]),
        "force_norm": float(np.linalg.norm(np.asarray(f))),
        "force_max_abs": float(np.max(np.abs(np.asarray(f)))),
    }
    if prof_ops is not None:
        res["profiler_top15_cuda"] = prof_ops

    del dp
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return res, np.asarray(f)


def run_worker_subprocess(
    model_path: str,
    rep: int,
    nframes: int,
    device: str,
    allow_tf32: bool = False,
    warmup: int = 5,
    iters: int = 15,
    do_profile: bool = False,
    env_extra: dict | None = None,
) -> dict:
    env = os.environ.copy()
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if env_extra:
        env.update(env_extra)
    cmd = [
        sys.executable,
        __file__,
        "--worker",
        "--model", str(model_path),
        "--rep", str(rep),
        "--nframes", str(nframes),
        "--device", device,
        "--warmup", str(warmup),
        "--iters", str(iters),
    ]
    if allow_tf32:
        cmd.append("--tf32")
    if do_profile:
        cmd.append("--profile")
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        return {"error": proc.stdout[-800:], "model": str(model_path), "device": device, "rep": rep, "nframes": nframes}
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("WORKER_JSON:"):
            return json.loads(line[len("WORKER_JSON:"):])
    return {"error": "No JSON output: " + proc.stdout[-500:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", type=str)
    parser.add_argument("--rep", type=int, default=1)
    parser.add_argument("--nframes", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tf32", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--tag", type=str, default="baseline")
    parser.add_argument("--out", type=str)
    parser.add_argument("--skip-stage1", action="store_true")
    args = parser.parse_args()

    if args.worker:
        res, _ = bench_model_inproc(
            args.model, args.rep, args.nframes, args.device,
            allow_tf32=args.tf32, warmup=args.warmup, iters=args.iters,
            do_profile=args.profile,
        )
        print("WORKER_JSON:" + json.dumps(res))
        return

    fp64_m = RUN_ROOT / "se_e2_a_fp64" / "frozen_model.pth"
    mixed_m = RUN_ROOT / "se_e2_a_mixed" / "frozen_model.pth"
    fp32_m = RUN_ROOT / "se_e2_a_fp32" / "frozen_model.pth"
    fp64_comp = RUN_ROOT / "se_e2_a_fp64" / "compressed_s0.01.pth"
    fp32_comp = RUN_ROOT / "se_e2_a_fp32" / "compressed_s0.01.pth"
    pt_expt_m = RUN_ROOT / "se_e2_a_pt_expt_fp32" / "model_expt.pt2"
    pt_expt_comp = RUN_ROOT / "se_e2_a_pt_expt_fp32" / "model_expt_compressed.pt2"

    all_results = {
        "tag": args.tag,
        "stage1_cpu_scaling": [],
        "stage2_precision_hetero": [],
        "stage3_stride_sweep": [],
        "stage4_supercell_scaling": [],
        "stage4_batch_scaling": [],
        "stage4_pt_expt_vs_pt": [],
        "profiler_breakdowns": {},
    }

    # --- Stage 1: CPU Thread Scaling & Affinity (rep=2 -> 1536 atoms) ---
    if not args.skip_stage1:
        print("\n=== STAGE 1: CPU Thread Scaling & Affinity (1,536 atoms) ===")
        for model_label, mpath in [
            ("fp64_uncomp", fp64_m),
            ("fp32_uncomp", fp32_m),
            ("fp64_comp", fp64_comp),
            ("fp32_comp", fp32_comp),
        ]:
            if not mpath.exists():
                continue
            threads_list = [1, 2, 4, 8, 16, 32] if model_label in ("fp64_uncomp", "fp32_comp") else [1, 8, 16]
            for nt in threads_list:
                binds = ["close", "spread"] if (nt == 8 and model_label == "fp32_comp") else ["close"]
                for bind in binds:
                    env_x = {
                        "OMP_NUM_THREADS": str(nt),
                        "MKL_NUM_THREADS": str(nt),
                        "DP_INTRA_OP_PARALLELISM_THREADS": str(nt),
                        "OMP_PROC_BIND": bind,
                        "OMP_PLACES": "cores",
                    }
                    iters = 5 if (nt <= 2 and "uncomp" in model_label) else 10
                    r = run_worker_subprocess(mpath, rep=2, nframes=1, device="cpu", warmup=2, iters=iters, env_extra=env_x)
                    r["label"] = model_label
                    r["threads"] = nt
                    r["omp_proc_bind"] = bind
                    all_results["stage1_cpu_scaling"].append(r)
                    print(f"  CPU {model_label:12s} nt={nt:2d} bind={bind:6s} -> {r.get('median_ms')} ms ({r.get('us_per_atom')} us/atom)")

    # --- Stage 2: CPU vs GPU Heterogeneity & Precision Pareto (rep=1 -> 192 & rep=2 -> 1,536 & rep=3 -> 5,184 atoms) ---
    print("\n=== STAGE 2: GPU Precision & Compression Matrix (192, 1,536 & 5,184 atoms) ===")
    gpu_cases = [
        ("gpu_fp64_uncomp", fp64_m, False),
        ("gpu_mixed_uncomp", mixed_m, False),
        ("gpu_fp32_ieee_uncomp", fp32_m, False),
        ("gpu_fp32_tf32_uncomp", fp32_m, True),
        ("gpu_fp64_comp", fp64_comp, False),
        ("gpu_fp32_ieee_comp", fp32_comp, False),
        ("gpu_fp32_tf32_comp", fp32_comp, True),
    ]
    for rep in [1, 2, 3]:
        for label, mpath, tf32 in gpu_cases:
            if not mpath.exists():
                continue
            do_prof = (rep == 2 and label in ("gpu_fp64_uncomp", "gpu_fp32_ieee_uncomp", "gpu_fp64_comp", "gpu_fp32_tf32_comp"))
            r = run_worker_subprocess(mpath, rep=rep, nframes=1, device="cuda", allow_tf32=tf32, warmup=5, iters=20, do_profile=do_prof)
            r["label"] = label
            if "profiler_top15_cuda" in r:
                all_results["profiler_breakdowns"][label] = r.pop("profiler_top15_cuda")
            all_results["stage2_precision_hetero"].append(r)
            if "error" in r:
                print(f"  GPU rep={rep} ({192*rep**3:5d} at) {label:22s} -> ERROR: {r['error'].splitlines()[-1][:100]}")
            else:
                print(f"  GPU rep={rep} ({r['natoms']:5d} at) {label:22s} -> {r['median_ms']} ms ({r['us_per_atom']} us/at, VRAM={r['peak_vram_mb']} MB)")

    # --- Stage 3: Compression Stride Sweep & RTX 4060 32 MiB L2 Residency (rep=3 -> 5,184 atoms) ---
    print("\n=== STAGE 3: Compression Stride Sweep (5,184 atoms on RTX 4060) ===")
    for stride in [0.1, 0.05, 0.01, 0.005, 0.001]:
        mpath = RUN_ROOT / "se_e2_a_fp32" / f"compressed_s{stride}.pth"
        if not mpath.exists():
            continue
        r_gpu = run_worker_subprocess(mpath, rep=3, nframes=1, device="cuda", allow_tf32=True, warmup=5, iters=25)
        r_gpu["stride"] = stride
        r_gpu["file_size_mb"] = round(mpath.stat().st_size / 1024**2, 3)
        all_results["stage3_stride_sweep"].append(r_gpu)
        print(f"  stride={stride:<5} size={r_gpu['file_size_mb']:6.2f} MB -> GPU {r_gpu.get('median_ms')} ms ({r_gpu.get('us_per_atom')} us/at, VRAM={r_gpu.get('peak_vram_mb')} MB)")

    # --- Stage 4A: Supercell Scaling (192 -> 24,000 atoms, exposes launch-bound & 8GB VRAM limit) ---
    print("\n=== STAGE 4A: Supercell Scaling (192 -> 24,000 atoms) ===")
    for rep in [1, 2, 3, 4, 5]:
        for label, mpath, tf32 in [
            ("fp64_uncomp", fp64_m, False),
            ("fp32_uncomp", fp32_m, True),
            ("fp32_comp", fp32_comp, True),
        ]:
            if not mpath.exists():
                continue
            iters = 20 if rep <= 3 else 10
            r = run_worker_subprocess(mpath, rep=rep, nframes=1, device="cuda", allow_tf32=tf32, warmup=3, iters=iters)
            r["label"] = label
            all_results["stage4_supercell_scaling"].append(r)
            if "error" in r:
                print(f"  rep={rep} ({192*rep**3:5d} at) {label:12s} -> ERROR/OOM")
            else:
                print(f"  rep={rep} ({r['natoms']:5d} at) {label:12s} -> {r['median_ms']} ms ({r['us_per_atom']} us/at, VRAM={r['peak_vram_mb']} MB)")

    # --- Stage 4B: Batch Scaling on 192-atom Water (eliminating Launch-Bound Overhead) ---
    print("\n=== STAGE 4B: Batch Scaling on 192-atom Water ===")
    for nf in [1, 4, 8, 16, 32]:
        for label, mpath in [("fp32_uncomp", fp32_m), ("fp32_comp", fp32_comp)]:
            if not mpath.exists():
                continue
            r = run_worker_subprocess(mpath, rep=1, nframes=nf, device="cuda", allow_tf32=True, warmup=5, iters=20)
            r["label"] = label
            all_results["stage4_batch_scaling"].append(r)
            print(f"  nframes={nf:2d} ({192*nf:5d} tot) {label:12s} -> {r.get('median_ms')} ms ({r.get('us_per_atom')} us/at, {r.get('katom_step_s')} katom/s)")

    # --- Stage 4C: pt (.pth) vs pt_expt AOTInductor (.pt2) ---
    print("\n=== STAGE 4C: pt (.pth) vs pt_expt AOTInductor (.pt2) ===")
    for rep in [1, 2, 3]:
        for label, mpath in [
            ("pt_fp32_uncomp", fp32_m),
            ("pt_fp32_comp", fp32_comp),
            ("pt_expt_fp32_uncomp", pt_expt_m),
            ("pt_expt_fp32_comp", pt_expt_comp),
        ]:
            if not mpath.exists():
                continue
            r = run_worker_subprocess(mpath, rep=rep, nframes=1, device="cuda", allow_tf32=True, warmup=5, iters=25)
            r["label"] = label
            all_results["stage4_pt_expt_vs_pt"].append(r)
            print(f"  rep={rep} {label:22s} -> {r.get('median_ms')} ms ({r.get('us_per_atom')} us/at)")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print("\nSaved Stage 0-4 benchmark results to", args.out)


if __name__ == "__main__":
    main()
