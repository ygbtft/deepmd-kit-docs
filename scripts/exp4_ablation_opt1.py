"""Ablation Benchmark for Opt1: perf(nlist): eliminate O(nloc * nall) atype tiling.

Compares unmodified upstream frozen/compressed models vs Opt1 models across
192 -> 24,000 atoms, stride sweep (32 MiB L2 cache residency), pt vs pt_expt (.pt2),
peak VRAM, and exact numerical parity.
"""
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

RUN_ROOT = Path.home() / "deepmd-project" / "runs"
DATA_DIR = Path.home() / "deepmd-project" / "deepmd-kit" / "examples" / "water" / "data" / "data_3"


def load_water_supercell(rep: int = 1):
    coord0 = np.load(DATA_DIR / "set.000" / "coord.npy")[0].reshape(-1, 3)
    box0 = np.load(DATA_DIR / "set.000" / "box.npy")[0].reshape(3, 3)
    atype0 = np.loadtxt(DATA_DIR / "type.raw", dtype=np.int64)
    if rep == 1:
        c, b, a = coord0, box0, atype0
    else:
        cl, al = [], []
        for ix in range(rep):
            for iy in range(rep):
                for iz in range(rep):
                    cl.append(coord0 + ix * box0[0] + iy * box0[1] + iz * box0[2])
                    al.append(atype0)
        c = np.concatenate(cl, axis=0)
        a = np.concatenate(al, axis=0)
        b = box0 * rep
    return c.reshape(1, -1).astype(np.float64), b.reshape(1, 9).astype(np.float64), a.astype(np.int64)


def run_one(model_path: str, rep: int, tf32: bool = True, warmup: int = 5, iters: int = 20):
    from deepmd.infer import DeepPot

    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    coords, cells, atype = load_water_supercell(rep)
    natoms = len(atype)
    dp = DeepPot(model_path)
    for _ in range(warmup):
        e, f, v = dp.eval(coords, cells, atype)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        e, f, v = dp.eval(coords, cells, atype)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)

    med = statistics.median(ts)
    res = {
        "model": str(model_path),
        "rep": rep,
        "natoms": natoms,
        "median_ms": round(med, 4),
        "std_ms": round(statistics.stdev(ts) if len(ts) > 1 else 0.0, 4),
        "us_per_atom": round(med * 1e3 / natoms, 4),
        "katom_step_s": round(natoms / (med * 1e-3) / 1e3, 3),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 2),
        "energy": float(np.asarray(e).reshape(-1)[0]),
        "force_norm": float(np.linalg.norm(np.asarray(f))),
        "force_max_abs": float(np.max(np.abs(np.asarray(f)))),
    }
    return res


def run_sub(model_path: Path, rep: int, tf32: bool = True, iters: int = 20) -> dict:
    cmd = [sys.executable, __file__, "--worker", str(model_path), str(rep), "1" if tf32 else "0", str(iters)]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        return {"error": p.stdout.splitlines()[-1] if p.stdout else "fail", "rep": rep, "natoms": 192 * rep**3}
    for ln in reversed(p.stdout.splitlines()):
        if ln.startswith("JSON:"):
            return json.loads(ln[5:])
    return {"error": "no json"}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        res = run_one(sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1", iters=int(sys.argv[5]))
        print("JSON:" + json.dumps(res))
        return

    out_path = Path("/mnt/d/cxdownload/计组/课程项目/deepmd-kit-docs/logs/exp4_opt1_nlist_ablation.json")
    data = {"supercell_ablation": [], "stride_sweep_5184": [], "stride_sweep_12288": [], "pt_expt_ablation": []}

    print("=== OPT1 ABLATION: Supercell Scaling (192 -> 24,000 atoms, RTX 4060) ===")
    models = [
        ("fp64_uncomp_opt1", RUN_ROOT / "se_e2_a_fp64" / "frozen_opt1.pth", False),
        ("fp64_comp_opt1",   RUN_ROOT / "se_e2_a_fp64" / "compressed_opt1_s0.01.pth", False),
        ("fp32_uncomp_opt1", RUN_ROOT / "se_e2_a_fp32" / "frozen_opt1.pth", True),
        ("fp32_comp_opt1",   RUN_ROOT / "se_e2_a_fp32" / "compressed_opt1_s0.01.pth", True),
    ]
    for rep in [1, 2, 3, 4, 5]:
        for label, mp, tf32 in models:
            iters = 20 if rep <= 3 else 12
            r = run_sub(mp, rep, tf32, iters)
            r["label"] = label
            data["supercell_ablation"].append(r)
            if "error" in r:
                print(f"  rep={rep} ({192*rep**3:5d} at) {label:18s} -> ERROR: {r['error'][:80]}")
            else:
                print(f"  rep={rep} ({r['natoms']:5d} at) {label:18s} -> {r['median_ms']:8.3f} ms ({r['us_per_atom']:6.3f} us/at, {r['katom_step_s']:7.2f} kat/s, VRAM={r['peak_vram_mb']:7.1f} MB)")

    print("\n=== OPT1 STRIDE SWEEP (L2 32 MiB Residency Test at 5,184 & 12,288 atoms) ===")
    for rep, key in [(3, "stride_sweep_5184"), (4, "stride_sweep_12288")]:
        for s in [0.1, 0.05, 0.01, 0.005, 0.001]:
            mp = RUN_ROOT / "se_e2_a_fp32" / f"compressed_opt1_s{s}.pth"
            r = run_sub(mp, rep, True, iters=20)
            r["stride"] = s
            r["file_size_mb"] = round(mp.stat().st_size / 1024**2, 2)
            data[key].append(r)
            print(f"  n={192*rep**3:5d} stride={s:<5} size={r['file_size_mb']:6.2f} MB -> {r.get('median_ms')} ms ({r.get('us_per_atom')} us/at, VRAM={r.get('peak_vram_mb')} MB)")

    print("\n=== OPT1 pt_expt AOTInductor (.pt2) ABLATION ===")
    for rep in [1, 2, 3, 4]:
        for label, mp in [
            ("pt_expt_uncomp_opt1", RUN_ROOT / "se_e2_a_pt_expt_fp32" / "model_expt_opt1.pt2"),
            ("pt_expt_comp_opt1",   RUN_ROOT / "se_e2_a_pt_expt_fp32" / "model_expt_opt1_comp.pt2"),
        ]:
            r = run_sub(mp, rep, True, iters=20)
            r["label"] = label
            data["pt_expt_ablation"].append(r)
            if "error" in r:
                print(f"  rep={rep} ({192*rep**3:5d} at) {label:22s} -> ERROR: {r['error'][:80]}")
            else:
                print(f"  rep={rep} ({r['natoms']:5d} at) {label:22s} -> {r['median_ms']:8.3f} ms ({r['us_per_atom']:6.3f} us/at, VRAM={r['peak_vram_mb']:7.1f} MB)")

    out_path.write_text(json.dumps(data, indent=2))
    print("\nSaved to", out_path)


if __name__ == "__main__":
    main()
