"""Microbenchmark & end-to-end ablation for Branch 3 (VesinNeighborList ghost deduplication).

Measures on real water supercells (192 -> 24,000 atoms):
1. Ghost count & nall reduction ratio (upstream edge-duplicated vs Opt3 unique (j, shift)).
2. VesinNeighborList.build() latency and extended tensor footprint.
3. End-to-end DeepPot inference latency & peak VRAM (pt_expt .pt2 and pt+vesin),
   with numerical parity check against upstream.
"""
import argparse
import json
import os
import statistics
import time

import numpy as np
import torch

from deepmd.infer import DeepPot
from deepmd.pt_expt.utils.vesin_neighbor_list import VesinNeighborList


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


def bench_vesin_build(reps, device="cuda"):
    rows = []
    builder = VesinNeighborList()
    rcut, sel = 6.0, [46, 92]
    for rep in reps:
        coord_np, atype_np, box_np = make_water_supercell(rep)
        nloc = atype_np.shape[1]
        coord_t = torch.tensor(coord_np, dtype=torch.float32, device=device)
        atype_t = torch.tensor(atype_np, dtype=torch.int64, device=device)
        box_t = torch.tensor(box_np, dtype=torch.float32, device=device)

        # Raw ghost edge count from vesin
        ii, jj, ss = builder._search.compute(coord_t[0], box_t[0].reshape(3, 3), rcut, frame=0)
        ghost_edges = int(torch.any(ss != 0, dim=1).sum().item())

        # Warmup
        for _ in range(3):
            ec, ea, nl, mp = builder.build(coord_t, atype_t, box_t, rcut, sel)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        times = []
        iters = 20 if nloc <= 5184 else 10
        for _ in range(iters):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            ec, ea, nl, mp = builder.build(coord_t, atype_t, box_t, rcut, sel)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)

        nall = int(ec.shape[1])
        nghost = nall - nloc
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
        row = {
            "nloc": nloc,
            "rep": list(rep),
            "raw_ghost_edges": ghost_edges,
            "upstream_nall": nloc + ghost_edges,
            "actual_nghost": nghost,
            "actual_nall": nall,
            "ghost_reduction_x": round(ghost_edges / max(nghost, 1), 2),
            "nall_reduction_x": round((nloc + ghost_edges) / max(nall, 1), 2),
            "build_median_ms": round(statistics.median(times), 4),
            "peak_mem_mb": round(peak_mb, 2),
        }
        rows.append(row)
        print(
            f"[vesin.build] nloc={nloc:5d} | ghosts: {ghost_edges:6d} -> {nghost:5d} ({row['ghost_reduction_x']:5.2f}x) | "
            f"nall: {nloc + ghost_edges:6d} -> {nall:5d} ({row['nall_reduction_x']:5.2f}x) | "
            f"build={row['build_median_ms']:6.3f} ms | vram={peak_mb:6.1f} MB"
        )
    return rows


def bench_model_eval(model_path: str, reps, tag: str, extra_kwargs=None):
    extra_kwargs = extra_kwargs or {}
    dp = DeepPot(model_path, **extra_kwargs)
    rows = []
    for rep in reps:
        coord_np, atype_np, box_np = make_water_supercell(rep)
        nloc = atype_np.shape[1]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            # Warmup
            for _ in range(3):
                e, f, v = dp.eval(coord_np, box_np, atype_np[0])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times = []
            iters = 15 if nloc <= 5184 else 8
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                e, f, v = dp.eval(coord_np, box_np, atype_np[0])
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e3)
            med = statistics.median(times)
            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
            row = {
                "tag": tag,
                "nloc": nloc,
                "median_ms": round(med, 4),
                "us_per_atom": round(med * 1e3 / nloc, 4),
                "katom_step_s": round(nloc / med, 2),
                "peak_vram_mb": round(peak_mb, 2),
                "energy_per_atom": round(float(e.ravel()[0]) / nloc, 8),
                "force_l2": round(float(np.linalg.norm(f)), 6),
            }
            print(
                f"[{tag:24s}] nloc={nloc:5d} | {med:7.2f} ms ({row['us_per_atom']:6.3f} us/at, "
                f"{row['katom_step_s']:6.1f} kat/s) | VRAM={peak_mb:7.1f} MB | E/at={row['energy_per_atom']:.6f}"
            )
        except Exception as exc:
            row = {"tag": tag, "nloc": nloc, "error": str(exc)[:200]}
            print(f"[{tag:24s}] nloc={nloc:5d} | ERROR: {row['error']}")
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    reps = [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4), (5, 5, 5)]
    out = {"tag": args.tag}
    out["vesin_build_cuda"] = bench_vesin_build(reps, device="cuda")

    runs = "/home/zhq/deepmd-project/runs"
    out["pt_expt_fp32_comp_orig"] = bench_model_eval(
        f"{runs}/se_e2_a_pt_expt_fp32/model_expt_compressed.pt2",
        reps,
        "pt_expt_comp_orig",
    )
    out["pt_expt_fp32_comp_opt1"] = bench_model_eval(
        f"{runs}/se_e2_a_pt_expt_fp32/model_expt_opt1_comp.pt2",
        reps,
        "pt_expt_comp_opt1",
    )
    out["pt_fp32_comp_opt1_vesin"] = bench_model_eval(
        f"{runs}/se_e2_a_fp32/compressed_opt1_s0.01.pth",
        reps,
        "pt_fp32_comp_opt1_vesin",
        extra_kwargs={"nlist_backend": "vesin"},
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("Saved results to", args.out)


if __name__ == "__main__":
    main()
