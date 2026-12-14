"""Stage 2 & Stage 3 Training, Compression, and Accuracy Pareto Experiment.

Uses official deepmodeling/deepmd-kit examples/water/data ({data_0..data_2} train, data_3 val).
Measures:
  1. Training throughput (CPU 16c vs RTX 4060 GPU; FP64 vs Mixed vs FP32 vs pt_expt compiled)
  2. Held-out accuracy (Energy RMSE/atom, Force RMSE) across precision & compression strides
  3. Produces frozen (.pth) and compressed (.pth) models + pt_expt (.pt2) for Stage 0-5 inference benchmarks.
"""
import argparse
import copy
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


REPO_DIR = Path.home() / "deepmd-project" / "deepmd-kit"
RUN_ROOT = Path.home() / "deepmd-project" / "runs"
DATA_DIR = REPO_DIR / "examples" / "water" / "data"
BASE_CFG = REPO_DIR / "examples" / "water" / "se_e2_a" / "input_torch.json"


def run_cmd(cmd: list[str], cwd: Path, env: dict | None = None) -> tuple[float, str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f"COMMAND FAILED ({proc.returncode}): {' '.join(cmd)}")
        print(proc.stdout[-3000:])
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")
    return dt, proc.stdout


def parse_dp_test(output: str) -> dict:
    res = {}
    patterns = {
        "energy_rmse_eV": r"Energy RMSE\s*:\s*([0-9eE.+\-]+)\s*eV",
        "energy_rmse_per_atom_eV": r"Energy RMSE/Natoms\s*:\s*([0-9eE.+\-]+)\s*eV",
        "force_rmse_eV_A": r"Force\s+RMSE\s*:\s*([0-9eE.+\-]+)\s*eV/[AÅ]",
        "energy_mae_per_atom_eV": r"Energy MAE/Natoms\s*:\s*([0-9eE.+\-]+)\s*eV",
        "force_mae_eV_A": r"Force\s+MAE\s*:\s*([0-9eE.+\-]+)\s*eV/[AÅ]",
    }
    for key, pat in patterns.items():
        m = re.search(pat, output)
        if m:
            res[key] = float(m.group(1))
    return res


def make_config(
    desc_prec: str,
    fit_prec: str,
    numb_steps: int,
    seed: int = 10,
    enable_compile: bool = False,
) -> dict:
    cfg = json.loads(BASE_CFG.read_text())
    cfg["model"]["descriptor"]["precision"] = desc_prec
    cfg["model"]["fitting_net"]["precision"] = fit_prec
    cfg["training"]["training_data"]["systems"] = [
        str(DATA_DIR / "data_0"),
        str(DATA_DIR / "data_1"),
        str(DATA_DIR / "data_2"),
    ]
    cfg["training"]["validation_data"]["systems"] = [str(DATA_DIR / "data_3")]
    cfg["training"]["numb_steps"] = numb_steps
    cfg["training"]["seed"] = seed
    cfg["training"]["disp_freq"] = max(50, numb_steps // 10)
    cfg["training"]["save_freq"] = numb_steps
    cfg["training"]["stat_file"] = "./se_e2_a.hdf5"
    if enable_compile:
        cfg["training"]["enable_compile"] = True
    return cfg


def parse_lcurve_step_time(lcurve_path: Path) -> dict:
    if not lcurve_path.exists():
        return {}
    lines = [ln.strip() for ln in lcurve_path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        return {}
    last = lines[-1].split()
    return {"last_lcurve_row": last}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {"steps": args.steps, "models": {}, "train_throughput": {}, "compression_sweep": []}

    # 1. Train three matched precision models on RTX 4060 GPU (dp --pt)
    variants = [
        ("se_e2_a_fp64", "float64", "float64"),
        ("se_e2_a_mixed", "float32", "float64"),
        ("se_e2_a_fp32", "float32", "float32"),
    ]

    for name, dp_p, fp_p in variants:
        wdir = RUN_ROOT / name
        wdir.mkdir(parents=True, exist_ok=True)
        cfg_path = wdir / "input.json"
        cfg_path.write_text(json.dumps(make_config(dp_p, fp_p, args.steps), indent=2))

        frozen = wdir / "frozen_model.pth"
        if not frozen.exists():
            print(f"\n>>> Training {name} ({dp_p}/{fp_p}, {args.steps} steps) on GPU ...")
            dt_train, out_train = run_cmd(
                ["dp", "--pt", "train", "input.json", "--skip-neighbor-stat"],
                cwd=wdir,
            )
            print(f"    Trained {name} in {dt_train:.2f}s ({args.steps / dt_train:.2f} steps/s)")
            dt_freeze, _ = run_cmd(["dp", "--pt", "freeze", "-o", "frozen_model.pth"], cwd=wdir)
        else:
            print(f">>> Reusing existing {frozen}")
            dt_train = None

        dt_test, out_test = run_cmd(
            ["dp", "--pt", "test", "-m", "frozen_model.pth", "-s", str(DATA_DIR / "data_3"), "-n", "40"],
            cwd=wdir,
        )
        metrics = parse_dp_test(out_test)
        summary["models"][name] = {
            "descriptor_precision": dp_p,
            "fitting_precision": fp_p,
            "train_wall_s": round(dt_train, 3) if dt_train is not None else None,
            "train_steps_per_s": round(args.steps / dt_train, 3) if dt_train else None,
            "model_size_mb": round(frozen.stat().st_size / 1024**2, 3),
            "test_metrics": metrics,
        }
        print(f"    {name} test metrics: {metrics}")

    # 2. Controlled 200-step Training Throughput Comparison (CPU 16c vs GPU FP64 vs GPU FP32 vs pt_expt)
    tp_steps = 200
    tp_cases = [
        ("cpu_16t_fp64", "pt", "float64", "float64", False, {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "16", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}),
        ("cpu_16t_fp32", "pt", "float32", "float32", False, {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "16", "OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}),
        ("gpu_fp64", "pt", "float64", "float64", False, {}),
        ("gpu_mixed", "pt", "float32", "float64", False, {}),
        ("gpu_fp32", "pt", "float32", "float32", False, {}),
        ("gpu_pt_expt_fp32_eager", "pt-expt", "float32", "float32", False, {}),
        ("gpu_pt_expt_fp32_compile", "pt-expt", "float32", "float32", True, {}),
    ]
    for label, backend, dp_p, fp_p, comp, env_extra in tp_cases:
        wdir = RUN_ROOT / f"tp_{label}"
        wdir.mkdir(parents=True, exist_ok=True)
        for old in wdir.glob("model.ckpt*"):
            old.unlink()
        (wdir / "input.json").write_text(json.dumps(make_config(dp_p, fp_p, tp_steps, enable_compile=comp), indent=2))
        print(f"\n>>> Training throughput bench: {label} ({tp_steps} steps) ...")
        try:
            dt, out = run_cmd(
                ["dp", f"--{backend}", "train", "input.json", "--skip-neighbor-stat"],
                cwd=wdir,
                env=env_extra,
            )
            # Extract pure training loop wall time from "total wall time" if printed
            m = re.search(r"total wall time\s*:\s*([0-9.]+)\s*s", out)
            wall_inner = float(m.group(1)) if m else dt
            summary["train_throughput"][label] = {
                "steps": tp_steps,
                "proc_wall_s": round(dt, 3),
                "train_wall_s": round(wall_inner, 3),
                "steps_per_s": round(tp_steps / wall_inner, 3),
            }
            print(f"    {label}: wall={wall_inner:.2f}s ({tp_steps / wall_inner:.2f} steps/s)")
        except Exception as e:
            print(f"    WARNING: {label} failed: {e}")
            summary["train_throughput"][label] = {"error": str(e)}

    # 3. Compression stride sweep on FP64 and FP32 models (dp --pt compress)
    for base_name in ["se_e2_a_fp64", "se_e2_a_fp32"]:
        wdir = RUN_ROOT / base_name
        strides = [0.1, 0.05, 0.01, 0.005, 0.001] if base_name == "se_e2_a_fp32" else [0.01]
        for stride in strides:
            comp_file = wdir / f"compressed_s{stride}.pth"
            if not comp_file.exists():
                print(f"\n>>> Compressing {base_name} with stride={stride} ...")
                dt_c, _ = run_cmd(
                    [
                        "dp", "--pt", "compress",
                        "-i", "frozen_model.pth",
                        "-o", comp_file.name,
                        "-t", "input.json",
                        "-s", str(stride),
                        "-e", "5",
                        "-f", "-1",
                    ],
                    cwd=wdir,
                )
            else:
                dt_c = 0.0
            _, out_test = run_cmd(
                ["dp", "--pt", "test", "-m", comp_file.name, "-s", str(DATA_DIR / "data_3"), "-n", "40"],
                cwd=wdir,
            )
            metrics = parse_dp_test(out_test)
            rec = {
                "base_model": base_name,
                "stride": stride,
                "compress_time_s": round(dt_c, 3),
                "file_size_mb": round(comp_file.stat().st_size / 1024**2, 3),
                "test_metrics": metrics,
            }
            summary["compression_sweep"].append(rec)
            print(f"    {base_name} s={stride}: size={rec['file_size_mb']} MB, metrics={metrics}")

    # 4. Also freeze & compress pt_expt FP32 model (.pt2 AOTInductor!) for Stage 4
    pt_expt_dir = RUN_ROOT / "se_e2_a_pt_expt_fp32"
    pt_expt_dir.mkdir(parents=True, exist_ok=True)
    if not (pt_expt_dir / "model_expt_compressed.pt2").exists():
        print("\n>>> Training & exporting pt_expt AOTInductor (.pt2) model ...")
        (pt_expt_dir / "input.json").write_text(json.dumps(make_config("float32", "float32", 500), indent=2))
        try:
            if not (pt_expt_dir / "model.ckpt.pt").exists():
                run_cmd(["dp", "--pt-expt", "train", "input.json", "--skip-neighbor-stat"], cwd=pt_expt_dir)
            if not (pt_expt_dir / "model_expt.pt2").exists():
                run_cmd(["dp", "--pt-expt", "freeze", "-c", "model.ckpt.pt", "-o", "model_expt.pt2"], cwd=pt_expt_dir)
            run_cmd(
                [
                    "dp", "--pt-expt", "compress",
                    "-i", "model_expt.pt2",
                    "-o", "model_expt_compressed.pt2",
                    "-t", "input.json",
                    "-s", "0.01", "-e", "5", "-f", "-1",
                ],
                cwd=pt_expt_dir,
            )
            summary["pt_expt_export"] = {
                "uncompressed_mb": round((pt_expt_dir / "model_expt.pt2").stat().st_size / 1024**2, 3),
                "compressed_mb": round((pt_expt_dir / "model_expt_compressed.pt2").stat().st_size / 1024**2, 3),
            }
        except Exception as e:
            print(f"    WARNING: pt_expt export error: {e}")
            summary["pt_expt_export"] = {"error": str(e)}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved experiment 1 summary to", args.out)


if __name__ == "__main__":
    main()
