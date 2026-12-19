"""Compare the actual tiled and flattened grouping functions from Git."""

import argparse
import ctypes
import functools
import importlib.metadata
import importlib.util
import itertools
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

BASELINE = "9ae748f200b718681475da38aea924f68ffd03ab"
CANDIDATE = "b8e4a0be2e010f1546e0af80ffbd9fc18fc974a6"
MODULES = {
    "dpmodel": "deepmd.dpmodel.utils.nlist",
    "pt": "deepmd.pt.utils.nlist",
    "paddle": "deepmd.pd.utils.nlist",
    "jax2tf": "deepmd.jax.jax2tf.nlist",
}
SIZES = {"small": 1, "medium": 2, "large": 3}
CAPS = {1: [138], 2: [46, 92], 3: [46, 46, 46]}
MODES = ("baseline", "candidate")
PATHS = {
    "numpy": ("dpmodel", "cpu"),
    "torch-array-cpu": ("dpmodel", "cpu"),
    "torch-array-cuda": ("dpmodel", "cuda"),
    "pytorch-cpu": ("pt", "cpu"),
    "pytorch-cuda": ("pt", "cuda"),
    "paddle-cpu": ("paddle", "cpu"),
    "jax2tf-cpu": ("jax2tf", "cpu"),
    "vesin-plus-grouping": ("dpmodel", "cuda"),
}


def from_git(repo, ref, backend, directory, mode):
    module_name = MODULES[backend]
    path = module_name.replace(".", "/") + ".py"
    source = subprocess.check_output(["git", "show", f"{ref}:{path}"], cwd=repo)
    snapshot = directory / f"{mode}_nlist.py"
    snapshot.write_bytes(source)
    package = module_name.rpartition(".")[0]
    spec = importlib.util.spec_from_file_location(f"{package}._{mode}_nlist", snapshot)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.nlist_distinguish_types


def water_inputs(repo, rep, ntypes):
    dataset = repo / "examples/water/data/data_3"
    frame = np.load(dataset / "set.000/coord.npy")[0].reshape(-1, 3)
    cell = np.load(dataset / "set.000/box.npy")[0].reshape(3, 3)
    atype = np.loadtxt(dataset / "type.raw", dtype=np.int64)
    if ntypes == 1:
        atype.fill(0)
    if ntypes == 3:
        atype[np.flatnonzero(atype == 1)[1::2]] = 2
    shifts = np.asarray(list(itertools.product(range(rep), repeat=3))) @ cell
    return (
        (shifts[:, None, :] + frame).reshape(1, -1, 3).astype(np.float32),
        np.tile(atype, (1, len(shifts))),
        (cell * rep)[None].astype(np.float32),
    )


def rss_mib(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) / 1024
    raise RuntimeError(f"{field} is unavailable")


def measure_peak(call, sync, device, torch):
    if device == "cuda":
        sync()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        out = call()
        sync()
        return (torch.cuda.max_memory_allocated() - before) / 1024**2

    ctypes.CDLL(None).malloc_trim(0)
    Path("/proc/self/clear_refs").write_text("5\n")
    before = rss_mib("VmRSS")
    out = call()
    sync()
    peak = rss_mib("VmHWM") - before
    del out
    return peak


def benchmark(args, size, ntypes, functions, torch, backend, device):
    from deepmd.pt_expt.utils.vesin_neighbor_list import VesinNeighborList

    caps = CAPS[ntypes]
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    tensors = tuple(
        torch.as_tensor(x, device=device)
        for x in water_inputs(args.repo, SIZES[size], ntypes)
    )
    builder = VesinNeighborList(skin=0.0)

    def build():
        _, extended_types, neighbors, _ = builder.build(*tensors, args.rcut, caps)
        return neighbors, extended_types

    neighbors, extended_types = build()
    sync()
    nloc, nnei = neighbors.shape[1:]
    nall = extended_types.shape[1]

    def convert(nlist, atype):
        if args.path == "numpy":
            return nlist.numpy(), atype.numpy()
        if backend == "paddle":
            import paddle

            return paddle.to_tensor(nlist.numpy()), paddle.to_tensor(atype.numpy())
        if backend == "jax2tf":
            import tensorflow as tf

            return tf.constant(nlist.numpy()), tf.constant(atype.numpy(), tf.int32)
        return nlist, atype

    def group(mode, pair):
        return functions[mode](*pair, caps)

    if backend == "jax2tf":
        import tensorflow as tf

        def trace(fn):
            @tf.function(
                input_signature=[
                    tf.TensorSpec([None, None, None], tf.int64),
                    tf.TensorSpec([None, None], tf.int32),
                ]
            )
            def traced(nlist, atype):
                return fn(nlist, atype, caps)

            return traced.get_concrete_function()

        functions = {mode: trace(fn) for mode, fn in functions.items()}

        def group(mode, pair):
            return functions[mode](*pair)

    inputs = convert(neighbors, extended_types)

    def run(mode):
        pair = build() if args.path == "vesin-plus-grouping" else inputs
        return group(mode, pair)

    row = {
        "path": args.path,
        "size": size,
        "ntypes": ntypes,
        "sel": caps,
        "nf": 1,
        "nloc": nloc,
        "nall": nall,
        "nnei": nnei,
        "rcut": args.rcut,
    }
    if args.peak_only:
        mode = args.peak_only
        # Initialize kernels on smaller inputs before measuring one full call.
        if args.path != "vesin-plus-grouping":
            tiny = convert(neighbors[:, :1] * 0, extended_types[:, :1])
            group(mode, tiny)
        row.update(
            mode=mode, peak_mib=measure_peak(lambda: run(mode), sync, device, torch)
        )
        return row

    def as_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.cpu().numpy()
        return np.asarray(value)

    # A fresh CUDA vesin build can renumber ghosts, so compare the two grouping
    # functions on one shared build even when timing build + grouping together.
    np.testing.assert_array_equal(*(as_numpy(group(mode, inputs)) for mode in MODES))
    for _ in range(args.warmup):
        for mode in MODES:
            run(mode)
            sync()

    samples = {mode: [] for mode in MODES}
    for i in range(args.rounds):
        for mode in MODES if i % 2 == 0 else reversed(MODES):
            start = time.perf_counter_ns()
            out = run(mode)
            sync()
            samples[mode].append((time.perf_counter_ns() - start) / 1e6)
            del out
    row["samples_ms"] = samples
    if device == "cuda":
        row["peak_mib"] = {
            mode: measure_peak(functools.partial(run, mode), sync, device, torch)
            for mode in MODES
        }
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--path", choices=PATHS, required=True)
    parser.add_argument("--size", choices=SIZES)
    parser.add_argument("--types", type=int, choices=CAPS)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--candidate", default=CANDIDATE)
    parser.add_argument("--rcut", type=float, default=5.0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=17)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--peak-only", choices=MODES)
    args = parser.parse_args()
    if args.peak_only and (args.size is None or args.types is None):
        parser.error(
            "--peak-only requires --size and --types for a fresh process per case"
        )

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "TF_NUM_INTRAOP_THREADS"):
        os.environ[var] = str(args.threads)
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["DP_INTRA_OP_PARALLELISM_THREADS"] = str(args.threads)
    os.environ["DP_INTER_OP_PARALLELISM_THREADS"] = "1"
    os.environ["DEVICE"] = PATHS[args.path][1]

    import torch

    torch.set_num_threads(args.threads)
    backend, device = PATHS[args.path]
    versions = {"numpy": np.__version__, "torch": torch.__version__}
    for package in (
        "array-api-compat",
        "vesin-torch",
        "tensorflow-cpu",
        "paddlepaddle",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue

    sizes = SIZES if args.size is None else [args.size]
    type_counts = CAPS if args.types is None else [args.types]
    with tempfile.TemporaryDirectory() as directory, torch.no_grad():
        functions = {
            mode: from_git(args.repo, ref, backend, Path(directory), mode)
            for mode, ref in zip(MODES, (args.baseline, args.candidate), strict=True)
            if not args.peak_only or mode == args.peak_only
        }
        for size, ntypes in itertools.product(sizes, type_counts):
            row = benchmark(args, size, ntypes, functions, torch, backend, device)
            row.update(
                threads=args.threads,
                baseline=args.baseline,
                candidate=args.candidate,
                versions=versions,
                platform=platform.platform(),
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
            )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
