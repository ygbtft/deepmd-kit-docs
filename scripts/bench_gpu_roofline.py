"""Hardware Roofline Calibration for NVIDIA RTX 4060 Laptop GPU (sm_89)."""
import time
import torch


def bench_bandwidth_gbs(n_elems: int, dtype: torch.dtype, iters: int = 100) -> float:
    a = torch.empty(n_elems, dtype=dtype, device="cuda")
    b = torch.ones(n_elems, dtype=dtype, device="cuda")
    c = torch.full((n_elems,), 0.5, dtype=dtype, device="cuda")
    # Triad-like op: a = b + 3.0 * c -> 3 * n_elems * elem_size bytes
    for _ in range(10):
        torch.add(b, c, alpha=3.0, out=a)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        torch.add(b, c, alpha=3.0, out=a)
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    bytes_moved = 3 * n_elems * a.element_size()
    return bytes_moved / (ms * 1e-3) / 1e9


def bench_gemm_tflops(n: int, dtype: torch.dtype, allow_tf32: bool = False, iters: int = 30) -> float:
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    a = torch.randn((n, n), dtype=dtype, device="cuda")
    b = torch.randn((n, n), dtype=dtype, device="cuda")
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        c = a @ b
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    flops = 2.0 * n * n * n
    return flops / (ms * 1e-3) / 1e12


def main():
    props = torch.cuda.get_device_properties(0)
    print("=== GPU ROOFLINE CALIBRATION ===")
    print(f"Device: {props.name}")
    print(f"Compute Capability: sm_{props.major}{props.minor}")
    print(f"SM Count: {props.multi_processor_count}, VRAM: {props.total_memory / 1024**3:.2f} GiB")
    print(f"L2 Cache Size: {props.L2_cache_size / 1024**2:.1f} MiB")
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")

    print("\n[1] GPU Memory Hierarchy Bandwidth Sweep (FP32 Triad):")
    # Total footprint = 3 * n_elems * 4 bytes
    for mb in [1, 4, 8, 16, 24, 36, 64, 128, 384]:
        n_elems = (mb * 1024 * 1024) // (3 * 4)
        iters = 300 if mb <= 24 else 80
        bw = bench_bandwidth_gbs(n_elems, torch.float32, iters=iters)
        print(f"  footprint={mb:4d} MiB : {bw:8.2f} GB/s")

    print("\n[2] Sustained GEMM Compute Ceiling (TFLOP/s):")
    fp64 = bench_gemm_tflops(2048, torch.float64, allow_tf32=False, iters=10)
    fp32_ieee = bench_gemm_tflops(4096, torch.float32, allow_tf32=False, iters=30)
    fp32_tf32 = bench_gemm_tflops(4096, torch.float32, allow_tf32=True, iters=50)
    fp16 = bench_gemm_tflops(4096, torch.float16, allow_tf32=False, iters=80)
    bf16 = bench_gemm_tflops(4096, torch.bfloat16, allow_tf32=False, iters=80)
    print(f"  FP64 (IEEE)        : {fp64 * 1000:8.2f} GFLOP/s ({fp64:.3f} TFLOP/s)")
    print(f"  FP32 (IEEE CUDA)   : {fp32_ieee * 1000:8.2f} GFLOP/s ({fp32_ieee:.3f} TFLOP/s)")
    print(f"  FP32 (TF32 Tensor) : {fp32_tf32 * 1000:8.2f} GFLOP/s ({fp32_tf32:.3f} TFLOP/s)")
    print(f"  FP16 (Tensor Core) : {fp16 * 1000:8.2f} GFLOP/s ({fp16:.3f} TFLOP/s)")
    print(f"  BF16 (Tensor Core) : {bf16 * 1000:8.2f} GFLOP/s ({bf16:.3f} TFLOP/s)")


if __name__ == "__main__":
    main()
