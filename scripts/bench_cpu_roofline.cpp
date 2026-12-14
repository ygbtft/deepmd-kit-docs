// SPDX-License-Identifier: MIT
// Hardware Roofline Calibration Benchmark for AMD Ryzen 9 7945HX (Zen 4)
// Measures:
//   1. STREAM Triad sustained bandwidth across thread counts & affinity
//   2. Cache hierarchy bandwidth (L1 -> L2 -> L3 -> DRAM)
//   3. Sustained FP64 and FP32 FMA compute ceiling (GFLOP/s)

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double now_sec() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Measure STREAM Triad: a[i] = b[i] + scalar * c[i] (3 arrays * 8 bytes = 24 bytes/iter)
static double bench_triad(size_t n, int nthreads, int repeats) {
  double* a = nullptr;
  double* b = nullptr;
  double* c = nullptr;
  if (posix_memalign(reinterpret_cast<void**>(&a), 64, n * sizeof(double)) != 0 ||
      posix_memalign(reinterpret_cast<void**>(&b), 64, n * sizeof(double)) != 0 ||
      posix_memalign(reinterpret_cast<void**>(&c), 64, n * sizeof(double)) != 0) {
    std::fprintf(stderr, "Allocation failed\n");
    std::exit(1);
  }

  omp_set_num_threads(nthreads);
#pragma omp parallel for schedule(static)
  for (size_t i = 0; i < n; ++i) {
    a[i] = 1.0;
    b[i] = 2.0;
    c[i] = 0.5;
  }

  const double scalar = 3.0;
  double best_bw = 0.0;
  for (int r = 0; r < repeats; ++r) {
    double t0 = now_sec();
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
      a[i] = b[i] + scalar * c[i];
    }
    double dt = now_sec() - t0;
    double bytes = 3.0 * static_cast<double>(n) * sizeof(double);
    double bw_gbs = bytes / dt / 1e9;
    if (bw_gbs > best_bw) best_bw = bw_gbs;
  }

  // Prevent dead-code elimination
  volatile double sink = a[n / 2];
  (void)sink;
  free(a);
  free(b);
  free(c);
  return best_bw;
}

// Measure sustained FMA FLOP/s using 128 independent accumulators per thread
// (saturates Zen 4's 2x256-bit FMA units for both FP64 and FP32 without RAW stalls)
template <typename T>
static double bench_fma_gflops(int nthreads, long long iters_per_thread) {
  constexpr int K = 128;
  std::vector<T> sinks(static_cast<size_t>(nthreads), T(0));
  omp_set_num_threads(nthreads);

  // Warmup
#pragma omp parallel
  {
    int tid = omp_get_thread_num();
    alignas(64) T acc[K];
    for (int j = 0; j < K; ++j) acc[j] = T(1.0 + 0.001 * (j + tid));
    T mul = T(1.0000001);
    T add = T(0.0000003);
    for (long long i = 0; i < iters_per_thread / 10; ++i) {
#pragma omp simd aligned(acc : 64)
      for (int j = 0; j < K; ++j) {
        acc[j] = acc[j] * mul + add;
      }
    }
    T sum = 0;
    for (int j = 0; j < K; ++j) sum += acc[j];
    sinks[tid] = sum;
  }

  double best_gflops = 0.0;
  for (int r = 0; r < 5; ++r) {
    double t0 = now_sec();
#pragma omp parallel
    {
      int tid = omp_get_thread_num();
      alignas(64) T acc[K];
      for (int j = 0; j < K; ++j) acc[j] = T(1.0 + 0.001 * (j + tid));
      T mul = T(1.0000001);
      T add = T(0.0000003);
      for (long long i = 0; i < iters_per_thread; ++i) {
#pragma omp simd aligned(acc : 64)
        for (int j = 0; j < K; ++j) {
          acc[j] = acc[j] * mul + add;
        }
      }
      T sum = 0;
      for (int j = 0; j < K; ++j) sum += acc[j];
      sinks[tid] = sum;
    }
    double dt = now_sec() - t0;
    double flops = 2.0 * K * static_cast<double>(iters_per_thread) * nthreads;
    double gflops = flops / dt / 1e9;
    if (gflops > best_gflops) best_gflops = gflops;
  }
  volatile T guard = sinks[0];
  (void)guard;
  return best_gflops;
}

int main() {
  std::printf("=== CPU ROOFLINE CALIBRATION ===\n");
  // 1. STREAM Triad DRAM (3 * 32M * 8B = 768 MB >> 64 MB L3)
  const size_t n_dram = 32ULL * 1024ULL * 1024ULL;
  std::printf("\n[1] STREAM Triad DRAM Bandwidth (768 MB footprint):\n");
  for (int nt : {1, 2, 4, 8, 16, 32}) {
    double bw = bench_triad(n_dram, nt, 8);
    std::printf("  threads=%2d : %.2f GB/s\n", nt, bw);
  }

  // 2. Memory Hierarchy Sweep (16 threads, working set from 192 KB to 768 MB)
  std::printf("\n[2] Cache Hierarchy Bandwidth Sweep (16 threads):\n");
  const size_t sizes_kb[] = {192, 512, 2048, 8192, 24576, 49152, 98304, 262144, 786432};
  for (size_t total_kb : sizes_kb) {
    size_t n = (total_kb * 1024ULL) / (3ULL * sizeof(double));
    int reps = total_kb < 16384 ? 200 : (total_kb < 131072 ? 30 : 8);
    double bw = bench_triad(n, 16, reps);
    std::printf("  footprint=%7zu KiB (%6.2f MiB) : %8.2f GB/s\n",
                total_kb, total_kb / 1024.0, bw);
  }

  // 3. Sustained Compute Peak (FP64 and FP32)
  std::printf("\n[3] Sustained FMA Compute Ceiling:\n");
  double fp64_1 = bench_fma_gflops<double>(1, 6000000LL);
  double fp64_16 = bench_fma_gflops<double>(16, 6000000LL);
  double fp32_1 = bench_fma_gflops<float>(1, 10000000LL);
  double fp32_16 = bench_fma_gflops<float>(16, 10000000LL);
  std::printf("  FP64 (1 thread)  : %.2f GFLOP/s\n", fp64_1);
  std::printf("  FP64 (16 threads): %.2f GFLOP/s\n", fp64_16);
  std::printf("  FP32 (1 thread)  : %.2f GFLOP/s\n", fp32_1);
  std::printf("  FP32 (16 threads): %.2f GFLOP/s\n", fp32_16);
  return 0;
}
