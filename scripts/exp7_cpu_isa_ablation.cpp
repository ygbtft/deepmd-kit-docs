// Standalone C++17 microbenchmark comparing upstream vs Opt2 tabulate_fusion_se_a_cpu
// across x86-64 SIMD ISA flags (SSE2, AVX2+FMA, AVX-512 -march=native).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "tabulate.h"

template <typename T>
void run_bench(const char* variant, const char* isa, const char* dtype_name,
               int nloc, int nnei, int last_layer_size, int iters) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const T lower = T(-1.0), upper = T(2.0), max_v = T(6.0), stride0 = T(0.01),
          stride1 = T(0.1);
  const int n_rows =
      int((upper - lower) / stride0) + int((max_v - upper) / stride1) + 2;
  std::vector<T> table_info = {lower, upper, max_v, stride0, stride1};
  std::vector<T> table(size_t(n_rows) * last_layer_size * 6);
  for (auto& v : table) v = T(u01(rng) - 0.5);

  const int active_nei = int(nnei * 0.65);
  std::vector<T> em_x(size_t(nloc) * nnei, T(-0.25));
  std::vector<T> em(size_t(nloc) * nnei * 4, T(0.0));
  for (int i = 0; i < nloc; ++i) {
    for (int j = 0; j < nnei; ++j) {
      if (j < active_nei) {
        T x = T(u01(rng) * 2.6 - 0.8);
        em_x[size_t(i) * nnei + j] = x;
        em[(size_t(i) * nnei + j) * 4 + 0] = x;
        em[(size_t(i) * nnei + j) * 4 + 1] = T(0.3) * x;
        em[(size_t(i) * nnei + j) * 4 + 2] = T(-0.2) * x;
        em[(size_t(i) * nnei + j) * 4 + 3] = T(0.1) * x;
      } else {
        em[(size_t(i) * nnei + j) * 4 + 0] = T(-0.25);
      }
    }
  }
  std::vector<T> dy(size_t(nloc) * 4 * last_layer_size);
  for (auto& v : dy) v = T(u01(rng) - 0.5);
  std::vector<T> out(size_t(nloc) * 4 * last_layer_size, T(0));
  std::vector<T> dy_dem_x(size_t(nloc) * nnei, T(0));
  std::vector<T> dy_dem(size_t(nloc) * nnei * 4, T(0));

  for (int w = 0; w < 3; ++w) {
    deepmd::tabulate_fusion_se_a_cpu<T>(out.data(), table.data(),
                                        table_info.data(), em_x.data(),
                                        em.data(), nullptr, nloc, nnei,
                                        last_layer_size);
    deepmd::tabulate_fusion_se_a_grad_cpu<T>(
        dy_dem_x.data(), dy_dem.data(), nullptr, table.data(),
        table_info.data(), em_x.data(), em.data(), nullptr, dy.data(), nloc,
        nnei, last_layer_size);
  }

  std::vector<double> fwd_ms, bwd_ms;
  for (int it = 0; it < iters; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    deepmd::tabulate_fusion_se_a_cpu<T>(out.data(), table.data(),
                                        table_info.data(), em_x.data(),
                                        em.data(), nullptr, nloc, nnei,
                                        last_layer_size);
    auto t1 = std::chrono::steady_clock::now();
    deepmd::tabulate_fusion_se_a_grad_cpu<T>(
        dy_dem_x.data(), dy_dem.data(), nullptr, table.data(),
        table_info.data(), em_x.data(), em.data(), nullptr, dy.data(), nloc,
        nnei, last_layer_size);
    auto t2 = std::chrono::steady_clock::now();
    fwd_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    bwd_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
  }
  std::sort(fwd_ms.begin(), fwd_ms.end());
  std::sort(bwd_ms.begin(), bwd_ms.end());
  double fmed = fwd_ms[fwd_ms.size() / 2];
  double bmed = bwd_ms[bwd_ms.size() / 2];
  double chk = 0.0;
  for (auto v : out) chk += double(v);
  std::printf(
      "{\"variant\":\"%s\",\"isa\":\"%s\",\"dtype\":\"%s\",\"nloc\":%d,"
      "\"fwd_ms\":%.4f,\"bwd_ms\":%.4f,\"tot_ms\":%.4f,\"chk\":%.8f}\n",
      variant, isa, dtype_name, nloc, fmed, bmed, fmed + bmed, chk);
}

int main(int argc, char** argv) {
  const char* variant = argc > 1 ? argv[1] : "opt2";
  const char* isa = argc > 2 ? argv[2] : "sse2";
  run_bench<double>(variant, isa, "fp64", 1536, 138, 100, 15);
  run_bench<float>(variant, isa, "fp32", 1536, 138, 100, 15);
  return 0;
}
