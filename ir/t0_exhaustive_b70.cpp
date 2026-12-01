// Dual-mode (strict CPU IEEE-754 OR B70 SYCL -O3) 2^32 exhaustive unary verifier.
// Compile CPU: g++ -O3 -std=c++20 -fopenmp -fno-fast-math -ffp-contract=off -DMODE_CPU -DCAND_HEADER=\"...\" t0_exhaustive_b70.cpp -o ...
// Compile GPU: icpx -fsycl -O3 -std=c++20 -fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg-g31-a0" -DMODE_GPU -DCAND_HEADER=\"...\" t0_exhaustive_b70.cpp -o ...
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef MODE_GPU
#include <sycl/sycl.hpp>
#else
#include <omp.h>
#endif

#ifndef SPEC_ID
#define SPEC_ID 0
#endif

#ifdef CAND_HEADER
#include CAND_HEADER
#else
inline uint32_t cand_fn(uint32_t x) { return x; }
#endif

// Exact upstream specs
inline uint32_t spec_mxfp4_e2m1_bf16(uint32_t x_bits) {
  float x = std::bit_cast<float>(x_bits);
  const float b[7] = {
      0.25f + 0x1p-10f, 0.75f - 0x1p-9f, 1.25f + 0x1p-8f, 1.75f - 0x1p-8f,
      2.5f + 0x1p-7f,   3.5f - 0x1p-7f,  5.0f + 0x1p-6f};
  uint32_t sign = (x < 0.0f) ? 0x8u : 0x0u;
  float a = (x < 0.0f) ? -x : x;
  uint32_t code = (a > b[0]) + (a >= b[1]) + (a > b[2]) + (a >= b[3]) +
                  (a > b[4]) + (a >= b[5]) + (a > b[6]);
  return code | sign;
}

inline uint32_t spec_deepseek_encode_fp4(uint32_t x_bits) {
  float x = std::bit_cast<float>(x_bits);
  uint32_t sign = (x < 0.0f) ? 0x8u : 0x0u;
  float a = (x < 0.0f) ? -x : x;
  uint32_t code = (a > 0.25f) + (a > 0.75f) + (a > 1.25f) + (a > 1.75f) +
                  (a > 2.5f) + (a > 3.5f) + (a > 5.0f);
  return code | sign;
}

inline uint32_t spec_fp8_e4m3fn_clamped(uint32_t x_bits) {
  constexpr uint32_t fp8_max = 1087u << 20;
  constexpr uint32_t denorm_mask = 141u << 23;
  uint32_t sign = x_bits & 0x80000000u;
  uint32_t f_bits = x_bits ^ sign;
  uint8_t result = 0u;
  if (f_bits >= fp8_max) {
    result = (f_bits > 0x7F800000u) ? 0x7Fu : 0x7Eu;
  } else if (f_bits < (121u << 23)) {
    float s = std::bit_cast<float>(f_bits) + std::bit_cast<float>(denorm_mask);
    result = static_cast<uint8_t>(std::bit_cast<uint32_t>(s) - denorm_mask);
  } else {
    uint8_t mant_odd = static_cast<uint8_t>((f_bits >> 20) & 1u);
    f_bits += (static_cast<uint32_t>(7 - 127) << 23) + 0x7FFFFu + mant_odd;
    result = static_cast<uint8_t>(f_bits >> 20);
    if (result == 0x7Fu) result = 0x7Eu;
  }
  return static_cast<uint32_t>(result) | (sign >> 24);
}

inline uint32_t spec_fp8_e5m2_clamped(uint32_t x_bits) {
  constexpr uint32_t fp32_inf = 255u << 23;
  constexpr uint32_t fp8_max = 143u << 23;
  constexpr uint32_t denorm_mask = 134u << 23;
  uint32_t sign = x_bits & 0x80000000u;
  uint32_t f_bits = x_bits ^ sign;
  uint8_t result = 0u;
  if (f_bits >= fp8_max) {
    result = (f_bits > fp32_inf) ? 0x7Fu : 0x7Cu;
  } else if (f_bits < (113u << 23)) {
    float s = std::bit_cast<float>(f_bits) + std::bit_cast<float>(denorm_mask);
    result = static_cast<uint8_t>(std::bit_cast<uint32_t>(s) - denorm_mask);
  } else {
    uint32_t mant_odd = (f_bits >> 21) & 1u;
    f_bits += (static_cast<uint32_t>(15 - 127) << 23) + 0xFFFFFu + mant_odd;
    result = static_cast<uint8_t>(f_bits >> 21);
  }
  return static_cast<uint32_t>(result) | (sign >> 24);
}

inline bool domain_ok(uint32_t x_bits) {
  if constexpr (SPEC_ID == 0 || SPEC_ID == 1) {
    // Finite floats (non-NaN, non-Inf)
    return (x_bits & 0x7F800000u) != 0x7F800000u;
  } else if constexpr (SPEC_ID == 2) {
    // |x| <= 448.0f
    return (x_bits & 0x7FFFFFFFu) <= 0x43E00000u;
  } else if constexpr (SPEC_ID == 3) {
    // |x| <= 57344.0f
    return (x_bits & 0x7FFFFFFFu) <= 0x47600000u;
  } else if constexpr (SPEC_ID == 4 || SPEC_ID == 5) {
    // Non-negative finite floats (magnitude-only FP4)
    return (x_bits < 0x7F800000u);
  } else if constexpr (SPEC_ID == 6) {
    // Non-negative |x| <= 448.0f (magnitude-only FP8 e4m3fn)
    return (x_bits <= 0x43E00000u);
  }
  return true;
}

inline uint32_t eval_spec(uint32_t x_bits) {
  if constexpr (SPEC_ID == 0) return spec_mxfp4_e2m1_bf16(x_bits);
  if constexpr (SPEC_ID == 1) return spec_deepseek_encode_fp4(x_bits);
  if constexpr (SPEC_ID == 2) return spec_fp8_e4m3fn_clamped(x_bits);
  if constexpr (SPEC_ID == 3) return spec_fp8_e5m2_clamped(x_bits);
  if constexpr (SPEC_ID == 4) return spec_mxfp4_e2m1_bf16(x_bits) & 0x7u;
  if constexpr (SPEC_ID == 5) return spec_deepseek_encode_fp4(x_bits) & 0x7u;
  if constexpr (SPEC_ID == 6) return spec_fp8_e4m3fn_clamped(x_bits) & 0x7Fu;
  return 0u;
}

struct CounterEx {
  uint32_t x, exp, got;
};

int main() {
  uint64_t total_err = 0;
  CounterEx ce[8]{};
  uint32_t ce_n = 0;

#ifdef MODE_GPU
  sycl::queue q(sycl::gpu_selector_v);
  uint64_t* d_err = sycl::malloc_shared<uint64_t>(1, q);
  uint32_t* d_ce_n = sycl::malloc_shared<uint32_t>(1, q);
  CounterEx* d_ce = sycl::malloc_shared<CounterEx>(8, q);
  *d_err = 0;
  *d_ce_n = 0;

  constexpr uint64_t TOTAL = 1ULL << 32;
  constexpr uint32_t VEC = 64;
  constexpr uint64_t ITEMS = TOTAL / VEC;
  q.parallel_for(sycl::range<1>(ITEMS), [=](sycl::id<1> idx) {
    uint64_t base = idx[0] * VEC;
    for (uint32_t k = 0; k < VEC; ++k) {
      uint32_t x = static_cast<uint32_t>(base + k);
      if (!domain_ok(x)) continue;
      uint32_t e = eval_spec(x);
      uint32_t g = cand_fn(x);
      if (e != g) {
        sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ae(*d_err);
        ae.fetch_add(1);
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ac(*d_ce_n);
        uint32_t slot = ac.fetch_add(1);
        if (slot < 8) d_ce[slot] = {x, e, g};
      }
    }
  }).wait();
  total_err = *d_err;
  ce_n = std::min<uint32_t>(*d_ce_n, 8);
  for (uint32_t i = 0; i < ce_n; ++i) ce[i] = d_ce[i];
  sycl::free(d_err, q);
  sycl::free(d_ce_n, q);
  sycl::free(d_ce, q);
#else
#pragma omp parallel
  {
    uint64_t local_err = 0;
    CounterEx local_ce[8];
    uint32_t local_n = 0;
#pragma omp for schedule(static)
    for (uint64_t base = 0; base < (1ULL << 32); base += 65536ULL) {
      for (uint32_t k = 0; k < 65536u; ++k) {
        uint32_t x = static_cast<uint32_t>(base + k);
        if (!domain_ok(x)) continue;
        uint32_t e = eval_spec(x);
        uint32_t g = cand_fn(x);
        if (e != g) {
          ++local_err;
          if (local_n < 8) local_ce[local_n++] = {x, e, g};
        }
      }
    }
#pragma omp critical
    {
      total_err += local_err;
      for (uint32_t i = 0; i < local_n && ce_n < 8; ++i) ce[ce_n++] = local_ce[i];
    }
  }
#endif

  std::printf("{\"mismatches\": %llu, \"counterexamples\": [", static_cast<unsigned long long>(total_err));
  for (uint32_t i = 0; i < ce_n; ++i) {
    std::printf("%s{\"x\": \"0x%08x\", \"exp\": %u, \"got\": %u}", i ? ", " : "", ce[i].x, ce[i].exp, ce[i].got);
  }
  std::printf("]}\n");
  return total_err == 0 ? 0 : 1;
}
