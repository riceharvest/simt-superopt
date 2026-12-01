// Path B: Ultra-Fast L2-Resident SYCL ESIMD `dpas` AVX2 Program Rollout Engine (vocab=256, 7.60 MB slab).
// Enforces 100% grammar-legal 4-token AVX2 tuples (OP, DST, SRC1, SRC2_OR_IMM) directly on GPU during sampling!
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../ir/simt_isa.hpp"
#include "simd_model_io.hpp"

using namespace sycl;
namespace es = sycl::ext::intel::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;

static constexpr int V_SIZE = 256;
static constexpr int D_MOD = 256;
static constexpr int N_HEADS = 8;
static constexpr int N_KV = 2;
static constexpr int D_HEAD = 32;
static constexpr int D_FF = 768;
static constexpr int N_LAYERS = 20;
static constexpr int N_PREFIX_KV = 4;
static constexpr int MAX_PROMPT = 192;
static constexpr int MAX_GEN = 144;
static constexpr int MAX_SEQ = 320;
static constexpr float INV_SQRT_DH = 0.17677669529663688f;

static inline float philox_u01(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1) {
  uint32_t x0 = c0, x1 = c1, x2 = 0x9E3779B9u, x3 = 0xBB67AE85u;
  constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
  for (int r = 0; r < 10; ++r) {
    uint64_t p0 = (uint64_t)M0 * x0, p1 = (uint64_t)M1 * x2;
    uint32_t nx0 = (uint32_t)(p1 >> 32) ^ x1 ^ k0, nx1 = (uint32_t)p1;
    uint32_t nx2 = (uint32_t)(p0 >> 32) ^ x3 ^ k1, nx3 = (uint32_t)p0;
    x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
  return ((float)(x0 >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// Zero-spill ESIMD dpas INT8 GEMM + fused FP32 dequant (+ optional residual add)
template <int K, int N, bool ADD_RES>
static void launch_dpas_gemm(
    queue &q, const int8_t *dA_packed, const float *dActScale,
    const int8_t *dW_vnni, const float *dWScale, float *dOut, int M) {
  constexpr int KB = K / 32;
  constexpr int N_PAIRS = (N / 16) / 2;
  const int NT_M = (M + 7) / 8;
  q.submit([&](handler &h) {
    h.parallel_for(range<2>((size_t)NT_M, (size_t)N_PAIRS), [=](id<2> idx) SYCL_ESIMD_KERNEL {
      const int tm = (int)idx[0], nt0 = (int)idx[1] * 2, nt1 = nt0 + 1;
      es::simd<int32_t, 128> c0(0), c1(0);
      #pragma nounroll
      for (int kb = 0; kb < KB; ++kb) {
        es::simd<int8_t, 256> a; a.copy_from(dA_packed + ((size_t)tm * KB + kb) * 256);
        es::simd<int8_t, 512> b;
        b.copy_from(dW_vnni + ((size_t)nt0 * KB + kb) * 512);
        c0 = ex::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, ex::dpas_argument_type::s8, ex::dpas_argument_type::s8>(c0, b, a);
        b.copy_from(dW_vnni + ((size_t)nt1 * KB + kb) * 512);
        c1 = ex::dpas<8, 8, int32_t, int32_t, int8_t, int8_t, ex::dpas_argument_type::s8, ex::dpas_argument_type::s8>(c1, b, a);
      }
      es::simd<float, 16> ws0, ws1;
      ws0.copy_from(dWScale + nt0 * 16);
      ws1.copy_from(dWScale + nt1 * 16);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        int m = tm * 8 + r;
        if (m < M) {
          float as = dActScale[m];
          es::simd<int32_t, 16> i0 = c0.select<16, 1>(r * 16);
          es::simd<int32_t, 16> i1 = c1.select<16, 1>(r * 16);
          es::simd<float, 16> v0 = es::simd<float, 16>(i0) * (as * ws0);
          es::simd<float, 16> v1 = es::simd<float, 16>(i1) * (as * ws1);
          float *dst0 = dOut + (size_t)m * N + nt0 * 16;
          float *dst1 = dOut + (size_t)m * N + nt1 * 16;
          if constexpr (ADD_RES) {
            es::simd<float, 16> old0, old1; old0.copy_from(dst0); old1.copy_from(dst1);
            v0 += old0; v1 += old1;
          }
          v0.copy_to(dst0); v1.copy_to(dst1);
        }
      }
    });
  });
}

static void launch_rmsnorm_quant_256(queue &q, const float *dX, const float *dNW, float eps, int8_t *dAP, float *dAS, int M) {
  const int Mp = ((M + 7) / 8) * 8;
  q.submit([&](handler &h) {
    h.parallel_for(nd_range<1>((size_t)Mp * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
      int m = (int)it.get_group(0), lane = (int)it.get_local_id(0);
      auto sg = it.get_sub_group();
      int tm = m >> 3, r = m & 7;
      if (m >= M) {
        for (int kb = 0; kb < 8; ++kb) dAP[((size_t)tm * 8 + kb) * 256 + r * 32 + lane] = 0;
        if (lane == 0) dAS[m] = 1.0f;
        return;
      }
      const float *xp = dX + (size_t)m * 256;
      float vals[8], ss = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) { float v = xp[i * 32 + lane]; vals[i] = v; ss += v * v; }
      float inv_rms = 1.0f / sycl::sqrt(reduce_over_group(sg, ss, plus<>()) * (1.0f / 256.0f) + eps);
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) { vals[i] = vals[i] * inv_rms * dNW[i * 32 + lane]; amax = sycl::fmax(amax, sycl::fabs(vals[i])); }
      float sc = sycl::fmax(reduce_over_group(sg, amax, maximum<>()), 1e-8f) / 127.0f;
      if (lane == 0) dAS[m] = sc;
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) dAP[((size_t)tm * 8 + kb) * 256 + r * 32 + lane] = (int8_t)sycl::clamp((int)sycl::rint(vals[kb] / sc), -127, 127);
    });
  });
}

static void launch_quant_256(queue &q, const float *dX, int8_t *dAP, float *dAS, int M) {
  const int Mp = ((M + 7) / 8) * 8;
  q.submit([&](handler &h) {
    h.parallel_for(nd_range<1>((size_t)Mp * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
      int m = (int)it.get_group(0), lane = (int)it.get_local_id(0);
      auto sg = it.get_sub_group();
      int tm = m >> 3, r = m & 7;
      if (m >= M) {
        for (int kb = 0; kb < 8; ++kb) dAP[((size_t)tm * 8 + kb) * 256 + r * 32 + lane] = 0;
        if (lane == 0) dAS[m] = 1.0f;
        return;
      }
      const float *xp = dX + (size_t)m * 256;
      float vals[8], amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) { float v = xp[i * 32 + lane]; vals[i] = v; amax = sycl::fmax(amax, sycl::fabs(v)); }
      float sc = sycl::fmax(reduce_over_group(sg, amax, maximum<>()), 1e-8f) / 127.0f;
      if (lane == 0) dAS[m] = sc;
      #pragma unroll
      for (int kb = 0; kb < 8; ++kb) dAP[((size_t)tm * 8 + kb) * 256 + r * 32 + lane] = (int8_t)sycl::clamp((int)sycl::rint(vals[kb] / sc), -127, 127);
    });
  });
}

static void launch_swiglu_quant_768(queue &q, const float *dGU, int8_t *dAP, float *dAS, int M) {
  const int Mp = ((M + 7) / 8) * 8;
  q.submit([&](handler &h) {
    h.parallel_for(nd_range<1>((size_t)Mp * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
      int m = (int)it.get_group(0), lane = (int)it.get_local_id(0);
      auto sg = it.get_sub_group();
      int tm = m >> 3, r = m & 7;
      if (m >= M) {
        for (int kb = 0; kb < 24; ++kb) dAP[((size_t)tm * 24 + kb) * 256 + r * 32 + lane] = 0;
        if (lane == 0) dAS[m] = 1.0f;
        return;
      }
      const float *gp = dGU + (size_t)m * 1536, *up = gp + 768;
      float vals[24], amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 24; ++i) {
        int idx = i * 32 + lane;
        float g = gp[idx], u = up[idx];
        float v = (g / (1.0f + sycl::exp(-g))) * u;
        vals[i] = v; amax = sycl::fmax(amax, sycl::fabs(v));
      }
      float sc = sycl::fmax(reduce_over_group(sg, amax, maximum<>()), 1e-8f) / 127.0f;
      if (lane == 0) dAS[m] = sc;
      #pragma unroll
      for (int kb = 0; kb < 24; ++kb) dAP[((size_t)tm * 24 + kb) * 256 + r * 32 + lane] = (int8_t)sycl::clamp((int)sycl::rint(vals[kb] / sc), -127, 127);
    });
  });
}

static inline float read_emb_vnni(const int8_t *ev, const float *es_, int tok, int d) {
  int nt = tok >> 4, n = tok & 15, kb = d >> 5, rem = d & 31, dd = rem >> 2, j = rem & 3;
  return (float)ev[(((size_t)nt * 8 + kb) * 8 + dd) * 64 + n * 4 + j] * es_[tok];
}

// Dataflow-SSA grammar-constrained GPU sampling for vocab=256 (1 thread per vocab token -> 100% legal SIMT IR!)
static void launch_sample_simt(
    queue &q, const float *dLogits, int32_t *dNextTok, int32_t *dCurPos,
    uint8_t *dFinished, int32_t *dGenIds, int32_t *dGenLens, int32_t *dActive,
    const int32_t *dSgSize, const uint8_t *dAllowMem, const uint8_t *dAllowFp, const int32_t *dNPool, uint32_t *dWMask,
    int B, int step, int max_new, float temp, uint32_t seed) {
  q.submit([&](handler &h) {
    local_accessor<float, 1> sm_f(256, h);
    local_accessor<int32_t, 1> sm_i(256, h);
    h.parallel_for(nd_range<1>((size_t)B * 256, 256), [=](nd_item<1> it) {
      const int b = (int)it.get_group(0);
      const int tid = (int)it.get_local_id(0);  // vocab ID 0..255!
      if (dFinished[b] != 0) {
        if (tid == 0) dGenIds[(size_t)b * max_new + step] = -1;
        return;
      }
      const int sg_size = dSgSize[b]; const bool allow_mem = dAllowMem[b] != 0; const bool allow_fp = dAllowFp[b] != 0; const int n_pool = dNPool[b];
      const uint32_t wmask = dWMask[b];
      const int slot = step & 3;
      bool allowed = false;
      if (slot == 0) {
        if (step + 4 > max_new) {
          allowed = (tid == simt_ir::TOK_EOS);
        } else {
          int op = tid - simt_ir::TOK_OP_BASE;
          allowed = simt_ir::op_allowed_for_spec(sg_size, allow_mem, allow_fp, op) ||
                    (step >= 4 && tid == simt_ir::TOK_EOS);
        }
      } else if (slot == 1) {
        int op = dGenIds[(size_t)b * max_new + (step - 1)] - simt_ir::TOK_OP_BASE;
        int reg = tid - simt_ir::TOK_REG_BASE;
        if (reg >= 0 && reg < simt_ir::N_REGS_ACTIVE) {
          if (simt_ir::op_reads_dst(op)) {
            allowed = ((wmask >> reg) & 1u) != 0u;
          } else {
            int nxt = simt_ir::lowest_unwritten_reg(wmask);
            allowed = (((wmask >> reg) & 1u) != 0u) || (reg == nxt);
          }
        }
      } else if (slot == 2) {
        int op = dGenIds[(size_t)b * max_new + (step - 2)] - simt_ir::TOK_OP_BASE;
        int d = dGenIds[(size_t)b * max_new + (step - 1)] - simt_ir::TOK_REG_BASE;
        int reg = tid - simt_ir::TOK_REG_BASE;
        if (reg >= 0 && reg < simt_ir::N_REGS_ACTIVE) {
          if (simt_ir::op_ignores_src1(op)) {
            allowed = (reg == 0);
          } else if (op == simt_ir::OP_MOV && sycl::popcount(wmask) > 1) {
            allowed = (((wmask >> reg) & 1u) != 0u) && (reg != d);
          } else {
            allowed = ((wmask >> reg) & 1u) != 0u;
          }
        }
      } else {
        int op = dGenIds[(size_t)b * max_new + (step - 3)] - simt_ir::TOK_OP_BASE;
        if (simt_ir::op_uses_imm(op)) {
          int imm = tid - simt_ir::TOK_IMM_BASE;
          if (op == simt_ir::OP_SHFL_XOR || op == simt_ir::OP_SHFL_UP || op == simt_ir::OP_SHFL_DOWN || op == simt_ir::OP_BCAST) {
            allowed = simt_ir::shfl_imm_allowed(op, sg_size, imm);
          } else {
            allowed = (imm >= 0 && imm < simt_ir::op_imm_bound(op, n_pool));
          }
        } else if (simt_ir::op_ignores_src2(op)) {
          allowed = (tid == simt_ir::TOK_REG_BASE + 0);
        } else {
          int reg = tid - simt_ir::TOK_REG_BASE;
          int a = dGenIds[(size_t)b * max_new + (step - 1)] - simt_ir::TOK_REG_BASE;
          allowed = (reg >= 0 && reg < simt_ir::N_REGS_ACTIVE && (((wmask >> reg) & 1u) != 0u) && (!simt_ir::op_is_commutative(op) || reg <= a));
        }
      }

      float val = allowed ? dLogits[(size_t)b * V_SIZE + tid] : -1e30f;
      sm_f[tid] = val;
      sm_i[tid] = tid;
      it.barrier(access::fence_space::local_space);
      for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sm_f[tid + s] > sm_f[tid]) { sm_f[tid] = sm_f[tid + s]; sm_i[tid] = sm_i[tid + s]; }
        it.barrier(access::fence_space::local_space);
      }
      float gmax = sm_f[0];
      int picked = sm_i[0];

      if (temp > 0.0f) {
        float p = allowed ? sycl::exp((val - gmax) / temp) : 0.0f;
        sm_f[tid] = p;
        it.barrier(access::fence_space::local_space);
        if (tid == 0) {
          float acc = 0.0f;
          for (int k = 0; k < 256; ++k) acc += sm_f[k];
          float u = philox_u01((uint32_t)b, (uint32_t)step, seed, 0xA511E9B3u) * acc;
          float run = 0.0f;
          int ch = picked;
          for (int k = 0; k < 256; ++k) {
            run += sm_f[k];
            if (u < run) { ch = k; break; }
          }
          sm_i[0] = ch;
        }
        it.barrier(access::fence_space::local_space);
        picked = sm_i[0];
      }

      if (tid == 0) {
        dNextTok[b] = picked;
        dGenIds[(size_t)b * max_new + step] = picked;
        dGenLens[b] = step + 1;
        if (picked == simt_ir::TOK_EOS) {
          dFinished[b] = 1;
        } else {
          if (slot == 3) {
            int op = dGenIds[(size_t)b * max_new + (step - 3)] - simt_ir::TOK_OP_BASE;
            int d = dGenIds[(size_t)b * max_new + (step - 2)] - simt_ir::TOK_REG_BASE;
            dWMask[b] = simt_ir::update_wmask(wmask, op, d);
          }
          dCurPos[b] += 1;
          atomic_ref<int32_t, memory_order::relaxed, memory_scope::device, access::address_space::global_space> ac(*dActive);
          ac.fetch_add(1);
        }
      }
    });
  });
}

struct SimdRolloutEngine {
  queue q;
  int max_B = 2048;
  int max_G = 128;
  int prefill_chunk_G = 32;
  simdb70::HostWeights hw;
  int8_t *dInt8Slab = nullptr;
  float *dFp32Slab = nullptr;
  sycl::half *dPromptK = nullptr, *dPromptV = nullptr;
  sycl::half *dGenK = nullptr, *dGenV = nullptr;
  float *dX = nullptr, *dQKV = nullptr, *dV0 = nullptr, *dV0_G = nullptr, *dQOut = nullptr, *dAttn = nullptr, *dGU = nullptr;
  int8_t *dAP = nullptr;
  float *dAS = nullptr, *dXLast_G = nullptr, *dXLast = nullptr, *dLogits = nullptr;
  int32_t *dPIds = nullptr, *dLastPos = nullptr, *dPromptT = nullptr, *dCurPos = nullptr, *dNextTok = nullptr, *dGenIds = nullptr, *dGenLens = nullptr, *dActive = nullptr;
  int32_t *dSgSize = nullptr, *dNPool = nullptr;
  uint8_t *dAllowMem = nullptr, *dAllowFp = nullptr, *dFinished = nullptr;
  uint32_t *dWMask = nullptr;

  SimdRolloutEngine(int mb, int mg = 128) : q(gpu_selector_v, property::queue::in_order{}), max_B(mb), max_G(mg) {
    int max_M = std::max(max_B, prefill_chunk_G * MAX_PROMPT);
    int max_Mp = ((max_M + 15) / 16) * 16;
    size_t pkv = (size_t)N_LAYERS * max_G * N_KV * MAX_PROMPT * D_HEAD;
    size_t gkv = (size_t)N_LAYERS * max_B * N_KV * MAX_GEN * D_HEAD;
    dPromptK = malloc_device<sycl::half>(pkv, q);
    dPromptV = malloc_device<sycl::half>(pkv, q);
    dGenK = malloc_device<sycl::half>(gkv, q);
    dGenV = malloc_device<sycl::half>(gkv, q);
    dX = malloc_device<float>((size_t)max_M * D_MOD, q);
    dQKV = malloc_device<float>((size_t)max_M * 384, q);
    dV0 = malloc_device<float>((size_t)max_B * 64, q);
    dV0_G = malloc_device<float>((size_t)prefill_chunk_G * MAX_PROMPT * 64, q);
    dQOut = malloc_device<float>((size_t)max_M * D_MOD, q);
    dAttn = malloc_device<float>((size_t)max_M * D_MOD, q);
    dGU = malloc_device<float>((size_t)max_M * 1536, q);
    dAP = malloc_device<int8_t>((size_t)max_Mp * D_FF, q);
    dAS = malloc_device<float>(max_Mp, q);
    dXLast_G = malloc_device<float>((size_t)max_G * D_MOD, q);
    dXLast = malloc_device<float>((size_t)max_B * D_MOD, q);
    dLogits = malloc_device<float>((size_t)max_B * V_SIZE, q);
    dPIds = malloc_device<int32_t>((size_t)max_G * MAX_PROMPT, q);
    dLastPos = malloc_device<int32_t>(max_G, q);
    dPromptT = malloc_device<int32_t>(max_B, q);
    dCurPos = malloc_device<int32_t>(max_B, q);
    dNextTok = malloc_device<int32_t>(max_B, q);
    dFinished = malloc_device<uint8_t>(max_B, q);
    dGenIds = malloc_device<int32_t>((size_t)max_B * MAX_GEN, q);
    dGenLens = malloc_device<int32_t>(max_B, q);
    dActive = malloc_device<int32_t>(1, q);
    dSgSize = malloc_device<int32_t>(max_B, q);
    dNPool = malloc_device<int32_t>(max_B, q);
    dAllowMem = malloc_device<uint8_t>(max_B, q);
    dAllowFp = malloc_device<uint8_t>(max_B, q);
    dWMask = malloc_device<uint32_t>(max_B, q);
  }

  ~SimdRolloutEngine() {
    if (dInt8Slab) free(dInt8Slab, q); if (dFp32Slab) free(dFp32Slab, q);
    free(dPromptK, q); free(dPromptV, q); free(dGenK, q); free(dGenV, q);
    free(dX, q); free(dQKV, q); free(dV0, q); free(dV0_G, q); free(dQOut, q); free(dAttn, q); free(dGU, q);
    free(dAP, q); free(dAS, q); free(dXLast_G, q); free(dXLast, q); free(dLogits, q);
    free(dPIds, q); free(dLastPos, q); free(dPromptT, q); free(dCurPos, q); free(dNextTok, q);
    free(dFinished, q); free(dGenIds, q); free(dGenLens, q); free(dActive, q);
    free(dSgSize, q); free(dNPool, q); free(dAllowMem, q); free(dAllowFp, q); free(dWMask, q);
  }

  void load_weights(const std::string &path) {
    hw = simdb70::load_model_int8(path);
    if (!dInt8Slab) dInt8Slab = malloc_device<int8_t>(hw.int8_slab.size(), q);
    if (!dFp32Slab) dFp32Slab = malloc_device<float>(hw.fp32_slab.size(), q);
    q.memcpy(dInt8Slab, hw.int8_slab.data(), hw.int8_slab.size());
    q.memcpy(dFp32Slab, hw.fp32_slab.data(), hw.fp32_slab.size() * sizeof(float));
    q.wait();
  }

  void prefill_group_chunk(const int32_t *gIds, const int32_t *gLens, int g0, int gc, int max_L) {
    const int T = N_PREFIX_KV + max_L, M = gc * T;
    const float eps = hw.hdr.eps;
    const size_t plstride = (size_t)max_G * N_KV * MAX_PROMPT * D_HEAD;
    const size_t goff = (size_t)g0 * N_KV * MAX_PROMPT * D_HEAD;
    std::vector<int32_t> lp(gc);
    for (int i = 0; i < gc; ++i) lp[i] = N_PREFIX_KV + gLens[g0 + i] - 1;
    q.memcpy(dPIds, gIds + (size_t)g0 * max_L, (size_t)gc * max_L * 4);
    q.memcpy(dLastPos + g0, lp.data(), (size_t)gc * 4).wait();

    {
      const int32_t *ids = dPIds; const int8_t *ev = dInt8Slab + hw.off_emb_vnni;
      const float *es_ = dFp32Slab + hw.off_emb_scale, *regs = dFp32Slab + hw.off_registers;
      float *xo = dX;
      q.submit([&](handler &h) {
        h.parallel_for(range<1>((size_t)gc * T * D_MOD), [=](id<1> idx) {
          size_t g = idx[0]; int d = (int)(g & 255u); size_t bt = g >> 8; int t = (int)(bt % T), b = (int)(bt / T);
          xo[g] = (t < N_PREFIX_KV) ? regs[t * D_MOD + d] : read_emb_vnni(ev, es_, ids[b * max_L + (t - N_PREFIX_KV)], d);
        });
      });
    }

    for (int li = 0; li < N_LAYERS; ++li) {
      int bi = (hw.hdr.n_blocks == 20) ? li : (li >> 1);
      sycl::half *kL = dPromptK + li * plstride + goff;
      sycl::half *vL = dPromptV + li * plstride + goff;
      launch_rmsnorm_quant_256(q, dX, dFp32Slab + hw.off_attn_norm[bi], eps, dAP, dAS, M);
      launch_dpas_gemm<256, 384, false>(q, dAP, dAS, dInt8Slab + hw.off_qkv_vnni[bi], dFp32Slab + hw.off_qkv_scale[bi], dQKV, M);
      {
        const float *qkv = dQKV, *vrg = dFp32Slab + hw.off_vr_gate;
        const float *qn = dFp32Slab + hw.off_q_norm[bi], *kn = dFp32Slab + hw.off_k_norm[bi];
        const float *rc = dFp32Slab + hw.off_rope_cos, *rs = dFp32Slab + hw.off_rope_sin;
        float *v0 = dV0_G, *qo = dQOut;
        q.submit([&](handler &h) {
          h.parallel_for(nd_range<1>((size_t)M * 10 * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            int wg = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            auto sg = it.get_sub_group();
            int m = wg / 10, head = wg % 10, b = m / T, t = m % T;
            const float *row = qkv + (size_t)m * 384;
            if (head < 8) {
              float v = row[head * 32 + lane];
              v = v / sycl::sqrt(reduce_over_group(sg, v * v, plus<>()) * (1.0f / 32.0f) + eps) * qn[lane];
              float p = permute_group_by_xor(sg, v, 1); int pair = lane >> 1;
              qo[((size_t)m * 8 + head) * 32 + lane] = (lane & 1) ? (p * rs[t * 16 + pair] + v * rc[t * 16 + pair]) : (v * rc[t * 16 + pair] - p * rs[t * 16 + pair]);
            } else {
              int kh = head - 8;
              float kv_ = row[256 + kh * 32 + lane];
              kv_ = kv_ / sycl::sqrt(reduce_over_group(sg, kv_ * kv_, plus<>()) * (1.0f / 32.0f) + eps) * kn[lane];
              float p = permute_group_by_xor(sg, kv_, 1); int pair = lane >> 1;
              float ko = (lane & 1) ? (p * rs[t * 16 + pair] + kv_ * rc[t * 16 + pair]) : (kv_ * rc[t * 16 + pair] - p * rs[t * 16 + pair]);
              float vv = row[320 + kh * 32 + lane];
              size_t vi = (size_t)m * 64 + kh * 32 + lane;
              if (li == 0) v0[vi] = vv; else { float g = vrg[(li - 1) * 64 + kh * 32 + lane]; vv = (1.0f - g) * vv + g * v0[vi]; }
              size_t ci = (((size_t)b * N_KV + kh) * MAX_PROMPT + t) * 32 + lane;
              kL[ci] = (sycl::half)ko; vL[ci] = (sycl::half)vv;
            }
          });
        });
      }
      {
        const float *qo = dQOut; float *ao = dAttn;
        q.submit([&](handler &h) {
          h.parallel_for(nd_range<1>((size_t)M * 8 * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            int wg = (int)it.get_group(0), lane = (int)it.get_local_id(0);
            auto sg = it.get_sub_group();
            int m = wg >> 3, head = wg & 7, b = m / T, tq = m % T, kh = head >> 2;
            float qv = qo[((size_t)m * 8 + head) * 32 + lane];
            const sycl::half *kb = kL + ((size_t)b * N_KV + kh) * MAX_PROMPT * 32;
            const sycl::half *vb = vL + ((size_t)b * N_KV + kh) * MAX_PROMPT * 32;
            float mi = -1e30f, li_ = 0.0f, acc = 0.0f;
            for (int t = 0; t <= tq; ++t) {
              float dot = reduce_over_group(sg, qv * (float)kb[(size_t)t * 32 + lane], plus<>()) * INV_SQRT_DH;
              float mn = sycl::fmax(mi, dot);
              float a = sycl::exp(mi - mn), b_ = sycl::exp(dot - mn);
              acc = acc * a + b_ * (float)vb[(size_t)t * 32 + lane]; li_ = li_ * a + b_; mi = mn;
            }
            ao[(size_t)m * 256 + head * 32 + lane] = acc / li_;
          });
        });
      }
      launch_quant_256(q, dAttn, dAP, dAS, M);
      launch_dpas_gemm<256, 256, true>(q, dAP, dAS, dInt8Slab + hw.off_o_vnni[bi], dFp32Slab + hw.off_o_scale[bi], dX, M);
      launch_rmsnorm_quant_256(q, dX, dFp32Slab + hw.off_mlp_norm[bi], eps, dAP, dAS, M);
      launch_dpas_gemm<256, 1536, false>(q, dAP, dAS, dInt8Slab + hw.off_gu_vnni[bi], dFp32Slab + hw.off_gu_scale[bi], dGU, M);
      launch_swiglu_quant_768(q, dGU, dAP, dAS, M);
      launch_dpas_gemm<768, 256, true>(q, dAP, dAS, dInt8Slab + hw.off_d_vnni[bi], dFp32Slab + hw.off_d_scale[bi], dX, M);
    }

    {
      const float *xi = dX; const int32_t *lp_ = dLastPos + g0; float *xo = dXLast_G + (size_t)g0 * D_MOD;
      q.submit([&](handler &h) {
        h.parallel_for(range<1>((size_t)gc * D_MOD), [=](id<1> idx) {
          size_t g = idx[0]; int d = (int)(g & 255u), b = (int)(g >> 8);
          xo[g] = xi[((size_t)b * T + lp_[b]) * D_MOD + d];
        });
      });
    }
  }

  void run_rollouts(const int32_t *gIds, const int32_t *gLens, const int32_t *gSg, const int32_t *gNIn,
                    const uint8_t *gMem, const uint8_t *gFp, const int32_t *gNPool,
                    int B, int G, int max_L, int max_new, float temp, uint32_t seed,
                    std::vector<int32_t> &outLens, std::vector<int32_t> &outIds, double &ms, int64_t &tot_toks) {
    auto t0 = std::chrono::steady_clock::now();
    const int group_size = B / G;
    std::vector<int32_t> init_pos(B), b_pt(B), b_sg(B), b_np(B);
    std::vector<uint8_t> b_mem(B), b_fp(B);
    std::vector<uint32_t> init_wmask(B);
    for (int g = 0; g < G; ++g) {
      int plen = gLens[g];
      int sep = -1;
      for (int p = plen - 1; p >= 0; --p) {
        if (gIds[(size_t)g * max_L + p] == simt_ir::TOK_SEP) { sep = p; break; }
      }
      uint32_t wm = (gNIn[g] >= 32) ? 0xFFFFFFFFu : ((1u << gNIn[g]) - 1u);
      for (int p = sep + 1; p + 3 < plen; p += 4) {
        int op = gIds[(size_t)g * max_L + p] - simt_ir::TOK_OP_BASE;
        int d = gIds[(size_t)g * max_L + p + 1] - simt_ir::TOK_REG_BASE;
        wm = simt_ir::update_wmask(wm, op, d);
      }
      for (int k = 0; k < group_size; ++k) {
        int b = g * group_size + k;
        b_pt[b] = N_PREFIX_KV + plen;
        init_pos[b] = N_PREFIX_KV + plen;
        b_sg[b] = gSg[g];
        b_mem[b] = gMem[g];
        b_fp[b] = gFp[g];
        b_np[b] = gNPool[g];
        init_wmask[b] = wm;
      }
    }
    q.memcpy(dPromptT, b_pt.data(), (size_t)B * 4);
    q.memcpy(dCurPos, init_pos.data(), (size_t)B * 4);
    q.memcpy(dSgSize, b_sg.data(), (size_t)B * 4);
    q.memcpy(dAllowMem, b_mem.data(), (size_t)B);
    q.memcpy(dAllowFp, b_fp.data(), (size_t)B);
    q.memcpy(dNPool, b_np.data(), (size_t)B * 4);
    q.memcpy(dWMask, init_wmask.data(), (size_t)B * 4);
    q.memset(dFinished, 0, (size_t)B);
    q.memset(dGenLens, 0, (size_t)B * 4);
    q.wait();

    for (int g0 = 0; g0 < G; g0 += prefill_chunk_G)
      prefill_group_chunk(gIds, gLens, g0, std::min(prefill_chunk_G, G - g0), max_L);

    {
      const float *xg = dXLast_G; float *xb = dXLast;
      q.submit([&](handler &h) {
        h.parallel_for(range<1>((size_t)B * D_MOD), [=](id<1> idx) {
          size_t i = idx[0]; int d = (int)(i & 255u), b = (int)(i >> 8), g = b / group_size;
          xb[i] = xg[(size_t)g * D_MOD + d];
        });
      });
    }

    const float eps = hw.hdr.eps;
    launch_rmsnorm_quant_256(q, dXLast, dFp32Slab + hw.off_final_norm, eps, dAP, dAS, B);
    launch_dpas_gemm<256, 256, false>(q, dAP, dAS, dInt8Slab + hw.off_emb_vnni, dFp32Slab + hw.off_emb_scale, dLogits, B);
    q.memset(dActive, 0, 4);
    launch_sample_simt(q, dLogits, dNextTok, dCurPos, dFinished, dGenIds, dGenLens, dActive, dSgSize, dAllowMem, dAllowFp, dNPool, dWMask, B, 0, max_new, temp, seed);
    q.memcpy(dCurPos, init_pos.data(), (size_t)B * 4).wait();

    const size_t plstride = (size_t)max_G * N_KV * MAX_PROMPT * D_HEAD;
    const size_t glstride = (size_t)max_B * N_KV * MAX_GEN * D_HEAD;
    for (int step = 1; step < max_new; ++step) {
      if (step % 8 == 0) {
        int32_t act = 0;
        q.memcpy(&act, dActive, 4).wait();
        if (act == 0) break;
      }
      q.memset(dActive, 0, 4);
      {
        const int32_t *nt = dNextTok; const int8_t *ev = dInt8Slab + hw.off_emb_vnni; const float *es_ = dFp32Slab + hw.off_emb_scale; float *xo = dX;
        q.submit([&](handler &h) {
          h.parallel_for(range<1>((size_t)B * D_MOD), [=](id<1> idx) {
            size_t g = idx[0]; xo[g] = read_emb_vnni(ev, es_, nt[g >> 8], (int)(g & 255u));
          });
        });
      }
      const int gen_idx = step - 1;
      for (int li = 0; li < N_LAYERS; ++li) {
        int bi = (hw.hdr.n_blocks == 20) ? li : (li >> 1);
        const sycl::half *pkL = dPromptK + li * plstride, *pvL = dPromptV + li * plstride;
        sycl::half *gkL = dGenK + li * glstride, *gvL = dGenV + li * glstride;
        launch_rmsnorm_quant_256(q, dX, dFp32Slab + hw.off_attn_norm[bi], eps, dAP, dAS, B);
        launch_dpas_gemm<256, 384, false>(q, dAP, dAS, dInt8Slab + hw.off_qkv_vnni[bi], dFp32Slab + hw.off_qkv_scale[bi], dQKV, B);
        {
          const float *qkv = dQKV, *vrg = dFp32Slab + hw.off_vr_gate;
          const float *qn = dFp32Slab + hw.off_q_norm[bi], *kn = dFp32Slab + hw.off_k_norm[bi];
          const float *rc = dFp32Slab + hw.off_rope_cos, *rs = dFp32Slab + hw.off_rope_sin;
          const int32_t *dp = dCurPos; float *v0 = dV0, *qo = dQOut;
          q.submit([&](handler &h) {
            h.parallel_for(nd_range<1>((size_t)B * 10 * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
              int wg = (int)it.get_group(0), lane = (int)it.get_local_id(0);
              auto sg = it.get_sub_group();
              int b = wg / 10, head = wg % 10; int pos = dp[b]; if (pos >= MAX_SEQ) pos = MAX_SEQ - 1;
              const float *row = qkv + (size_t)b * 384;
              if (head < 8) {
                float v = row[head * 32 + lane];
                v = v / sycl::sqrt(reduce_over_group(sg, v * v, plus<>()) * (1.0f / 32.0f) + eps) * qn[lane];
                float p = permute_group_by_xor(sg, v, 1); int pair = lane >> 1;
                qo[((size_t)b * 8 + head) * 32 + lane] = (lane & 1) ? (p * rs[pos * 16 + pair] + v * rc[pos * 16 + pair]) : (v * rc[pos * 16 + pair] - p * rs[pos * 16 + pair]);
              } else {
                int kh = head - 8;
                float kv_ = row[256 + kh * 32 + lane];
                kv_ = kv_ / sycl::sqrt(reduce_over_group(sg, kv_ * kv_, plus<>()) * (1.0f / 32.0f) + eps) * kn[lane];
                float p = permute_group_by_xor(sg, kv_, 1); int pair = lane >> 1;
                float ko = (lane & 1) ? (p * rs[pos * 16 + pair] + kv_ * rc[pos * 16 + pair]) : (kv_ * rc[pos * 16 + pair] - p * rs[pos * 16 + pair]);
                float vv = row[320 + kh * 32 + lane];
                size_t vi = (size_t)b * 64 + kh * 32 + lane;
                if (li == 0) v0[vi] = vv; else { float g = vrg[(li - 1) * 64 + kh * 32 + lane]; vv = (1.0f - g) * vv + g * v0[vi]; }
                size_t ci = (((size_t)b * N_KV + kh) * MAX_GEN + gen_idx) * 32 + lane;
                gkL[ci] = (sycl::half)ko; gvL[ci] = (sycl::half)vv;
              }
            });
          });
        }
        {
          const float *qo = dQOut; const int32_t *pt = dPromptT; float *ao = dAttn;
          q.submit([&](handler &h) {
            h.parallel_for(nd_range<1>((size_t)B * 8 * 32, 32), [=](nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
              int wg = (int)it.get_group(0), lane = (int)it.get_local_id(0);
              auto sg = it.get_sub_group();
              int b = wg >> 3, head = wg & 7, kh = head >> 2, g = b / group_size;
              int plen_t = pt[b];
              float qv = qo[((size_t)b * 8 + head) * 32 + lane];
              const sycl::half *pkb = pkL + ((size_t)g * N_KV + kh) * MAX_PROMPT * 32;
              const sycl::half *pvb = pvL + ((size_t)g * N_KV + kh) * MAX_PROMPT * 32;
              const sycl::half *gkb = gkL + ((size_t)b * N_KV + kh) * MAX_GEN * 32;
              const sycl::half *gvb = gvL + ((size_t)b * N_KV + kh) * MAX_GEN * 32;
              float mi = -1e30f, li_ = 0.0f, acc = 0.0f;
              for (int t = 0; t < plen_t; ++t) {
                float dot = reduce_over_group(sg, qv * (float)pkb[(size_t)t * 32 + lane], plus<>()) * INV_SQRT_DH;
                float mn = sycl::fmax(mi, dot);
                float a = sycl::exp(mi - mn), b_ = sycl::exp(dot - mn);
                acc = acc * a + b_ * (float)pvb[(size_t)t * 32 + lane]; li_ = li_ * a + b_; mi = mn;
              }
              for (int s = 0; s <= gen_idx; ++s) {
                float dot = reduce_over_group(sg, qv * (float)gkb[(size_t)s * 32 + lane], plus<>()) * INV_SQRT_DH;
                float mn = sycl::fmax(mi, dot);
                float a = sycl::exp(mi - mn), b_ = sycl::exp(dot - mn);
                acc = acc * a + b_ * (float)gvb[(size_t)s * 32 + lane]; li_ = li_ * a + b_; mi = mn;
              }
              ao[(size_t)b * 256 + head * 32 + lane] = acc / li_;
            });
          });
        }
        launch_quant_256(q, dAttn, dAP, dAS, B);
        launch_dpas_gemm<256, 256, true>(q, dAP, dAS, dInt8Slab + hw.off_o_vnni[bi], dFp32Slab + hw.off_o_scale[bi], dX, B);
        launch_rmsnorm_quant_256(q, dX, dFp32Slab + hw.off_mlp_norm[bi], eps, dAP, dAS, B);
        launch_dpas_gemm<256, 1536, false>(q, dAP, dAS, dInt8Slab + hw.off_gu_vnni[bi], dFp32Slab + hw.off_gu_scale[bi], dGU, B);
        launch_swiglu_quant_768(q, dGU, dAP, dAS, B);
        launch_dpas_gemm<768, 256, true>(q, dAP, dAS, dInt8Slab + hw.off_d_vnni[bi], dFp32Slab + hw.off_d_scale[bi], dX, B);
      }
      launch_rmsnorm_quant_256(q, dX, dFp32Slab + hw.off_final_norm, eps, dAP, dAS, B);
      launch_dpas_gemm<256, 256, false>(q, dAP, dAS, dInt8Slab + hw.off_emb_vnni, dFp32Slab + hw.off_emb_scale, dLogits, B);
      launch_sample_simt(q, dLogits, dNextTok, dCurPos, dFinished, dGenIds, dGenLens, dActive, dSgSize, dAllowMem, dAllowFp, dNPool, dWMask, B, step, max_new, temp, seed);
    }

    outLens.resize(B); outIds.resize((size_t)B * max_new);
    q.memcpy(outLens.data(), dGenLens, (size_t)B * 4);
    q.memcpy(outIds.data(), dGenIds, (size_t)B * max_new * 4);
    q.wait();
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    tot_toks = 0; for (int i = 0; i < B; ++i) tot_toks += outLens[i];
  }
};

int main(int argc, char **argv) {
  if (argc < 3 || std::string(argv[1]) != "--server") {
    std::fprintf(stderr, "Usage: %s --server <model_int8.bin> [max_B]\n", argv[0]);
    return 1;
  }
  int max_B = argc > 3 ? std::atoi(argv[3]) : 2048;
  SimdRolloutEngine eng(max_B, 256);
  eng.load_weights(argv[2]);
  std::printf("READY max_B=%d int8_slab=%zu\n", max_B, eng.hw.int8_slab.size());
  std::fflush(stdout);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string cmd; iss >> cmd;
    if (cmd == "QUIT") { std::printf("BYE\n"); std::fflush(stdout); break; }
    else if (cmd == "LOAD") {
      std::string p; std::getline(iss >> std::ws, p);
      auto t0 = std::chrono::steady_clock::now();
      eng.load_weights(p);
      double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("OK %.2f\n", ms); std::fflush(stdout);
    } else if (cmd == "ROLLOUT") {
      int max_new = 96; float temp = 1.0f; uint32_t seed = 42;
      std::string in_p, out_p;
      iss >> max_new >> temp >> seed >> in_p >> out_p;
      std::ifstream inf(in_p, std::ios::binary);
      int32_t B = 0, G = 0, max_L = 0;
      inf.read((char *)&B, 4); inf.read((char *)&G, 4); inf.read((char *)&max_L, 4);
      if (G <= 0 || G > eng.max_G || B <= 0 || B > eng.max_B || (B % G) != 0) {
        std::printf("ERR bounds B=%d G=%d\n", B, G); std::fflush(stdout); continue;
      }
      std::vector<int32_t> glens(G), gsg(G), gnin(G), gnpool(G), gids((size_t)G * max_L);
      std::vector<uint8_t> gmem(G), gfp(G);
      inf.read((char *)glens.data(), (std::streamsize)G * 4);
      inf.read((char *)gsg.data(), (std::streamsize)G * 4);
      inf.read((char *)gnin.data(), (std::streamsize)G * 4);
      inf.read((char *)gmem.data(), (std::streamsize)G);
      inf.read((char *)gfp.data(), (std::streamsize)G);
      inf.read((char *)gnpool.data(), (std::streamsize)G * 4);
      inf.read((char *)gids.data(), (std::streamsize)G * max_L * 4);
      std::vector<int32_t> olens, oids;
      double ms = 0; int64_t toks = 0;
      eng.run_rollouts(gids.data(), glens.data(), gsg.data(), gnin.data(), gmem.data(), gfp.data(), gnpool.data(),
                       B, G, max_L, max_new, temp, seed, olens, oids, ms, toks);
      std::ofstream of(out_p, std::ios::binary);
      of.write((char *)&B, 4); of.write((char *)&max_new, 4);
      of.write((char *)olens.data(), (std::streamsize)B * 4);
      of.write((char *)oids.data(), (std::streamsize)B * max_new * 4);
      std::printf("OK %.3f %lld\n", ms, (long long)toks); std::fflush(stdout);
    } else {
      std::printf("ERR %s\n", cmd.c_str()); std::fflush(stdout);
    }
  }
  return 0;
}
