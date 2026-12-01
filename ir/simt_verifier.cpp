#include "simt_isa.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <vector>

using namespace simt_ir;

namespace {

inline float u2f(uint32_t u) { return std::bit_cast<float>(u); }
inline uint32_t f2u(float f) { return std::bit_cast<uint32_t>(f); }

inline uint16_t f32_to_f16_rne(float x) {
  uint32_t f = f2u(x);
  uint32_t sign = (f >> 16) & 0x8000u;
  uint32_t abs_f = f & 0x7FFFFFFFu;
  if (abs_f >= 0x7F800000u) {
    if (abs_f == 0x7F800000u) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | 0x7E00u | ((abs_f >> 13) & 0x03FFu));
  }
  if (abs_f >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u);
  if (abs_f < 0x38800000u) {
    if (abs_f < 0x33000000u) return static_cast<uint16_t>(sign);
    uint32_t exp = abs_f >> 23;
    uint32_t mant = (abs_f & 0x007FFFFFu) | 0x00800000u;
    int shift = 126 - static_cast<int>(exp);
    uint32_t res = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (res & 1u))) res++;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t res = (((abs_f >> 23) - 112u) << 10) | ((abs_f >> 13) & 0x03FFu);
  uint32_t rem = abs_f & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) res++;
  return static_cast<uint16_t>(sign | res);
}

inline float f16_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  if (exp == 0) {
    if (mant == 0) return u2f(sign);
    exp = 1;
    while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
    mant &= 0x03FFu;
    return u2f(sign | ((exp + 112u) << 23) | (mant << 13));
  }
  if (exp == 31) {
    return (mant == 0) ? u2f(sign | 0x7F800000u) : u2f(sign | 0x7FC00000u | (mant << 13));
  }
  return u2f(sign | ((exp + 112u) << 23) | (mant << 13));
}

inline uint16_t f32_to_bf16_rne(uint32_t u) {
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounded = u + 0x7FFFu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
}

inline uint32_t cvt_f32_i32_sat(float x) {
  if (std::isnan(x)) return 0u;
  if (x <= -2147483648.0f) return 0x80000000u;
  if (x >= 2147483520.0f) return 0x7FFFFFFFu;
  return static_cast<uint32_t>(static_cast<int32_t>(x));
}

inline uint32_t f32_to_ord(uint32_t u) {
  uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u;
  return u ^ mask;
}

inline uint32_t ord_to_f32(uint32_t u) {
  uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
  return u ^ mask;
}

struct Inst {
  int op, d, a, b;
};

inline int decode_progs(const int32_t* toks, int len, int n_pool, Inst* out) {
  int n = std::min(len / 4, MAX_EVAL_INST);
  for (int i = 0; i < n; ++i) {
    int op = toks[i * 4 + 0] - TOK_OP_BASE;
    int d = toks[i * 4 + 1] - TOK_REG_BASE;
    int a = toks[i * 4 + 2] - TOK_REG_BASE;
    int b_raw = toks[i * 4 + 3];
    int b = op_uses_imm(op) ? (b_raw - TOK_IMM_BASE) : (b_raw - TOK_REG_BASE);
    if (op < 0 || op >= NUM_OPS || d < 0 || d >= N_REGS || a < 0 || a >= N_REGS) return -1;
    if (op_uses_imm(op)) {
      int bound = op_imm_bound(op, n_pool);
      if (bound <= 0) return -1;
      if (b < 0 || b >= bound) b = ((b % bound) + bound) % bound;
    } else {
      if (b < 0 || b >= N_REGS) return -1;
    }
    out[i] = {op, d, a, b};
  }
  return n;
}

inline void exec_lane_op(const Inst& in, uint32_t* r, uint32_t* rcb, const uint32_t* rc,
                         const uint32_t* pool, int n_pool, int lane) {
  switch (in.op) {
    case OP_FADD: r[in.d] = f2u(u2f(r[in.a]) + u2f(r[in.b])); break;
    case OP_FSUB: r[in.d] = f2u(u2f(r[in.a]) - u2f(r[in.b])); break;
    case OP_FMUL: r[in.d] = f2u(u2f(r[in.a]) * u2f(r[in.b])); break;
    case OP_FMIN: r[in.d] = f2u(std::fmin(u2f(r[in.a]), u2f(r[in.b]))); break;
    case OP_FMAX: r[in.d] = f2u(std::fmax(u2f(r[in.a]), u2f(r[in.b]))); break;
    case OP_FABS: r[in.d] = r[in.a] & 0x7FFFFFFFu; break;
    case OP_FNEG: r[in.d] = r[in.a] ^ 0x80000000u; break;
    case OP_FMA:  r[in.d] = f2u(std::fma(u2f(r[in.a]), u2f(r[in.b]), u2f(r[in.d]))); break;
    case OP_FRNE: r[in.d] = f2u(std::rint(u2f(r[in.a]))); break;
    case OP_FRNDD: r[in.d] = f2u(std::floor(u2f(r[in.a]))); break;
    case OP_FRNDZ: r[in.d] = f2u(std::trunc(u2f(r[in.a]))); break;

    case OP_IADD: r[in.d] = r[in.a] + r[in.b]; break;
    case OP_ISUB: r[in.d] = r[in.a] - r[in.b]; break;
    case OP_IMUL: r[in.d] = r[in.a] * r[in.b]; break;
    case OP_MULHI_U: r[in.d] = static_cast<uint32_t>((static_cast<uint64_t>(r[in.a]) * r[in.b]) >> 32); break;
    case OP_UMIN: r[in.d] = std::min(r[in.a], r[in.b]); break;
    case OP_UMAX: r[in.d] = std::max(r[in.a], r[in.b]); break;
    case OP_IMIN: r[in.d] = static_cast<uint32_t>(std::min(static_cast<int32_t>(r[in.a]), static_cast<int32_t>(r[in.b]))); break;
    case OP_IMAX: r[in.d] = static_cast<uint32_t>(std::max(static_cast<int32_t>(r[in.a]), static_cast<int32_t>(r[in.b]))); break;
    case OP_AND:  r[in.d] = r[in.a] & r[in.b]; break;
    case OP_OR:   r[in.d] = r[in.a] | r[in.b]; break;
    case OP_XOR:  r[in.d] = r[in.a] ^ r[in.b]; break;
    case OP_NOT:  r[in.d] = ~r[in.a]; break;
    case OP_ANDN: r[in.d] = r[in.a] & ~r[in.b]; break;
    case OP_SHL_I: r[in.d] = r[in.a] << (in.b & 31); break;
    case OP_SHR_I: r[in.d] = r[in.a] >> (in.b & 31); break;
    case OP_ASR_I: r[in.d] = static_cast<uint32_t>(static_cast<int32_t>(r[in.a]) >> (in.b & 31)); break;
    case OP_SHL_R: r[in.d] = r[in.a] << (r[in.b] & 31); break;
    case OP_SHR_R: r[in.d] = r[in.a] >> (r[in.b] & 31); break;
    case OP_IADD_I: r[in.d] = r[in.a] + static_cast<uint32_t>(in.b); break;

    case OP_CTZ:  r[in.d] = r[in.a] ? static_cast<uint32_t>(__builtin_ctz(r[in.a])) : 32u; break;
    case OP_CLZ:  r[in.d] = r[in.a] ? static_cast<uint32_t>(__builtin_clz(r[in.a])) : 32u; break;
    case OP_POPC: r[in.d] = static_cast<uint32_t>(__builtin_popcount(r[in.a])); break;
    case OP_F32_TO_ORD: r[in.d] = f32_to_ord(r[in.a]); break;
    case OP_ORD_TO_F32: r[in.d] = ord_to_f32(r[in.a]); break;

    case OP_CMP_FGT: r[in.d] = (u2f(r[in.a]) >  u2f(r[in.b])) ? 0xFFFFFFFFu : 0u; break;
    case OP_CMP_FGE: r[in.d] = (u2f(r[in.a]) >= u2f(r[in.b])) ? 0xFFFFFFFFu : 0u; break;
    case OP_CMP_FEQ: r[in.d] = (u2f(r[in.a]) == u2f(r[in.b])) ? 0xFFFFFFFFu : 0u; break;
    case OP_CMP_FNE: r[in.d] = (u2f(r[in.a]) != u2f(r[in.b])) ? 0xFFFFFFFFu : 0u; break;
    case OP_CMP_IGT: r[in.d] = (static_cast<int32_t>(r[in.a]) >  static_cast<int32_t>(r[in.b])) ? 0xFFFFFFFFu : 0u; break;
    case OP_CMP_IEQ: r[in.d] = (r[in.a] == r[in.b]) ? 0xFFFFFFFFu : 0u; break;
    case OP_CMP_INE: r[in.d] = (r[in.a] != r[in.b]) ? 0xFFFFFFFFu : 0u; break;
    case OP_CMP_UGT: r[in.d] = (r[in.a] >  r[in.b]) ? 0xFFFFFFFFu : 0u; break;

    case OP_SEL:  r[in.d] = (r[in.d] != 0) ? r[in.a] : r[in.b]; break;
    case OP_CMOV: if (r[in.a] != 0) r[in.d] = r[in.b]; break;
    case OP_MOV:  r[in.d] = r[in.a]; break;
    case OP_CONST: {
      int idx = in.b;
      r[in.d] = (idx < NUM_UNIV_CONSTS) ? CONST_UNIV[idx] :
                ((idx - NUM_UNIV_CONSTS < n_pool && pool) ? pool[idx - NUM_UNIV_CONSTS] : 0u);
      break;
    }

    case OP_CVT_F32_F16: r[in.d] = static_cast<uint32_t>(f32_to_f16_rne(u2f(r[in.a]))); break;
    case OP_CVT_F16_F32: r[in.d] = f2u(f16_to_f32(static_cast<uint16_t>(r[in.a] & 0xFFFFu))); break;
    case OP_CVT_F32_BF16: r[in.d] = static_cast<uint32_t>(f32_to_bf16_rne(r[in.a])); break;
    case OP_CVT_BF16_F32: r[in.d] = (r[in.a] & 0xFFFFu) << 16; break;
    case OP_CVT_F32_I32: r[in.d] = cvt_f32_i32_sat(u2f(r[in.a])); break;
    case OP_CVT_I32_F32: r[in.d] = f2u(static_cast<float>(static_cast<int32_t>(r[in.a]))); break;

    case OP_RD_RCB_S: r[in.d] = rcb[in.b & 7]; break;
    case OP_WR_RCB_S: rcb[in.b & 7] = r[in.a]; break;
    case OP_WR_RCB_X: if (r[in.d] != 0) rcb[r[in.b] & 7] = r[in.a]; break;
    case OP_RD_RC_S:  r[in.d] = rc[in.b & 7]; break;
    case OP_CWR_RCB_S: if (r[in.d] != 0) rcb[in.b & 7] = r[in.a]; break;
    case OP_LANE_ID: r[in.d] = static_cast<uint32_t>(lane); break;
    case OP_LANEMASK_LT: r[in.d] = (lane == 0) ? 0u : ((lane >= 32) ? 0xFFFFFFFFu : ((1u << lane) - 1u)); break;
    default: break;
  }
}

inline void exec_subgroup_prog(const Inst* prog, int n_inst, int sg_size,
                               uint32_t regs[SG_SIZE_MAX][N_REGS],
                               uint32_t rcb[SG_SIZE_MAX][VPT], const uint32_t rc[SG_SIZE_MAX][VPT],
                               const uint32_t* pool, int n_pool) {
  for (int i = 0; i < n_inst; ++i) {
    const Inst& in = prog[i];
    if (in.op < OP_SHFL_XOR) {
      for (int l = 0; l < sg_size; ++l) {
        exec_lane_op(in, regs[l], rcb[l], rc[l], pool, n_pool, l);
      }
    } else if (in.op == OP_SHFL_XOR) {
      int mask = in.b & (sg_size - 1);
      uint32_t tmp[SG_SIZE_MAX];
      for (int l = 0; l < sg_size; ++l) tmp[l] = regs[l ^ mask][in.a];
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = tmp[l];
    } else if (in.op == OP_SHFL_IDX) {
      uint32_t tmp[SG_SIZE_MAX];
      for (int l = 0; l < sg_size; ++l) tmp[l] = regs[regs[l][in.b] & (sg_size - 1)][in.a];
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = tmp[l];
    } else if (in.op == OP_SHFL_UP) {
      int dlt = in.b;
      uint32_t tmp[SG_SIZE_MAX];
      for (int l = 0; l < sg_size; ++l) tmp[l] = regs[(l >= dlt) ? (l - dlt) : l][in.a];
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = tmp[l];
    } else if (in.op == OP_SHFL_DOWN) {
      int dlt = in.b;
      uint32_t tmp[SG_SIZE_MAX];
      for (int l = 0; l < sg_size; ++l) tmp[l] = regs[(l + dlt < sg_size) ? (l + dlt) : l][in.a];
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = tmp[l];
    } else if (in.op == OP_BCAST) {
      int src_l = in.b & (sg_size - 1);
      uint32_t v = regs[src_l][in.a];
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = v;
    } else if (in.op == OP_RED_FMAX) {
      float mx = u2f(regs[0][in.a]);
      for (int l = 1; l < sg_size; ++l) {
        float v = u2f(regs[l][in.a]);
        if (mx < v) mx = v;
      }
      uint32_t mxu = f2u(mx);
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = mxu;
    } else if (in.op == OP_RED_IMIN) {
      int32_t mn = static_cast<int32_t>(regs[0][in.a]);
      for (int l = 1; l < sg_size; ++l) mn = std::min(mn, static_cast<int32_t>(regs[l][in.a]));
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = static_cast<uint32_t>(mn);
    } else if (in.op == OP_RED_UMAX) {
      uint32_t mx = regs[0][in.a];
      for (int l = 1; l < sg_size; ++l) mx = std::max(mx, regs[l][in.a]);
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = mx;
    } else if (in.op == OP_RED_UMIN) {
      uint32_t mn = regs[0][in.a];
      for (int l = 1; l < sg_size; ++l) mn = std::min(mn, regs[l][in.a]);
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = mn;
    } else if (in.op == OP_RED_IADD) {
      uint32_t s = 0;
      for (int l = 0; l < sg_size; ++l) s += regs[l][in.a];
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = s;
    } else if (in.op == OP_BALLOT) {
      uint32_t mask = 0;
      for (int l = 0; l < sg_size; ++l) {
        if (regs[l][in.a] != 0) mask |= (1u << l);
      }
      for (int l = 0; l < sg_size; ++l) regs[l][in.d] = mask;
    } else if (in.op == OP_SCAN_EXCL_IADD) {
      uint32_t acc = 0;
      for (int l = 0; l < sg_size; ++l) {
        uint32_t v = regs[l][in.a];
        regs[l][in.d] = acc;
        acc += v;
      }
    }
  }
}

inline int dce_prog(const Inst* in_p, int n, uint32_t out_reg_mask, Inst* out_p) {
  if (n <= 0) return 0;
  std::vector<bool> keep(n, false);
  uint32_t live = out_reg_mask;
  for (int i = n - 1; i >= 0; --i) {
    const Inst& ins = in_p[i];
    bool side = (ins.op == OP_WR_RCB_S || ins.op == OP_WR_RCB_X || ins.op == OP_CWR_RCB_S);
    if (side || ((live >> ins.d) & 1u)) {
      keep[i] = true;
      if (op_writes_dst(ins.op) && !op_reads_dst(ins.op)) live &= ~(1u << ins.d);
      if (op_reads_dst(ins.op)) live |= (1u << ins.d);
      if (!op_ignores_src1(ins.op)) live |= (1u << ins.a);
      if (!op_uses_imm(ins.op) && !op_ignores_src2(ins.op)) live |= (1u << ins.b);
    }
  }
  int m = 0;
  for (int i = 0; i < n; ++i) {
    if (keep[i]) out_p[m++] = in_p[i];
  }
  return m;
}

inline int prog_cost(const Inst* p, int n) {
  int c = 0;
  for (int i = 0; i < n; ++i) c += op_proxy_cost(p[i].op);
  return c;
}

}  // namespace

extern "C" {

// Generic probe evaluator: inputs[n_cases * sg_size * n_in], outputs[n_progs * n_cases * sg_size * n_out]
void simt_eval_probes(
    const int32_t* progs_2d, int stride, const int* lens, int n_progs,
    int sg_size, int n_in, int n_out,
    const uint32_t* inputs, int n_cases,
    const uint32_t* pool, int n_pool,
    uint32_t* outputs, int* costs, int* lives, int nthreads) {
  omp_set_num_threads(std::max(1, nthreads));
#pragma omp parallel for schedule(dynamic, 16)
  for (int pi = 0; pi < n_progs; ++pi) {
    Inst raw[MAX_EVAL_INST], opt[MAX_EVAL_INST];
    int n_raw = decode_progs(progs_2d + static_cast<size_t>(pi) * stride, lens[pi], n_pool, raw);
    if (n_raw <= 0) {
      costs[pi] = 999999;
      lives[pi] = 999999;
      continue;
    }
    uint32_t omask = (n_out >= 32) ? 0xFFFFFFFFu : ((1u << n_out) - 1u);
    int n_live = dce_prog(raw, n_raw, omask, opt);
    costs[pi] = prog_cost(opt, n_live);
    lives[pi] = n_live;
    uint32_t* dst = outputs + static_cast<size_t>(pi) * n_cases * sg_size * n_out;
    for (int ci = 0; ci < n_cases; ++ci) {
      uint32_t regs[SG_SIZE_MAX][N_REGS]{};
      uint32_t rcb[SG_SIZE_MAX][VPT]{};
      uint32_t rc[SG_SIZE_MAX][VPT]{};
      const uint32_t* src = inputs + static_cast<size_t>(ci) * sg_size * n_in;
      for (int l = 0; l < sg_size; ++l) {
        for (int k = 0; k < n_in && k < N_REGS; ++k) regs[l][k] = src[l * n_in + k];
      }
      exec_subgroup_prog(opt, n_live, sg_size, regs, rcb, rc, pool, n_pool);
      for (int l = 0; l < sg_size; ++l) {
        for (int k = 0; k < n_out && k < N_REGS; ++k) dst[(ci * sg_size + l) * n_out + k] = regs[l][k];
      }
    }
  }
}

// Score batch against reference outputs (task-agnostic: balanced per-code accuracy + exact pass rate + cost bonus)
void simt_score_against_ref(
    const int32_t* progs_2d, int stride, const int* lens, int n_progs,
    int sg_size, int n_in, int n_out,
    const uint32_t* inputs, const uint32_t* ref_outputs, int n_cases,
    const uint32_t* pool, int n_pool,
    double* out_rew, double* out_acc, int* out_exact, int* out_cost, int* out_live, int nthreads) {
  omp_set_num_threads(std::max(1, nthreads));
  const uint64_t total_elems = static_cast<uint64_t>(n_cases) * sg_size * n_out;
  // Precompute discrete code table for balanced per-code accuracy when n_out == 1 and 2 <= K <= 256
  std::vector<uint32_t> uniq_codes;
  std::vector<int> ref_code_idx;
  uint32_t max_ref_v = 0;
  bool use_balanced = false;
  if (n_out == 1 && total_elems > 0) {
    for (uint64_t i = 0; i < total_elems; ++i) {
      uint32_t rv = ref_outputs[i];
      if (rv > max_ref_v) max_ref_v = rv;
      int found = -1;
      for (int k = 0; k < (int)uniq_codes.size(); ++k) {
        if (uniq_codes[k] == rv) { found = k; break; }
      }
      if (found < 0) {
        if (uniq_codes.size() >= 256) { uniq_codes.clear(); break; }
        found = (int)uniq_codes.size();
        uniq_codes.push_back(rv);
      }
      ref_code_idx.push_back(found);
    }
    if (uniq_codes.size() >= 2 && uniq_codes.size() <= 256) use_balanced = true;
  }
  const int K_codes = (int)uniq_codes.size();

#pragma omp parallel for schedule(dynamic, 16)
  for (int pi = 0; pi < n_progs; ++pi) {
    Inst raw[MAX_EVAL_INST], opt[MAX_EVAL_INST];
    int n_raw = decode_progs(progs_2d + static_cast<size_t>(pi) * stride, lens[pi], n_pool, raw);
    if (n_raw <= 0) {
      out_rew[pi] = -1.0; out_acc[pi] = 0.0; out_exact[pi] = 0; out_cost[pi] = 999999; out_live[pi] = 999999;
      continue;
    }
    uint32_t omask = (n_out >= 32) ? 0xFFFFFFFFu : ((1u << n_out) - 1u);
    int n_live = dce_prog(raw, n_raw, omask, opt);
    int c = prog_cost(opt, n_live);
    int exact_cnt = 0;
    uint64_t bit_match = 0;
    int hits[256]{}, cnts[256]{};
    double l1_sum = 0.0;
    for (int ci = 0; ci < n_cases; ++ci) {
      uint32_t regs[SG_SIZE_MAX][N_REGS]{};
      uint32_t rcb[SG_SIZE_MAX][VPT]{};
      uint32_t rc[SG_SIZE_MAX][VPT]{};
      const uint32_t* src = inputs + static_cast<size_t>(ci) * sg_size * n_in;
      const uint32_t* ref = ref_outputs + static_cast<size_t>(ci) * sg_size * n_out;
      for (int l = 0; l < sg_size; ++l) {
        for (int k = 0; k < n_in && k < N_REGS; ++k) regs[l][k] = src[l * n_in + k];
      }
      exec_subgroup_prog(opt, n_live, sg_size, regs, rcb, rc, pool, n_pool);
      for (int l = 0; l < sg_size; ++l) {
        for (int k = 0; k < n_out && k < N_REGS; ++k) {
          uint32_t g = regs[l][k], r = ref[l * n_out + k];
          if (g == r) ++exact_cnt;
          bit_match += 32u - static_cast<uint32_t>(__builtin_popcount(g ^ r));
          if (use_balanced) {
            int kc = ref_code_idx[ci * sg_size + l];
            ++cnts[kc];
            if (g == r) ++hits[kc];
            uint32_t gc = std::min<uint32_t>(g, max_ref_v + 8u);
            l1_sum += std::abs(static_cast<double>(gc) - static_cast<double>(r)) / std::max(1.0, static_cast<double>(max_ref_v));
          }
        }
      }
    }
    int ex = (exact_cnt == static_cast<int>(total_elems)) ? 1 : 0;
    if (use_balanced) {
      double bal_rec = 0.0;
      for (int k = 0; k < K_codes; ++k) {
        bal_rec += cnts[k] ? (static_cast<double>(hits[k]) / cnts[k]) : 0.0;
      }
      bal_rec /= K_codes;
      double above_const = std::max(0.0, (bal_rec - 1.0 / K_codes) / (1.0 - 1.0 / K_codes));
      double norm_l1 = l1_sum / std::max<uint64_t>(1, total_elems);
      out_acc[pi] = 0.85 * above_const + 0.15 * std::max(0.0, 1.0 - norm_l1);
    } else {
      double pass_rate = static_cast<double>(exact_cnt) / std::max<uint64_t>(1, total_elems);
      double bit_acc = static_cast<double>(bit_match) / std::max<uint64_t>(1, total_elems * 32ULL);
      out_acc[pi] = 0.7 * pass_rate + 0.3 * bit_acc;
    }
    out_exact[pi] = ex;
    out_cost[pi] = c;
    out_live[pi] = n_live;
    out_rew[pi] = ex ? (2.0 + 0.05 * std::max(0, 64 - c)) : out_acc[pi];
  }
}

int simt_dce(int n_out, const int32_t* toks, int len, int n_pool, int32_t* out_toks) {
  Inst raw[MAX_EVAL_INST], opt[MAX_EVAL_INST];
  int n = decode_progs(toks, len, n_pool, raw);
  if (n <= 0) return 0;
  uint32_t omask = (n_out >= 32) ? 0xFFFFFFFFu : ((1u << n_out) - 1u);
  int m = dce_prog(raw, n, omask, opt);
  for (int i = 0; i < m; ++i) {
    out_toks[i * 4 + 0] = TOK_OP_BASE + opt[i].op;
    out_toks[i * 4 + 1] = TOK_REG_BASE + opt[i].d;
    out_toks[i * 4 + 2] = TOK_REG_BASE + opt[i].a;
    out_toks[i * 4 + 3] = op_uses_imm(opt[i].op) ? (TOK_IMM_BASE + opt[i].b) : (TOK_REG_BASE + opt[i].b);
  }
  return m * 4;
}

// Enumerative 2-for-1 / 1-for-2 peephole optimizer over exact probe outputs
int simt_peephole_optimize(
    const int32_t* toks, int len, int sg_size, int n_in, int n_out,
    const uint32_t* inputs, const uint32_t* ref_outputs, int n_cases,
    const uint32_t* pool, int n_pool, int32_t* out_toks) {
  Inst cur[MAX_EVAL_INST];
  int n = decode_progs(toks, len, n_pool, cur);
  if (n <= 0) return 0;
  uint32_t omask = (n_out >= 32) ? 0xFFFFFFFFu : ((1u << n_out) - 1u);
  n = dce_prog(cur, n, omask, cur);

  auto check_exact = [&](const Inst* p, int np) -> bool {
    for (int ci = 0; ci < n_cases; ++ci) {
      uint32_t regs[SG_SIZE_MAX][N_REGS]{};
      uint32_t rcb[SG_SIZE_MAX][VPT]{};
      uint32_t rc[SG_SIZE_MAX][VPT]{};
      const uint32_t* src = inputs + static_cast<size_t>(ci) * sg_size * n_in;
      const uint32_t* ref = ref_outputs + static_cast<size_t>(ci) * sg_size * n_out;
      for (int l = 0; l < sg_size; ++l)
        for (int k = 0; k < n_in && k < N_REGS; ++k) regs[l][k] = src[l * n_in + k];
      exec_subgroup_prog(p, np, sg_size, regs, rcb, rc, pool, n_pool);
      for (int l = 0; l < sg_size; ++l)
        for (int k = 0; k < n_out && k < N_REGS; ++k)
          if (regs[l][k] != ref[l * n_out + k]) return false;
    }
    return true;
  };

  if (!check_exact(cur, n)) return 0;

  // Greedily try removing each single instruction (if DCE didn't already)
  bool changed = true;
  while (changed) {
    changed = false;
    for (int i = 0; i < n; ++i) {
      Inst cand[MAX_EVAL_INST];
      int m = 0;
      for (int j = 0; j < n; ++j) if (j != i) cand[m++] = cur[j];
      if (m > 0 && check_exact(cand, m)) {
        n = dce_prog(cand, m, omask, cur);
        changed = true;
        break;
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    out_toks[i * 4 + 0] = TOK_OP_BASE + cur[i].op;
    out_toks[i * 4 + 1] = TOK_REG_BASE + cur[i].d;
    out_toks[i * 4 + 2] = TOK_REG_BASE + cur[i].a;
    out_toks[i * 4 + 3] = op_uses_imm(cur[i].op) ? (TOK_IMM_BASE + cur[i].b) : (TOK_REG_BASE + cur[i].b);
  }
  return n * 4;
}


// Multi-island MAP-Elites memetic refinement (128 cells per island: collectives x compares x live_regs)
void simt_map_elites_refine(
    const int32_t* seeds_2d, int stride, const int* lens, int n_seeds,
    int sg_size, int n_in, int n_out, int allow_mem, int allow_fp,
    const uint32_t* inputs, const uint32_t* ref_outputs, int n_cases,
    const uint32_t* pool, int n_pool,
    int max_inst_cap, int n_muts, int n_islands, uint64_t seed,
    int32_t* out_toks_2d, int* out_lens, double* out_accs, int* out_exact,
    int* out_cost, int* out_live, int nthreads) {
  omp_set_num_threads(std::max(1, nthreads));
  const uint32_t omask = (n_out >= 32) ? 0xFFFFFFFFu : ((1u << n_out) - 1u);
  const uint64_t total_elems = static_cast<uint64_t>(n_cases) * sg_size * n_out;
  std::vector<int> legal_ops;
  for (int op = 0; op < NUM_OPS; ++op) {
    if (op_allowed_for_spec(sg_size, allow_mem != 0, allow_fp != 0, op)) legal_ops.push_back(op);
  }

  struct Cand {
    std::vector<Inst> p;
    double acc = 0.0;
    int exact = 0;
    int cost = 999999;
    int live = 999999;
    int cell = 0;
  };

  std::vector<uint32_t> uniq_codes;
  std::vector<int> ref_code_idx;
  uint32_t max_ref_v = 0;
  bool use_balanced = false;
  if (n_out == 1 && total_elems > 0) {
    for (uint64_t i = 0; i < total_elems; ++i) {
      uint32_t rv = ref_outputs[i];
      if (rv > max_ref_v) max_ref_v = rv;
      int found = -1;
      for (int k = 0; k < (int)uniq_codes.size(); ++k) {
        if (uniq_codes[k] == rv) { found = k; break; }
      }
      if (found < 0) {
        if (uniq_codes.size() >= 256) { uniq_codes.clear(); break; }
        found = (int)uniq_codes.size();
        uniq_codes.push_back(rv);
      }
      ref_code_idx.push_back(found);
    }
    if (uniq_codes.size() >= 2 && uniq_codes.size() <= 256) use_balanced = true;
  }
  const int K_codes = (int)uniq_codes.size();

  auto eval_cand = [&](Cand& c) {
    Inst opt[MAX_EVAL_INST];
    int n_live = dce_prog(c.p.data(), static_cast<int>(c.p.size()), omask, opt);
    c.p.assign(opt, opt + n_live);
    c.live = n_live;
    c.cost = prog_cost(opt, n_live);
    if (n_live <= 0) { c.acc = 0.0; c.exact = 0; c.cell = 0; return; }
    int exact_cnt = 0;
    uint64_t bit_match = 0;
    int hits[256]{}, cnts[256]{};
    double l1_sum = 0.0;
    int q_hits[4]{}, q_cnts[4]{};
    for (int ci = 0; ci < n_cases; ++ci) {
      uint32_t regs[SG_SIZE_MAX][N_REGS]{};
      uint32_t rcb[SG_SIZE_MAX][VPT]{};
      uint32_t rc[SG_SIZE_MAX][VPT]{};
      const uint32_t* src = inputs + static_cast<size_t>(ci) * sg_size * n_in;
      const uint32_t* ref = ref_outputs + static_cast<size_t>(ci) * sg_size * n_out;
      for (int l = 0; l < sg_size; ++l)
        for (int k = 0; k < n_in && k < N_REGS; ++k) regs[l][k] = src[l * n_in + k];
      exec_subgroup_prog(opt, n_live, sg_size, regs, rcb, rc, pool, n_pool);
      int q = std::min(3, (ci * 4) / std::max(1, n_cases));
      for (int l = 0; l < sg_size; ++l) {
        for (int k = 0; k < n_out && k < N_REGS; ++k) {
          uint32_t g = regs[l][k], r = ref[l * n_out + k];
          ++q_cnts[q];
          if (g == r) { ++exact_cnt; ++q_hits[q]; }
          bit_match += 32u - static_cast<uint32_t>(__builtin_popcount(g ^ r));
          if (use_balanced) {
            int kc = ref_code_idx[ci * sg_size + l];
            ++cnts[kc];
            if (g == r) ++hits[kc];
            uint32_t gc = std::min<uint32_t>(g, max_ref_v + 8u);
            l1_sum += std::abs(static_cast<double>(gc) - static_cast<double>(r)) / std::max(1.0, static_cast<double>(max_ref_v));
          }
        }
      }
    }
    if (use_balanced) {
      double bal_rec = 0.0;
      for (int k = 0; k < K_codes; ++k) bal_rec += cnts[k] ? (static_cast<double>(hits[k]) / cnts[k]) : 0.0;
      bal_rec /= K_codes;
      double above_const = std::max(0.0, (bal_rec - 1.0 / K_codes) / (1.0 - 1.0 / K_codes));
      double norm_l1 = l1_sum / std::max<uint64_t>(1, total_elems);
      c.acc = 0.85 * above_const + 0.15 * std::max(0.0, 1.0 - norm_l1);
    } else {
      double pr = static_cast<double>(exact_cnt) / std::max<uint64_t>(1, total_elems);
      double ba = static_cast<double>(bit_match) / std::max<uint64_t>(1, total_elems * 32ULL);
      c.acc = 0.7 * pr + 0.3 * ba;
    }
    c.exact = (exact_cnt == static_cast<int>(total_elems)) ? 1 : 0;
    int n_coll = 0, n_cmp = 0, n_bit = 0;
    for (const auto& in : c.p) {
      if (in.op >= OP_SHFL_XOR) ++n_coll;
      if (in.op >= OP_CMP_FGT && in.op <= OP_CMP_UGT) ++n_cmp;
      if (in.op >= OP_AND && in.op <= OP_POPC) ++n_bit;
    }
    int len_b = (n_live <= 6) ? 0 : (n_live <= 10 ? 1 : (n_live <= 16 ? 2 : 3));
    int op_mix = (n_coll > 0) ? 3 : ((n_bit >= 2 * n_cmp) ? 0 : ((n_cmp > 2) ? 2 : 1));
    int cov_h = 0;
    if (use_balanced) {
      uint32_t h = 2166136261u;
      for (int k = 0; k < K_codes; ++k) {
        if (cnts[k] > 0 && hits[k] * 5 >= cnts[k] * 4) { h ^= static_cast<uint32_t>(k + 1); h *= 16777619u; }
      }
      cov_h = static_cast<int>(h & 0xFu);
    } else {
      for (int q = 0; q < 4; ++q) if (q_cnts[q] > 0 && q_hits[q] * 10 >= q_cnts[q] * 9) cov_h |= (1 << q);
    }
    c.cell = (len_b << 6) | (op_mix << 4) | cov_h;
  };

  int n_isl = std::max(1, n_islands);
  std::vector<std::vector<Cand>> isl_grids(n_isl, std::vector<Cand>(256));
  std::vector<Cand> isl_best(n_isl);

#pragma omp parallel for schedule(static)
  for (int isl = 0; isl < n_isl; ++isl) {
    uint64_t rng = seed ^ (0x9E3779B97F4A7C15ULL * (isl + 1));
    auto next_u = [&]() -> uint32_t {
      rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
      return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    auto& grid = isl_grids[isl];
    for (int s = 0; s < n_seeds; ++s) {
      Inst raw[MAX_EVAL_INST];
      int nr = decode_progs(seeds_2d + static_cast<size_t>(s) * stride, lens[s], n_pool, raw);
      if (nr > 0) {
        Cand c; c.p.assign(raw, raw + nr); eval_cand(c);
        if (c.exact > grid[c.cell].exact || (c.exact == grid[c.cell].exact && (c.exact ? (c.cost < grid[c.cell].cost) : (c.acc > grid[c.cell].acc))))
          grid[c.cell] = c;
        if (c.exact > isl_best[isl].exact || (c.exact == isl_best[isl].exact && (c.exact ? (c.cost < isl_best[isl].cost) : (c.acc > isl_best[isl].acc))))
          isl_best[isl] = c;
      }
    }
    std::vector<int> active_cells;
    for (int i = 0; i < 256; ++i) if (!grid[i].p.empty()) active_cells.push_back(i);

    int muts_per_isl = std::max(1, n_muts / n_isl);
    for (int m = 0; m < muts_per_isl; ++m) {
      Cand c;
      if (active_cells.empty() || (next_u() % 10 == 0 && !isl_best[isl].exact)) {
        int len = 3 + (next_u() % 8);
        for (int k = 0; k < len; ++k) {
          int op = legal_ops[next_u() % legal_ops.size()];
          int d = next_u() % N_REGS_ACTIVE;
          int a = next_u() % N_REGS_ACTIVE;
          int b = op_uses_imm(op) ? (next_u() % std::max(1, op_imm_bound(op, n_pool))) : (next_u() % N_REGS_ACTIVE);
          if (op == OP_SHFL_XOR) { int ims[5]={1,2,4,8,16}; b = ims[next_u() % (sg_size==16?4:5)]; }
          c.p.push_back({op, d, a, b});
        }
      } else {
        c.p = grid[active_cells[next_u() % active_cells.size()]].p;
        int kind = next_u() % 7;
        if (kind == 0 && !c.p.empty()) {
          int idx = next_u() % c.p.size();
          int op = c.p[idx].op;
          if (op_uses_imm(op)) {
            c.p[idx].b = next_u() % std::max(1, op_imm_bound(op, n_pool));
            if (op == OP_SHFL_XOR) { int ims[5]={1,2,4,8,16}; c.p[idx].b = ims[next_u() % (sg_size==16?4:5)]; }
          } else {
            c.p[idx].b = next_u() % N_REGS_ACTIVE;
          }
        } else if (kind == 1 && !c.p.empty()) {
          c.p[next_u() % c.p.size()].a = next_u() % N_REGS_ACTIVE;
        } else if (kind == 2 && !c.p.empty()) {
          c.p[next_u() % c.p.size()].d = next_u() % N_REGS_ACTIVE;
        } else if (kind == 3 && !c.p.empty()) {
          int idx = next_u() % c.p.size();
          int op = legal_ops[next_u() % legal_ops.size()];
          c.p[idx].op = op;
          if (op_uses_imm(op)) c.p[idx].b = next_u() % std::max(1, op_imm_bound(op, n_pool));
          else c.p[idx].b = next_u() % N_REGS_ACTIVE;
          if (op == OP_SHFL_XOR) { int ims[5]={1,2,4,8,16}; c.p[idx].b = ims[next_u() % (sg_size==16?4:5)]; }
        } else if (kind == 4 && (int)c.p.size() < max_inst_cap) {
          int op = legal_ops[next_u() % legal_ops.size()];
          int d = next_u() % N_REGS_ACTIVE, a = next_u() % N_REGS_ACTIVE;
          int b = op_uses_imm(op) ? (next_u() % std::max(1, op_imm_bound(op, n_pool))) : (next_u() % N_REGS_ACTIVE);
          if (op == OP_SHFL_XOR) { int ims[5]={1,2,4,8,16}; b = ims[next_u() % (sg_size==16?4:5)]; }
          c.p.insert(c.p.begin() + (next_u() % (c.p.size() + 1)), {op, d, a, b});
        } else if (kind == 5 && c.p.size() > 1) {
          c.p.erase(c.p.begin() + (next_u() % c.p.size()));
        } else if (active_cells.size() >= 2 && c.p.size() >= 2) {
          const auto& p2 = grid[active_cells[next_u() % active_cells.size()]].p;
          if (p2.size() >= 2) {
            int cut1 = next_u() % c.p.size(), cut2 = next_u() % p2.size();
            std::vector<Inst> ch(c.p.begin(), c.p.begin() + cut1);
            ch.insert(ch.end(), p2.begin() + cut2, p2.end());
            if ((int)ch.size() <= max_inst_cap && !ch.empty()) c.p = std::move(ch);
          }
        }
      }
      eval_cand(c);
      if (!c.p.empty()) {
        bool was_empty = grid[c.cell].p.empty();
        if (was_empty || c.exact > grid[c.cell].exact ||
            (c.exact == grid[c.cell].exact && (c.exact ? (c.cost < grid[c.cell].cost) : (c.acc > grid[c.cell].acc)))) {
          grid[c.cell] = c;
          if (was_empty) active_cells.push_back(c.cell);
        }
        if (c.exact > isl_best[isl].exact ||
            (c.exact == isl_best[isl].exact && (c.exact ? (c.cost < isl_best[isl].cost) : (c.acc > isl_best[isl].acc)))) {
          isl_best[isl] = c;
        }
      }
    }
  }
  std::vector<Cand> all;
  for (int isl = 0; isl < n_isl; ++isl) {
    if (!isl_best[isl].p.empty()) all.push_back(isl_best[isl]);
    for (const auto& c : isl_grids[isl]) if (!c.p.empty()) all.push_back(c);
  }
  std::sort(all.begin(), all.end(), [](const Cand& a, const Cand& b) {
    if (a.exact != b.exact) return a.exact > b.exact;
    if (a.exact) return std::tie(a.cost, a.live) < std::tie(b.cost, b.live);
    return a.acc > b.acc;
  });

  for (int i = 0; i < n_seeds; ++i) {
    if (i < (int)all.size()) {
      const auto& c = all[i];
      int m = std::min<int>(c.p.size(), stride / 4);
      out_lens[i] = m * 4;
      out_accs[i] = c.acc;
      out_exact[i] = c.exact;
      out_cost[i] = c.cost;
      out_live[i] = c.live;
      for (int j = 0; j < m; ++j) {
        out_toks_2d[i * stride + j * 4 + 0] = TOK_OP_BASE + c.p[j].op;
        out_toks_2d[i * stride + j * 4 + 1] = TOK_REG_BASE + c.p[j].d;
        out_toks_2d[i * stride + j * 4 + 2] = TOK_REG_BASE + c.p[j].a;
        out_toks_2d[i * stride + j * 4 + 3] = op_uses_imm(c.p[j].op) ? (TOK_IMM_BASE + c.p[j].b) : (TOK_REG_BASE + c.p[j].b);
      }
    } else {
      out_lens[i] = 0; out_accs[i] = 0.0; out_exact[i] = 0; out_cost[i] = 999999; out_live[i] = 999999;
    }
  }
}

}  // extern "C"
