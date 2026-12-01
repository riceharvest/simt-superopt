#pragma once
#include <cstdint>

namespace simt_ir {

constexpr int VOCAB_SIZE = 256;
constexpr int TOK_PAD = 0;
constexpr int TOK_BOS = 1;
constexpr int TOK_EOS = 2;
constexpr int TOK_SEP = 3;

constexpr int TOK_REG_BASE = 4;
constexpr int N_REGS = 16;
constexpr int N_REGS_ACTIVE = 16;

constexpr int TOK_OP_BASE = 20;
constexpr int NUM_OPS = 72;  // tokens 20..91
constexpr int TOK_TAG_BASE = 92;   // 92..111 (20 prompt-only tags)
constexpr int TOK_IMM_BASE = 112;  // 112..255 (0..47 imms/consts, 48..143 prompt sketch)

constexpr int MAX_PROMPT = 192;
constexpr int MAX_GEN = 144;
constexpr int MAX_SEQ = 320;
constexpr int MAX_INST = 40;
constexpr int MAX_EVAL_INST = 128;

constexpr int SG_SIZE_MAX = 32;
constexpr int VPT = 8;
constexpr int NUM_UNIV_CONSTS = 16;
constexpr int MAX_POOL_CONSTS = 32;

enum OpCode : int {
  // Float (0..10)
  OP_FADD = 0,
  OP_FSUB = 1,
  OP_FMUL = 2,
  OP_FMIN = 3,
  OP_FMAX = 4,
  OP_FABS = 5,
  OP_FNEG = 6,
  OP_FMA = 7,    // dst = fma(a, b, dst)
  OP_FRNE = 8,   // rint
  OP_FRNDD = 9,  // floor
  OP_FRNDZ = 10, // trunc

  // Integer & Bitwise (11..29)
  OP_IADD = 11,
  OP_ISUB = 12,
  OP_IMUL = 13,
  OP_MULHI_U = 14,
  OP_UMIN = 15,
  OP_UMAX = 16,
  OP_IMIN = 17,
  OP_IMAX = 18,
  OP_AND = 19,
  OP_OR = 20,
  OP_XOR = 21,
  OP_NOT = 22,
  OP_ANDN = 23,
  OP_SHL_I = 24,
  OP_SHR_I = 25,
  OP_ASR_I = 26,
  OP_SHL_R = 27,
  OP_SHR_R = 28,
  OP_IADD_I = 29,

  // Bit-scan & Order-preserving float encoding (30..34)
  OP_CTZ = 30,
  OP_CLZ = 31,
  OP_POPC = 32,
  OP_F32_TO_ORD = 33,
  OP_ORD_TO_F32 = 34,

  // Comparisons (35..42) - dropped redundant FLT/ILT/ULT
  OP_CMP_FGT = 35,
  OP_CMP_FGE = 36,
  OP_CMP_FEQ = 37,
  OP_CMP_FNE = 38,
  OP_CMP_IGT = 39,
  OP_CMP_IEQ = 40,
  OP_CMP_INE = 41,
  OP_CMP_UGT = 42,

  // Select / Move / Const (43..46)
  OP_SEL = 43,   // dst = (dst != 0) ? a : b
  OP_CMOV = 44,  // if (a != 0) dst = b
  OP_MOV = 45,
  OP_CONST = 46,

  // Conversions (47..52)
  OP_CVT_F32_F16 = 47,
  OP_CVT_F16_F32 = 48,
  OP_CVT_F32_BF16 = 49,
  OP_CVT_BF16_F32 = 50,
  OP_CVT_F32_I32 = 51,  // saturating
  OP_CVT_I32_F32 = 52,

  // Lane-array / Memory (53..57)
  OP_RD_RCB_S = 53,
  OP_WR_RCB_S = 54,
  OP_WR_RCB_X = 55,  // lift-only, banned in search
  OP_RD_RC_S = 56,
  OP_CWR_RCB_S = 57,

  // Subgroup Collectives (58..71)
  OP_LANE_ID = 58,
  OP_LANEMASK_LT = 59,
  OP_SHFL_XOR = 60,
  OP_SHFL_IDX = 61,
  OP_SHFL_UP = 62,
  OP_SHFL_DOWN = 63,
  OP_BCAST = 64,
  OP_RED_FMAX = 65,
  OP_RED_IMIN = 66,
  OP_RED_UMAX = 67,
  OP_RED_UMIN = 68,
  OP_RED_IADD = 69,
  OP_BALLOT = 70,
  OP_SCAN_EXCL_IADD = 71,
};

inline constexpr uint32_t CONST_UNIV[NUM_UNIV_CONSTS] = {
    0x00000000u,  // 0: 0 / +0.0f
    0x00000001u,  // 1: 1
    0xFFFFFFFFu,  // 2: -1 / all-ones
    0x0000FFFFu,  // 3: 0xFFFF
    0x7FFFFFFFu,  // 4: INT32_MAX / f32 abs mask
    0x80000000u,  // 5: INT32_MIN / f32 sign bit
    0x3F800000u,  // 6: 1.0f
    0xBF800000u,  // 7: -1.0f
    0x7F800000u,  // 8: +inf / f32 exp mask
    0xFF800000u,  // 9: -inf
    0x0000000Fu,  // 10: 0xF
    0x000000FFu,  // 11: 0xFF
    0x0000001Fu,  // 12: 31
    0x00000020u,  // 13: 32
    0x00007FFFu,  // 14: f16 abs mask
    0x00008000u,  // 15: f16 sign bit
};

inline bool op_uses_imm(int op) {
  switch (op) {
    case OP_SHL_I:
    case OP_SHR_I:
    case OP_ASR_I:
    case OP_IADD_I:
    case OP_CONST:
    case OP_RD_RCB_S:
    case OP_WR_RCB_S:
    case OP_RD_RC_S:
    case OP_CWR_RCB_S:
    case OP_SHFL_XOR:
    case OP_SHFL_UP:
    case OP_SHFL_DOWN:
    case OP_BCAST:
      return true;
    default:
      return false;
  }
}

inline int op_imm_bound(int op, int n_pool = 0) {
  switch (op) {
    case OP_CONST:
      return NUM_UNIV_CONSTS + (n_pool > MAX_POOL_CONSTS ? MAX_POOL_CONSTS : (n_pool < 0 ? 0 : n_pool));
    case OP_RD_RCB_S:
    case OP_WR_RCB_S:
    case OP_RD_RC_S:
    case OP_CWR_RCB_S:
      return VPT;
    case OP_SHFL_XOR:
    case OP_SHFL_UP:
    case OP_SHFL_DOWN:
    case OP_BCAST:
    case OP_SHL_I:
    case OP_SHR_I:
    case OP_ASR_I:
    case OP_IADD_I:
      return 32;
    default:
      return 0;
  }
}

inline bool op_is_commutative(int op) {
  switch (op) {
    case OP_FADD:
    case OP_FMUL:
    case OP_FMIN:
    case OP_FMAX:
    case OP_IADD:
    case OP_IMUL:
    case OP_MULHI_U:
    case OP_UMIN:
    case OP_UMAX:
    case OP_IMIN:
    case OP_IMAX:
    case OP_AND:
    case OP_OR:
    case OP_XOR:
    case OP_CMP_FEQ:
    case OP_CMP_FNE:
    case OP_CMP_IEQ:
    case OP_CMP_INE:
      return true;
    default:
      return false;
  }
}

inline int op_proxy_cost(int op) {
  switch (op) {
    case OP_WR_RCB_X:
      return 12;
    case OP_SHFL_XOR:
    case OP_SHFL_IDX:
    case OP_SHFL_UP:
    case OP_SHFL_DOWN:
    case OP_BCAST:
    case OP_RED_FMAX:
    case OP_RED_IMIN:
    case OP_RED_UMAX:
    case OP_RED_UMIN:
    case OP_RED_IADD:
    case OP_BALLOT:
    case OP_SCAN_EXCL_IADD:
      return 3;
    case OP_IMUL:
    case OP_MULHI_U:
    case OP_FMUL:
    case OP_FMA:
      return 2;
    default:
      return 1;
  }
}

inline bool op_reads_dst(int op) {
  return op == OP_FMA || op == OP_SEL || op == OP_CMOV || op == OP_CWR_RCB_S || op == OP_WR_RCB_X;
}

inline bool op_writes_dst(int op) {
  return op != OP_WR_RCB_S && op != OP_WR_RCB_X && op != OP_CWR_RCB_S;
}

inline bool op_ignores_src1(int op) {
  return op == OP_CONST || op == OP_RD_RCB_S || op == OP_RD_RC_S || op == OP_LANE_ID || op == OP_LANEMASK_LT;
}

inline bool op_ignores_src2(int op) {
  switch (op) {
    case OP_FABS:
    case OP_FNEG:
    case OP_FRNE:
    case OP_FRNDD:
    case OP_FRNDZ:
    case OP_NOT:
    case OP_CTZ:
    case OP_CLZ:
    case OP_POPC:
    case OP_F32_TO_ORD:
    case OP_ORD_TO_F32:
    case OP_MOV:
    case OP_CVT_F32_F16:
    case OP_CVT_F16_F32:
    case OP_CVT_F32_BF16:
    case OP_CVT_BF16_F32:
    case OP_CVT_F32_I32:
    case OP_CVT_I32_F32:
    case OP_LANE_ID:
    case OP_LANEMASK_LT:
    case OP_RED_FMAX:
    case OP_RED_IMIN:
    case OP_RED_UMAX:
    case OP_RED_UMIN:
    case OP_RED_IADD:
    case OP_BALLOT:
    case OP_SCAN_EXCL_IADD:
      return true;
    default:
      return false;
  }
}

inline bool op_allowed_for_spec(int sg_size, bool allow_mem, bool allow_fp, int op) {
  if (op < 0 || op >= NUM_OPS) return false;
  if (op == OP_WR_RCB_X) return false;  // lift-only
  if (!allow_mem && op >= OP_RD_RCB_S && op <= OP_CWR_RCB_S) return false;
  if (sg_size <= 1 && op >= OP_LANE_ID) return false;
  if (!allow_fp && (op <= OP_FRNDZ || (op >= OP_F32_TO_ORD && op <= OP_CMP_FNE) ||
                    (op >= OP_CVT_F32_F16 && op <= OP_CVT_I32_F32) || op == OP_RED_FMAX)) {
    return false;
  }
  return true;
}

inline bool shfl_imm_allowed(int op, int sg_size, int imm) {
  if (op == OP_SHFL_XOR) {
    if (sg_size == 16) return imm == 1 || imm == 2 || imm == 4 || imm == 8;
    return imm == 1 || imm == 2 || imm == 4 || imm == 8 || imm == 16;
  }
  if (op == OP_SHFL_UP || op == OP_SHFL_DOWN) {
    return imm >= 1 && imm < sg_size;
  }
  if (op == OP_BCAST) {
    return imm >= 0 && imm < sg_size;
  }
  return true;
}

inline int lowest_unwritten_reg(uint32_t wmask) {
  for (int r = 0; r < N_REGS_ACTIVE; ++r) {
    if (((wmask >> r) & 1u) == 0u) return r;
  }
  return -1;
}

inline uint32_t update_wmask(uint32_t wmask, int op, int d) {
  if (op_writes_dst(op) && d >= 0 && d < N_REGS_ACTIVE) wmask |= (1u << d);
  return wmask;
}

}  // namespace simt_ir
