"""SIMT Sub-Group IR v3 Python bindings, SYCL C++ emitter, and canonicalizer."""
from __future__ import annotations
import ctypes
from pathlib import Path
import numpy as np

import os
REPO_ROOT = Path(__file__).resolve().parent.parent
IR_DIR = REPO_ROOT / "ir"
LIB_PATH = Path(os.environ.get("SIMT_VERIFIER_LIB", str(IR_DIR / "libsimt_verifier.so")))

TOK_PAD = 0
TOK_BOS = 1
TOK_EOS = 2
TOK_SEP = 3
TOK_REG_BASE = 4
N_REGS = 16
TOK_OP_BASE = 20
NUM_OPS = 72
TOK_TAG_BASE = 92
TOK_IMM_BASE = 112
MAX_INST = 40
VPT = 8
NUM_UNIV_CONSTS = 16
MAX_POOL_CONSTS = 32

(
    OP_FADD, OP_FSUB, OP_FMUL, OP_FMIN, OP_FMAX, OP_FABS, OP_FNEG, OP_FMA, OP_FRNE, OP_FRNDD, OP_FRNDZ,
    OP_IADD, OP_ISUB, OP_IMUL, OP_MULHI_U, OP_UMIN, OP_UMAX, OP_IMIN, OP_IMAX,
    OP_AND, OP_OR, OP_XOR, OP_NOT, OP_ANDN, OP_SHL_I, OP_SHR_I, OP_ASR_I, OP_SHL_R, OP_SHR_R, OP_IADD_I,
    OP_CTZ, OP_CLZ, OP_POPC, OP_F32_TO_ORD, OP_ORD_TO_F32,
    OP_CMP_FGT, OP_CMP_FGE, OP_CMP_FEQ, OP_CMP_FNE, OP_CMP_IGT, OP_CMP_IEQ, OP_CMP_INE, OP_CMP_UGT,
    OP_SEL, OP_CMOV, OP_MOV, OP_CONST,
    OP_CVT_F32_F16, OP_CVT_F16_F32, OP_CVT_F32_BF16, OP_CVT_BF16_F32, OP_CVT_F32_I32, OP_CVT_I32_F32,
    OP_RD_RCB_S, OP_WR_RCB_S, OP_WR_RCB_X, OP_RD_RC_S, OP_CWR_RCB_S,
    OP_LANE_ID, OP_LANEMASK_LT, OP_SHFL_XOR, OP_SHFL_IDX, OP_SHFL_UP, OP_SHFL_DOWN, OP_BCAST,
    OP_RED_FMAX, OP_RED_IMIN, OP_RED_UMAX, OP_RED_UMIN, OP_RED_IADD, OP_BALLOT, OP_SCAN_EXCL_IADD,
) = range(NUM_OPS)

CONST_UNIV = [
    0x00000000, 0x00000001, 0xFFFFFFFF, 0x0000FFFF,
    0x7FFFFFFF, 0x80000000, 0x3F800000, 0xBF800000,
    0x7F800000, 0xFF800000, 0x0000000F, 0x000000FF,
    0x0000001F, 0x00000020, 0x00007FFF, 0x00008000,
]

IMM_OPS = {
    OP_SHL_I, OP_SHR_I, OP_ASR_I, OP_IADD_I, OP_CONST,
    OP_RD_RCB_S, OP_WR_RCB_S, OP_RD_RC_S, OP_CWR_RCB_S,
    OP_SHFL_XOR, OP_SHFL_UP, OP_SHFL_DOWN, OP_BCAST,
}
COMMUTATIVE_OPS = {
    OP_FADD, OP_FMUL, OP_FMIN, OP_FMAX,
    OP_IADD, OP_IMUL, OP_MULHI_U, OP_UMIN, OP_UMAX, OP_IMIN, OP_IMAX,
    OP_AND, OP_OR, OP_XOR, OP_CMP_FEQ, OP_CMP_FNE, OP_CMP_IEQ, OP_CMP_INE,
}
READS_DST_OPS = {OP_FMA, OP_SEL, OP_CMOV, OP_CWR_RCB_S, OP_WR_RCB_X}
NO_WRITE_DST_OPS = {OP_WR_RCB_S, OP_WR_RCB_X, OP_CWR_RCB_S}
IGNORES_SRC1_OPS = {OP_CONST, OP_RD_RCB_S, OP_RD_RC_S, OP_LANE_ID, OP_LANEMASK_LT}
IGNORES_SRC2_OPS = {
    OP_FABS, OP_FNEG, OP_FRNE, OP_FRNDD, OP_FRNDZ, OP_NOT, OP_CTZ, OP_CLZ, OP_POPC,
    OP_F32_TO_ORD, OP_ORD_TO_F32, OP_MOV,
    OP_CVT_F32_F16, OP_CVT_F16_F32, OP_CVT_F32_BF16, OP_CVT_BF16_F32, OP_CVT_F32_I32, OP_CVT_I32_F32,
    OP_LANE_ID, OP_LANEMASK_LT, OP_RED_FMAX, OP_RED_IMIN, OP_RED_UMAX, OP_RED_UMIN, OP_RED_IADD,
    OP_BALLOT, OP_SCAN_EXCL_IADD,
}


def inst(op: int, d: int, a: int, b: int) -> list[int]:
    b_tok = (TOK_IMM_BASE + b) if (op in IMM_OPS) else (TOK_REG_BASE + b)
    return [TOK_OP_BASE + op, TOK_REG_BASE + d, TOK_REG_BASE + a, b_tok]


def prog(*insts: list[int]) -> list[int]:
    out: list[int] = []
    for it in insts:
        out.extend(it)
    return out


def build_const_pool(literals: list[int]) -> list[int]:
    univ = set(CONST_UNIV)
    pool: list[int] = []
    seen: set[int] = set(univ)
    for lit in literals:
        u = lit & 0xFFFFFFFF
        if u not in seen and len(pool) < MAX_POOL_CONSTS:
            seen.add(u)
            pool.append(u)
    return pool


def op_allowed(sg_size: int, allow_mem: bool, allow_fp: bool, op: int) -> bool:
    if op < 0 or op >= NUM_OPS or op == OP_WR_RCB_X:
        return False
    if not allow_mem and OP_RD_RCB_S <= op <= OP_CWR_RCB_S:
        return False
    if sg_size <= 1 and op >= OP_LANE_ID:
        return False
    if not allow_fp and (
        op <= OP_FRNDZ or (OP_F32_TO_ORD <= op <= OP_CMP_FNE) or (OP_CVT_F32_F16 <= op <= OP_CVT_I32_F32) or op == OP_RED_FMAX
    ):
        return False
    return True


def allowed_tokens_v3(sg_size: int, allow_mem: bool, allow_fp: bool, n_pool: int, wmask: int, gen: list[int], step: int, max_new: int) -> set[int]:
    slot = step & 3
    if slot == 0:
        if step + 4 > max_new:
            return {TOK_EOS}
        s = {TOK_OP_BASE + op for op in range(NUM_OPS) if op_allowed(sg_size, allow_mem, allow_fp, op)}
        if step >= 4:
            s.add(TOK_EOS)
        return s
    if slot == 1:
        op = gen[step - 1] - TOK_OP_BASE
        if op in READS_DST_OPS:
            return {TOK_REG_BASE + r for r in range(N_REGS) if (wmask >> r) & 1}
        nxt = next((r for r in range(N_REGS) if not ((wmask >> r) & 1)), -1)
        return {TOK_REG_BASE + r for r in range(N_REGS) if ((wmask >> r) & 1) or r == nxt}
    if slot == 2:
        op = gen[step - 2] - TOK_OP_BASE
        d = gen[step - 1] - TOK_REG_BASE
        if op in IGNORES_SRC1_OPS:
            return {TOK_REG_BASE}
        if op == OP_MOV and wmask.bit_count() > 1:
            return {TOK_REG_BASE + r for r in range(N_REGS) if ((wmask >> r) & 1) and r != d}
        return {TOK_REG_BASE + r for r in range(N_REGS) if (wmask >> r) & 1}
    op = gen[step - 3] - TOK_OP_BASE
    if op in IMM_OPS:
        if op == OP_SHFL_XOR:
            imms = (1, 2, 4, 8) if sg_size == 16 else (1, 2, 4, 8, 16)
            return {TOK_IMM_BASE + i for i in imms}
        if op in (OP_SHFL_UP, OP_SHFL_DOWN):
            return {TOK_IMM_BASE + i for i in range(1, sg_size)}
        if op == OP_BCAST:
            return {TOK_IMM_BASE + i for i in range(sg_size)}
        if op == OP_CONST:
            return {TOK_IMM_BASE + i for i in range(NUM_UNIV_CONSTS + n_pool)}
        if op in (OP_RD_RCB_S, OP_WR_RCB_S, OP_RD_RC_S, OP_CWR_RCB_S):
            return {TOK_IMM_BASE + i for i in range(VPT)}
        return {TOK_IMM_BASE + i for i in range(32)}
    if op in IGNORES_SRC2_OPS:
        return {TOK_REG_BASE}
    a = gen[step - 1] - TOK_REG_BASE
    if op in COMMUTATIVE_OPS:
        return {TOK_REG_BASE + r for r in range(a + 1) if (wmask >> r) & 1}
    return {TOK_REG_BASE + r for r in range(N_REGS) if (wmask >> r) & 1}


def emit_sycl_cpp(toks: list[int], pool: list[int] | None = None, sg_size: int = 32, n_in: int = 1, n_out: int = 1) -> str:
    pool = pool or []
    lines = []
    for i in range(0, len(toks), 4):
        op = toks[i] - TOK_OP_BASE
        d = f"r{toks[i+1] - TOK_REG_BASE}"
        a = f"r{toks[i+2] - TOK_REG_BASE}"
        b_raw = toks[i + 3]
        b_imm = b_raw - TOK_IMM_BASE
        b = f"r{b_raw - TOK_REG_BASE}"
        if op == OP_FADD: lines.append(f"{d} = f2u(u2f({a}) + u2f({b}));")
        elif op == OP_FSUB: lines.append(f"{d} = f2u(u2f({a}) - u2f({b}));")
        elif op == OP_FMUL: lines.append(f"{d} = f2u(u2f({a}) * u2f({b}));")
        elif op == OP_FMIN: lines.append(f"{d} = f2u(sycl::fmin(u2f({a}), u2f({b})));")
        elif op == OP_FMAX: lines.append(f"{d} = f2u(sycl::fmax(u2f({a}), u2f({b})));")
        elif op == OP_FABS: lines.append(f"{d} = {a} & 0x7FFFFFFFu;")
        elif op == OP_FNEG: lines.append(f"{d} = {a} ^ 0x80000000u;")
        elif op == OP_FMA:  lines.append(f"{d} = f2u(sycl::fma(u2f({a}), u2f({b}), u2f({d})));")
        elif op == OP_FRNE: lines.append(f"{d} = f2u(sycl::rint(u2f({a})));")
        elif op == OP_FRNDD: lines.append(f"{d} = f2u(sycl::floor(u2f({a})));")
        elif op == OP_FRNDZ: lines.append(f"{d} = f2u(sycl::trunc(u2f({a})));")
        elif op == OP_IADD: lines.append(f"{d} = {a} + {b};")
        elif op == OP_ISUB: lines.append(f"{d} = {a} - {b};")
        elif op == OP_IMUL: lines.append(f"{d} = {a} * {b};")
        elif op == OP_MULHI_U: lines.append(f"{d} = sycl::mul_hi({a}, {b});")
        elif op == OP_UMIN: lines.append(f"{d} = sycl::min({a}, {b});")
        elif op == OP_UMAX: lines.append(f"{d} = sycl::max({a}, {b});")
        elif op == OP_IMIN: lines.append(f"{d} = static_cast<uint32_t>(sycl::min(static_cast<int32_t>({a}), static_cast<int32_t>({b})));")
        elif op == OP_IMAX: lines.append(f"{d} = static_cast<uint32_t>(sycl::max(static_cast<int32_t>({a}), static_cast<int32_t>({b})));")
        elif op == OP_AND:  lines.append(f"{d} = {a} & {b};")
        elif op == OP_OR:   lines.append(f"{d} = {a} | {b};")
        elif op == OP_XOR:  lines.append(f"{d} = {a} ^ {b};")
        elif op == OP_NOT:  lines.append(f"{d} = ~{a};")
        elif op == OP_ANDN: lines.append(f"{d} = {a} & ~{b};")
        elif op == OP_SHL_I: lines.append(f"{d} = {a} << {b_imm & 31};")
        elif op == OP_SHR_I: lines.append(f"{d} = {a} >> {b_imm & 31};")
        elif op == OP_ASR_I: lines.append(f"{d} = static_cast<uint32_t>(static_cast<int32_t>({a}) >> {b_imm & 31});")
        elif op == OP_SHL_R: lines.append(f"{d} = {a} << ({b} & 31u);")
        elif op == OP_SHR_R: lines.append(f"{d} = {a} >> ({b} & 31u);")
        elif op == OP_IADD_I: lines.append(f"{d} = {a} + {b_imm}u;")
        elif op == OP_CTZ:  lines.append(f"{d} = sycl::ctz({a});")
        elif op == OP_CLZ:  lines.append(f"{d} = sycl::clz({a});")
        elif op == OP_POPC: lines.append(f"{d} = sycl::popcount({a});")
        elif op == OP_F32_TO_ORD: lines.append(f"{d} = ({a} ^ (static_cast<uint32_t>(static_cast<int32_t>({a}) >> 31) | 0x80000000u));")
        elif op == OP_ORD_TO_F32: lines.append(f"{d} = ({a} ^ (({a} & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu));")
        elif op == OP_CMP_FGT: lines.append(f"{d} = (u2f({a}) > u2f({b})) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_CMP_FGE: lines.append(f"{d} = (u2f({a}) >= u2f({b})) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_CMP_FEQ: lines.append(f"{d} = (u2f({a}) == u2f({b})) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_CMP_FNE: lines.append(f"{d} = (u2f({a}) != u2f({b})) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_CMP_IGT: lines.append(f"{d} = (static_cast<int32_t>({a}) > static_cast<int32_t>({b})) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_CMP_IEQ: lines.append(f"{d} = ({a} == {b}) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_CMP_INE: lines.append(f"{d} = ({a} != {b}) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_CMP_UGT: lines.append(f"{d} = ({a} > {b}) ? 0xFFFFFFFFu : 0u;")
        elif op == OP_SEL:  lines.append(f"{d} = ({d} != 0u) ? {a} : {b};")
        elif op == OP_CMOV: lines.append(f"if ({a} != 0u) {d} = {b};")
        elif op == OP_MOV:  lines.append(f"{d} = {a};")
        elif op == OP_CONST:
            cval = CONST_UNIV[b_imm] if b_imm < NUM_UNIV_CONSTS else pool[b_imm - NUM_UNIV_CONSTS]
            lines.append(f"{d} = 0x{cval:08X}u;")
        elif op == OP_CVT_F32_F16: lines.append(f"{d} = static_cast<uint32_t>(sycl::bit_cast<uint16_t>(static_cast<sycl::half>(u2f({a}))));")
        elif op == OP_CVT_F16_F32: lines.append(f"{d} = f2u(static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>({a} & 0xFFFFu))));")
        elif op == OP_CVT_F32_BF16: lines.append(f"{d} = static_cast<uint32_t>(sycl::bit_cast<uint16_t>(static_cast<sycl::ext::oneapi::bfloat16>(u2f({a}))));")
        elif op == OP_CVT_BF16_F32: lines.append(f"{d} = ({a} & 0xFFFFu) << 16;")
        elif op == OP_CVT_F32_I32: lines.append(f"{d} = cvt_f32_i32_sat(u2f({a}));")
        elif op == OP_CVT_I32_F32: lines.append(f"{d} = f2u(static_cast<float>(static_cast<int32_t>({a})));")
        elif op == OP_LANE_ID: lines.append(f"{d} = lane;")
        elif op == OP_LANEMASK_LT: lines.append(f"{d} = (lane == 0u) ? 0u : ((1u << lane) - 1u);")
        elif op == OP_SHFL_XOR: lines.append(f"{d} = sycl::permute_group_by_xor(sg, {a}, {b_imm}u);")
        elif op == OP_SHFL_IDX: lines.append(f"{d} = sycl::select_from_group(sg, {a}, {b} & {sg_size - 1}u);")
        elif op == OP_SHFL_UP: lines.append(f"{d} = sycl::shift_group_right(sg, {a}, {b_imm}u);")
        elif op == OP_SHFL_DOWN: lines.append(f"{d} = sycl::shift_group_left(sg, {a}, {b_imm}u);")
        elif op == OP_BCAST: lines.append(f"{d} = sycl::group_broadcast(sg, {a}, {b_imm}u);")
        elif op == OP_RED_FMAX: lines.append(f"{d} = f2u(sycl::reduce_over_group(sg, u2f({a}), sycl::maximum<float>()));")
        elif op == OP_RED_IMIN: lines.append(f"{d} = static_cast<uint32_t>(sycl::reduce_over_group(sg, static_cast<int32_t>({a}), sycl::minimum<int32_t>()));")
        elif op == OP_RED_UMAX: lines.append(f"{d} = sycl::reduce_over_group(sg, {a}, sycl::maximum<uint32_t>());")
        elif op == OP_RED_UMIN: lines.append(f"{d} = sycl::reduce_over_group(sg, {a}, sycl::minimum<uint32_t>());")
        elif op == OP_RED_IADD: lines.append(f"{d} = sycl::reduce_over_group(sg, {a}, sycl::plus<uint32_t>());")
        elif op == OP_BALLOT: lines.append(f"{d} = 0u; sycl::ext::oneapi::group_ballot(sg, {a} != 0u).extract_bits({d});")
        elif op == OP_SCAN_EXCL_IADD: lines.append(f"{d} = sycl::exclusive_scan_over_group(sg, {a}, sycl::plus<uint32_t>());")
    return "\n".join(lines)


class SimtVerifierV3:
    def __init__(self, so_path: Path = LIB_PATH):
        self.lib = ctypes.CDLL(str(so_path))
        self.lib.simt_eval_probes.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ]
        self.lib.simt_score_against_ref.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ]
        self.lib.simt_dce.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)]
        self.lib.simt_dce.restype = ctypes.c_int
        self.lib.simt_peephole_optimize.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.simt_peephole_optimize.restype = ctypes.c_int

    def eval_probes(self, progs_2d: np.ndarray, lens: np.ndarray, sg_size: int, n_in: int, n_out: int,
                    inputs: np.ndarray, pool: list[int] | None = None, nthreads: int = 16):
        n_progs, stride = progs_2d.shape
        n_cases = inputs.shape[0]
        p_arr = np.ascontiguousarray(progs_2d, dtype=np.int32)
        l_arr = np.ascontiguousarray(lens, dtype=np.int32)
        in_arr = np.ascontiguousarray(inputs, dtype=np.uint32)
        pool_arr = np.ascontiguousarray(pool or [], dtype=np.uint32)
        out = np.zeros((n_progs, n_cases, sg_size, n_out), dtype=np.uint32)
        costs = np.zeros(n_progs, dtype=np.int32)
        lives = np.zeros(n_progs, dtype=np.int32)
        self.lib.simt_eval_probes(
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), stride,
            l_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), n_progs,
            sg_size, n_in, n_out,
            in_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), n_cases,
            pool_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(pool_arr) else None, len(pool_arr),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            costs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            lives.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), nthreads,
        )
        return out, costs, lives

    def peephole(self, toks: list[int], sg_size: int, n_in: int, n_out: int,
                 inputs: np.ndarray, ref_outputs: np.ndarray, pool: list[int] | None = None) -> list[int]:
        arr = np.ascontiguousarray(toks, dtype=np.int32)
        in_arr = np.ascontiguousarray(inputs, dtype=np.uint32)
        ref_arr = np.ascontiguousarray(ref_outputs, dtype=np.uint32)
        pool_arr = np.ascontiguousarray(pool or [], dtype=np.uint32)
        out = np.zeros(len(toks), dtype=np.int32)
        k = self.lib.simt_peephole_optimize(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(toks),
            sg_size, n_in, n_out,
            in_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ref_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), inputs.shape[0],
            pool_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if len(pool_arr) else None, len(pool_arr),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return out[:k].tolist()


def canonicalize_ir(toks: list[int], n_in: int = 1, n_out: int = 1) -> list[int]:
    """Renumber scratch registers in topological read-before-write order, then sort commutative operands."""
    pinned = max(n_in, n_out)
    cur = list(toks)
    for _ in range(2):
        reg_map = {r: r for r in range(pinned)}
        nxt = pinned
        nxt_out: list[int] = []
        for i in range(0, len(cur), 4):
            op = cur[i] - TOK_OP_BASE
            d = cur[i + 1] - TOK_REG_BASE
            a = cur[i + 2] - TOK_REG_BASE
            b_raw = cur[i + 3]
            if op not in IGNORES_SRC1_OPS:
                if a not in reg_map:
                    reg_map[a] = nxt; nxt += 1
                na = reg_map[a]
            else:
                na = 0
            if op in IMM_OPS:
                nb_tok = b_raw
            elif op in IGNORES_SRC2_OPS:
                nb_tok = TOK_REG_BASE
            else:
                b = b_raw - TOK_REG_BASE
                if b not in reg_map:
                    reg_map[b] = nxt; nxt += 1
                nb = reg_map[b]
                if op in COMMUTATIVE_OPS and nb > na:
                    na, nb = nb, na
                nb_tok = TOK_REG_BASE + nb
            if op in READS_DST_OPS and d not in reg_map:
                reg_map[d] = nxt; nxt += 1
            if d not in reg_map:
                reg_map[d] = nxt; nxt += 1
            nd = reg_map[d]
            nxt_out.extend([TOK_OP_BASE + op, TOK_REG_BASE + nd, TOK_REG_BASE + na, nb_tok])
        if nxt_out == cur:
            break
        cur = nxt_out
    return cur
