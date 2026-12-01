"""Holdout task specs, lifted incumbents, adversarial 64/4096 probe suites, and frozen const_pools."""
from __future__ import annotations
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from . import emitter as E


def f2u(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


@dataclass
class HoldoutSpec:
    name: str
    sg_size: int
    n_in: int
    n_out: int
    allow_fp: int
    pool: list[int]
    incumbent: list[int]
    inp64: np.ndarray
    ref64: np.ndarray
    inp4096: np.ndarray
    ref4096: np.ndarray
    spec_2p32: str | None = None


def _eval_ref(toks: list[int], sg: int, nin: int, inp: np.ndarray, pool: list[int]) -> np.ndarray:
    v = E.SimtVerifierV3()
    arr = np.array([toks], dtype=np.int32)
    lens = np.array([len(toks)], dtype=np.int32)
    out, _, _ = v.eval_probes(arr, lens, sg, nin, 1, inp, pool=pool, nthreads=4)
    return out[0]


def _make_f32_probes(n_cases: int, sg: int, seed: int, extra: list[int] | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 2**32, size=(n_cases, sg, 1), dtype=np.uint32)
    # Replace NaNs/Infs with finite values for finite-domain specs
    f = arr.view(np.float32)
    bad = ~np.isfinite(f)
    f[bad] = 1.25
    corners = [
        0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x00000001, 0x80000001,
        f2u(0.25), f2u(0.75), f2u(1.25), f2u(1.75), f2u(2.5), f2u(3.5), f2u(5.0), f2u(6.0),
        f2u(-0.25), f2u(-5.0), f2u(448.0), f2u(-448.0),
    ] + (extra or [])
    for i, u in enumerate(corners):
        if i < n_cases:
            arr[i, 0, 0] = u & 0xFFFFFFFF
            if sg > 1:
                arr[i, :, 0] = u & 0xFFFFFFFF
                arr[i, sg // 2, 0] = f2u(0.5)
    return arr


def build_h5() -> HoldoutSpec:
    # H5: sg_top2_sum_sg32 (top1 + top2 across 32 lanes, ties at max count twice)
    # Incumbent: 2-pass RED_FMAX + CMP_FEQ + RED_IADD + CMP_IEQ(1) + SEL + RED_FMAX + FADD
    inc = E.prog(
        E.inst(E.OP_RED_FMAX, 1, 0, 0),
        E.inst(E.OP_CMP_FEQ, 2, 0, 1),
        E.inst(E.OP_CONST, 3, 0, 1),       # 1
        E.inst(E.OP_AND, 3, 2, 3),         # eq ? 1 : 0
        E.inst(E.OP_RED_IADD, 4, 3, 0),    # count_max1
        E.inst(E.OP_CONST, 5, 0, 1),       # 1
        E.inst(E.OP_CMP_IEQ, 6, 4, 5),     # count_max1 == 1
        E.inst(E.OP_AND, 7, 6, 2),         # count==1 && eq
        E.inst(E.OP_CONST, 8, 0, 9),       # -inf
        E.inst(E.OP_SEL, 7, 8, 0),         # r7 = (r7 != 0) ? -inf : r0
        E.inst(E.OP_RED_FMAX, 9, 7, 0),    # max2
        E.inst(E.OP_FADD, 0, 1, 9),        # max1 + max2
    )
    inp64 = _make_f32_probes(64, 32, 501)
    inp4096 = _make_f32_probes(4096, 32, 502)
    tie_pairs = [(0,1),(0,2),(0,3),(0,4),(0,8),(0,16),(0,31),(1,2),(3,4),(5,12),(14,15),(30,31)]
    tie_triples = [(0,1,2),(0,15,31)]
    for arr in (inp64, inp4096):
        idx = 0
        for a, b in tie_pairs:
            arr[idx, :, 0] = f2u(1.0)
            arr[idx, a, 0] = f2u(7.5)
            arr[idx, b, 0] = f2u(7.5)
            idx += 1
        for a, b, c in tie_triples:
            arr[idx, :, 0] = f2u(-2.0)
            arr[idx, a, 0] = f2u(4.25)
            arr[idx, b, 0] = f2u(4.25)
            arr[idx, c, 0] = f2u(4.25)
            idx += 1
        for l in (0, 1, 15, 16, 31):
            arr[idx, :, 0] = f2u(-1.5)
            arr[idx, l, 0] = f2u(9.0)
            idx += 1
        arr[idx, :, 0] = f2u(3.0); idx += 1
        arr[idx, :, 0] = 0x80000000; arr[idx, 0, 0] = 0x00000000; idx += 1
    return HoldoutSpec("H5", 32, 1, 1, 1, [], inc, inp64, _eval_ref(inc, 32, 1, inp64, []), inp4096, _eval_ref(inc, 32, 1, inp4096, []))


def _staircase_incumbent(thresholds: list[float]) -> tuple[list[int], list[int]]:
    # pool[0..6] = thresholds
    # r1 = abs(x), r2 = sign(x) = (x < 0) ? 8 : 0
    # r3 = sum(r1 >/>= th[i])
    pool = [f2u(t) for t in thresholds] + [
        f2u(6.0), f2u(0.5), f2u(2.0), f2u(4.0),
        0x00800000, 0x007FFFFF, 0x00400000, 0x00200000, 0x00600000, 0x01800000,
        0x3E400000, 0x3EFFFFFF, 0x3F7FFFFF, 0x4B000000, 0x00000007, 0x00000008,
        0x0000007E, 0x0000007F, 0x3D800000,
    ]
    inc = [
        *E.inst(E.OP_FABS, 1, 0, 0),
        *E.inst(E.OP_CONST, 2, 0, 0),  # 0.0f
        *E.inst(E.OP_CMP_FGT, 3, 2, 0),  # 0 > x  <=> x < 0
        *E.inst(E.OP_SHR_I, 2, 3, 28),   # 0x8 or 0x0
        *E.inst(E.OP_CONST, 4, 0, 0),    # acc = 0
    ]
    for idx in range(7):
        inc.extend(E.inst(E.OP_CONST, 5, 0, E.NUM_UNIV_CONSTS + idx))
        cmp_op = E.OP_CMP_FGE if (thresholds[0] != 0.25 and idx in (1, 3, 5)) else E.OP_CMP_FGT
        inc.extend(E.inst(cmp_op, 6, 1, 5))
        inc.extend(E.inst(E.OP_CONST, 7, 0, 1))
        inc.extend(E.inst(E.OP_AND, 6, 6, 7))
        inc.extend(E.inst(E.OP_IADD, 4, 4, 6))
    inc.extend(E.inst(E.OP_OR, 0, 4, 2))
    return inc, pool


def build_h2() -> HoldoutSpec:
    th = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    inc, pool = _staircase_incumbent(th)
    extra = [f2u(t) + d for t in th for d in (-1, 0, 1)]
    inp64 = _make_f32_probes(64, 1, 201, extra)
    inp4096 = _make_f32_probes(4096, 1, 202, extra)
    return HoldoutSpec("H2", 1, 1, 1, 1, pool, inc, inp64, _eval_ref(inc, 1, 1, inp64, pool), inp4096, _eval_ref(inc, 1, 1, inp4096, pool), "deepseek_encode_fp4")


def build_h1() -> HoldoutSpec:
    th = [0.25 + 2**-10, 0.75 - 2**-9, 1.25 + 2**-8, 1.75 - 2**-8, 2.5 + 2**-7, 3.5 - 2**-7, 5.0 + 2**-6]
    inc, pool = _staircase_incumbent(th)
    extra = [f2u(t) + d for t in th for d in (-1, 0, 1)]
    inp64 = _make_f32_probes(64, 1, 101, extra)
    inp4096 = _make_f32_probes(4096, 1, 102, extra)
    return HoldoutSpec("H1", 1, 1, 1, 1, pool, inc, inp64, _eval_ref(inc, 1, 1, inp64, pool), inp4096, _eval_ref(inc, 1, 1, inp4096, pool), "mxfp4_e2m1_bf16")


def build_h3() -> HoldoutSpec:
    # H3: fp8_e4m3fn_clamped on |x| <= 448.0f
    pool = [
        (121 << 23), (141 << 23), (((7 - 127) & 0xFF) << 23), 0x0007FFFF,
        0x0000007E, 0x0000007F, 0x43E00000, 0x3C800000,
    ]
    inc = E.prog(
        E.inst(E.OP_CONST, 1, 0, 4),        # 0x7FFFFFFF
        E.inst(E.OP_AND, 2, 0, 1),          # f_bits = |x|
        E.inst(E.OP_CONST, 3, 0, 5),        # 0x80000000
        E.inst(E.OP_AND, 4, 0, 3),          # sign
        E.inst(E.OP_SHR_I, 4, 4, 24),       # sign >> 24
        # denorm path: r5 = f2u(u2f(f_bits) + u2f(141<<23)) - (141<<23)
        E.inst(E.OP_CONST, 6, 0, 17),       # 141<<23
        E.inst(E.OP_FADD, 5, 2, 6),
        E.inst(E.OP_ISUB, 5, 5, 6),
        # normal path: mant_odd = (f_bits >> 20) & 1; f_bits + ((7-127)<<23) + 0x7FFFF + mant_odd
        E.inst(E.OP_SHR_I, 7, 2, 20),
        E.inst(E.OP_CONST, 8, 0, 1),
        E.inst(E.OP_AND, 7, 7, 8),
        E.inst(E.OP_CONST, 9, 0, 18),       # (7-127)<<23
        E.inst(E.OP_CONST, 10, 0, 19),      # 0x7FFFF
        E.inst(E.OP_IADD, 11, 2, 9),
        E.inst(E.OP_IADD, 11, 11, 10),
        E.inst(E.OP_IADD, 11, 11, 7),
        E.inst(E.OP_SHR_I, 11, 11, 20),
        E.inst(E.OP_CONST, 12, 0, 20),      # 0x7E
        E.inst(E.OP_UMIN, 11, 11, 12),
        # select denorm vs normal: f_bits < (121<<23) <=> (121<<23) > f_bits
        E.inst(E.OP_CONST, 13, 0, 16),      # 121<<23
        E.inst(E.OP_CMP_UGT, 14, 13, 2),
        E.inst(E.OP_SEL, 14, 5, 11),
        E.inst(E.OP_OR, 0, 14, 4),
    )
    inp64 = _make_f32_probes(64, 1, 301)
    inp4096 = _make_f32_probes(4096, 1, 302)
    # Clamp all inputs to |x| <= 448.0f
    for arr in (inp64, inp4096):
        u = arr.view(np.uint32)
        s = u & 0x80000000
        a = np.minimum(u & 0x7FFFFFFF, 0x43E00000)
        arr[:] = (s | a).view(np.uint32)
    return HoldoutSpec("H3", 1, 1, 1, 1, pool, inc, inp64, _eval_ref(inc, 1, 1, inp64, pool), inp4096, _eval_ref(inc, 1, 1, inp4096, pool), "fp8_e4m3fn_clamped")


def build_h4() -> HoldoutSpec:
    # H4: compact_mask_vpt4_sg16 (r0=keep_pred, r1=base_offset -> r1 + excl_scan(keep != 0))
    inc = E.prog(
        E.inst(E.OP_CONST, 2, 0, 0),
        E.inst(E.OP_CMP_INE, 3, 0, 2),
        E.inst(E.OP_CONST, 4, 0, 1),
        E.inst(E.OP_AND, 3, 3, 4),
        E.inst(E.OP_SCAN_EXCL_IADD, 5, 3, 0),
        E.inst(E.OP_IADD, 0, 1, 5),
    )
    rng = np.random.default_rng(401)
    inp64 = rng.integers(0, 2, size=(64, 16, 2), dtype=np.uint32)
    inp64[:, :, 1] = rng.integers(0, 1000, size=(64, 16), dtype=np.uint32)
    inp4096 = rng.integers(0, 2, size=(4096, 16, 2), dtype=np.uint32)
    inp4096[:, :, 1] = rng.integers(0, 1000, size=(4096, 16), dtype=np.uint32)
    return HoldoutSpec("H4", 16, 2, 1, 0, [], inc, inp64, _eval_ref(inc, 16, 2, inp64, []), inp4096, _eval_ref(inc, 16, 2, inp4096, []))


_MAG_POOL = [
    f2u(0.25), f2u(0.75), f2u(1.25), f2u(1.75), f2u(2.5), f2u(3.5), f2u(5.0), f2u(6.0),
    0x3E800000, 0x3EC00000, 0x3F000000, 0x3F400000, 0x3FC00000, 0x40000000, 0x40400000, 0x40800000,
    0x40C00000, 0x3E400000, 0x3E000000, 0x00800000, 0x00600000, 0x005FFFFF, 0x00400000, 0x00200000,
    0x001FFFFF, 0x003FFFFF, 0x007FFFFF, 0x00000007, 0x0000007E, 0x0000007F, 0x3F7FFFFF, 0x3EFFFFFF,
][:32]

def _mag_staircase(thresholds: list[float], ge_mask: int) -> list[int]:
    inc = [*E.inst(E.OP_CONST, 4, 0, 0)]
    for idx in range(7):
        inc.extend(E.inst(E.OP_CONST, 5, 0, E.NUM_UNIV_CONSTS + idx))
        cmp_op = E.OP_CMP_FGE if ((ge_mask >> idx) & 1) else E.OP_CMP_FGT
        inc.extend(E.inst(cmp_op, 6, 0, 5))
        inc.extend(E.inst(E.OP_CONST, 7, 0, 1))
        inc.extend(E.inst(E.OP_AND, 6, 6, 7))
        inc.extend(E.inst(E.OP_IADD, 4, 4, 6))
    inc.extend(E.inst(E.OP_MOV, 0, 4, 0))
    return inc

def _make_mag_probes(n_cases: int, thresholds: list[float], seed: int, max_val: float | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if max_val is not None and len(thresholds) == 2:
        # H3_mag: stratify across exponents 118..135 (0x3B000000..0x43E00000)
        exps = rng.integers(118, 136, size=n_cases, dtype=np.uint32)
        mants = rng.integers(0, 1 << 23, size=n_cases, dtype=np.uint32)
        u = np.minimum((exps << 23) | mants, f2u(max_val))
        specials = [0, 1, (121 << 23) - 1, 121 << 23, (121 << 23) + 1, f2u(max_val) - 1, f2u(max_val)]
        for i, s in enumerate(specials):
            if i < n_cases: u[i] = s
        return u.reshape(n_cases, 1, 1)
    # H1_mag / H2_mag: stratify evenly across all 8 bins
    edges = [0] + [f2u(t) for t in thresholds] + [0x7F800000]
    vals = []
    per_bin = max(1, n_cases // 8)
    for b in range(8):
        lo, hi = edges[b], edges[b + 1]
        vals.append(lo)
        if b > 0: vals.append(lo + 1)
        if hi - lo > 2: vals.append(hi - 1)
        while len(vals) < (b + 1) * per_bin:
            vals.append(int(rng.integers(lo, hi)))
    while len(vals) < n_cases:
        b = len(vals) % 8
        vals.append(int(rng.integers(edges[b], edges[b + 1])))
    return np.array(vals[:n_cases], dtype=np.uint32).reshape(n_cases, 1, 1)

def build_h1_mag() -> HoldoutSpec:
    th = [0.25 + 2**-10, 0.75 - 2**-9, 1.25 + 2**-8, 1.75 - 2**-8, 2.5 + 2**-7, 3.5 - 2**-7, 5.0 + 2**-6]
    pool = [f2u(t) for t in th] + _MAG_POOL[7:32]
    inc = _mag_staircase(th, 0b0101010)
    inp64 = _make_mag_probes(64, th, 1101)
    inp4096 = _make_mag_probes(4096, th, 1102)
    return HoldoutSpec("H1_mag", 1, 1, 1, 1, pool, inc, inp64, _eval_ref(inc, 1, 1, inp64, pool), inp4096, _eval_ref(inc, 1, 1, inp4096, pool), "mxfp4_e2m1_bf16_mag")

def build_h2_mag() -> HoldoutSpec:
    th = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    pool = list(_MAG_POOL)
    inc = _mag_staircase(th, 0)
    inp64 = _make_mag_probes(64, th, 1201)
    inp4096 = _make_mag_probes(4096, th, 1202)
    return HoldoutSpec("H2_mag", 1, 1, 1, 1, pool, inc, inp64, _eval_ref(inc, 1, 1, inp64, pool), inp4096, _eval_ref(inc, 1, 1, inp4096, pool), "deepseek_encode_fp4_mag")

def build_h3_mag() -> HoldoutSpec:
    pool = [(121 << 23), (141 << 23), (((7 - 127) & 0xFF) << 23), 0x0007FFFF, 0x0000007E, 0x0000007F, 0x43E00000, 0x3C800000]
    inc = E.prog(
        E.inst(E.OP_CONST, 6, 0, 17), E.inst(E.OP_FADD, 5, 0, 6), E.inst(E.OP_ISUB, 5, 5, 6),
        E.inst(E.OP_SHR_I, 7, 0, 20), E.inst(E.OP_CONST, 8, 0, 1), E.inst(E.OP_AND, 7, 7, 8),
        E.inst(E.OP_CONST, 9, 0, 18), E.inst(E.OP_CONST, 10, 0, 19),
        E.inst(E.OP_IADD, 11, 0, 9), E.inst(E.OP_IADD, 11, 11, 10), E.inst(E.OP_IADD, 11, 11, 7),
        E.inst(E.OP_SHR_I, 11, 11, 20), E.inst(E.OP_CONST, 12, 0, 20), E.inst(E.OP_UMIN, 11, 11, 12),
        E.inst(E.OP_CONST, 13, 0, 16), E.inst(E.OP_CMP_UGT, 14, 13, 0), E.inst(E.OP_SEL, 14, 5, 11),
        E.inst(E.OP_MOV, 0, 14, 0),
    )
    inp64 = _make_mag_probes(64, [0.001953125, 448.0], 1301, max_val=448.0)
    inp4096 = _make_mag_probes(4096, [0.001953125, 448.0], 1302, max_val=448.0)
    return HoldoutSpec("H3_mag", 1, 1, 1, 1, pool, inc, inp64, _eval_ref(inc, 1, 1, inp64, pool), inp4096, _eval_ref(inc, 1, 1, inp4096, pool), "fp8_e4m3fn_clamped_mag")

ALL_HOLDOUTS = {
    "H1": build_h1,
    "H2": build_h2,
    "H3": build_h3,
    "H4": build_h4,
    "H5": build_h5,
    "H1_mag": build_h1_mag,
    "H2_mag": build_h2_mag,
    "H3_mag": build_h3_mag,
}
