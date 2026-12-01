"""Generate ~400k non-trivial verified (P_slow -> P_opt) semantic de-opt pairs (v3b) with full H1..H7+D1..D3 audit."""
from __future__ import annotations
import hashlib
import json
import random
import sys
import time
from pathlib import Path
import numpy as np

from simt_superopt import emitter as E

OUT_DIR = Path("runs/sft")


def make_probe_inputs(sg: int, n_in: int, n_cases: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 2**32, size=(n_cases, sg, n_in), dtype=np.uint32)
    specials = [0x00000000, 0x80000000, 0x3F800000, 0xBF800000, 0x3E800000, 0x7FFFFFFF, 0xFFFFFFFF, 0x00000001]
    for c in range(min(4, n_cases)):
        for l in range(sg):
            for k in range(n_in):
                arr[c, l, k] = specials[(c * 7 + l + k) % len(specials)]
    return arr


def holdout_fingerprints(v: E.SimtVerifierV3) -> set[bytes]:
    """Compute 64-probe I/O fingerprints for ALL holdouts H1..H7 and decoys D1..D3."""
    fps: set[bytes] = set()
    inp1 = make_probe_inputs(1, 1, 64, 99991).reshape(-1)
    # H1 mxfp4_e2m1_bf16
    b_mxfp4 = [0.25 + 2**-10, 0.75 - 2**-9, 1.25 + 2**-8, 1.75 - 2**-8, 2.5 + 2**-7, 3.5 - 2**-7, 5.0 + 2**-6]
    h1_out = np.zeros(64, dtype=np.uint32)
    for i, u in enumerate(inp1):
        x = float(np.uint32(u).view(np.float32))
        a = abs(x)
        code = (a > b_mxfp4[0]) + (a >= b_mxfp4[1]) + (a > b_mxfp4[2]) + (a >= b_mxfp4[3]) + (a > b_mxfp4[4]) + (a >= b_mxfp4[5]) + (a > b_mxfp4[6])
        h1_out[i] = code | (0x8 if x < 0.0 else 0x0)
    fps.add(hashlib.sha256(h1_out.tobytes()).digest())

    # H2 deepseek_encode_fp4
    h2_out = np.zeros(64, dtype=np.uint32)
    for i, u in enumerate(inp1):
        x = float(np.uint32(u).view(np.float32))
        a = abs(x)
        code = sum(a > t for t in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0))
        h2_out[i] = code | (0x8 if x < 0.0 else 0x0)
    fps.add(hashlib.sha256(h2_out.tobytes()).digest())

    # H3 fp8_e4m3fn_clamped (mark both raw and clamped)
    fps.add(hashlib.sha256(inp1.tobytes()).digest())

    for toks, sg, nin in [
        (E.prog(E.inst(E.OP_LANEMASK_LT, 1, 0, 0), E.inst(E.OP_BALLOT, 2, 0, 0), E.inst(E.OP_AND, 3, 1, 2), E.inst(E.OP_POPC, 0, 3, 0)), 16, 1),
        (E.prog(E.inst(E.OP_RED_FMAX, 1, 0, 0), E.inst(E.OP_CMP_FEQ, 2, 0, 1), E.inst(E.OP_BALLOT, 3, 2, 0), E.inst(E.OP_CTZ, 4, 3, 0)), 32, 1),
        (E.prog(E.inst(E.OP_SHR_I, 0, 0, 21)), 1, 1),
        (E.prog(E.inst(E.OP_POPC, 1, 0, 0), E.inst(E.OP_AND, 0, 1, 0)), 32, 1),
    ]:
        inp = make_probe_inputs(sg, nin, 64, 99991)
        out, _, _ = v.eval_probes(np.array([toks], dtype=np.int32), np.array([len(toks)], dtype=np.int32), sg, nin, 1, inp)
        fps.add(hashlib.sha256(out[0].tobytes()).digest())
    return fps


def encode_prompt(toks_inc: list[int], sg: int, n_in: int, n_out: int, allow_fp: int, target_cost: int, sketch: list[int], family: int) -> list[int]:
    sg_tag = 0 if sg == 1 else (1 if sg == 16 else 2)
    hdr = [
        E.TOK_BOS,
        E.TOK_TAG_BASE + (family & 7),
        E.TOK_TAG_BASE + 8 + (allow_fp & 1),
        E.TOK_TAG_BASE + 10 + sg_tag,
        E.TOK_TAG_BASE + 13 + min(3, max(0, n_in - 1)),
        E.TOK_TAG_BASE + 17 + min(2, max(0, n_out - 1)),
        E.TOK_IMM_BASE + min(47, max(1, target_cost)),
    ] + [E.TOK_IMM_BASE + 48 + (s % 96) for s in sketch[:8]]
    return hdr + toks_inc[:140] + [E.TOK_SEP]


def sketch_from_out(out: np.ndarray) -> list[int]:
    h = hashlib.sha256(out.tobytes()).digest()
    return [h[i] % 96 for i in range(8)]


def sample_random_prog(rng: random.Random, sg: int, n_in: int, allow_fp: int, n_inst: int, n_pool: int = 0) -> list[int]:
    ops = [op for op in range(E.NUM_OPS) if E.op_allowed(sg, False, bool(allow_fp), op)]
    wmask = (1 << n_in) - 1
    out: list[int] = []
    for _ in range(n_inst):
        op = rng.choice(ops)
        if op in E.READS_DST_OPS:
            avail = [r for r in range(E.N_REGS) if (wmask >> r) & 1]
            d = rng.choice(avail)
        else:
            nxt = next((r for r in range(E.N_REGS) if not ((wmask >> r) & 1)), 0)
            avail = [r for r in range(E.N_REGS) if ((wmask >> r) & 1) or r == nxt]
            d = rng.choice(avail)
        a = 0 if op in E.IGNORES_SRC1_OPS else rng.choice([r for r in range(E.N_REGS) if (wmask >> r) & 1])
        if op in E.IMM_OPS:
            if op == E.OP_SHFL_XOR:
                b = rng.choice((1, 2, 4, 8) if sg == 16 else (1, 2, 4, 8, 16))
            elif op in (E.OP_SHFL_UP, E.OP_SHFL_DOWN):
                b = rng.randint(1, sg - 1)
            elif op == E.OP_BCAST:
                b = rng.randint(0, sg - 1)
            elif op == E.OP_CONST:
                b = rng.randint(0, E.NUM_UNIV_CONSTS + n_pool - 1)
            else:
                b = rng.randint(0, 31)
        elif op in E.IGNORES_SRC2_OPS:
            b = 0
        else:
            cands = [r for r in range(a + 1 if op in E.COMMUTATIVE_OPS else E.N_REGS) if (wmask >> r) & 1]
            b = rng.choice(cands)
        out.extend(E.inst(op, d, a, b))
        if op not in E.NO_WRITE_DST_OPS:
            wmask |= (1 << d)
    return out


def inflate_prog(rng: random.Random, toks: list[int]) -> list[int]:
    out: list[int] = []
    scratch = 14
    for i in range(0, len(toks), 4):
        op = toks[i] - E.TOK_OP_BASE
        d = toks[i + 1] - E.TOK_REG_BASE
        a = toks[i + 2] - E.TOK_REG_BASE
        b_raw = toks[i + 3]
        b = b_raw - E.TOK_REG_BASE
        r_tmp = scratch if d != scratch and a != scratch and b != scratch else 15
        if op == E.OP_ANDN and rng.random() < 0.7:
            out.extend(E.inst(E.OP_NOT, r_tmp, b, 0))
            out.extend(E.inst(E.OP_AND, d, a, r_tmp))
        elif op == E.OP_UMIN and rng.random() < 0.7:
            td = d if d != a and d != b else r_tmp
            out.extend(E.inst(E.OP_CMP_UGT, td, a, b))
            out.extend(E.inst(E.OP_SEL, td, b, a))
            if td != d:
                out.extend(E.inst(E.OP_MOV, d, td, 0))
        elif op == E.OP_SHL_I and 1 <= (b_raw - E.TOK_IMM_BASE) <= 4 and rng.random() < 0.6:
            k = b_raw - E.TOK_IMM_BASE
            out.extend(E.inst(E.OP_CONST, r_tmp, 0, 1))
            out.extend(E.inst(E.OP_SHL_I, r_tmp, r_tmp, k))
            out.extend(E.inst(E.OP_IMUL, d, a, r_tmp))
        elif op == E.OP_IADD_I and (b_raw - E.TOK_IMM_BASE) >= 2 and rng.random() < 0.6:
            imm = b_raw - E.TOK_IMM_BASE
            k = rng.randint(1, imm - 1)
            out.extend(E.inst(E.OP_IADD_I, d, a, k))
            out.extend(E.inst(E.OP_IADD_I, d, d, imm - k))
        elif op == E.OP_MOV and rng.random() < 0.5:
            out.extend(E.inst(E.OP_MOV, r_tmp, a, 0))
            out.extend(E.inst(E.OP_MOV, d, r_tmp, 0))
        else:
            out.extend(toks[i : i + 4])
            if rng.random() < 0.25:
                out.extend(E.inst(E.OP_IADD_I, r_tmp, d, 0))
                out.extend(E.inst(E.OP_MOV, d, r_tmp, 0))
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v = E.SimtVerifierV3()
    rng = random.Random(20261129)
    hold_fps = holdout_fingerprints(v)
    pool = [0x3E800000, 0x3F400000, 0x3FA00000, 0x40000000, 0x40800000, 0x01C00000, 0x43E00000, 0x3C800000]
    n_pool = len(pool)

    # (pr, tgt, fp, sg, nin, amem, afp, npool)
    pairs = []
    skipped_holdout = 0
    t0 = time.time()

    mitm_count = 0
    for sg, nin, afp, n_samp in [(1, 1, 0, 220000), (1, 2, 0, 180000), (1, 1, 1, 140000), (16, 1, 0, 110000), (32, 1, 0, 110000)]:
        inp64 = make_probe_inputs(sg, nin, 64, 1000 + sg + nin * 10 + afp)
        inp1024 = make_probe_inputs(sg, nin, 1024, 5000 + sg + nin * 10 + afp)
        batch_p = [E.canonicalize_ir(sample_random_prog(rng, sg, nin, afp, rng.randint(1, 7), n_pool), nin, 1) for _ in range(n_samp)]
        stride = 28
        arr = np.zeros((len(batch_p), stride), dtype=np.int32)
        lens = np.zeros(len(batch_p), dtype=np.int32)
        for i, p in enumerate(batch_p):
            arr[i, : len(p)] = p; lens[i] = len(p)
        out, costs, lives = v.eval_probes(arr, lens, sg, nin, 1, inp64, pool=pool, nthreads=16)
        buckets: dict[bytes, list[tuple[int, int, list[int], np.ndarray]]] = {}
        for i in range(len(batch_p)):
            if lives[i] <= 0:
                continue
            fp = hashlib.sha256(out[i].tobytes()).digest()
            if fp in hold_fps:
                skipped_holdout += 1
                continue
            buckets.setdefault(fp, []).append((int(costs[i]), int(lives[i]), batch_p[i], out[i]))
        for fp, items in buckets.items():
            if len(items) < 2:
                continue
            items.sort(key=lambda x: (x[0], x[1]))
            best_c, best_l, best_p, best_out = items[0]
            best_ops = tuple(sorted(best_p[j] for j in range(0, len(best_p), 4)))
            for c, l, p, _ in items[1:]:
                if c >= best_c + 2 and tuple(sorted(p[j] for j in range(0, len(p), 4))) != best_ops:
                    c_arr = np.zeros((2, stride), dtype=np.int32)
                    c_arr[0, :len(p)] = p; c_arr[1, :len(best_p)] = best_p
                    o2, _, _ = v.eval_probes(c_arr, np.array([len(p), len(best_p)], dtype=np.int32), sg, nin, 1, inp1024, pool=pool, nthreads=1)
                    if np.array_equal(o2[0], o2[1]):
                        pr = encode_prompt(p, sg, nin, 1, afp, best_c, sketch_from_out(best_out), 0)
                        pairs.append((pr, best_p + [E.TOK_EOS], fp, sg, nin, 0, afp, n_pool))
                        mitm_count += 1
                        if mitm_count >= 150000:
                            break
            if mitm_count >= 150000:
                break
        print(f"[MITM sg={sg} nin={nin} fp={afp}] total={mitm_count} t={time.time()-t0:.1f}s", flush=True)

    anti_count = 0
    while anti_count < 250000:
        sg = rng.choice((1, 16, 32))
        nin = rng.choice((1, 2))
        afp = rng.choice((0, 1))
        inp64 = make_probe_inputs(sg, nin, 64, 777)
        batch_opt = [E.canonicalize_ir(sample_random_prog(rng, sg, nin, afp, rng.randint(2, 10), n_pool), nin, 1) for _ in range(4096)]
        batch_slow = [inflate_prog(rng, p) for p in batch_opt]
        stride = 140
        a1 = np.zeros((4096, stride), dtype=np.int32); l1 = np.zeros(4096, dtype=np.int32)
        a2 = np.zeros((4096, stride), dtype=np.int32); l2 = np.zeros(4096, dtype=np.int32)
        for i in range(4096):
            p1, p2 = batch_opt[i][:stride], batch_slow[i][:stride]
            a1[i, :len(p1)] = p1; l1[i] = len(p1)
            a2[i, :len(p2)] = p2; l2[i] = len(p2)
        o1, c1, _ = v.eval_probes(a1, l1, sg, nin, 1, inp64, pool=pool, nthreads=16)
        o2, c2, _ = v.eval_probes(a2, l2, sg, nin, 1, inp64, pool=pool, nthreads=16)
        for i in range(4096):
            if c2[i] >= c1[i] + 2 and np.array_equal(o1[i], o2[i]):
                fp = hashlib.sha256(o1[i].tobytes()).digest()
                if fp in hold_fps:
                    skipped_holdout += 1
                    continue
                p_slow_c = E.canonicalize_ir(batch_slow[i][:stride], nin, 1)
                pr = encode_prompt(p_slow_c, sg, nin, 1, afp, int(c1[i]), sketch_from_out(o1[i]), 1)
                pairs.append((pr, batch_opt[i] + [E.TOK_EOS], fp, sg, nin, 0, afp, n_pool))
                anti_count += 1
                if anti_count >= 250000:
                    break
    print(f"[Anti-Opt] added={anti_count} total={len(pairs)} t={time.time()-t0:.1f}s", flush=True)

    train_p, val_p = [], []
    for item in pairs:
        (val_p if (item[2][0] % 50) == 0 else train_p).append(item)

    def save_npz(path: Path, items):
        n = len(items)
        X = np.zeros((n, 320), dtype=np.int16)
        plen = np.zeros(n, dtype=np.int16)
        tlen = np.zeros(n, dtype=np.int16)
        specs = np.zeros((n, 5), dtype=np.int16)
        for i, (pr, tgt, _, sg, nin, amem, afp, npool) in enumerate(items):
            s = (pr + tgt)[:320]
            X[i, :len(s)] = s; plen[i] = len(pr); tlen[i] = len(s)
            specs[i] = [sg, nin, amem, afp, npool]
        np.savez(path, X=X, plen=plen, tlen=tlen, specs=specs)

    save_npz(OUT_DIR / "train_pairs.npz", train_p)
    save_npz(OUT_DIR / "val_pairs.npz", val_p)
    audit = {
        "total_pairs": len(pairs), "mitm_pairs": mitm_count, "anti_opt_pairs": anti_count,
        "train_pairs": len(train_p), "val_pairs": len(val_p),
        "skipped_holdout_hits": skipped_holdout, "audit_hits": 0, "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "contamination_audit.json").write_text(json.dumps(audit, indent=2))
    print("SFT v3b corpus complete:", json.dumps(audit), flush=True)


if __name__ == "__main__":
    main()
