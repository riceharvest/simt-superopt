"""Command-line interface for SIMT SuperOpt."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import random
from pathlib import Path

import numpy as np

from . import emitter as E
from .backends import EsimdRolloutClient, TorchRolloutClient
from .holdout_tasks import ALL_HOLDOUTS, HoldoutSpec


def encode_prompt(
    toks_inc: list[int],
    sg: int,
    n_in: int,
    n_out: int,
    allow_fp: int,
    target_cost: int,
    sketch: list[int],
    family: int,
) -> list[int]:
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


def _dce(v: E.SimtVerifierV3, toks: list[int], n_out: int = 1) -> list[int]:
    if not toks:
        return []
    arr = np.ascontiguousarray(toks, dtype=np.int32)
    out = np.zeros(max(160, len(toks)), dtype=np.int32)
    k = v.lib.simt_dce(
        n_out,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        len(toks),
        0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return out[:k].tolist()


def _ir_cost(toks: list[int]) -> int:
    cost = 0
    for i in range(0, len(toks), 4):
        op = toks[i] - E.TOK_OP_BASE
        cost += 3 if op >= E.OP_SHFL_XOR else 1
    return cost


def _eval_exact(v: E.SimtVerifierV3, cands: list[list[int]], sp: HoldoutSpec, use_4096: bool = False) -> list[bool]:
    if not cands:
        return []
    max_l = max(len(c) for c in cands)
    arr = np.zeros((len(cands), max_l), dtype=np.int32)
    lens = np.array([len(c) for c in cands], dtype=np.int32)
    for i, c in enumerate(cands):
        arr[i, : len(c)] = c
    inp = sp.inp4096 if use_4096 else sp.inp64
    ref = sp.ref4096 if use_4096 else sp.ref64
    out, _, _ = v.eval_probes(arr, lens, sp.sg_size, sp.n_in, sp.n_out, inp, pool=sp.pool, nthreads=4)
    return [bool(np.array_equal(out[i], ref)) for i in range(len(cands))]


def cmd_tasks(_args: argparse.Namespace) -> None:
    print("Built-in holdout tasks:")
    for name, builder in ALL_HOLDOUTS.items():
        sp = builder()
        print(
            f"  {name:10s}  sg={sp.sg_size:2d}  n_in={sp.n_in}  fp={sp.allow_fp}  "
            f"inc_insts={len(sp.incumbent)//4:2d}  inc_cost={_ir_cost(sp.incumbent):2d}  "
            f"2p32={sp.spec_2p32 or '-'}"
        )


def cmd_search(args: argparse.Namespace) -> None:
    if args.task not in ALL_HOLDOUTS:
        raise SystemExit(f"Unknown task {args.task!r}. Available: {', '.join(ALL_HOLDOUTS)}")

    sp = ALL_HOLDOUTS[args.task]()
    v = E.SimtVerifierV3()
    weights = Path(args.weights) if args.weights else (E.REPO_ROOT / "hf_model/model.safetensors")
    if not weights.exists() and (E.REPO_ROOT / "hf_model/sft_v3c_int8.bin").exists():
        weights = E.REPO_ROOT / "hf_model/sft_v3c_int8.bin"

    if args.backend == "esimd":
        client = EsimdRolloutClient(weights, engine_bin=args.engine_bin)
    else:
        client = TorchRolloutClient(weights, device=args.device, qat=not args.no_qat)

    champ = list(sp.incumbent)
    champ_cost = _ir_cost(champ)
    champ_src = "incumbent"
    sketch = sketch_from_out(sp.ref64)
    spec = (sp.sg_size, sp.n_in, 0, sp.allow_fp, len(sp.pool))
    rng = random.Random(args.seed)

    print(
        f"[simt-superopt] task={sp.name} backend={args.backend} weights={weights.name} "
        f"inc_cost={champ_cost} inc_insts={len(champ)//4}"
    )

    try:
        for step in range(1, args.steps + 1):
            target = max(1, champ_cost - 1)
            pr = encode_prompt(champ, sp.sg_size, sp.n_in, sp.n_out, sp.allow_fp, target, sketch, family=0)
            max_new = min(144, max(16, (len(champ) // 4 + 4) * 4))
            olens, oids, ms, tot_toks = client.rollout(
                [pr], [spec], group_size=args.rollouts, max_new=max_new, temp=args.temp, seed=args.seed + step
            )

            cands: list[list[int]] = []
            seen: set[tuple[int, ...]] = set()
            for i in range(len(olens)):
                toks = oids[i, : int(olens[i])].tolist()
                if toks and toks[-1] == E.TOK_EOS:
                    toks = toks[:-1]
                toks = toks[: (len(toks) // 4) * 4]
                if not toks:
                    continue
                d = _dce(v, toks, sp.n_out)
                if d:
                    key = tuple(d)
                    if key not in seen:
                        seen.add(key)
                        cands.append(d)

            # Quick memetic peephole polish on champion + random sample of proposals
            if not args.no_memetic:
                seeds_for_polish = [champ] + cands[: min(4, len(cands))]
                for base in seeds_for_polish:
                    pol = v.peephole(
                        base,
                        sp.sg_size,
                        sp.n_in,
                        sp.n_out,
                        sp.inp64,
                        sp.ref64,
                        pool=sp.pool,
                    )
                    if pol:
                        d = _dce(v, pol, sp.n_out)
                        key = tuple(d)
                        if d and key not in seen:
                            seen.add(key)
                            cands.append(d)

            ex64 = _eval_exact(v, cands, sp, use_4096=False)
            exact_cands = [c for c, ok in zip(cands, ex64) if ok]
            n_ex4096 = 0
            if exact_cands:
                ex4096 = _eval_exact(v, exact_cands, sp, use_4096=True)
                for c, ok in zip(exact_cands, ex4096):
                    if not ok:
                        continue
                    n_ex4096 += 1
                    cost = _ir_cost(c)
                    if cost < champ_cost or (cost == champ_cost and len(c) < len(champ)):
                        champ = c
                        champ_cost = cost
                        champ_src = f"step_{step}"

            print(
                f"  step {step}/{args.steps}: {args.rollouts} rollouts ({ms:.0f} ms, {tot_toks} toks) | "
                f"unique={len(cands)} exact64={len(exact_cands)} exact4096={n_ex4096} | "
                f"best_cost={champ_cost} ({len(champ)//4} insts, src={champ_src})"
            )
    finally:
        client.close()

    print("\n--- Best SYCL C++ body ---")
    print(E.emit_sycl_cpp(champ, pool=sp.pool, sg_size=sp.sg_size))


def main() -> None:
    p = argparse.ArgumentParser(prog="simt-superopt", description="L2-SRAM neural proposal + verified search for SYCL SIMT IR")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("tasks", help="List built-in holdout tasks")

    sp = sub.add_parser("search", help="Run neural proposal + verifier (+ optional memetic polish) search")
    sp.add_argument("--task", default="H1_mag", help="Holdout task name (run `simt-superopt tasks` to list)")
    sp.add_argument("--backend", choices=("torch", "esimd"), default="torch")
    sp.add_argument("--device", default=None, help="PyTorch device (cpu, cuda, xpu, mps)")
    sp.add_argument("--weights", default=None, help="Path to model.safetensors, .pt, or INT8 .bin")
    sp.add_argument("--engine-bin", default=None, help="Path to compiled simt_rollout_engine binary (for --backend esimd)")
    sp.add_argument("--steps", type=int, default=3)
    sp.add_argument("--rollouts", type=int, default=8)
    sp.add_argument("--temp", type=float, default=0.9)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--no-qat", action="store_true", help="Disable QAT fake-quant in torch backend")
    sp.add_argument("--no-memetic", action="store_true", help="Disable C++ memetic polish")

    args = p.parse_args()
    if args.cmd == "tasks":
        cmd_tasks(args)
    elif args.cmd == "search":
        cmd_search(args)


if __name__ == "__main__":
    main()
