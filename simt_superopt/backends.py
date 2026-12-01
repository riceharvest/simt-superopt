"""Rollout backends for SIMT SuperOpt: portable PyTorch (CPU/CUDA/XPU) and fast Xe2 ESIMD."""
from __future__ import annotations

import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from . import emitter as E
from .model import Cfg, SimtSuperoptLM
from .quant import forward_qat_logits, load_int8_to_model


class RolloutBackend(Protocol):
    def rollout(
        self,
        g_prompts: list[list[int]],
        g_specs: list[tuple[int, int, int, int, int]],
        group_size: int = 1,
        max_new: int = 64,
        temp: float = 1.0,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, float, int]: ...

    def close(self) -> None: ...


def load_model_weights(weights_path: str | Path, device: str | torch.device = "cpu") -> SimtSuperoptLM:
    """Load SimtSuperoptLM from .safetensors, .pt, or INT8 .bin (+ companion .json)."""
    p = Path(weights_path)
    if p.suffix == ".bin":
        meta_p = p.with_suffix(".json")
        return load_int8_to_model(p, meta_p, device=device)

    model = SimtSuperoptLM(Cfg(vocab_size=256, max_seq_len=320))
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file
        sd = load_file(str(p), device="cpu")
    else:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(sd)
    return model.to(device).eval()


class TorchRolloutClient:
    """Portable grammar-masked PyTorch rollout backend (CPU, CUDA, XPU, or MPS)."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str | None = None,
        qat: bool = True,
    ):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                device = "xpu"
            else:
                device = "cpu"
        self.device = torch.device(device)
        self.qat = qat
        self.model = load_model_weights(weights_path, device=self.device)

    @torch.no_grad()
    def rollout(
        self,
        g_prompts: list[list[int]],
        g_specs: list[tuple[int, int, int, int, int]],
        group_size: int = 1,
        max_new: int = 64,
        temp: float = 1.0,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        t0 = time.perf_counter()
        G = len(g_prompts)
        B = G * group_size
        gen_rng = torch.Generator(device="cpu").manual_seed(int(seed))

        # Expand prompts and specs across group_size
        seqs: list[list[int]] = []
        specs: list[tuple[int, int, int, int, int]] = []
        wmasks: list[int] = []
        gens: list[list[int]] = []
        done = [False] * B

        for g_idx in range(G):
            pr = list(g_prompts[g_idx])
            sp = g_specs[g_idx]
            sg, n_in, amem, afp, npool = sp
            wm0 = (1 << n_in) - 1
            sep = -1
            for k in range(len(pr) - 1, -1, -1):
                if pr[k] == E.TOK_SEP:
                    sep = k
                    break
            if sep >= 0:
                for k in range(sep + 1, len(pr) - 3, 4):
                    op = pr[k] - E.TOK_OP_BASE
                    d_r = pr[k + 1] - E.TOK_REG_BASE
                    if op not in E.NO_WRITE_DST_OPS and 0 <= d_r < E.N_REGS:
                        wm0 |= 1 << d_r
            for _ in range(group_size):
                seqs.append(list(pr))
                specs.append(sp)
                wmasks.append(wm0)
                gens.append([])

        max_ctx = self.model.cfg.max_seq_len - self.model.cfg.n_registers
        olens = np.zeros(B, dtype=np.int32)
        oids = np.zeros((B, max_new), dtype=np.int32)
        tot_toks = 0

        for step in range(max_new):
            active = [i for i in range(B) if not done[i] and len(seqs[i]) < max_ctx]
            if not active:
                break
            max_l = max(len(seqs[i]) for i in active)
            x = torch.zeros((len(active), max_l), dtype=torch.long, device=self.device)
            last_pos = []
            for row, i in enumerate(active):
                s = seqs[i]
                x[row, : len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
                last_pos.append(len(s) - 1)

            logits = forward_qat_logits(self.model, x, qat=self.qat).float()
            row_idx = torch.arange(len(active), device=self.device)
            step_logits = logits[row_idx, torch.tensor(last_pos, device=self.device)].cpu()

            for row, i in enumerate(active):
                sg, _nin, amem, afp, npool = specs[i]
                legal = sorted(E.allowed_tokens_v3(sg, bool(amem), bool(afp), npool, wmasks[i], gens[i], step, max_new))
                lg = step_logits[row]
                masked = torch.full_like(lg, -1e9)
                masked[legal] = lg[legal]
                if temp <= 0.0:
                    tok = int(torch.argmax(masked).item())
                else:
                    probs = torch.softmax(masked / temp, dim=-1)
                    tok = int(torch.multinomial(probs, 1, generator=gen_rng).item())

                oids[i, step] = tok
                olens[i] = step + 1
                tot_toks += 1
                seqs[i].append(tok)
                if tok == E.TOK_EOS:
                    done[i] = True
                else:
                    gens[i].append(tok)
                    if (step & 3) == 3:
                        op = gens[i][step - 3] - E.TOK_OP_BASE
                        d = gens[i][step - 2] - E.TOK_REG_BASE
                        if op not in E.NO_WRITE_DST_OPS:
                            wmasks[i] |= 1 << d

        ms = (time.perf_counter() - t0) * 1000.0
        return olens, oids, ms, tot_toks

    def close(self) -> None:
        pass


class EsimdRolloutClient:
    """High-throughput Intel Xe2 / Arc Pro B70 L2-SRAM-resident ESIMD rollout backend."""

    def __init__(
        self,
        model_bin: str | Path,
        engine_bin: str | Path | None = None,
        max_b: int = 2048,
        shm_dir: str | Path | None = None,
    ):
        eng = Path(engine_bin) if engine_bin else (E.REPO_ROOT / "cpp/simt_rollout_engine")
        if not eng.exists():
            raise FileNotFoundError(
                f"ESIMD engine binary not found at {eng}. Build it with `make esimd` on an Intel Xe2 system, "
                "or use --backend torch."
            )
        self.shm_dir = str(shm_dir) if shm_dir else ("/dev/shm" if Path("/dev/shm").exists() else None)
        env = os.environ.copy()
        self.proc = subprocess.Popen(
            [str(eng), "--server", str(model_bin), str(max_b)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        line = self.proc.stdout.readline()
        if not line.startswith("READY"):
            raise RuntimeError(f"ESIMD engine failed to start: {line}")

    def rollout(
        self,
        g_prompts: list[list[int]],
        g_specs: list[tuple[int, int, int, int, int]],
        group_size: int = 1,
        max_new: int = 64,
        temp: float = 1.0,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        G = len(g_prompts)
        B = G * group_size
        if G > 256 or B > 2048:
            raise ValueError(f"ESIMD engine bounds exceeded: G={G} (<=256), B={B} (<=2048)")
        max_l = max(len(p) for p in g_prompts)
        with tempfile.TemporaryDirectory(dir=self.shm_dir, prefix="simt_ro_") as td:
            in_p = Path(td) / "in.bin"
            out_p = Path(td) / "out.bin"
            glens = np.array([len(p) for p in g_prompts], dtype=np.int32)
            gsg = np.array([s[0] for s in g_specs], dtype=np.int32)
            gnin = np.array([s[1] for s in g_specs], dtype=np.int32)
            gmem = np.array([s[2] for s in g_specs], dtype=np.uint8)
            gfp = np.array([s[3] for s in g_specs], dtype=np.uint8)
            gnpool = np.array([s[4] for s in g_specs], dtype=np.int32)
            gids = np.zeros((G, max_l), dtype=np.int32)
            for i, p in enumerate(g_prompts):
                gids[i, : len(p)] = p
            with in_p.open("wb") as f:
                f.write(struct.pack("<iii", B, G, max_l))
                for arr in (glens, gsg, gnin, gmem, gfp, gnpool, gids):
                    f.write(arr.tobytes())
            self.proc.stdin.write(f"ROLLOUT {max_new} {temp} {seed} {in_p} {out_p}\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
            if not resp.startswith("OK "):
                raise RuntimeError(f"ESIMD rollout failed: {resp}")
            parts = resp.split()
            ms = float(parts[1])
            tot_toks = int(parts[2])
            raw = out_p.read_bytes()
            rb, rm = struct.unpack("<ii", raw[:8])
            olens = np.frombuffer(raw, dtype=np.int32, count=rb, offset=8)
            oids = np.frombuffer(raw, dtype=np.int32, count=rb * rm, offset=8 + rb * 4).reshape(rb, rm)
            return olens.copy(), oids.copy(), ms, tot_toks

    def load(self, model_bin: str | Path) -> None:
        self.proc.stdin.write(f"LOAD {model_bin}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("OK "):
            raise RuntimeError(f"ESIMD load failed: {resp}")

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
