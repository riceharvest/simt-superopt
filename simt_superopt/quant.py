"""QAT fake-quant, INT8 binary export/load, and INT8-simulated forward pass."""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .model import Cfg, SimtSuperoptLM, apply_rope

MAGIC = b"B70INT8\x00"
VERSION = 1
ALIGN = 64
SCALE_EPS = 1e-8
LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def fake_quant_weight_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symmetric per-output-channel INT8 fake-quant [-127, 127] with STE."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=SCALE_EPS)
    scale = (amax / 127.0).to(torch.float16).float().clamp(min=SCALE_EPS)
    q = torch.clamp(torch.round(wf / scale), -127.0, 127.0)
    deq = (q * scale).to(w.dtype)
    return w + (deq - w).detach()


def fake_quant_act_per_token(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token symmetric INT8 fake-quant [-127, 127] with STE."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=SCALE_EPS)
    scale = amax / 127.0
    q = torch.clamp(torch.round(xf / scale), -127.0, 127.0)
    deq = (q * scale).to(x.dtype)
    return x + (deq - x).detach()


def forward_qat_hidden(model: SimtSuperoptLM, ids: torch.Tensor, trim_last: bool = False, qat: bool = True) -> torch.Tensor:
    """Full-sequence hidden states with optional QAT fake-quant on all 70 linears + tied embeddings."""
    cfg = model.cfg
    B, T = ids.shape
    assert T + cfg.n_registers <= cfg.max_seq_len, T

    emb_w = fake_quant_weight_per_channel(model.embed_tokens.weight) if qat else model.embed_tokens.weight
    emb = F.embedding(ids, emb_w)
    regs = model.registers[None].expand(B, -1, -1).to(emb.dtype)
    x = torch.cat([regs, emb], dim=1)
    T_full = x.shape[1]
    cos, sin = model._tables(x.device)

    v0 = None
    rep = cfg.n_heads // cfg.n_kv_heads
    qd = cfg.n_heads * cfg.d_head
    kvd = cfg.n_kv_heads * cfg.d_head

    b_w = []
    for blk in model.blocks:
        if qat:
            wq = fake_quant_weight_per_channel(blk.q_proj.weight)
            wk = fake_quant_weight_per_channel(blk.k_proj.weight)
            wv = fake_quant_weight_per_channel(blk.v_proj.weight)
            wo = fake_quant_weight_per_channel(blk.o_proj.weight)
            wg = fake_quant_weight_per_channel(blk.gate_proj.weight)
            wu = fake_quant_weight_per_channel(blk.up_proj.weight)
            wd = fake_quant_weight_per_channel(blk.down_proj.weight)
        else:
            wq, wk, wv, wo = blk.q_proj.weight, blk.k_proj.weight, blk.v_proj.weight, blk.o_proj.weight
            wg, wu, wd = blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight
        b_w.append((blk, torch.cat((wq, wk, wv), 0), wo, torch.cat((wg, wu), 0), wd))

    for li, bi in enumerate(cfg.layer_map):
        blk, w_qkv, wo, w_gu, wd = b_w[bi]
        h = blk.attn_norm(x)
        h_in = fake_quant_act_per_token(h) if qat else h
        q, k, v = F.linear(h_in, w_qkv.to(h_in.dtype)).split((qd, kvd, kvd), dim=-1)
        q = q.view(B, T_full, cfg.n_heads, cfg.d_head).transpose(1, 2)
        k = k.view(B, T_full, cfg.n_kv_heads, cfg.d_head).transpose(1, 2)
        v = v.view(B, T_full, cfg.n_kv_heads, cfg.d_head).transpose(1, 2)
        if li == 0:
            v0 = v
        else:
            lam = torch.sigmoid(model.vr_lambda[li - 1]).view(1, cfg.n_kv_heads, 1, cfg.d_head).to(v.dtype)
            v = (1.0 - lam) * v + lam * v0
        q = apply_rope(blk.q_norm(q), cos[:T_full], sin[:T_full])
        k = apply_rope(blk.k_norm(k), cos[:T_full], sin[:T_full])
        k_, v_ = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        a = F.scaled_dot_product_attention(q, k_, v_, is_causal=True)
        a = a.transpose(1, 2).reshape(B, T_full, -1)
        a_in = fake_quant_act_per_token(a) if qat else a
        x = x + F.linear(a_in, wo.to(a_in.dtype))

        h = blk.mlp_norm(x)
        h_in = fake_quant_act_per_token(h) if qat else h
        g, u = F.linear(h_in, w_gu.to(h_in.dtype)).chunk(2, dim=-1)
        mid = F.silu(g) * u
        mid_in = fake_quant_act_per_token(mid) if qat else mid
        x = x + F.linear(mid_in, wd.to(mid_in.dtype))

    end = T_full - 1 if trim_last else T_full
    return model.final_norm(x[:, cfg.n_registers:end])


def forward_qat_logits(model: SimtSuperoptLM, ids: torch.Tensor, trim_last: bool = False, qat: bool = True) -> torch.Tensor:
    h = forward_qat_hidden(model, ids, trim_last=trim_last, qat=qat)
    h_in = fake_quant_act_per_token(h) if qat else h
    w_emb = fake_quant_weight_per_channel(model.embed_tokens.weight) if qat else model.embed_tokens.weight
    return F.linear(h_in, w_emb.to(h_in.dtype))


def quantize_weight_per_channel(w: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Return (int8[out, in], float16[out]) symmetric per-output-channel quantization."""
    wf = w.detach().float().cpu().numpy()
    amax = np.maximum(np.abs(wf).max(axis=-1), SCALE_EPS)
    scale_f16 = (amax / 127.0).astype(np.float16)
    scale_f32 = np.maximum(scale_f16.astype(np.float32), SCALE_EPS)
    q = np.clip(np.rint(wf / scale_f32[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale_f16)


def _pad64(buf: bytearray) -> None:
    rem = len(buf) % ALIGN
    if rem:
        buf.extend(b"\x00" * (ALIGN - rem))


def export_int8(model: SimtSuperoptLM, bin_path: str | Path, meta_path: str | Path) -> Dict:
    """Export model to a 64-byte-aligned INT8 binary (~7.67 MB at vocab=256) and JSON manifest."""
    cfg = model.cfg
    tensors: List[Tuple[str, np.ndarray]] = []

    emb_q, emb_s = quantize_weight_per_channel(model.embed_tokens.weight)
    tensors.append(("embed_tokens.weight_q", emb_q))
    tensors.append(("embed_tokens.scale", emb_s))
    tensors.append(("registers", np.ascontiguousarray(model.registers.detach().float().cpu().numpy().astype(np.float16))))
    tensors.append(("vr_lambda", np.ascontiguousarray(model.vr_lambda.detach().float().cpu().numpy().astype(np.float16))))
    tensors.append(("final_norm.weight", np.ascontiguousarray(model.final_norm.weight.detach().float().cpu().numpy().astype(np.float16))))

    for bi, blk in enumerate(model.blocks):
        p = f"blocks.{bi}."
        tensors.append((p + "attn_norm.weight", np.ascontiguousarray(blk.attn_norm.weight.detach().float().cpu().numpy().astype(np.float16))))
        tensors.append((p + "q_norm.weight", np.ascontiguousarray(blk.q_norm.weight.detach().float().cpu().numpy().astype(np.float16))))
        tensors.append((p + "k_norm.weight", np.ascontiguousarray(blk.k_norm.weight.detach().float().cpu().numpy().astype(np.float16))))
        tensors.append((p + "mlp_norm.weight", np.ascontiguousarray(blk.mlp_norm.weight.detach().float().cpu().numpy().astype(np.float16))))
        for lname in LINEAR_NAMES:
            wq, ws = quantize_weight_per_channel(getattr(blk, lname).weight)
            tensors.append((p + lname + ".weight_q", wq))
            tensors.append((p + lname + ".scale", ws))

    header = struct.pack(
        "<8s11I2fI",
        MAGIC,
        VERSION,
        cfg.vocab_size,
        cfg.d_model,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.d_head,
        cfg.d_ff,
        cfg.n_blocks,
        len(cfg.layer_map),
        cfg.n_registers,
        cfg.max_seq_len,
        float(cfg.rope_theta),
        float(cfg.eps),
        len(tensors),
    )
    assert len(header) == 64

    buf = bytearray(header)
    manifest = []
    for name, arr in tensors:
        _pad64(buf)
        off = len(buf)
        raw = arr.tobytes()
        buf.extend(raw)
        manifest.append({
            "name": name,
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "offset": off,
            "nbytes": len(raw),
        })

    data = bytes(buf)
    sha = hashlib.sha256(data).hexdigest()
    Path(bin_path).write_bytes(data)

    meta = {
        "format_version": VERSION,
        "bin_path": str(Path(bin_path).name),
        "bin_nbytes": len(data),
        "bin_sha256": sha,
        "cfg": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "d_head": cfg.d_head,
            "d_ff": cfg.d_ff,
            "n_blocks": cfg.n_blocks,
            "layer_map": list(cfg.layer_map),
            "n_registers": cfg.n_registers,
            "max_seq_len": cfg.max_seq_len,
            "rope_theta": cfg.rope_theta,
            "eps": cfg.eps,
        },
        "tensors": manifest,
    }
    Path(meta_path).write_text(json.dumps(meta, indent=1))
    return meta


def load_int8_to_model(bin_path: str | Path, meta_path: str | Path, device: str | torch.device = "cpu") -> SimtSuperoptLM:
    """Load an INT8 binary + JSON manifest into a dequantized SimtSuperoptLM."""
    meta = json.loads(Path(meta_path).read_text())
    raw = Path(bin_path).read_bytes()
    assert raw[:8] == MAGIC, "Bad magic in INT8 model binary"
    c = meta["cfg"]
    cfg = Cfg(**{k: (tuple(v) if k == "layer_map" else v) for k, v in c.items()})
    model = SimtSuperoptLM(cfg)
    raw_t = {}
    for entry in meta["tensors"]:
        dt = np.int8 if entry["dtype"] == "int8" else np.float16
        arr = np.frombuffer(
            raw, dtype=dt, count=entry["nbytes"] // np.dtype(dt).itemsize, offset=entry["offset"]
        ).reshape(entry["shape"])
        raw_t[entry["name"]] = torch.from_numpy(arr.copy())

    with torch.no_grad():
        eq, es = raw_t["embed_tokens.weight_q"], raw_t["embed_tokens.scale"]
        model.embed_tokens.weight.copy_(eq.float() * es.float()[:, None])
        model.registers.copy_(raw_t["registers"].float())
        model.vr_lambda.copy_(raw_t["vr_lambda"].float())
        model.final_norm.weight.copy_(raw_t["final_norm.weight"].float())
        for bi, blk in enumerate(model.blocks):
            p = f"blocks.{bi}."
            blk.attn_norm.weight.copy_(raw_t[p + "attn_norm.weight"].float())
            blk.q_norm.weight.copy_(raw_t[p + "q_norm.weight"].float())
            blk.k_norm.weight.copy_(raw_t[p + "k_norm.weight"].float())
            blk.mlp_norm.weight.copy_(raw_t[p + "mlp_norm.weight"].float())
            for lname in LINEAR_NAMES:
                wq, ws = raw_t[p + lname + ".weight_q"], raw_t[p + lname + ".scale"]
                getattr(blk, lname).weight.copy_(wq.float() * ws.float()[:, None])
    return model.to(device).eval()
