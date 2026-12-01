"""L2-SRAM-resident looped-block Transformer (~7.6M params at vocab=256, zero linear biases).

Architecture:
- d_model=256, 8 query heads / 2 KV heads (GQA), d_head=32, SwiGLU d_ff=768.
- 10 unique blocks looped pairwise to 20 effective layers.
- RoPE (theta=10000), pre-RMSNorm (eps=1e-6), per-head QK-RMSNorm.
- Value residual on effective layers 1..19 with learnable per-channel sigmoid gate.
- 4 learnable register tokens prepended to every sequence and stripped before lm_head.
- Tied input/output embeddings.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Cfg:
    vocab_size: int = 256
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 2
    d_head: int = 32
    d_ff: int = 768
    n_blocks: int = 10
    layer_map: tuple[int, ...] = (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9)
    n_registers: int = 4
    max_seq_len: int = 320
    rope_theta: float = 10000.0
    eps: float = 1e-6


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rope_tables(cfg: Cfg, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    half = cfg.d_head // 2
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, half, dtype=torch.float32) / half))
    t = torch.arange(cfg.max_seq_len, dtype=torch.float32)
    f = torch.outer(t, inv)
    return torch.cos(f).to(device), torch.sin(f).to(device)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2].float(), x[..., 1::2].float()
    c, s = cos[None, None], sin[None, None]
    o1, o2 = x1 * c - x2 * s, x1 * s + x2 * c
    return torch.stack((o1, o2), dim=-1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        self.cfg = cfg
        d, dh = cfg.d_model, cfg.d_head
        self.attn_norm = RMSNorm(d, cfg.eps)
        self.q_proj = nn.Linear(d, cfg.n_heads * dh, bias=False)
        self.k_proj = nn.Linear(d, cfg.n_kv_heads * dh, bias=False)
        self.v_proj = nn.Linear(d, cfg.n_kv_heads * dh, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * dh, d, bias=False)
        self.q_norm = RMSNorm(dh, cfg.eps)
        self.k_norm = RMSNorm(dh, cfg.eps)
        self.mlp_norm = RMSNorm(d, cfg.eps)
        self.gate_proj = nn.Linear(d, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(d, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, d, bias=False)

    def forward(self, x, cos, sin, v0, lam, attn_mask=None):
        cfg = self.cfg
        B, T, _ = x.shape
        qd, kvd = cfg.n_heads * cfg.d_head, cfg.n_kv_heads * cfg.d_head
        h = self.attn_norm(x)
        w_qkv = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), 0)
        q, k, v = F.linear(h, w_qkv).split((qd, kvd, kvd), -1)
        q = q.view(B, T, cfg.n_heads, cfg.d_head).transpose(1, 2)
        k = k.view(B, T, cfg.n_kv_heads, cfg.d_head).transpose(1, 2)
        v = v.view(B, T, cfg.n_kv_heads, cfg.d_head).transpose(1, 2)
        if lam is not None:
            g = lam.view(1, cfg.n_kv_heads, 1, cfg.d_head).to(v.dtype)
            v = (1 - g) * v + g * v0
        q = apply_rope(self.q_norm(q), cos[:T], sin[:T])
        k = apply_rope(self.k_norm(k), cos[:T], sin[:T])
        rep = cfg.n_heads // cfg.n_kv_heads
        k_, v_ = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        if attn_mask is None:
            a = F.scaled_dot_product_attention(q, k_, v_, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k_, v_, attn_mask=attn_mask)
        x = x + self.o_proj(a.transpose(1, 2).reshape(B, T, -1))
        h = self.mlp_norm(x)
        g, u = F.linear(h, torch.cat((self.gate_proj.weight, self.up_proj.weight), 0)).chunk(2, -1)
        x = x + self.down_proj(F.silu(g) * u)
        return x, v


class SimtSuperoptLM(nn.Module):
    def __init__(self, cfg: Cfg | None = None):
        super().__init__()
        cfg = cfg or Cfg()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.registers = nn.Parameter(torch.zeros(cfg.n_registers, cfg.d_model))
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks)])
        kv_dim = cfg.n_kv_heads * cfg.d_head
        self.vr_lambda = nn.Parameter(torch.zeros(len(cfg.layer_map) - 1, kv_dim))
        self.final_norm = RMSNorm(cfg.d_model, cfg.eps)
        self.apply(self._init)
        nn.init.normal_(self.registers, std=0.02)
        self._rope = None

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def _tables(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope is None or self._rope[0].device != device:
            self._rope = rope_tables(self.cfg, device)
        return self._rope

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.linear(self.hidden(ids), self.embed_tokens.weight)

    def hidden(self, ids: torch.Tensor, trim_last: bool = False) -> torch.Tensor:
        cfg = self.cfg
        B, T = ids.shape
        assert T + cfg.n_registers <= cfg.max_seq_len, f"seq len {T} + {cfg.n_registers} > {cfg.max_seq_len}"
        emb = self.embed_tokens(ids)
        x = torch.cat([self.registers[None].expand(B, -1, -1).to(emb.dtype), emb], 1)
        T_full = x.shape[1]
        cos, sin = self._tables(x.device)
        v0 = None
        for li, bi in enumerate(cfg.layer_map):
            lam = None if li == 0 else torch.sigmoid(self.vr_lambda[li - 1])
            x, v = self.blocks[bi](x, cos, sin, v0, lam)
            if li == 0:
                v0 = v
        end = T_full - 1 if trim_last else T_full
        return self.final_norm(x[:, cfg.n_registers:end])


def count_params(model: nn.Module) -> tuple[int, dict[str, int]]:
    """Unique parameter count (tied weights counted once) with per-component breakdown."""
    seen, tot, comp = set(), 0, {}
    for n, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        tot += p.numel()
        key = "blocks.*." + n.split(".", 2)[2] if n.startswith("blocks.") else n
        comp[key] = comp.get(key, 0) + p.numel()
    return tot, comp
