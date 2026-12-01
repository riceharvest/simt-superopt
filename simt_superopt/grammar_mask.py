"""Shared SIMT IR v3 grammar mask for SFT, ExIt distillation, and portable PyTorch sampling."""
from __future__ import annotations

import torch

from . import emitter as E


def apply_simt_v3_grammar_mask_logits(
    logits: torch.Tensor,
    x_ids: torch.Tensor,
    prompt_lens: list[int] | torch.Tensor,
    specs: list[tuple[int, int, int, int, int]],
) -> torch.Tensor:
    """Mask logits at target positions (t >= p_len - 1) to match allowed_tokens_v3 100%."""
    B, L, V = logits.shape
    mask = torch.ones((B, L, V), dtype=torch.bool, device=logits.device)
    x_cpu = x_ids.detach().cpu().tolist()
    for b in range(B):
        p_len = int(prompt_lens[b])
        sg, n_in, amem, afp, npool = specs[b]
        wm = (1 << n_in) - 1
        sep = -1
        for k in range(p_len - 1, -1, -1):
            if x_cpu[b][k] == E.TOK_SEP:
                sep = k
                break
        if sep >= 0:
            for k in range(sep + 1, p_len - 3, 4):
                op = x_cpu[b][k] - E.TOK_OP_BASE
                d_r = x_cpu[b][k + 1] - E.TOK_REG_BASE
                if op not in E.NO_WRITE_DST_OPS and 0 <= d_r < E.N_REGS:
                    wm |= (1 << d_r)
        gen: list[int] = []
        for t in range(p_len, L):
            pos = t - 1
            step = t - p_len
            legal = E.allowed_tokens_v3(sg, bool(amem), bool(afp), npool, wm, gen, step, 144)
            mask[b, pos, :] = False
            for tok in legal:
                mask[b, pos, tok] = True
            actual = x_cpu[b][t]
            mask[b, pos, actual] = True
            if actual == E.TOK_EOS or actual == E.TOK_PAD:
                break
            gen.append(actual)
            if (step & 3) == 3:
                op = gen[step - 3] - E.TOK_OP_BASE
                d = gen[step - 2] - E.TOK_REG_BASE
                if op not in E.NO_WRITE_DST_OPS:
                    wm |= (1 << d)
    return logits.masked_fill(~mask, -1e9)
