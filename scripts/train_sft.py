"""Fine-tune SFT v3c from sft_v3b_ckpt.pt on B70 XPU with QAT + grammar-masked CE + 30% prefix continuation."""
from __future__ import annotations
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from simt_superopt import Cfg, SimtSuperoptLM, emitter as E, export_int8, forward_qat_logits
from simt_superopt.backends import TorchRolloutClient
from simt_superopt.grammar_mask import apply_simt_v3_grammar_mask_logits

OUT_DIR = Path("runs/sft")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = SimtSuperoptLM(Cfg(vocab_size=256, max_seq_len=320)).to(device)
    ck = torch.load(OUT_DIR / "init_ckpt.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])

    tr = np.load(OUT_DIR / "train_pairs.npz")
    X, pl, tl, sp = tr["X"], tr["plen"], tr["tlen"], tr["specs"]
    N = len(X)

    steps = 1000
    B = 64
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)
    rng = random.Random(42)
    t0 = time.time()

    model.train()
    for step in range(1, steps + 1):
        idx = [rng.randint(0, N - 1) for _ in range(B)]
        xb_np = X[idx].copy()
        pls = pl[idx].tolist()
        tls = tl[idx].tolist()
        sps = [tuple(int(x) for x in s) for s in sp[idx]]

        L = int(max(tls))
        xb = torch.tensor(xb_np[:, :L], dtype=torch.long, device=device)
        yb = torch.full((B, L), -100, dtype=torch.long, device=device)
        for j in range(B):
            p_l, t_l = pls[j], tls[j]
            if t_l - p_l >= 8 and rng.random() < 0.30:
                n_inst = (t_l - p_l - 1) // 4
                if n_inst >= 2:
                    p_l = p_l + rng.randint(1, n_inst - 1) * 4
                    pls[j] = p_l
            if p_l < t_l:
                yb[j, p_l - 1 : t_l - 1] = xb[j, p_l:t_l]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"):
            raw = forward_qat_logits(model, xb, qat=True).float()
            logits = apply_simt_v3_grammar_mask_logits(raw, xb, pls, sps)
            loss = F.cross_entropy(logits.reshape(-1, 256), yb.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == 1:
            print(f"[SFT v3c step={step}/{steps}] loss={loss.item():.4f} t={time.time()-t0:.1f}s", flush=True)

    torch.save({"model": model.state_dict()}, OUT_DIR / "sft_v3c_ckpt.pt")
    export_int8(model, str(OUT_DIR / "sft_v3c_int8.bin"), str(OUT_DIR / "sft_v3c_int8.json"))

    # Verify PyTorch vs C++ ESIMD step-0 parity with max_new=8 across 16 prompts
    model.eval()
    client = TorchRolloutClient(OUT_DIR / "sft_v3c_int8.bin", device=str(device))
    matches = 0
    for i in range(16):
        pr = X[i, : int(pl[i])].tolist()
        spec = tuple(int(x) for x in sp[i])
        xb = torch.tensor([pr], dtype=torch.long, device=device)
        with torch.no_grad():
            raw = forward_qat_logits(model, xb, qat=True).float()
            lg = apply_simt_v3_grammar_mask_logits(raw, xb, [len(pr)], [spec])[0, -1]
            pt_tok = int(torch.argmax(lg).item())
        _, oids, _, _ = client.rollout([pr], [spec], group_size=1, max_new=8, temp=0.0, seed=1)
        esimd_tok = int(oids[0, 0])
        matches += int(pt_tok == esimd_tok)
    print(f"Step-0 parity (max_new=8): {matches}/16", flush=True)
    assert matches == 16, f"PyTorch vs ESIMD step-0 parity mismatch: {matches}/16"

    # Greedy unseen exactness on val_synth_pairs.npz
    va = np.load(OUT_DIR / "val_synth_pairs.npz")
    n_ev = min(256, len(va["X"]))
    prompts = [va["X"][i, : int(va["plen"][i])].tolist() for i in range(n_ev)]
    specs = [tuple(int(x) for x in va["specs"][i]) for i in range(n_ev)]
    olens, oids, _, _ = client.rollout(prompts, specs, group_size=1, max_new=32, temp=0.0, seed=42)
    client.close()
    v = E.SimtVerifierV3()
    pool = [0x3E400000, 0x3EC00000, 0x3F200000, 0x3FA00000, 0x40200000, 0x40A00000, 0x41000000, 0x3D800000]
    from gen_sft_v3 import make_probe_inputs
    inp = make_probe_inputs(1, 1, 64, 888)
    n_ex = 0
    for i in range(n_ev):
        gen = oids[i, : int(olens[i])].tolist()
        if gen and gen[-1] == E.TOK_EOS: gen = gen[:-1]
        p_ref = va["X"][i, int(va["plen"][i]) : int(va["tlen"][i]) - 1].tolist()
        if not gen or not p_ref: continue
        arr = np.zeros((2, 64), dtype=np.int32)
        arr[0, :len(p_ref)] = p_ref; arr[1, :len(gen)] = gen[:64]
        out, _, _ = v.eval_probes(arr, np.array([len(p_ref), min(64, len(gen))], dtype=np.int32), 1, 1, 1, inp, pool=pool, nthreads=1)
        if np.array_equal(out[0], out[1]): n_ex += 1
    print(f"[SFT v3c Val Synth] exact={n_ex}/{n_ev} ({100*n_ex/n_ev:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
