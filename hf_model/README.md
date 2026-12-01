---
license: apache-2.0
tags:
  - code
  - compiler
  - superoptimization
  - sycl
  - intel-xpu
  - xe2
  - reinforcement-learning
  - quantized
library_name: pytorch
---

# SIMT SuperOpt v3c (7.6M / 7.67 MB INT8)

An L2-SRAM-resident looped-block Transformer trained with QAT and grammar-masked SFT/ExIt to propose **72-op SIMT IR** micro-kernels for Intel Xe2 / SYCL GPUs (developed on an Intel Arc Pro B70).

## What this model is (and is not)

- **It is** a compact proposal distribution designed to sit inside a verified search loop (C++ verifier + memetic local search + CEGIS) where millions of cheap candidate rollouts are needed.
- **It is not** a standalone text-to-SYCL LLM. It operates strictly on a 256-token closed grammar (`simt_isa.hpp`) and requires the grammar mask and emitter from the companion [`riceharvest/simt-superopt`](https://github.com/riceharvest/simt-superopt) repository.

## Files

| File | Description | Size |
|---|---|---|
| `model.safetensors` | FP32 weights (`SimtSuperoptLM`, 7,610,432 unique params) | ~30.5 MB |
| `sft_v3c_int8.bin` | 64-byte-aligned per-channel INT8 slab for the Xe2 L2-resident ESIMD engine | 7.67 MB |
| `sft_v3c_int8.json` | Tensor offset/scale manifest and SHA-256 for `sft_v3c_int8.bin` | 26 KB |
| `cost_model_v3b.json` | 4-target (`pvc`, `bmg-g21`, `bmg-g31`, `cri`) post-DCE ISA cost surrogate | 9 KB |
| `config.json` | Model architecture configuration | <1 KB |
| `SHA256SUMS.txt` | Checksums for all artifacts | <1 KB |

## Architecture

- `d_model = 256`, `n_heads = 8`, `n_kv_heads = 2` (GQA), `d_head = 32`, SwiGLU `d_ff = 768`, zero biases
- `10` unique blocks looped pairwise to `20` effective layers (`layer_map = [0,0,1,1,...,9,9]`)
- RoPE (`theta = 10000`), pre-RMSNorm (`eps = 1e-6`), per-head QK-RMSNorm, learned value-residual gates (`vr_lambda`), 4 learned register tokens, tied embeddings
- `vocab_size = 256`, `max_seq_len = 320`

## Quickstart

```bash
git clone https://github.com/riceharvest/simt-superopt
cd simt-superopt
make verifier
pip install -e .
hf download darioooooo0o/simt-superopt-v3c --local-dir hf_model
simt-superopt search --task H1_mag --backend torch --weights hf_model/model.safetensors
```

## Evaluation & Ablations

From `eval/h5_ablation.json` (3 seeds on `H5: sg_top2_sum_sg32`, incumbent 18 cost / 12 live ops):

- **Policy-only:** `18/12` on all 3 seeds (did not beat incumbent)
- **Memetic-only:** `15/9` on all 3 seeds (0–1 CEGIS counterexamples added)
- **Full (policy + memetic + ExIt + CEGIS):** `15/9`, `16/10`, **`14/8`** (5–23 CEGIS counterexamples added)

On `H1_mag` (`mxfp4_e2m1_bf16_mag`) and `H2_mag` (`deepseek_encode_fp4_mag`), the search reduced IR cost from `37 → 30` with **0 mismatches across all $2^{32}$ FP32 inputs** on both strict CPU and B70 GPU exhaustive checks (while final `icpx` ISA instruction counts remained matched at 32/27/24 across `pvc`/`bmg-g31`/`cri`).

Data leakage audit (`eval/leakage_audit.json`): `16,656` synthetic pairs, `130` distinct buckets, `0` leaked holdout fingerprints.

## License

Apache-2.0
