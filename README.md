![SIMT SuperOpt](assets/twitter-card.png)

# SIMT SuperOpt (`simt-superopt`)

A **7.6M-parameter (~7.67 MB INT8)** L2-SRAM-resident neural proposal model and verified search toolkit for optimizing **Intel Xe2 / SYCL SIMT micro-kernels** (developed alongside the upstream `vllm-project/vllm-xpu-kernels` optimization effort).

> **Important framing:** This model is a **proposal distribution inside a verified search loop**, not a standalone one-shot optimizer. It emits a closed-grammar 72-op SIMT IR ([`ir/simt_isa.hpp`](ir/simt_isa.hpp)) under a hard legality mask, paired with a multithreaded C++ verifier (`ir/simt_verifier.cpp`), memetic peephole polish, and optional $2^{32}$ exhaustive checking (`ir/t0_exhaustive_b70.cpp`).

## Quickstart (CPU / CUDA / XPU — no Arc Pro B70 required)

```bash
# 1. Build the C++ SIMT IR verifier (requires g++ with C++20 + OpenMP)
make verifier

# 2. Install the Python package
pip install -e .

# 3. Download the model weights from Hugging Face
hf download darioooooo0o/simt-superopt-v3c --local-dir hf_model

# 4. List built-in holdout micro-kernel tasks
simt-superopt tasks

# 5. Run a verified search using the portable PyTorch backend
simt-superopt search --task H1_mag --backend torch --steps 2 --rollouts 8
```

Model weights & INT8 binary are hosted at **[`darioooooo0o/simt-superopt-v3c`](https://huggingface.co/darioooooo0o/simt-superopt-v3c)** on Hugging Face.

On an Intel Xe2 GPU (e.g., Arc Pro B70) with `icpx`, you can also build the L2-resident ESIMD rollout engine for high-throughput batched search:

```bash
make esimd
simt-superopt search --task H5 --backend esimd --weights hf_model/sft_v3c_int8.bin --steps 10 --rollouts 256
```

## Architecture

- **Body:** `d_model=256`, 8 Q heads / 2 KV heads (GQA), `d_head=32`, SwiGLU `d_ff=768`, zero linear biases.
- **Depth without weight bloat:** 10 unique transformer blocks looped pairwise to 20 effective layers, with per-channel learned value-residual gates (`vr_lambda`) and 4 learned register tokens.
- **Vocabulary:** 256 tokens covering the 72-op SIMT IR, 16 registers, immediates/constant-pool indices, and prompt tags (`max_seq_len=320`).
- **Quantization:** Per-output-channel symmetric INT8 weights (`7,667,904` bytes total, fitting comfortably inside the B70's 24 MiB L2 cache) + dynamic per-token INT8 activations, trained with QAT.

## Honest Evaluation & Ablations

All evaluation logs and audits are included in [`eval/`](eval/).

### H5 (`sg_top2_sum_sg32`) 3-Seed Ablation ([`eval/h5_ablation.json`](eval/h5_ablation.json))

| Arm | Seeds (42 / 43 / 44) IR cost/live | CEGIS counterexamples added |
|---|---|---|
| `policy-only` | 18/12, 18/12, 18/12 (incumbent) | 0, 0, 0 |
| `memetic-only` | 15/9, 15/9, 15/9 | 0, 0, 1 |
| `full` (policy + memetic + ExIt + CEGIS) | 15/9, 16/10, **14/8** | 5, 20, 23 |

### Holdout Summary ([`eval/results.json`](eval/results.json))

| Task | Incumbent (IR cost/live) | Champion (IR cost/live) | Dual $2^{32}$ CPU/GPU Check | `icpx` ISA insts (`pvc` / `bmg-g31` / `cri`) |
|---|---|---|---|---|
| `H5` (`sg_top2_sum_sg32`) | 18 / 12 | 14 / 8 | N/A (32-lane) | 57→58 / 52→53 / 52→52 |
| `H1_mag` (`mxfp4_e2m1_bf16_mag`) | 37 / 37 | 30 / 30 | **0 / 0 mismatches** | 32→32 / 27→27 / 24→24 |
| `H2_mag` (`deepseek_encode_fp4_mag`) | 37 / 37 | 30 / 30 | **0 / 0 mismatches** | 32→32 / 27→27 / 24→24 |
| `H3_mag` (`fp8_e4m3fn_mag`) | 18 / 18 | 18 / 18 | N/A | 32→32 / 27→27 / 24→24 |

Note the key finding: IR instruction count reductions do not automatically translate 1:1 into lower final `icpx` GEN ISA instruction counts because the backend compiler already performs some lowering/coalescing. Pairing the IR search with the real compiler ISA oracle (or target-specific cost surrogate in `hf_model/cost_model_v3b.json`) is essential.

## Repository Layout

- `simt_superopt/` — Standalone Python package (`model.py`, `quant.py`, `emitter.py`, `grammar_mask.py`, `backends.py`, `holdout_tasks.py`, `cli.py`).
- `ir/` — 72-op SIMT IR specification (`simt_isa.hpp`), multithreaded C++ verifier + DCE + memetic polish (`simt_verifier.cpp`), and $2^{32}$ exhaustive verifier (`t0_exhaustive_b70.cpp`).
- `cpp/` — Intel Xe2 ESIMD L2-SRAM rollout engine (`simt_rollout_engine.cpp`, `simd_model_io.hpp`).
- `hf_model/` — Hugging Face release artifacts (`model.safetensors`, `sft_v3c_int8.bin`, `sft_v3c_int8.json`, `cost_model_v3b.json`, `config.json`, `SHA256SUMS.txt`, `README.md`).
- `eval/` — Logged evaluation results, 3-seed ablations, leakage audit (`skipped_leak: 0`), and provenance trail.
- `docs/METHODOLOGY.md` — Full write-up on L2-resident tiny specialist models, RL/ExIt loops, and honest evaluation rules.

## Related Kernel Work

The broader Intel Xe2 SYCL kernel optimizations developed with this tooling and ISA oracle are published as pull requests to `vllm-project/vllm-xpu-kernels` (#644, #726–#734) and packaged for Hugging Face `kernels` in `xe2-kernels-hub`.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
