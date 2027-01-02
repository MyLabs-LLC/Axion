# Axino — Pure C++20 + CUDA Track

**Axino** (*"little axion"*) is the lean, native **C++20 + CUDA** sibling of Axion — **zero Python, zero PyTorch, zero third-party ML frameworks** (built solely on CUDA Runtime + cuBLAS + POSIX `mmap`).

## Scaling Rungs (All Implemented & Parity-Tested)

| Rung | Binary | Params | Architecture |
|---|---|---|---|
| **Rung 0** | `output/cuda/build/axino-1p` | `1` | Scalar GPU regression ($\hat{y} = w \cdot x$), MSE loss, clipped SGD, optional FineWeb-Edu `--data` memmap |
| **Rung 1** | `output/cuda/build/axino-bigram` | `V²` (`65,536` at `V=256`, `16.8M` at `V=4096`) | Next-token lookup logits, fused softmax + cross-entropy CUDA kernel, AdamW + cosine LR, built-in haloscope sampler |
| **Rung 2** | `output/cuda/build/axino-1m` | `2,229,888` (`axion_1m` defaults) | Full Axion-1M decoder: pre-norm `RMSNorm`, **interleaved RoPE**, fused-QKV causal MHA (fused FlashAttention-style kernels), exact-erf **GELU** MLP, untied `embed`/`lm_head`, **OCP MXFP6 (`E2M3`/`E3M2` + `E8M0`) default** with BF16 Tensor Core `cublasGemmEx` & packed 6-bit activations/relics (`--precision fp6|bf16|fp32`), resumable checkpoints, built-in haloscope |
| **CUDA Inference** | `output/cuda/build/axino-infer-cuda` | `*-cuda.axino` (`AXINO6M`) | Dedicated NVIDIA CUDA runtime: on-GPU KV cache + warp-shuffle (`__shfl_down_sync`) fused OCP MXFP6 `E2M3` GEMV (no cuBLAS, ~3 MiB total VRAM for `axino-1m`) |
| **Apple GPU Inference** | `output/cuda/build/axino-infer-apple` | `*-apple.axino` (`AXINO6M`) | Dedicated Apple Silicon Metal runtime (`metal/axino.metal` + `metal/axino_metal.mm`): `simd_sum` 4-row-per-threadgroup fused MXFP6 `E2M3` GEMV + unified-memory KV cache |
| **Intel Linux CPU Inference** | `output/cuda/build/axino-infer-intel-cpu` | `*-intel-cpu.axino` (`AXINO6M`) | Dedicated Intel x86-64 Linux runtime (`-mavx2 -mfma -fopenmp`): explicit `<immintrin.h>` AVX2+FMA3 fused MXFP6 `E2M3` GEMV (L1 LUT + factored `E8M0` scale) + L3-resident KV cache |
| **CPU Trainer / Fallback** | `output/cuda/build/axino-cpu` | All 3 rungs (`1p`, `bigram`, `1m`) | Pure C++20 (`g++`/`clang++`, zero CUDA required) OpenMP + 4×4 register-tiled GEMM CPU trainer & fallback sampler |
| **Quality Bench** | `output/cuda/build/axino-bench` | Any `*-intel-cpu.axino` | Held-out FineWeb-Edu `val_ce`/`val_ppl`/`val_bpb`, 64 quality probes, generation diversity, official BLiMP and ARC-Easy, plus Intel CPU AVX2+FMA3 decode/prefill `tok/s`, TTFT, RAM, and Pareto score (`cuda/SCALING_LADDER.md`) |

## Layout

```text
cuda/
  Makefile                 # nvcc -std=c++20 (sm_86 default for RTX 3090) + g++ host checks
  include/
    cuda_check.cuh         # CUDA_CHECK macro & GPU banner
    config.hpp             # axino-1p TrainConfig + CLI arg parser (C++20)
    data.hpp               # POSIX mmap FineWeb-Edu reader (uint16 BPE / uint8 bytes)
    metrics.hpp            # JsonlLogger + Big Rip divergence guard (C++20)
    relic.hpp              # Atomic binary checkpoint save/load for axino-1p
    model_1p.cuh           # Rung 0: axino::Model1P (1 param)
    model_bigram.cuh       # Rung 1: axino::ModelBigram (V x V)
    fp6.cuh                # OCP MXFP6 (E2M3/E3M2 + E8M0 block-32) warp-shuffle CUDA codec
    model_1m.cuh           # Rung 2: axino::Model1M (full Axion-1M Transformer, FP6/BF16/FP32)
    export_targets.hpp     # Auto-exports 3 target relics: cuda, apple-silicon, intel-linux-cpu
    infer_cuda.cuh         # Dedicated KV-cached warp-shuffle MXFP6 CUDA inference engine
    infer_intel_cpu.hpp    # Dedicated KV-cached AVX2+FMA3 MXFP6 Intel x86-64 Linux CPU engine
    quality_probes.hpp     # Fixed 64-item quality probes + 8 generation prompts
    eval_sets.hpp          # JSONL loaders for official BLiMP and ARC-Easy
    cpu_models.hpp         # Fast pure C++20 OpenMP + AVX2/FMA CPU backends for all 3 rungs
  src/
    model_1p.cu            # Rung 0 CUDA kernels
    train_single.cu        # Rung 0 trainer (output/cuda/build/axino-1p)
    model_bigram.cu        # Rung 1 fused softmax+CE & AdamW kernels
    train_bigram.cu        # Rung 1 trainer + haloscope (output/cuda/build/axino-bigram)
    model_1m.cu            # Rung 2 Transformer forward/backward CUDA + cuBLAS kernels
    train_1m.cu            # Rung 2 trainer + auto-export of all 3 inference targets (output/cuda/build/axino-1m)
    cpu_models.cpp         # OpenMP + 4x4 register-tiled AVX2/FMA CPU engines (FP32 + MXFP6)
    axino_cpu.cpp          # Unified local CPU train/inference CLI (output/cuda/build/axino-cpu, no CUDA needed)
  infer/
    infer_cuda.cu          # Dedicated NVIDIA CUDA KV-cached MXFP6 CLI (output/cuda/build/axino-infer-cuda)
    infer_intel_cpu.cpp    # Dedicated Intel Linux AVX2+FMA3 KV-cached MXFP6 CLI (output/cuda/build/axino-infer-intel-cpu)
  metal/
    axino.metal            # Apple Silicon Metal simd_sum MXFP6 GEMV + KV-cache MHA shaders
    axino_metal.mm         # Dedicated Apple Silicon GPU runtime (output/cuda/build/axino-infer-apple)
  tests/
    test_host.cpp          # Pure C++20 host tests (config, mmap data, metrics/Big Rip, relic, Metal erf)
    test_cpu.cpp           # Pure C++20 CPU tests (1p, bigram, 1m finite-diff parity + MXFP6)
    test_1p.cu             # Rung 0 GPU exact CPU parity & convergence tests
    test_bigram.cu         # Rung 1 GPU exact CPU parity & Bayes-optimal convergence tests
    test_1m.cu             # Rung 2 GPU exact CPU logits + finite-diff gradient parity (incl. S=300, head_dim 32/64/128),
                           #   BF16/MXFP6 gradient agreement, checkpoint resume, non-finite skip, token-range checks
    test_fp6.cu            # OCP MXFP6 codec, GPU/CPU bit-exact parity, SR unbiasedness, VRAM & relic tests
    test_infer.cu          # Cross-backend KV-cache parity: CUDA vs Intel AVX2+FMA vs full-seq reference
```

## Build & Verify

From the repo root, `make install` sets up `uv` + Python 3.14 and the C++20/CUDA toolchain, then builds these binaries.

```bash
make -C cuda                 # Linux: CUDA + Intel CPU binaries | macOS: Apple Metal + CPU
make -C cuda infer           # build optimized inference binaries for current OS
make -C cuda intel-cpu       # build Intel x86-64 Linux AVX2+FMA3 inference binary (output/cuda/build/axino-infer-intel-cpu)
make -C cuda metal           # macOS only: build Apple Silicon Metal binary (output/cuda/build/axino-infer-apple)
make -C cuda bench           # build quality CPU benchmark (output/cuda/build/axino-bench)
make -C cuda test            # run all 8 test suites (host + bench + cpu + 1p + bigram + 1m + mxfp6 + 3-target infer)
make -C cuda test-cpu        # run CPU-only test suites (host + cpu, no GPU required)
make -C cuda run             # 100-step axino-1p GPU smoke
make -C cuda run-bigram      # 50-step axino-bigram synthetic GPU smoke
make -C cuda run-1m          # 20-step axino-1m MXFP6 synthetic GPU smoke
make -C cuda run-cpu         # 10-step axino-1m MXFP6 local CPU smoke (OpenMP + AVX2/FMA)
make -C cuda check-host      # pure C++20 host tests via g++ (no nvcc needed)
```

## Training on FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)

Prepare a flat `uint16` FineWeb-Edu memmap (or `rsync` an existing `data/fineweb_edu_*.bin` from `oblivion`). The command works from any directory, loads `.env`, reuses an existing tokenizer, and resumes an interrupted corpus:

```bash
# Example: 10M train + 200K val FineWeb-Edu tokens with 4K BPE tokenizer (~20 MB)
uv run scripts/prepare_data.py \
  --tokens 10200000 --train-tokens 10000000 --val-tokens 200000 \
  --out data/fineweb_edu_10M.bin \
  --meta data/meta_10m.json
```

Then run any Axino rung directly on the FineWeb-Edu memmap (zero Python during training):

```bash
# Rung 0: 1-parameter data-pipeline smoke on FineWeb-Edu
./output/cuda/build/axino-1p \
  --data data/fineweb_edu_10M.bin --dtype uint16 --vocab-size 4096 --val-tokens 200000 \
  --steps 100 --run-name axino-1p-fineweb

# Rung 1: Bigram next-token LM on FineWeb-Edu (4K BPE)
./output/cuda/build/axino-bigram \
  --data data/fineweb_edu_10M.bin --dtype uint16 --vocab-size 4096 --val-tokens 200000 \
  --batch-tokens 16384 --steps 500 --eval-every 100 --run-name axino-bigram-fineweb

# Rung 2: Full Axino-1M (2.23M-param decoder transformer) on FineWeb-Edu in OCP MXFP6 (default)
./output/cuda/build/axino-1m \
  --data data/fineweb_edu_10M.bin --dtype uint16 --vocab-size 4096 --val-tokens 200000 \
  --precision fp6 --micro-batch 8 --n-microbatches 8 --seq-len 512 --steps 500 \
  --lr 0.003 --min-lr 0.0003 --warmup-steps 50 --eval-every 100 \
  --run-name axino-1m-fineweb
```

For raw UTF-8 byte-level files (zero tokenizer required), pass `--dtype uint8 --vocab-size 256` to any of the three binaries. Token IDs must be smaller than `--vocab-size`; an out-of-range ID stops the run with its file offset instead of being wrapped.

### Checkpoints, resume and divergence handling (`axino-1m`)

- `--checkpoint-every N` (default `500`) writes a durable, resumable checkpoint `output/relics/<run>/ckpt-step%08d.axinock`: FP32 weights, AdamW `m`/`v`, the MXFP6 stochastic-rounding RNG and the step. `--keep-checkpoints N` (default `2`) keeps the newest ones. `Ctrl-C` / `SIGTERM` saves a checkpoint at the end of the current step and exits.
- `--resume` loads the newest readable checkpoint and continues the LR schedule and data order. It refuses a checkpoint written with different `--steps`, `--micro-batch`, `--n-microbatches`, `--seed`, shape, `--seq-len` or `--precision`. With no checkpoint it starts fresh. A fresh run (no checkpoint loaded) clears old checkpoints and `metrics.jsonl` rows of that run name.
- A step whose loss or gradient norm is not finite is skipped (weights and AdamW state untouched) and logged with `"skipped": true`. More than `--max-consecutive-skips` (default `5`) in a row stops the run. A loss spike (Big Rip: more than 3× the trailing 20-step median) stops before the spike's update is applied and saves that last good state as a checkpoint. NaN/Inf inside an MXFP6 block now dequantizes to NaN (E8M0 `0xFF`) instead of silently becoming zeros.
- Validation results go into the same `metrics.jsonl` row as `val_loss` / `val_ppl` (same keys as the PyTorch trainer). `--val-batches N` (default `4`) sets how many micro-batches each evaluation scores.

### Fused attention

Causal attention in `axino-1m` runs in fused FlashAttention-style FP32 kernels (online softmax, 32-row tiles, backward recomputes probabilities from a saved log-sum-exp). No `[B, H, S, S]` score or probability buffers are stored, and `head_dim` can be up to `128`. On an RTX 3090 at `S=512` this took the 2M rung from 169K to 447K tok/s (`--micro-batch 8`) and the 128M rung from 10.9K to 22.7K tok/s (`--micro-batch 2`, 29.5K at `--micro-batch 8`).

## `1M → 512M` Model Scaling Regression (`release/0.0.3`)

See [SCALING_LADDER.md](SCALING_LADDER.md) for the complete `1M → 2M → 4M → 8M → 16M → 32M → 64M → 128M → 256M → 512M` FineWeb-Edu training commands, Smoke (`2×`) / Chinchilla (`20×`) / Overtrain (`50×`) / Supertrain (`100×`) token budgets, `--regime all`, layer-depth sweep matrix, and quality CPU benchmark runner with BLiMP and ARC-Easy (`cuda/scripts/run_scaling_ladder.sh`).

## Train on CUDA → Auto-Export & Run 3 Optimized Inference Targets

Every `axino-1m` training run automatically exports three target-tagged OCP MXFP6 (`AXINO6M`, ~`1.67 MiB` each) inference artifacts under `output/relics/<run>/targets/`:

```bash
# 1. NVIDIA CUDA GPU (on-GPU KV cache + warp-shuffle fused MXFP6 GEMV, ~3 MiB VRAM)
./output/cuda/build/axino-infer-cuda \
  --relic output/relics/axino-1m-smoke/targets/cuda/axino-1m-smoke-cuda.axino \
  --max-new-tokens 128

# 2. Apple Silicon GPU (Metal simd_sum fused MXFP6 GEMV + unified-memory KV cache)
make -C cuda metal
./output/cuda/build/axino-infer-apple \
  --relic output/relics/axino-1m-smoke/targets/apple/axino-1m-smoke-apple.axino \
  --max-new-tokens 128

# 3. Intel x86-64 Linux CPU (explicit AVX2+FMA3 fused MXFP6 GEMV + L3-resident KV cache)
make -C cuda intel-cpu
./output/cuda/build/axino-infer-intel-cpu \
  --relic output/relics/axino-1m-smoke/targets/intel-cpu/axino-1m-smoke-intel-cpu.axino \
  --max-new-tokens 128
```
