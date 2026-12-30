# Axino — Pure C++20 + CUDA Track

**Axino** (*"little axion"*) is the lean, native **C++20 + CUDA** sibling of Axion — **zero Python, zero PyTorch, zero third-party ML frameworks** (built solely on CUDA Runtime + cuBLAS + POSIX `mmap`).

## Scaling Rungs (All Implemented & Parity-Tested)

| Rung | Binary | Params | Architecture |
|---|---|---|---|
| **Rung 0** | `build/axino-1p` | `1` | Scalar GPU regression ($\hat{y} = w \cdot x$), MSE loss, clipped SGD, optional FineWeb-Edu `--data` memmap |
| **Rung 1** | `build/axino-bigram` | `V²` (`65,536` at `V=256`, `16.8M` at `V=4096`) | Next-token lookup logits, fused softmax + cross-entropy CUDA kernel, AdamW + cosine LR, built-in haloscope sampler |
| **Rung 2** | `build/axino-1m` | `2,229,888` (`axion_1m` defaults) | Full Axion-1M decoder: pre-norm `RMSNorm`, **interleaved RoPE**, fused-QKV causal MHA, exact-erf **GELU** MLP, untied `embed`/`lm_head`, **OCP MXFP6 (`E2M3`/`E3M2` + `E8M0`) default** with BF16 Tensor Core `cublasGemmEx` & packed 6-bit activations/relics (`--precision fp6|bf16|fp32`), built-in haloscope |
| **CPU Track** | `build/axino-cpu` | All 3 rungs (`1p`, `bigram`, `1m`) | Pure C++20 (`g++`/`clang++`, zero CUDA required), OpenMP + 4×4 register-tiled AVX2/FMA / NEON GEMMs, OCP MXFP6 (`--precision fp6|fp32`), cross-loads GPU `AXINO6M`/`AXINO1M` relics for fast local CPU training & inference |
| **Apple GPU (Metal)** | `build/axino-metal` | Any `AXINO6M`/`AXINO1M` relic | Native **Metal Shading Language** (`metal/axino.metal` + `metal/axino_metal.mm`) with on-GPU KV cache and fused **OCP MXFP6 `E2M3` register-dequantize matvec** (zero host unpacking, unified memory, 5.1× lower weight bandwidth on Apple Silicon) |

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
    cpu_models.hpp         # Fast pure C++20 OpenMP + AVX2/FMA CPU backends for all 3 rungs
  src/
    model_1p.cu            # Rung 0 CUDA kernels
    train_single.cu        # Rung 0 trainer (build/axino-1p)
    model_bigram.cu        # Rung 1 fused softmax+CE & AdamW kernels
    train_bigram.cu        # Rung 1 trainer + haloscope (build/axino-bigram)
    model_1m.cu            # Rung 2 Transformer forward/backward CUDA + cuBLAS kernels
    train_1m.cu            # Rung 2 trainer + CUDA haloscope (build/axino-1m)
    cpu_models.cpp         # OpenMP + 4x4 register-tiled AVX2/FMA CPU engines (FP32 + MXFP6)
    axino_cpu.cpp          # Unified local CPU train/inference CLI (build/axino-cpu, no CUDA needed)
  metal/
    axino.metal            # Apple GPU Metal compute shaders (fused MXFP6 matvec, RMSNorm, RoPE, KV-cache MHA, GELU)
    axino_metal.mm         # macOS Objective-C++20 Metal inference runtime (build/axino-metal)
  tests/
    test_host.cpp          # Pure C++20 host tests (config, mmap data, metrics/Big Rip, relic)
    test_cpu.cpp           # Pure C++20 CPU tests (1p, bigram, 1m finite-diff parity + MXFP6)
    test_1p.cu             # Rung 0 GPU exact CPU parity & convergence tests
    test_bigram.cu         # Rung 1 GPU exact CPU parity & Bayes-optimal convergence tests
    test_1m.cu             # Rung 2 GPU exact CPU logits + finite-diff all-layer gradient parity tests
    test_fp6.cu            # OCP MXFP6 codec, GPU/CPU bit-exact parity, SR unbiasedness, VRAM & relic tests
```

## Build & Verify

```bash
make -C cuda                 # Linux: CUDA + CPU binaries | macOS: Apple Metal + CPU binaries
make -C cuda cpu             # build axino-cpu only (plain g++/clang++, zero CUDA required)
make -C cuda metal           # macOS only: build Apple GPU Metal inference binary (build/axino-metal)
make -C cuda test            # run all 6 test suites (host + cpu + 1p + bigram + 1m + mxfp6)
make -C cuda test-cpu        # run CPU-only test suites (host + cpu, no GPU required)
make -C cuda run             # 100-step axino-1p GPU smoke
make -C cuda run-bigram      # 50-step axino-bigram synthetic GPU smoke
make -C cuda run-1m          # 20-step axino-1m MXFP6 synthetic GPU smoke
make -C cuda run-cpu         # 10-step axino-1m MXFP6 local CPU smoke (OpenMP + AVX2/FMA)
make -C cuda check-host      # pure C++20 host tests via g++ (no nvcc needed)
```

## Training on FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)

First prepare a flat `uint16` FineWeb-Edu memmap from the repo root (or `rsync` an existing `data/fineweb_edu_*.bin` from `oblivion`):

```bash
# Example: 10M train + 200K val FineWeb-Edu tokens with 4K BPE tokenizer (~20 MB)
uv run scripts/train_tokenizer.py --out-dir data/tokenizer --prefix axion4k --vocab-size 4096
uv run scripts/prepare_data.py \
  --tokens 10200000 --train-tokens 10000000 --val-tokens 200000 \
  --out data/fineweb_edu_10M.bin \
  --tokenizer data/tokenizer/axion4k.model \
  --meta data/meta_10m.json
```

Then run any Axino rung directly on the FineWeb-Edu memmap (zero Python during training):

```bash
# Rung 0: 1-parameter data-pipeline smoke on FineWeb-Edu
./cuda/build/axino-1p \
  --data data/fineweb_edu_10M.bin --dtype uint16 --vocab-size 4096 --val-tokens 200000 \
  --steps 100 --run-name axino-1p-fineweb

# Rung 1: Bigram next-token LM on FineWeb-Edu (4K BPE)
./cuda/build/axino-bigram \
  --data data/fineweb_edu_10M.bin --dtype uint16 --vocab-size 4096 --val-tokens 200000 \
  --batch-tokens 16384 --steps 500 --eval-every 100 --run-name axino-bigram-fineweb

# Rung 2: Full Axino-1M (2.23M-param decoder transformer) on FineWeb-Edu in OCP MXFP6 (default)
./cuda/build/axino-1m \
  --data data/fineweb_edu_10M.bin --dtype uint16 --vocab-size 4096 --val-tokens 200000 \
  --precision fp6 --micro-batch 8 --n-microbatches 8 --seq-len 512 --steps 500 \
  --lr 0.003 --min-lr 0.0003 --warmup-steps 50 --eval-every 100 \
  --run-name axino-1m-fineweb
```

For raw UTF-8 byte-level files (zero tokenizer required), pass `--dtype uint8 --vocab-size 256` to any of the three binaries.

## Train on CUDA, Run Everywhere (CUDA GPU, Apple Metal GPU, Local CPU)

All three runtimes load the exact same portable **`AXINO6M` (OCP MXFP6, ~1.67 MiB)** or **`AXINO1M` (FP32)** binary relics:

```bash
# 1. Run on NVIDIA CUDA GPU (RTX 3090)
./cuda/build/axino-1m --precision fp6 \
  --load-relic cuda/relics/axino-1m-smoke/final-mxfp6.bin \
  --seq-len 256 --sample-only --sample-tokens 64

# 2. Run on Apple Silicon / Mac GPU (Metal, on-GPU KV cache + fused MXFP6 matvec)
make -C cuda metal
./cuda/build/axino-metal \
  --relic cuda/relics/axino-1m-smoke/final-mxfp6.bin \
  --max-new-tokens 64

# 3. Run on Local CPU (Linux x86-64 AVX2/OpenMP or macOS ARM64 NEON, zero GPU required)
make -C cuda cpu
./cuda/build/axino-cpu --model 1m --precision fp6 \
  --load-relic cuda/relics/axino-1m-smoke/final-mxfp6.bin \
  --seq-len 256 --sample-only --sample-tokens 64
```
