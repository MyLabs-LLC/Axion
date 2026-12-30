# Axion CUDA/C++ Track — 1-Parameter Baseline

Pure **C++20 + CUDA** implementation of the Axion training scaffold — **zero Python, zero PyTorch, zero third-party frameworks**.

Starts at the smallest possible rung: a **1-parameter model** ($\hat{y} = w \cdot x$, 1 `float` on GPU) with:
- Fused CUDA forward, MSE loss, and analytic gradient reduction (`src/model_1p.cu`)
- On-device clipped SGD step (`sgd_step_kernel`)
- Atomic binary relic checkpoints (`relic-0-PQ.bin`, `final.bin`) (`include/relic.hpp`)
- JSONL step metrics + **Big Rip** divergence guard (`include/metrics.hpp`)
- Pure C++/CUDA parity and convergence tests (`tests/test_1p.cu`, `tests/test_host.cpp`)

## Layout

```text
cuda/
  Makefile                 # nvcc (sm_86 default for RTX 3090) + g++ host checks
  include/
    cuda_check.cuh         # CUDA_CHECK macro & GPU banner
    config.hpp             # TrainConfig + CLI arg parser (pure C++20)
    metrics.hpp            # JsonlLogger + Big Rip guard (pure C++20)
    relic.hpp              # Atomic binary relic save/load (pure C++20)
    model_1p.cuh           # 1-parameter CUDA model interface
  src/
    model_1p.cu            # GPU dataset, fused fwd/loss/grad reduction, SGD kernel
    train_single.cu        # Single-GPU M0 trainer
  tests/
    test_1p.cu             # CUDA parity, convergence, relic & Big Rip tests
    test_host.cpp          # Pure C++20 host tests (runs without nvcc)
```

## Build & Run

Requires `nvcc` (CUDA Toolkit) and a CUDA GPU (`CUDA_ARCH=sm_86` for RTX 3090):

```bash
cd cuda
make                    # build build/train_single
make test               # run C++ host tests + CUDA GPU parity/convergence tests
make run                # train 1-param model for 100 steps -> runs/ & relics/
```

Custom run flags:

```bash
./build/train_single --steps 120 --samples 65536 --lr 0.2 --init-w 0.02 --target-w 3.14159
```

Host-only C++ verification (works even before `cuda-toolkit` is installed):

```bash
make check-host
```
