UNAME_S := $(shell uname -s)
NVCC ?= $(shell command -v nvcc 2>/dev/null || ([ -x /usr/local/cuda/bin/nvcc ] && echo /usr/local/cuda/bin/nvcc) || echo nvcc)
CUDA_ARCH ?= sm_86
NVCCFLAGS := -std=c++20 -O3 -arch=$(CUDA_ARCH) -Iinclude -Xcompiler -Wall,-Wextra

ifeq ($(UNAME_S),Darwin)
  CXX ?= clang++
  CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Iinclude
  CPU_OPTFLAGS := -std=c++20 -O3 -mcpu=native -fno-math-errno -Wall -Wextra -Iinclude
  INTEL_CPU_FLAGS := -std=c++20 -O3 -fno-math-errno -Wall -Wextra -Iinclude
  METAL_FLAGS := -std=c++20 -ObjC++ -O3 -Wall -Wextra -Iinclude -framework Metal -framework Foundation
else
  CXX ?= g++
  CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Iinclude
  CPU_OPTFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Iinclude
  # Explicit Intel x86-64 Linux AVX2 + FMA3 + OpenMP target (portable across Intel Haswell+/Xeon & AMD Zen)
  INTEL_CPU_FLAGS := -std=c++20 -O3 -mavx2 -mfma -mf16c -fopenmp -fno-math-errno -Wall -Wextra -Iinclude
endif

ROOT_DIR := $(abspath ..)
BUILD_DIR := $(ROOT_DIR)/output/cuda/build
TRAIN_1P_BIN := $(BUILD_DIR)/axino-1p
TRAIN_BIGRAM_BIN := $(BUILD_DIR)/axino-bigram
TRAIN_1M_BIN := $(BUILD_DIR)/axino-1m
CPU_BIN := $(BUILD_DIR)/axino-cpu
INFER_CUDA_BIN := $(BUILD_DIR)/axino-infer-cuda
INFER_INTEL_BIN := $(BUILD_DIR)/axino-infer-intel-cpu
INFER_APPLE_BIN := $(BUILD_DIR)/axino-infer-apple
BENCH_BIN := $(BUILD_DIR)/axino-bench
TEST_HOST_BIN := $(BUILD_DIR)/test_axino_host
TEST_BENCH_BIN := $(BUILD_DIR)/test_axino_bench
TEST_CPU_BIN := $(BUILD_DIR)/test_axino_cpu
TEST_1P_BIN := $(BUILD_DIR)/test_axino_1p
TEST_BIGRAM_BIN := $(BUILD_DIR)/test_axino_bigram
TEST_1M_BIN := $(BUILD_DIR)/test_axino_1m
TEST_FP6_BIN := $(BUILD_DIR)/test_axino_fp6
TEST_INFER_BIN := $(BUILD_DIR)/test_axino_infer

.PHONY: all cpu intel-cpu metal infer bench run run-bigram run-1m run-cpu test test-cpu check-host check-nvcc check-darwin clean

ifeq ($(UNAME_S),Darwin)
all: $(INFER_APPLE_BIN) $(CPU_BIN) $(BENCH_BIN)
else
all: $(TRAIN_1P_BIN) $(TRAIN_BIGRAM_BIN) $(TRAIN_1M_BIN) $(CPU_BIN) $(INFER_CUDA_BIN) $(INFER_INTEL_BIN) $(BENCH_BIN)
endif

cpu: $(CPU_BIN) $(INFER_INTEL_BIN) $(BENCH_BIN)

intel-cpu: $(INFER_INTEL_BIN)

bench: $(BENCH_BIN)

metal: $(INFER_APPLE_BIN)

ifeq ($(UNAME_S),Darwin)
infer: $(INFER_APPLE_BIN)
else
infer: $(INFER_CUDA_BIN) $(INFER_INTEL_BIN)
endif

check-nvcc:
	@command -v "$(NVCC)" >/dev/null 2>&1 || [ -x "$(NVCC)" ] || { \
		echo "Error: nvcc not found. Install CUDA Toolkit first, e.g.:"; \
		echo "  sudo apt update && sudo apt install -y nvidia-cuda-toolkit"; \
		exit 127; \
	}

check-darwin:
	@[ "$(UNAME_S)" = "Darwin" ] || { \
		echo "Error: Apple Silicon Metal target (axino-infer-apple) must be built on macOS (Darwin)."; \
		exit 1; \
	}

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TRAIN_1P_BIN): src/train_single.cu src/model_1p.cu include/model_1p.cuh include/cuda_check.cuh include/config.hpp include/data.hpp include/metrics.hpp include/relic.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/train_single.cu src/model_1p.cu -o $@

$(TRAIN_BIGRAM_BIN): src/train_bigram.cu src/model_bigram.cu include/model_bigram.cuh include/cuda_check.cuh include/data.hpp include/metrics.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/train_bigram.cu src/model_bigram.cu -o $@

$(TRAIN_1M_BIN): src/train_1m.cu src/model_1m.cu include/model_1m.cuh include/fp6.cuh include/export_targets.hpp include/cuda_check.cuh include/data.hpp include/metrics.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/train_1m.cu src/model_1m.cu -lcublas -o $@

$(CPU_BIN): src/axino_cpu.cpp src/cpu_models.cpp include/cpu_models.hpp include/fp6.cuh include/data.hpp include/metrics.hpp include/relic.hpp | $(BUILD_DIR)
	$(CXX) $(CPU_OPTFLAGS) src/axino_cpu.cpp src/cpu_models.cpp -o $@

$(INFER_CUDA_BIN): infer/infer_cuda.cu include/infer_cuda.cuh include/export_targets.hpp include/fp6.cuh include/cuda_check.cuh | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) infer/infer_cuda.cu -o $@

$(INFER_INTEL_BIN): infer/infer_intel_cpu.cpp include/infer_intel_cpu.hpp include/export_targets.hpp include/fp6.cuh | $(BUILD_DIR)
	$(CXX) $(INTEL_CPU_FLAGS) infer/infer_intel_cpu.cpp -o $@

$(INFER_APPLE_BIN): metal/axino_metal.mm metal/axino.metal include/export_targets.hpp include/fp6.cuh | check-darwin $(BUILD_DIR)
	clang++ $(METAL_FLAGS) metal/axino_metal.mm -o $@

ifeq ($(UNAME_S),Darwin)
$(BENCH_BIN): bench/axino_bench.cpp include/infer_intel_cpu.hpp include/quality_eval.hpp include/standard_candles.hpp include/quality_probes.hpp include/eval_sets.hpp include/tokenizer_vocab.hpp include/data.hpp include/export_targets.hpp include/fp6.cuh | $(BUILD_DIR)
	$(CXX) $(INTEL_CPU_FLAGS) bench/axino_bench.cpp -o $@
else
$(BUILD_DIR)/quality_cuda.o: bench/quality_cuda.cu include/quality_cuda.hpp include/quality_eval.hpp include/infer_cuda.cuh include/export_targets.hpp include/fp6.cuh | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c bench/quality_cuda.cu -o $@

$(BENCH_BIN): bench/axino_bench.cpp $(BUILD_DIR)/quality_cuda.o include/infer_intel_cpu.hpp include/quality_eval.hpp include/quality_cuda.hpp include/standard_candles.hpp include/quality_probes.hpp include/eval_sets.hpp include/tokenizer_vocab.hpp include/data.hpp include/export_targets.hpp include/fp6.cuh | check-nvcc $(BUILD_DIR)
	$(CXX) $(INTEL_CPU_FLAGS) -DAXINO_BENCH_CUDA bench/axino_bench.cpp $(BUILD_DIR)/quality_cuda.o -o $@ -L/usr/local/cuda/lib64 -lcudart
endif

$(TEST_HOST_BIN): tests/test_host.cpp include/config.hpp include/data.hpp include/metrics.hpp include/relic.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_host.cpp -o $@

$(TEST_BENCH_BIN): tests/test_bench.cpp include/standard_candles.hpp include/quality_probes.hpp include/eval_sets.hpp include/tokenizer_vocab.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_bench.cpp -o $@

$(TEST_CPU_BIN): tests/test_cpu.cpp src/cpu_models.cpp include/cpu_models.hpp include/fp6.cuh include/relic.hpp | $(BUILD_DIR)
	$(CXX) $(CPU_OPTFLAGS) tests/test_cpu.cpp src/cpu_models.cpp -o $@

$(TEST_1P_BIN): tests/test_1p.cu src/model_1p.cu include/model_1p.cuh include/cuda_check.cuh include/metrics.hpp include/relic.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_1p.cu src/model_1p.cu -o $@

$(TEST_BIGRAM_BIN): tests/test_bigram.cu src/model_bigram.cu include/model_bigram.cuh include/cuda_check.cuh | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_bigram.cu src/model_bigram.cu -o $@

$(TEST_1M_BIN): tests/test_1m.cu src/model_1m.cu include/model_1m.cuh include/fp6.cuh include/cuda_check.cuh | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_1m.cu src/model_1m.cu -lcublas -o $@

$(TEST_FP6_BIN): tests/test_fp6.cu src/model_1m.cu include/model_1m.cuh include/fp6.cuh include/cuda_check.cuh | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_fp6.cu src/model_1m.cu -lcublas -o $@

$(TEST_INFER_BIN): tests/test_infer.cu src/model_1m.cu include/infer_cuda.cuh include/infer_intel_cpu.hpp include/export_targets.hpp include/model_1m.cuh include/fp6.cuh include/cuda_check.cuh | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_infer.cu src/model_1m.cu -lcublas -o $@

run: $(TRAIN_1P_BIN)
	cd $(ROOT_DIR) && $(TRAIN_1P_BIN) --steps 100

run-bigram: $(TRAIN_BIGRAM_BIN)
	cd $(ROOT_DIR) && $(TRAIN_BIGRAM_BIN) --allow-synthetic --steps 50

run-1m: $(TRAIN_1M_BIN)
	cd $(ROOT_DIR) && $(TRAIN_1M_BIN) --allow-synthetic --steps 20 --micro-batch 4 --n-microbatches 2 --seq-len 256 --sample-tokens 32

run-cpu: $(CPU_BIN)
	cd $(ROOT_DIR) && $(CPU_BIN) --model 1m --precision fp6 --allow-synthetic --steps 10 --micro-batch 2 --n-microbatches 2 --seq-len 128 --sample-tokens 32

test-cpu: $(TEST_HOST_BIN) $(TEST_BENCH_BIN) $(TEST_CPU_BIN)
	$(TEST_HOST_BIN)
	$(TEST_BENCH_BIN)
	$(TEST_CPU_BIN)

ifeq ($(UNAME_S),Darwin)
test: test-cpu $(INFER_APPLE_BIN) $(BENCH_BIN)
else
test: $(TEST_HOST_BIN) $(TEST_BENCH_BIN) $(TEST_CPU_BIN) $(TEST_1P_BIN) $(TEST_BIGRAM_BIN) $(TEST_1M_BIN) $(TEST_FP6_BIN) $(TEST_INFER_BIN)
	$(TEST_HOST_BIN)
	$(TEST_BENCH_BIN)
	$(TEST_CPU_BIN)
	$(TEST_1P_BIN)
	$(TEST_BIGRAM_BIN)
	$(TEST_1M_BIN)
	$(TEST_FP6_BIN)
	$(TEST_INFER_BIN)
endif

check-host: $(TEST_HOST_BIN)
	$(TEST_HOST_BIN)

clean:
	rm -rf $(BUILD_DIR)
