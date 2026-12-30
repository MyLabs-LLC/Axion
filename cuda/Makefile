UNAME_S := $(shell uname -s)
NVCC ?= $(shell command -v nvcc 2>/dev/null || ([ -x /usr/local/cuda/bin/nvcc ] && echo /usr/local/cuda/bin/nvcc) || echo nvcc)
CUDA_ARCH ?= sm_86
NVCCFLAGS := -std=c++20 -O3 -arch=$(CUDA_ARCH) -Iinclude -Xcompiler -Wall,-Wextra

ifeq ($(UNAME_S),Darwin)
  CXX ?= clang++
  CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Iinclude
  CPU_OPTFLAGS := -std=c++20 -O3 -mcpu=native -fno-math-errno -Wall -Wextra -Iinclude
  METAL_FLAGS := -std=c++20 -ObjC++ -O3 -Wall -Wextra -Iinclude -framework Metal -framework Foundation
else
  CXX ?= g++
  CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Iinclude
  CPU_OPTFLAGS := -std=c++20 -O3 -march=native -fopenmp -fno-math-errno -Wall -Wextra -Iinclude
endif

BUILD_DIR := build
TRAIN_1P_BIN := $(BUILD_DIR)/axino-1p
TRAIN_BIGRAM_BIN := $(BUILD_DIR)/axino-bigram
TRAIN_1M_BIN := $(BUILD_DIR)/axino-1m
CPU_BIN := $(BUILD_DIR)/axino-cpu
METAL_BIN := $(BUILD_DIR)/axino-metal
TEST_HOST_BIN := $(BUILD_DIR)/test_axino_host
TEST_CPU_BIN := $(BUILD_DIR)/test_axino_cpu
TEST_1P_BIN := $(BUILD_DIR)/test_axino_1p
TEST_BIGRAM_BIN := $(BUILD_DIR)/test_axino_bigram
TEST_1M_BIN := $(BUILD_DIR)/test_axino_1m
TEST_FP6_BIN := $(BUILD_DIR)/test_axino_fp6

.PHONY: all cpu metal run run-bigram run-1m run-cpu test test-cpu check-host check-nvcc check-darwin clean

ifeq ($(UNAME_S),Darwin)
all: $(METAL_BIN) $(CPU_BIN)
else
all: $(TRAIN_1P_BIN) $(TRAIN_BIGRAM_BIN) $(TRAIN_1M_BIN) $(CPU_BIN)
endif

cpu: $(CPU_BIN)

metal: $(METAL_BIN)

check-nvcc:
	@command -v "$(NVCC)" >/dev/null 2>&1 || [ -x "$(NVCC)" ] || { \
		echo "Error: nvcc not found. Install CUDA Toolkit first, e.g.:"; \
		echo "  sudo apt update && sudo apt install -y nvidia-cuda-toolkit"; \
		exit 127; \
	}

check-darwin:
	@[ "$(UNAME_S)" = "Darwin" ] || { \
		echo "Error: Apple Metal target (axino-metal) must be built on macOS (Darwin)."; \
		exit 1; \
	}

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TRAIN_1P_BIN): src/train_single.cu src/model_1p.cu include/model_1p.cuh include/cuda_check.cuh include/config.hpp include/data.hpp include/metrics.hpp include/relic.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/train_single.cu src/model_1p.cu -o $@

$(TRAIN_BIGRAM_BIN): src/train_bigram.cu src/model_bigram.cu include/model_bigram.cuh include/cuda_check.cuh include/data.hpp include/metrics.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/train_bigram.cu src/model_bigram.cu -o $@

$(TRAIN_1M_BIN): src/train_1m.cu src/model_1m.cu include/model_1m.cuh include/fp6.cuh include/cuda_check.cuh include/data.hpp include/metrics.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/train_1m.cu src/model_1m.cu -lcublas -o $@

$(CPU_BIN): src/axino_cpu.cpp src/cpu_models.cpp include/cpu_models.hpp include/fp6.cuh include/data.hpp include/metrics.hpp include/relic.hpp | $(BUILD_DIR)
	$(CXX) $(CPU_OPTFLAGS) src/axino_cpu.cpp src/cpu_models.cpp -o $@

$(METAL_BIN): metal/axino_metal.mm metal/axino.metal include/fp6.cuh | check-darwin $(BUILD_DIR)
	clang++ $(METAL_FLAGS) metal/axino_metal.mm -o $@

$(TEST_HOST_BIN): tests/test_host.cpp include/config.hpp include/data.hpp include/metrics.hpp include/relic.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_host.cpp -o $@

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

run: $(TRAIN_1P_BIN)
	./$(TRAIN_1P_BIN) --steps 100

run-bigram: $(TRAIN_BIGRAM_BIN)
	./$(TRAIN_BIGRAM_BIN) --allow-synthetic --steps 50

run-1m: $(TRAIN_1M_BIN)
	./$(TRAIN_1M_BIN) --allow-synthetic --steps 20 --micro-batch 4 --n-microbatches 2 --seq-len 256 --sample-tokens 32

run-cpu: $(CPU_BIN)
	./$(CPU_BIN) --model 1m --precision fp6 --allow-synthetic --steps 10 --micro-batch 2 --n-microbatches 2 --seq-len 128 --sample-tokens 32

test-cpu: $(TEST_HOST_BIN) $(TEST_CPU_BIN)
	./$(TEST_HOST_BIN)
	./$(TEST_CPU_BIN)

ifeq ($(UNAME_S),Darwin)
test: test-cpu $(METAL_BIN)
else
test: $(TEST_HOST_BIN) $(TEST_CPU_BIN) $(TEST_1P_BIN) $(TEST_BIGRAM_BIN) $(TEST_1M_BIN) $(TEST_FP6_BIN)
	./$(TEST_HOST_BIN)
	./$(TEST_CPU_BIN)
	./$(TEST_1P_BIN)
	./$(TEST_BIGRAM_BIN)
	./$(TEST_1M_BIN)
	./$(TEST_FP6_BIN)
endif

check-host: $(TEST_HOST_BIN)
	./$(TEST_HOST_BIN)

clean:
	rm -rf $(BUILD_DIR)
