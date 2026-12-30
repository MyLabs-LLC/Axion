NVCC ?= $(shell command -v nvcc 2>/dev/null || ([ -x /usr/local/cuda/bin/nvcc ] && echo /usr/local/cuda/bin/nvcc) || echo nvcc)
CXX ?= g++
CUDA_ARCH ?= sm_86
NVCCFLAGS := -std=c++20 -O3 -arch=$(CUDA_ARCH) -Iinclude -Xcompiler -Wall,-Wextra
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Iinclude

BUILD_DIR := build
TRAIN_BIN := $(BUILD_DIR)/train_single
TEST_CUDA_BIN := $(BUILD_DIR)/test_1p
TEST_HOST_BIN := $(BUILD_DIR)/test_host

.PHONY: all run test check-host check-nvcc clean

all: $(TRAIN_BIN)

check-nvcc:
	@command -v "$(NVCC)" >/dev/null 2>&1 || [ -x "$(NVCC)" ] || { \
		echo "Error: nvcc not found. Install CUDA Toolkit first, e.g.:"; \
		echo "  sudo apt update && sudo apt install -y nvidia-cuda-toolkit"; \
		exit 127; \
	}

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(TRAIN_BIN): src/train_single.cu src/model_1p.cu include/model_1p.cuh include/cuda_check.cuh include/config.hpp include/metrics.hpp include/relic.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) src/train_single.cu src/model_1p.cu -o $@

$(TEST_CUDA_BIN): tests/test_1p.cu src/model_1p.cu include/model_1p.cuh include/cuda_check.cuh include/metrics.hpp include/relic.hpp | check-nvcc $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) tests/test_1p.cu src/model_1p.cu -o $@

$(TEST_HOST_BIN): tests/test_host.cpp include/config.hpp include/metrics.hpp include/relic.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) tests/test_host.cpp -o $@

run: $(TRAIN_BIN)
	./$(TRAIN_BIN) --steps 100

test: $(TEST_HOST_BIN) $(TEST_CUDA_BIN)
	./$(TEST_HOST_BIN)
	./$(TEST_CUDA_BIN)

check-host: $(TEST_HOST_BIN)
	./$(TEST_HOST_BIN)

clean:
	rm -rf $(BUILD_DIR)
