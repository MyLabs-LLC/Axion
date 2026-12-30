#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(expr)                                                      \
    do {                                                                      \
        cudaError_t _err = (expr);                                            \
        if (_err != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s (%d)\n",               \
                         __FILE__, __LINE__, cudaGetErrorString(_err), _err); \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

namespace axion_cuda {

inline void print_device_banner(int device = 0) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    std::printf("CUDA device %d: %s (sm_%d%d, %.1f MiB)\n",
                device,
                prop.name,
                prop.major,
                prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));
}

}  // namespace axion_cuda
