#pragma once

#ifdef __CUDACC__
#include "cuda_check.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino CUDA track requires C++20");

#ifndef __CUDACC__
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

// Blackwell (sm_100+) exposes native MXFP6 Tensor Core instructions (mxf8f6f4).
// Ampere (sm_86, RTX 3090) uses identical OCP MXFP6 bit-packed storage + E8M0 scales
// and executes GEMMs on native BF16 Tensor Cores after exact MXFP6 quantization.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define AXINO_HAS_NATIVE_FP6_TC 1
#else
#define AXINO_HAS_NATIVE_FP6_TC 0
#endif

namespace axino {

constexpr int kMxBlockSize = 32;  // OCP MX v1.0 microscaling block size
constexpr int kMxPackedBytesPerBlock = (kMxBlockSize * 6) / 8;  // 24 bytes per 32 FP6 elements

enum class Fp6Format : uint8_t {
    E2M3 = 0,  // Weights: 2 exp bits (bias 1), 3 mantissa bits, max=7.5, emax=2
    E3M2 = 1,  // Activations & grads: 3 exp bits (bias 3), 2 mantissa bits, max=28.0, emax=4
};

// Exact magnitude lookup tables for the 32 non-negative bit patterns (bits [4:0]).
// Bit 5 is the sign bit; no NaN/Inf bit patterns exist in OCP FP6.
inline constexpr float kFp6E2M3Mag[32] = {
    0.0f,    0.125f,  0.25f,   0.375f,  0.5f,    0.625f,  0.75f,   0.875f,  // e=0 (subnormal)
    1.0f,    1.125f,  1.25f,   1.375f,  1.5f,    1.625f,  1.75f,   1.875f,  // e=1
    2.0f,    2.25f,   2.5f,    2.75f,   3.0f,    3.25f,   3.5f,    3.75f,   // e=2
    4.0f,    4.5f,    5.0f,    5.5f,    6.0f,    6.5f,    7.0f,    7.5f,    // e=3
};

inline constexpr float kFp6E3M2Mag[32] = {
    0.0f,    0.0625f, 0.125f,  0.1875f,  // e=0 (subnormal)
    0.25f,   0.3125f, 0.375f,  0.4375f,  // e=1
    0.5f,    0.625f,  0.75f,   0.875f,   // e=2
    1.0f,    1.25f,   1.5f,    1.75f,    // e=3
    2.0f,    2.5f,    3.0f,    3.5f,     // e=4
    4.0f,    5.0f,    6.0f,    7.0f,     // e=5
    8.0f,    10.0f,   12.0f,   14.0f,    // e=6
    16.0f,   20.0f,   24.0f,   28.0f,    // e=7
};

__host__ __device__ __forceinline__ uint32_t float_as_u32(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    return std::bit_cast<uint32_t>(f);
#endif
}

__host__ __device__ __forceinline__ float u32_as_float(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    return std::bit_cast<float>(u);
#endif
}

__host__ __device__ __forceinline__ uint32_t mx_hash32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

// OCP E8M0 reserves 0xFF for NaN. A block whose max_abs is NaN or Inf gets this scale,
// so every element of the block dequantizes to NaN instead of silently becoming zero.
inline constexpr uint8_t kE8M0Nan = 255u;

// Compute OCP E8M0 shared exponent byte for a block's max_abs.
// scale = 2^(e8m0 - 127), inv_scale = 2^(127 - e8m0) (exact FP32 powers of two).
__host__ __device__ __forceinline__ uint8_t compute_e8m0_scale(float max_abs, Fp6Format fmt) {
    const int emax = (fmt == Fp6Format::E2M3) ? 2 : 4;
    const uint32_t bits = float_as_u32(max_abs);
    const int biased_exp = static_cast<int>((bits >> 23) & 0xFFu);
    if (biased_exp == 0) {
        // Zero or FP32 subnormal block -> neutral scale 1.0 (e8m0 = 127).
        return 127u;
    }
    if (biased_exp == 255) {
        // NaN or Inf in the block: propagate as E8M0 NaN.
        return kE8M0Nan;
    }
    const int unbiased = biased_exp - 127;
    int e8m0 = (unbiased - emax) + 127;
    if (e8m0 < 1) {
        e8m0 = 1;
    } else if (e8m0 > 254) {
        e8m0 = 254;
    }
    return static_cast<uint8_t>(e8m0);
}

__host__ __device__ __forceinline__ float e8m0_to_scale(uint8_t e8m0) {
    if (e8m0 == kE8M0Nan) {
        return u32_as_float(0x7FC00000u);  // quiet NaN
    }
    return u32_as_float(static_cast<uint32_t>(e8m0) << 23);
}

__host__ __device__ __forceinline__ float e8m0_to_inv_scale(uint8_t e8m0) {
    if (e8m0 == kE8M0Nan) {
        return u32_as_float(0x7FC00000u);  // quiet NaN
    }
    return u32_as_float(static_cast<uint32_t>(254u - static_cast<uint32_t>(e8m0)) << 23);
}

// Block max(|x|) contribution that treats NaN as +Inf, so a NaN anywhere in a block
// reaches compute_e8m0_scale (plain `a > max` comparisons silently drop NaN).
__host__ __device__ __forceinline__ float mx_abs_for_max(float v) {
    const uint32_t mag = float_as_u32(v) & 0x7FFFFFFFu;
    return u32_as_float(mag > 0x7F800000u ? 0x7F800000u : mag);
}

__host__ __device__ __forceinline__ float fp6_e2m3_decode(uint8_t code) {
    const uint32_t e = (code >> 3) & 0x3u;
    const uint32_t m = code & 0x7u;
    const float mag =
        (e == 0u) ? (static_cast<float>(m) * 0.125f) : u32_as_float(((e + 126u) << 23) | (m << 20));
    return (code & 0x20u) ? -mag : mag;
}

__host__ __device__ __forceinline__ float fp6_e3m2_decode(uint8_t code) {
    const uint32_t e = (code >> 2) & 0x7u;
    const uint32_t m = code & 0x3u;
    const float mag =
        (e == 0u) ? (static_cast<float>(m) * 0.0625f) : u32_as_float(((e + 124u) << 23) | (m << 21));
    return (code & 0x20u) ? -mag : mag;
}

__host__ __device__ __forceinline__ float fp6_decode(uint8_t code, Fp6Format fmt) {
    return (fmt == Fp6Format::E2M3) ? fp6_e2m3_decode(code) : fp6_e3m2_decode(code);
}

// Exact IEEE-style Round-to-Nearest-Even (RNE) and Stochastic Rounding (SR) encoders
// for scaled values into 6-bit OCP E2M3 or E3M2 codes.
__host__ __device__ __forceinline__ uint8_t fp6_e2m3_encode(float v,
                                                            bool stochastic = false,
                                                            uint32_t rand_bits = 0) {
    const uint32_t raw = float_as_u32(v);
    const uint8_t sign = (raw & 0x80000000u) ? 0x20u : 0x00u;
    const float a = u32_as_float(raw & 0x7FFFFFFFu);

    if (a >= 7.5f) {
        return static_cast<uint8_t>(sign | 31u);
    }
    if (a < 1.0f) {
        // Subnormal uniform grid: 0/8 .. 7/8 (and 8/8 -> code 8 = 1.0).
        const float q = a * 8.0f;
        uint32_t idx = 0;
        if (stochastic) {
            const float lo = floorf(q);
            const float u = static_cast<float>(rand_bits >> 8) * (1.0f / 16777216.0f);
            idx = static_cast<uint32_t>(lo) + (((q - lo) > u) ? 1u : 0u);
        } else {
            idx = static_cast<uint32_t>(rintf(q));
        }
        return static_cast<uint8_t>(sign | (idx & 0x1Fu));
    }

    const uint32_t bits = float_as_u32(a);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;  // in {0, 1, 2}
    const uint32_t frac = bits & 0x7FFFFFu;
    const uint32_t m_lo = frac >> 20;      // top 3 mantissa bits
    const uint32_t rem = frac & 0xFFFFFu;  // remaining 20 bits

    uint32_t round_up = 0;
    if (stochastic) {
        round_up = (rem > (rand_bits & 0xFFFFFu)) ? 1u : 0u;
    } else {
        round_up = (rem > 0x80000u || (rem == 0x80000u && (m_lo & 1u) != 0u)) ? 1u : 0u;
    }

    uint32_t code = (static_cast<uint32_t>(exp + 1) << 3) | m_lo;
    code += round_up;
    if (code > 31u) {
        code = 31u;
    }
    return static_cast<uint8_t>(sign | code);
}

__host__ __device__ __forceinline__ uint8_t fp6_e3m2_encode(float v,
                                                            bool stochastic = false,
                                                            uint32_t rand_bits = 0) {
    const uint32_t raw = float_as_u32(v);
    const uint8_t sign = (raw & 0x80000000u) ? 0x20u : 0x00u;
    const float a = u32_as_float(raw & 0x7FFFFFFFu);

    if (a >= 28.0f) {
        return static_cast<uint8_t>(sign | 31u);
    }
    if (a < 0.25f) {
        // Subnormal uniform grid: 0/16 .. 3/16 (and 4/16 -> code 4 = 0.25).
        const float q = a * 16.0f;
        uint32_t idx = 0;
        if (stochastic) {
            const float lo = floorf(q);
            const float u = static_cast<float>(rand_bits >> 8) * (1.0f / 16777216.0f);
            idx = static_cast<uint32_t>(lo) + (((q - lo) > u) ? 1u : 0u);
        } else {
            idx = static_cast<uint32_t>(rintf(q));
        }
        return static_cast<uint8_t>(sign | (idx & 0x1Fu));
    }

    const uint32_t bits = float_as_u32(a);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;  // in {-2..4}
    const uint32_t frac = bits & 0x7FFFFFu;
    const uint32_t m_lo = frac >> 21;       // top 2 mantissa bits
    const uint32_t rem = frac & 0x1FFFFFu;  // remaining 21 bits

    uint32_t round_up = 0;
    if (stochastic) {
        round_up = (rem > (rand_bits & 0x1FFFFFu)) ? 1u : 0u;
    } else {
        round_up = (rem > 0x100000u || (rem == 0x100000u && (m_lo & 1u) != 0u)) ? 1u : 0u;
    }

    uint32_t code = (static_cast<uint32_t>(exp + 3) << 2) | m_lo;
    code += round_up;
    if (code > 31u) {
        code = 31u;
    }
    return static_cast<uint8_t>(sign | code);
}

__host__ __device__ __forceinline__ uint8_t fp6_encode(float v,
                                                       Fp6Format fmt,
                                                       bool stochastic = false,
                                                       uint32_t rand_bits = 0) {
    return (fmt == Fp6Format::E2M3) ? fp6_e2m3_encode(v, stochastic, rand_bits)
                                    : fp6_e3m2_encode(v, stochastic, rand_bits);
}

// Pack 4 6-bit codes into 3 bytes (little-endian bitstream).
__host__ __device__ __forceinline__ void pack_4x6bit(uint8_t c0,
                                                     uint8_t c1,
                                                     uint8_t c2,
                                                     uint8_t c3,
                                                     uint8_t* dst3) {
    const uint32_t w = (static_cast<uint32_t>(c0 & 0x3Fu)) |
                       (static_cast<uint32_t>(c1 & 0x3Fu) << 6) |
                       (static_cast<uint32_t>(c2 & 0x3Fu) << 12) |
                       (static_cast<uint32_t>(c3 & 0x3Fu) << 18);
    dst3[0] = static_cast<uint8_t>(w & 0xFFu);
    dst3[1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
    dst3[2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
}

// Unpack 3 bytes back into 4 6-bit codes.
__host__ __device__ __forceinline__ void unpack_4x6bit(const uint8_t* src3,
                                                       uint8_t& c0,
                                                       uint8_t& c1,
                                                       uint8_t& c2,
                                                       uint8_t& c3) {
    const uint32_t w = static_cast<uint32_t>(src3[0]) |
                       (static_cast<uint32_t>(src3[1]) << 8) |
                       (static_cast<uint32_t>(src3[2]) << 16);
    c0 = static_cast<uint8_t>(w & 0x3Fu);
    c1 = static_cast<uint8_t>((w >> 6) & 0x3Fu);
    c2 = static_cast<uint8_t>((w >> 12) & 0x3Fu);
    c3 = static_cast<uint8_t>((w >> 18) & 0x3Fu);
}

[[nodiscard]] __host__ __device__ constexpr size_t mxfp6_num_blocks(size_t n_elems) {
    return (n_elems + static_cast<size_t>(kMxBlockSize) - 1) / static_cast<size_t>(kMxBlockSize);
}

[[nodiscard]] __host__ __device__ constexpr size_t mxfp6_data_bytes(size_t n_elems) {
    // Store whole 32-element blocks (24 bytes each) for clean coalesced packing & Blackwell alignment.
    return mxfp6_num_blocks(n_elems) * static_cast<size_t>(kMxPackedBytesPerBlock);
}

[[nodiscard]] __host__ __device__ constexpr size_t mxfp6_total_bytes(size_t n_elems) {
    return mxfp6_data_bytes(n_elems) + mxfp6_num_blocks(n_elems);
}

// Host-side owning buffer for physically bit-packed OCP MXFP6 tensors (25 bytes / 32 floats).
struct MxFp6HostBuffer {
    size_t n_elems = 0;
    std::vector<uint8_t> data;
    std::vector<uint8_t> scales;

    void resize(size_t count) {
        n_elems = count;
        data.assign(mxfp6_data_bytes(count), 0u);
        scales.assign(mxfp6_num_blocks(count), 127u);
    }

    [[nodiscard]] size_t bytes() const { return data.size() + scales.size(); }
};

#ifdef __CUDACC__
// Owning GPU buffer holding a bit-packed OCP MXFP6 tensor (24 data bytes + 1 E8M0 scale / 32 elems).
struct MxFp6DeviceBuffer {
    size_t n_elems = 0;
    uint8_t* d_data = nullptr;    // [num_blocks * 24]
    uint8_t* d_scales = nullptr;  // [num_blocks]

    void allocate(size_t count) {
        free();
        n_elems = count;
        if (count == 0) {
            return;
        }
        CUDA_CHECK(cudaMalloc(&d_data, mxfp6_data_bytes(count)));
        CUDA_CHECK(cudaMalloc(&d_scales, mxfp6_num_blocks(count)));
    }

    void free() {
        if (d_scales != nullptr) {
            cudaFree(d_scales);
            d_scales = nullptr;
        }
        if (d_data != nullptr) {
            cudaFree(d_data);
            d_data = nullptr;
        }
        n_elems = 0;
    }

    [[nodiscard]] size_t bytes() const { return mxfp6_total_bytes(n_elems); }
};
#endif  // __CUDACC__

// Host-side OCP MXFP6 pack/unpack helpers (OpenMP-ready for fast CPU training & relics).
inline void mxfp6_pack_host(std::span<const float> src,
                            Fp6Format fmt,
                            std::vector<uint8_t>& out_data,
                            std::vector<uint8_t>& out_scales,
                            bool stochastic = false,
                            uint32_t rng_seed = 0u) {
    const size_t n = src.size();
    const size_t n_blocks = mxfp6_num_blocks(n);
    out_data.resize(n_blocks * static_cast<size_t>(kMxPackedBytesPerBlock));
    out_scales.resize(n_blocks);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_blocks >= 128)
#endif
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const size_t base = blk * static_cast<size_t>(kMxBlockSize);
        float max_abs = 0.0f;
        for (int i = 0; i < kMxBlockSize; ++i) {
            const size_t idx = base + static_cast<size_t>(i);
            if (idx < n) {
                const float a = mx_abs_for_max(src[idx]);
                if (a > max_abs) {
                    max_abs = a;
                }
            }
        }
        const uint8_t e8m0 = compute_e8m0_scale(max_abs, fmt);
        out_scales[blk] = e8m0;
        const float inv_scale = e8m0_to_inv_scale(e8m0);

        uint8_t codes[kMxBlockSize]{};
        for (int i = 0; i < kMxBlockSize; ++i) {
            const size_t idx = base + static_cast<size_t>(i);
            const float val = (idx < n) ? (src[idx] * inv_scale) : 0.0f;
            const uint32_t r = stochastic ? mx_hash32(rng_seed ^ static_cast<uint32_t>(idx)) : 0u;
            codes[i] = fp6_encode(val, fmt, stochastic, r);
        }
        uint8_t* dst = out_data.data() + blk * static_cast<size_t>(kMxPackedBytesPerBlock);
        for (int g = 0; g < 8; ++g) {
            pack_4x6bit(codes[4 * g + 0],
                        codes[4 * g + 1],
                        codes[4 * g + 2],
                        codes[4 * g + 3],
                        dst + 3 * g);
        }
    }
}

inline void mxfp6_unpack_host(std::span<const uint8_t> data,
                              std::span<const uint8_t> scales,
                              size_t n_elems,
                              Fp6Format fmt,
                              std::vector<float>& out) {
    const size_t n_blocks = mxfp6_num_blocks(n_elems);
    if (data.size() < n_blocks * static_cast<size_t>(kMxPackedBytesPerBlock) ||
        scales.size() < n_blocks) {
        throw std::invalid_argument("mxfp6_unpack_host buffer too small");
    }
    out.resize(n_elems);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_blocks >= 128)
#endif
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const float scale = e8m0_to_scale(scales[blk]);
        const uint8_t* src = data.data() + blk * static_cast<size_t>(kMxPackedBytesPerBlock);
        const size_t base = blk * static_cast<size_t>(kMxBlockSize);
        for (int g = 0; g < 8; ++g) {
            uint8_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            unpack_4x6bit(src + 3 * g, c0, c1, c2, c3);
            const uint8_t cs[4] = {c0, c1, c2, c3};
            for (int k = 0; k < 4; ++k) {
                const size_t idx = base + static_cast<size_t>(4 * g + k);
                if (idx < n_elems) {
                    out[idx] = fp6_decode(cs[k], fmt) * scale;
                }
            }
        }
    }
}

// Fast fused CPU MXFP6 quantize + dequantize (also optionally packs into MxFp6HostBuffer).
inline void mxfp6_quant_dequant_host(std::span<const float> src,
                                     Fp6Format fmt,
                                     std::vector<float>& dst_deq,
                                     MxFp6HostBuffer* pack_out = nullptr,
                                     bool stochastic = false,
                                     uint32_t rng_seed = 0u) {
    const size_t n = src.size();
    const size_t n_blocks = mxfp6_num_blocks(n);
    dst_deq.resize(n);
    if (pack_out != nullptr) {
        pack_out->resize(n);
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_blocks >= 128)
#endif
    for (size_t blk = 0; blk < n_blocks; ++blk) {
        const size_t base = blk * static_cast<size_t>(kMxBlockSize);
        float max_abs = 0.0f;
        for (int i = 0; i < kMxBlockSize; ++i) {
            const size_t idx = base + static_cast<size_t>(i);
            if (idx < n) {
                const float a = mx_abs_for_max(src[idx]);
                if (a > max_abs) {
                    max_abs = a;
                }
            }
        }
        const uint8_t e8m0 = compute_e8m0_scale(max_abs, fmt);
        const float scale = e8m0_to_scale(e8m0);
        const float inv_scale = e8m0_to_inv_scale(e8m0);
        if (pack_out != nullptr) {
            pack_out->scales[blk] = e8m0;
        }

        uint8_t codes[kMxBlockSize]{};
        for (int i = 0; i < kMxBlockSize; ++i) {
            const size_t idx = base + static_cast<size_t>(i);
            if (idx < n) {
                const uint32_t r = stochastic ? mx_hash32(rng_seed ^ static_cast<uint32_t>(idx)) : 0u;
                const uint8_t code = fp6_encode(src[idx] * inv_scale, fmt, stochastic, r);
                codes[i] = code;
                dst_deq[idx] = fp6_decode(code, fmt) * scale;
            }
        }
        if (pack_out != nullptr) {
            uint8_t* dst = pack_out->data.data() + blk * static_cast<size_t>(kMxPackedBytesPerBlock);
            for (int g = 0; g < 8; ++g) {
                pack_4x6bit(codes[4 * g + 0],
                            codes[4 * g + 1],
                            codes[4 * g + 2],
                            codes[4 * g + 3],
                            dst + 3 * g);
            }
        }
    }
}

#ifdef __CUDACC__

// Warp-per-block (32 threads = 1 OCP MX block of 32 elements) quantize + pack kernel.
// Optionally also emits dequantized __nv_bfloat16 immediately for Tensor Core GEMM.
template <Fp6Format kFmt>
__global__ void mxfp6_quantize_pack_kernel(const float* __restrict__ src,
                                           uint8_t* __restrict__ dst_data,
                                           uint8_t* __restrict__ dst_scales,
                                           __nv_bfloat16* __restrict__ dst_bf16_opt,
                                           size_t n_elems,
                                           bool stochastic,
                                           uint32_t rng_seed) {
    const size_t global_warp =
        (static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const size_t n_blocks = mxfp6_num_blocks(n_elems);
    if (global_warp >= n_blocks) {
        return;
    }

    const size_t idx = global_warp * 32ull + static_cast<size_t>(lane);
    const float val = (idx < n_elems) ? src[idx] : 0.0f;

    // Warp-level max(|val|) reduction using shuffle intrinsics (zero shared memory needed).
    // NaN counts as +Inf so every lane agrees on the (NaN) block scale.
    float max_abs = mx_abs_for_max(val);
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, max_abs, offset);
        if (other > max_abs) {
            max_abs = other;
        }
    }

    const uint8_t e8m0 = compute_e8m0_scale(max_abs, kFmt);
    if (lane == 0 && dst_scales != nullptr) {
        dst_scales[global_warp] = e8m0;
    }

    const float inv_scale = e8m0_to_inv_scale(e8m0);
    const uint32_t r = stochastic ? mx_hash32(rng_seed ^ static_cast<uint32_t>(idx)) : 0u;
    const uint8_t code = fp6_encode(val * inv_scale, kFmt, stochastic, r);

    // Pack 4 consecutive lanes into 3 bytes (lanes 0, 4, 8, ..., 28 write 3 bytes each).
    const uint8_t c1 = static_cast<uint8_t>(__shfl_down_sync(0xFFFFFFFFu, code, 1));
    const uint8_t c2 = static_cast<uint8_t>(__shfl_down_sync(0xFFFFFFFFu, code, 2));
    const uint8_t c3 = static_cast<uint8_t>(__shfl_down_sync(0xFFFFFFFFu, code, 3));
    if (dst_data != nullptr && (lane & 3) == 0) {
        const int group = lane >> 2;
        uint8_t* dst3 =
            dst_data + global_warp * static_cast<size_t>(kMxPackedBytesPerBlock) + 3 * group;
        pack_4x6bit(code, c1, c2, c3, dst3);
    }

    if (dst_bf16_opt != nullptr && idx < n_elems) {
        const float deq = fp6_decode(code, kFmt) * e8m0_to_scale(e8m0);
        dst_bf16_opt[idx] = __float2bfloat16(deq);
    }
}

// Unpack physically bit-packed MXFP6 (24 bytes + 1 E8M0 scale / 32 elems) into __nv_bfloat16 or float.
template <Fp6Format kFmt, typename OutT>
__global__ void mxfp6_unpack_kernel(const uint8_t* __restrict__ src_data,
                                    const uint8_t* __restrict__ src_scales,
                                    OutT* __restrict__ dst,
                                    size_t n_elems) {
    // 1 thread per 4-element group (8 threads per 32-element MX block).
    const size_t group_id =
        static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
    const size_t blk = group_id >> 3;
    const size_t n_blocks = mxfp6_num_blocks(n_elems);
    if (blk >= n_blocks) {
        return;
    }
    const int g = static_cast<int>(group_id & 7ull);
    const float scale = e8m0_to_scale(src_scales[blk]);
    const uint8_t* src3 =
        src_data + blk * static_cast<size_t>(kMxPackedBytesPerBlock) + 3 * g;

    uint8_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    unpack_4x6bit(src3, c0, c1, c2, c3);
    const uint8_t cs[4] = {c0, c1, c2, c3};
    const size_t base = blk * 32ull + static_cast<size_t>(4 * g);
    for (int k = 0; k < 4; ++k) {
        const size_t idx = base + static_cast<size_t>(k);
        if (idx < n_elems) {
            const float v = fp6_decode(cs[k], kFmt) * scale;
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
                dst[idx] = __float2bfloat16(v);
            } else {
                dst[idx] = v;
            }
        }
    }
}

__global__ inline void fp32_to_bf16_kernel(const float* __restrict__ src,
                                           __nv_bfloat16* __restrict__ dst,
                                           size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

template <Fp6Format kFmt>
inline void launch_mxfp6_quantize_pack(const float* d_src,
                                       uint8_t* d_data,
                                       uint8_t* d_scales,
                                       __nv_bfloat16* d_bf16_opt,
                                       size_t n_elems,
                                       bool stochastic = false,
                                       uint32_t rng_seed = 0) {
    const size_t n_blocks = mxfp6_num_blocks(n_elems);
    if (n_blocks == 0) {
        return;
    }
    constexpr int kThreads = 256;  // 8 warps = 8 MX blocks per CTA
    constexpr int kWarpsPerCta = kThreads / 32;
    const int grid = static_cast<int>((n_blocks + kWarpsPerCta - 1) / kWarpsPerCta);
    mxfp6_quantize_pack_kernel<kFmt><<<grid, kThreads>>>(
        d_src, d_data, d_scales, d_bf16_opt, n_elems, stochastic, rng_seed);
    CUDA_CHECK(cudaGetLastError());
}

template <Fp6Format kFmt, typename OutT>
inline void launch_mxfp6_unpack(const uint8_t* d_data,
                                const uint8_t* d_scales,
                                OutT* d_dst,
                                size_t n_elems) {
    const size_t n_groups = mxfp6_num_blocks(n_elems) * 8ull;
    if (n_groups == 0) {
        return;
    }
    constexpr int kThreads = 256;
    const int grid = static_cast<int>((n_groups + kThreads - 1) / kThreads);
    mxfp6_unpack_kernel<kFmt, OutT><<<grid, kThreads>>>(d_data, d_scales, d_dst, n_elems);
    CUDA_CHECK(cudaGetLastError());
}

inline void launch_fp32_to_bf16(const float* d_src, __nv_bfloat16* d_dst, size_t n_elems) {
    if (n_elems == 0) {
        return;
    }
    constexpr int kThreads = 256;
    const int grid = static_cast<int>((n_elems + kThreads - 1) / kThreads);
    fp32_to_bf16_kernel<<<grid, kThreads>>>(d_src, d_dst, n_elems);
    CUDA_CHECK(cudaGetLastError());
}

#endif  // __CUDACC__

}  // namespace axino
