#pragma once

#include "export_targets.hpp"
#include "fp6.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__) && !defined(__CUDACC__)
#include <immintrin.h>
#define AXINO_INTEL_AVX2_FMA 1
#else
#define AXINO_INTEL_AVX2_FMA 0
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

static_assert(__cplusplus >= 202002L, "Axino Intel CPU inference requires C++20");

namespace axino {

namespace intel_cpu_kernels {

constexpr float kInvSqrt2 = 0.70710678118654752440f;

// 64-entry L1-resident LUT for all 6-bit OCP FP6 E2M3 codes (256 bytes = 4 cache lines).
alignas(64) inline constexpr float kE2M3Lut[64] = {
    // Positive (bit 5 == 0)
     0.0f,  0.125f,  0.25f,  0.375f,  0.5f,  0.625f,  0.75f,  0.875f,
     1.0f,  1.125f,  1.25f,  1.375f,  1.5f,  1.625f,  1.75f,  1.875f,
     2.0f,  2.25f,   2.5f,   2.75f,   3.0f,  3.25f,   3.5f,   3.75f,
     4.0f,  4.5f,    5.0f,   5.5f,    6.0f,  6.5f,    7.0f,   7.5f,
    // Negative (bit 5 == 1)
    -0.0f, -0.125f, -0.25f, -0.375f, -0.5f, -0.625f, -0.75f, -0.875f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f,  -2.5f,  -2.75f,  -3.0f, -3.25f,  -3.5f,  -3.75f,
    -4.0f, -4.5f,   -5.0f,  -5.5f,   -6.0f, -6.5f,   -7.0f,  -7.5f,
};

#if AXINO_INTEL_AVX2_FMA
inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Compute dot product of one 32-element OCP MXFP6 E2M3 block against x[0..31] using AVX2 + FMA3.
// Factors shared E8M0 scale outside all 32 elements -> 1 vector FMA per 32 weights!
inline __m256 mxfp6_block32_dot_avx2(const uint8_t* __restrict__ blk_data24,
                                     const float* __restrict__ x32) {
    alignas(32) float wbuf[32];
    for (int g = 0; g < 8; ++g) {
        const uint8_t* p = blk_data24 + 3 * g;
        const uint32_t word = static_cast<uint32_t>(p[0]) |
                              (static_cast<uint32_t>(p[1]) << 8) |
                              (static_cast<uint32_t>(p[2]) << 16);
        wbuf[4 * g + 0] = kE2M3Lut[word & 0x3Fu];
        wbuf[4 * g + 1] = kE2M3Lut[(word >> 6) & 0x3Fu];
        wbuf[4 * g + 2] = kE2M3Lut[(word >> 12) & 0x3Fu];
        wbuf[4 * g + 3] = kE2M3Lut[(word >> 18) & 0x3Fu];
    }
    __m256 s0 = _mm256_mul_ps(_mm256_load_ps(wbuf + 0), _mm256_loadu_ps(x32 + 0));
    __m256 s1 = _mm256_mul_ps(_mm256_load_ps(wbuf + 8), _mm256_loadu_ps(x32 + 8));
    s0 = _mm256_fmadd_ps(_mm256_load_ps(wbuf + 16), _mm256_loadu_ps(x32 + 16), s0);
    s1 = _mm256_fmadd_ps(_mm256_load_ps(wbuf + 24), _mm256_loadu_ps(x32 + 24), s1);
    return _mm256_add_ps(s0, s1);
}
#endif

// Fused Intel x86-64 AVX2+FMA OCP MXFP6 E2M3 register-dequantize GEMV:
//   y[out_dim] = (accumulate ? y : 0) + W_mxfp6[out_dim, in_dim] @ x[in_dim]
// Keeps weights physically bit-packed at 6.25 bits/weight in L2/L3 cache!
inline void mxfp6_e2m3_gemv_intel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ w_scales,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  uint32_t out_dim,
                                  uint32_t in_dim,
                                  bool accumulate) {
    const bool block_aligned = (in_dim % 32u) == 0u;
    const size_t blocks_per_row = static_cast<size_t>(in_dim) >> 5;
    [[maybe_unused]] const bool use_omp = (static_cast<size_t>(out_dim) * in_dim) >= 131072ull;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_omp)
#endif
    for (uint32_t row = 0; row < out_dim; ++row) {
        float sum = 0.0f;
        if (block_aligned) {
            const size_t blk_base = static_cast<size_t>(row) * blocks_per_row;
#if AXINO_INTEL_AVX2_FMA
            __m256 acc = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t blk = blk_base + b;
                const __m256 blk_dot = mxfp6_block32_dot_avx2(
                    w_data + blk * static_cast<size_t>(kMxPackedBytesPerBlock),
                    x + (b << 5));
                const __m256 vscale = _mm256_set1_ps(e8m0_to_scale(w_scales[blk]));
                acc = _mm256_fmadd_ps(blk_dot, vscale, acc);
            }
            sum = hsum256_ps(acc);
#else
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t blk = blk_base + b;
                const uint8_t* p = w_data + blk * static_cast<size_t>(kMxPackedBytesPerBlock);
                const float* xb = x + (b << 5);
                float blk_sum = 0.0f;
                for (int g = 0; g < 8; ++g) {
                    const uint32_t word = static_cast<uint32_t>(p[3 * g]) |
                                          (static_cast<uint32_t>(p[3 * g + 1]) << 8) |
                                          (static_cast<uint32_t>(p[3 * g + 2]) << 16);
                    blk_sum += kE2M3Lut[word & 0x3Fu] * xb[4 * g + 0];
                    blk_sum += kE2M3Lut[(word >> 6) & 0x3Fu] * xb[4 * g + 1];
                    blk_sum += kE2M3Lut[(word >> 12) & 0x3Fu] * xb[4 * g + 2];
                    blk_sum += kE2M3Lut[(word >> 18) & 0x3Fu] * xb[4 * g + 3];
                }
                sum += blk_sum * e8m0_to_scale(w_scales[blk]);
            }
#endif
        } else {
            const size_t row_base = static_cast<size_t>(row) * in_dim;
            for (uint32_t k = 0; k < in_dim; ++k) {
                const size_t elem = row_base + k;
                const size_t blk = elem >> 5;
                const uint32_t local = static_cast<uint32_t>(elem & 31ull);
                const uint32_t g = local >> 2;
                const uint32_t lane4 = local & 3u;
                const uint8_t* p = w_data + blk * static_cast<size_t>(kMxPackedBytesPerBlock) + 3u * g;
                const uint32_t word = static_cast<uint32_t>(p[0]) |
                                      (static_cast<uint32_t>(p[1]) << 8) |
                                      (static_cast<uint32_t>(p[2]) << 16);
                const uint8_t code = static_cast<uint8_t>((word >> (lane4 * 6u)) & 0x3Fu);
                sum += kE2M3Lut[code] * e8m0_to_scale(w_scales[blk]) * x[k];
            }
        }
        y[row] = accumulate ? (y[row] + sum) : sum;
    }
}

inline float dot_f32_avx2(const float* __restrict__ a, const float* __restrict__ b, uint32_t n) {
    uint32_t i = 0;
    float sum = 0.0f;
#if AXINO_INTEL_AVX2_FMA
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7u < n; i += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    sum = hsum256_ps(acc);
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void axpy_f32_avx2(float alpha, const float* __restrict__ x, float* __restrict__ y, uint32_t n) {
    uint32_t i = 0;
#if AXINO_INTEL_AVX2_FMA
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 7u < n; i += 8u) {
        const __m256 vy = _mm256_loadu_ps(y + i);
        const __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
    }
#endif
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

}  // namespace intel_cpu_kernels

// Ultra-fast Intel x86-64 Linux CPU Inference Engine:
//   - Physically bit-packed OCP MXFP6 E2M3 weights resident in L2/L3 cache (6.25 bits/weight)
//   - Explicit AVX2 + FMA3 register-dequantize GEMV
//   - KV-cached O(pos) causal MHA decode + interleaved RoPE
class IntelCpuInferEngine {
  public:
    explicit IntelCpuInferEngine(const std::filesystem::path& relic_path) {
        load_mxfp6_relic(relic_path);
        allocate_runtime();
    }

    [[nodiscard]] const Axino6MHeader& header() const { return hdr_; }
    [[nodiscard]] size_t weight_ram_bytes() const { return weight_ram_bytes_; }
    [[nodiscard]] size_t total_ram_bytes() const { return total_ram_bytes_; }
    [[nodiscard]] static const char* simd_backend() {
#if AXINO_INTEL_AVX2_FMA
        return "AVX2+FMA3";
#else
        return "scalar-portable";
#endif
    }

    const std::vector<float>& forward_token(uint32_t token_id, uint32_t pos) {
        if (pos >= hdr_.seq_len) {
            throw std::runtime_error("position exceeded model seq_len");
        }
        using namespace intel_cpu_kernels;
        const uint32_t d = hdr_.d_model;
        const uint32_t ff = hdr_.d_ff;
        const uint32_t H = hdr_.n_heads;
        const uint32_t Dh = d / H;
        const uint32_t half = Dh >> 1;
        const uint32_t V = hdr_.vocab_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        // 1. Embedding lookup from packed MXFP6 E2M3
        const size_t emb_row = static_cast<size_t>(token_id % V) * d;
        for (uint32_t c = 0; c < d; ++c) {
            const size_t elem = emb_row + c;
            const size_t blk = elem >> 5;
            const uint32_t local = static_cast<uint32_t>(elem & 31ull);
            const uint32_t g = local >> 2;
            const uint32_t lane4 = local & 3u;
            const uint8_t* p = embed_.data.data() + blk * static_cast<size_t>(kMxPackedBytesPerBlock) + 3u * g;
            const uint32_t word = static_cast<uint32_t>(p[0]) |
                                  (static_cast<uint32_t>(p[1]) << 8) |
                                  (static_cast<uint32_t>(p[2]) << 16);
            const uint8_t code = static_cast<uint8_t>((word >> (lane4 * 6u)) & 0x3Fu);
            x_[c] = kE2M3Lut[code] * e8m0_to_scale(embed_.scales[blk]);
        }

        auto rmsnorm = [&](const float* in, const float* g, float* out) {
            const float ss = dot_f32_avx2(in, in, d);
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + 1e-6f);
            for (uint32_t c = 0; c < d; ++c) {
                out[c] = in[c] * inv * g[c];
            }
        };

        // 2. Transformer layers with L3-resident KV cache
        for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
            const auto& layer = layers_[l];
            rmsnorm(x_.data(), layer.attn_norm.data(), norm_.data());
            mxfp6_e2m3_gemv_intel(
                layer.qkv.data.data(), layer.qkv.scales.data(), norm_.data(), qkv_.data(), 3u * d, d, false);

            // Split QKV + interleaved RoPE + append to KV cache
            for (uint32_t h = 0; h < H; ++h) {
                const size_t kv_dst =
                    ((static_cast<size_t>(l) * H + h) * hdr_.seq_len + pos) * Dh;
                for (uint32_t p = 0; p < half; ++p) {
                    const float cs = rope_cos_[pos * half + p];
                    const float sn = rope_sin_[pos * half + p];
                    const uint32_t off_h = h * Dh + 2u * p;

                    const float q0 = qkv_[off_h], q1 = qkv_[off_h + 1u];
                    q_[off_h] = q0 * cs - q1 * sn;
                    q_[off_h + 1u] = q0 * sn + q1 * cs;

                    const float k0 = qkv_[d + off_h], k1 = qkv_[d + off_h + 1u];
                    k_cache_[kv_dst + 2u * p] = k0 * cs - k1 * sn;
                    k_cache_[kv_dst + 2u * p + 1u] = k0 * sn + k1 * cs;

                    v_cache_[kv_dst + 2u * p] = qkv_[2u * d + off_h];
                    v_cache_[kv_dst + 2u * p + 1u] = qkv_[2u * d + off_h + 1u];
                }
            }

            // Causal MHA decode over [0..pos]
            const uint32_t len = pos + 1u;
            for (uint32_t h = 0; h < H; ++h) {
                const float* qh = q_.data() + h * Dh;
                const float* kh = k_cache_.data() + (static_cast<size_t>(l) * H + h) * hdr_.seq_len * Dh;
                const float* vh = v_cache_.data() + (static_cast<size_t>(l) * H + h) * hdr_.seq_len * Dh;
                float* scores = att_scores_.data() + static_cast<size_t>(h) * hdr_.seq_len;

                float max_s = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0; j < len; ++j) {
                    const float sc = dot_f32_avx2(qh, kh + static_cast<size_t>(j) * Dh, Dh) * attn_scale;
                    scores[j] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (uint32_t j = 0; j < len; ++j) {
                    const float e = std::exp(scores[j] - max_s);
                    scores[j] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                float* out_h = attn_out_.data() + h * Dh;
                std::memset(out_h, 0, static_cast<size_t>(Dh) * sizeof(float));
                for (uint32_t j = 0; j < len; ++j) {
                    axpy_f32_avx2(scores[j] * inv_sum, vh + static_cast<size_t>(j) * Dh, out_h, Dh);
                }
            }

            mxfp6_e2m3_gemv_intel(layer.attn_proj.data.data(),
                                  layer.attn_proj.scales.data(),
                                  attn_out_.data(),
                                  x_.data(),
                                  d,
                                  d,
                                  true);

            // MLP block
            rmsnorm(x_.data(), layer.mlp_norm.data(), norm_.data());
            mxfp6_e2m3_gemv_intel(
                layer.mlp_fc.data.data(), layer.mlp_fc.scales.data(), norm_.data(), mlp_.data(), ff, d, false);
            for (uint32_t i = 0; i < ff; ++i) {
                const float v_in = mlp_[i];
                mlp_[i] = 0.5f * v_in * (1.0f + std::erff(v_in * kInvSqrt2));
            }
            mxfp6_e2m3_gemv_intel(
                layer.mlp_proj.data.data(), layer.mlp_proj.scales.data(), mlp_.data(), x_.data(), d, ff, true);
        }

        // 3. Final RMSNorm + untied LM head
        rmsnorm(x_.data(), final_norm_.data(), norm_.data());
        mxfp6_e2m3_gemv_intel(
            lm_head_.data.data(), lm_head_.scales.data(), norm_.data(), logits_.data(), V, d, false);
        return logits_;
    }

    std::vector<uint32_t> generate(const std::vector<uint32_t>& prompt,
                                   int max_new_tokens,
                                   float temperature,
                                   int top_k,
                                   uint32_t seed,
                                   double* out_decode_ms = nullptr) {
        std::vector<uint32_t> tokens = prompt.empty() ? std::vector<uint32_t>{1u} : prompt;
        uint32_t pos = 0;
        for (uint32_t tok : tokens) {
            if (pos >= hdr_.seq_len) break;
            (void)forward_token(tok, pos++);
        }

        std::mt19937 rng(seed);
        const float inv_temp = temperature > 1e-5f ? (1.0f / temperature) : 1.0f;
        const uint32_t V = hdr_.vocab_size;
        const uint32_t k = (top_k > 0 && static_cast<uint32_t>(top_k) < V) ? static_cast<uint32_t>(top_k) : V;
        std::vector<uint32_t> idx(V);
        std::vector<double> probs(k);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_new_tokens && pos < hdr_.seq_len; ++i) {
            const float* row = logits_.data();
            std::iota(idx.begin(), idx.end(), 0u);
            if (k < V) {
                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                  [row](uint32_t a, uint32_t b) { return row[a] > row[b]; });
            }
            float max_l = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0; j < k; ++j) max_l = std::max(max_l, row[idx[j]] * inv_temp);
            for (uint32_t j = 0; j < k; ++j) probs[j] = std::exp(static_cast<double>(row[idx[j]] * inv_temp - max_l));
            std::discrete_distribution<uint32_t> cat(probs.begin(), probs.end());
            const uint32_t next_tok = idx[cat(rng)];
            tokens.push_back(next_tok);
            if (i + 1 < max_new_tokens && pos < hdr_.seq_len) {
                (void)forward_token(next_tok, pos++);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out_decode_ms != nullptr) {
            *out_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return tokens;
    }

  private:
    struct LayerWeights {
        std::vector<float> attn_norm;
        MxFp6HostBuffer qkv;
        MxFp6HostBuffer attn_proj;
        std::vector<float> mlp_norm;
        MxFp6HostBuffer mlp_fc;
        MxFp6HostBuffer mlp_proj;
    };

    void load_mxfp6_relic(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("failed to open AXINO6M relic: " + path.string());
        }
        in.read(reinterpret_cast<char*>(&hdr_), sizeof(hdr_));
        if (!in || std::memcmp(hdr_.magic, "AXINO6M", 8) != 0 || hdr_.version != 1 ||
            hdr_.mx_block_size != kMxBlockSize) {
            throw std::runtime_error("invalid AXINO6M relic header: " + path.string());
        }

        auto read_fp32 = [&](std::vector<float>& dst, size_t count) {
            dst.resize(count);
            in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * sizeof(float)));
            weight_ram_bytes_ += count * sizeof(float);
        };
        auto read_mxfp6 = [&](MxFp6HostBuffer& dst, size_t count) {
            dst.resize(count);
            in.read(reinterpret_cast<char*>(dst.data.data()), static_cast<std::streamsize>(dst.data.size()));
            in.read(reinterpret_cast<char*>(dst.scales.data()), static_cast<std::streamsize>(dst.scales.size()));
            weight_ram_bytes_ += dst.bytes();
        };

        const size_t v = hdr_.vocab_size;
        const size_t d = hdr_.d_model;
        const size_t ff = hdr_.d_ff;
        read_mxfp6(embed_, v * d);
        layers_.resize(hdr_.n_layers);
        for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
            read_fp32(layers_[l].attn_norm, d);
            read_mxfp6(layers_[l].qkv, 3 * d * d);
            read_mxfp6(layers_[l].attn_proj, d * d);
            read_fp32(layers_[l].mlp_norm, d);
            read_mxfp6(layers_[l].mlp_fc, ff * d);
            read_mxfp6(layers_[l].mlp_proj, d * ff);
        }
        read_fp32(final_norm_, d);
        read_mxfp6(lm_head_, v * d);
        if (!in) {
            throw std::runtime_error("truncated AXINO6M relic: " + path.string());
        }
        total_ram_bytes_ = weight_ram_bytes_;
    }

    void allocate_runtime() {
        const size_t d = hdr_.d_model;
        const size_t ff = hdr_.d_ff;
        const size_t H = hdr_.n_heads;
        const size_t Dh = d / H;
        const size_t S = hdr_.seq_len;
        const size_t half = Dh / 2;

        rope_cos_.resize(S * half);
        rope_sin_.resize(S * half);
        for (size_t s = 0; s < S; ++s) {
            for (size_t p = 0; p < half; ++p) {
                const double inv_f = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta),
                                                    static_cast<double>(2 * p) / static_cast<double>(Dh));
                const double ang = static_cast<double>(s) * inv_f;
                rope_cos_[s * half + p] = static_cast<float>(std::cos(ang));
                rope_sin_[s * half + p] = static_cast<float>(std::sin(ang));
            }
        }
        x_.assign(d, 0.0f);
        norm_.assign(d, 0.0f);
        qkv_.assign(3 * d, 0.0f);
        q_.assign(d, 0.0f);
        k_cache_.assign(static_cast<size_t>(hdr_.n_layers) * H * S * Dh, 0.0f);
        v_cache_.assign(static_cast<size_t>(hdr_.n_layers) * H * S * Dh, 0.0f);
        att_scores_.assign(H * S, 0.0f);
        attn_out_.assign(d, 0.0f);
        mlp_.assign(ff, 0.0f);
        logits_.assign(hdr_.vocab_size, 0.0f);

        total_ram_bytes_ +=
            (rope_cos_.size() + rope_sin_.size() + x_.size() + norm_.size() + qkv_.size() +
             q_.size() + k_cache_.size() + v_cache_.size() + att_scores_.size() +
             attn_out_.size() + mlp_.size() + logits_.size()) *
            sizeof(float);
    }

    Axino6MHeader hdr_{};
    size_t weight_ram_bytes_ = 0;
    size_t total_ram_bytes_ = 0;

    MxFp6HostBuffer embed_{};
    std::vector<LayerWeights> layers_;
    std::vector<float> final_norm_;
    MxFp6HostBuffer lm_head_{};

    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    std::vector<float> x_;
    std::vector<float> norm_;
    std::vector<float> qkv_;
    std::vector<float> q_;
    std::vector<float> k_cache_;
    std::vector<float> v_cache_;
    std::vector<float> att_scores_;
    std::vector<float> attn_out_;
    std::vector<float> mlp_;
    std::vector<float> logits_;
};

}  // namespace axino
