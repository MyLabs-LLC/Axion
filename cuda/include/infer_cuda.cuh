#pragma once

#include "cuda_check.cuh"
#include "export_targets.hpp"
#include "fp6.cuh"

#include <cuda_runtime.h>

#include <algorithm>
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

static_assert(__cplusplus >= 202002L, "Axino CUDA inference requires C++20");

namespace axino {

namespace cuda_infer_kernels {

constexpr float kInvSqrt2 = 0.70710678118654752440f;

__device__ __forceinline__ float unpack_mxfp6_e2m3_dev(const uint8_t* __restrict__ data,
                                                       const uint8_t* __restrict__ scales,
                                                       size_t elem_idx) {
    const size_t blk = elem_idx >> 5;
    const uint32_t local = static_cast<uint32_t>(elem_idx & 31ull);
    const uint32_t group = local >> 2;
    const uint32_t lane4 = local & 3u;
    const size_t byte_off = blk * static_cast<size_t>(kMxPackedBytesPerBlock) + 3u * group;
    const uint32_t w = static_cast<uint32_t>(data[byte_off]) |
                       (static_cast<uint32_t>(data[byte_off + 1]) << 8) |
                       (static_cast<uint32_t>(data[byte_off + 2]) << 16);
    const uint8_t code = static_cast<uint8_t>((w >> (lane4 * 6u)) & 0x3Fu);
    return fp6_e2m3_decode(code) * e8m0_to_scale(scales[blk]);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        const float other = __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (other > v) {
            v = other;
        }
    }
    return v;
}

// Embedding lookup directly from bit-packed OCP MXFP6 E2M3 table.
__global__ inline void embed_mxfp6_kernel(const uint8_t* __restrict__ emb_data,
                                          const uint8_t* __restrict__ emb_scales,
                                          float* __restrict__ out,
                                          uint32_t token_id,
                                          uint32_t d_model) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < d_model) {
        out[c] = unpack_mxfp6_e2m3_dev(emb_data, emb_scales, static_cast<size_t>(token_id) * d_model + c);
    }
}

// Single-block RMSNorm (d_model <= 4096 typical).
__global__ inline void rmsnorm_1tok_kernel(const float* __restrict__ x,
                                           const float* __restrict__ g,
                                           float* __restrict__ y,
                                           uint32_t d_model,
                                           float eps) {
    __shared__ float s_sum[128];
    const uint32_t tid = threadIdx.x;
    float local = 0.0f;
    for (uint32_t c = tid; c < d_model; c += blockDim.x) {
        const float v = x[c];
        local += v * v;
    }
    s_sum[tid] = local;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(d_model) + eps);
    __syncthreads();
    for (uint32_t c = tid; c < d_model; c += blockDim.x) {
        y[c] = x[c] * inv_rms * g[c];
    }
}

// Ultra-fast Warp-Per-Row Fused OCP MXFP6 E2M3 Register-Dequantize GEMV:
//   y[out_dim] = (accumulate ? y : 0) + W_mxfp6[out_dim, in_dim] @ x[in_dim]
// 4 warps per block (128 threads) -> 4 output rows per block, zero shared memory!
__global__ inline void mxfp6_e2m3_gemv_kernel(const uint8_t* __restrict__ w_data,
                                              const uint8_t* __restrict__ w_scales,
                                              const float* __restrict__ x,
                                              float* __restrict__ y,
                                              uint32_t out_dim,
                                              uint32_t in_dim,
                                              int accumulate) {
    const uint32_t warp_in_blk = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (row >= out_dim) {
        return;
    }

    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (uint32_t k = lane; k < in_dim; k += 32u) {
        const float w = unpack_mxfp6_e2m3_dev(w_data, w_scales, row_base + k);
        acc += w * x[k];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        y[row] = accumulate ? (y[row] + acc) : acc;
    }
}

// Splits fused qkv[3*d], applies interleaved even/odd RoPE to Q & K, writes K/V into GPU KV cache.
__global__ inline void rope_kv_cache_kernel(const float* __restrict__ qkv,
                                            const float* __restrict__ rope_cos,
                                            const float* __restrict__ rope_sin,
                                            float* __restrict__ q_out,
                                            float* __restrict__ k_cache,
                                            float* __restrict__ v_cache,
                                            uint32_t d_model,
                                            uint32_t n_heads,
                                            uint32_t head_dim,
                                            uint32_t seq_len,
                                            uint32_t layer,
                                            uint32_t pos) {
    const uint32_t half = head_dim >> 1;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_heads * half) {
        return;
    }
    const uint32_t h = gid / half;
    const uint32_t pair = gid % half;
    const float cs = rope_cos[pos * half + pair];
    const float sn = rope_sin[pos * half + pair];

    const uint32_t off_h = h * head_dim + 2u * pair;
    const float q0 = qkv[off_h];
    const float q1 = qkv[off_h + 1u];
    q_out[off_h] = q0 * cs - q1 * sn;
    q_out[off_h + 1u] = q0 * sn + q1 * cs;

    const float k0 = qkv[d_model + off_h];
    const float k1 = qkv[d_model + off_h + 1u];
    const size_t kv_dst =
        ((static_cast<size_t>(layer) * n_heads + h) * seq_len + pos) * head_dim + 2u * pair;
    k_cache[kv_dst] = k0 * cs - k1 * sn;
    k_cache[kv_dst + 1u] = k0 * sn + k1 * cs;

    v_cache[kv_dst] = qkv[2u * d_model + off_h];
    v_cache[kv_dst + 1u] = qkv[2u * d_model + off_h + 1u];
}

// One block (128 threads) per attention head h in [0..n_heads).
__global__ inline void causal_mha_decode_kernel(const float* __restrict__ q,
                                                const float* __restrict__ k_cache,
                                                const float* __restrict__ v_cache,
                                                float* __restrict__ att_scores,
                                                float* __restrict__ attn_out,
                                                uint32_t n_heads,
                                                uint32_t head_dim,
                                                uint32_t seq_len,
                                                uint32_t layer,
                                                uint32_t pos,
                                                float scale) {
    const uint32_t h = blockIdx.x;
    if (h >= n_heads) {
        return;
    }
    __shared__ float s_buf[128];
    const uint32_t tid = threadIdx.x;
    const uint32_t len = pos + 1u;
    const float* qh = q + h * head_dim;
    const float* kh = k_cache + (static_cast<size_t>(layer) * n_heads + h) * seq_len * head_dim;
    const float* vh = v_cache + (static_cast<size_t>(layer) * n_heads + h) * seq_len * head_dim;
    float* scores = att_scores + static_cast<size_t>(h) * seq_len;

    float local_max = -INFINITY;
    for (uint32_t j = tid; j < len; j += blockDim.x) {
        const float* kj = kh + static_cast<size_t>(j) * head_dim;
        float dot = 0.0f;
        for (uint32_t c = 0u; c < head_dim; ++c) {
            dot += qh[c] * kj[c];
        }
        const float sc = dot * scale;
        scores[j] = sc;
        if (sc > local_max) {
            local_max = sc;
        }
    }
    s_buf[tid] = local_max;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0u; off >>= 1) {
        if (tid < off && s_buf[tid + off] > s_buf[tid]) {
            s_buf[tid] = s_buf[tid + off];
        }
        __syncthreads();
    }
    const float max_val = s_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (uint32_t j = tid; j < len; j += blockDim.x) {
        const float e = expf(scores[j] - max_val);
        scores[j] = e;
        local_sum += e;
    }
    s_buf[tid] = local_sum;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_buf[tid] += s_buf[tid + off];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_buf[0];
    __syncthreads();

    for (uint32_t j = tid; j < len; j += blockDim.x) {
        scores[j] *= inv_sum;
    }
    __syncthreads();

    float* out_h = attn_out + h * head_dim;
    for (uint32_t c = tid; c < head_dim; c += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < len; ++j) {
            acc += scores[j] * vh[static_cast<size_t>(j) * head_dim + c];
        }
        out_h[c] = acc;
    }
}

__global__ inline void gelu_inplace_kernel(float* __restrict__ x, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
}

__global__ inline void embed_mxfp6_batch_kernel(const uint8_t* __restrict__ emb_data,
                                                const uint8_t* __restrict__ emb_scales,
                                                float* __restrict__ out,
                                                const uint32_t* __restrict__ token_ids,
                                                uint32_t d_model,
                                                uint32_t batch) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n = batch * d_model;
    if (gid >= n) {
        return;
    }
    const uint32_t b = gid / d_model;
    const uint32_t c = gid % d_model;
    out[gid] = unpack_mxfp6_e2m3_dev(emb_data, emb_scales, static_cast<size_t>(token_ids[b]) * d_model + c);
}

__global__ inline void rmsnorm_batch_kernel(const float* __restrict__ x,
                                            const float* __restrict__ g,
                                            float* __restrict__ y,
                                            uint32_t d_model,
                                            float eps) {
    __shared__ float s_sum[128];
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* xb = x + static_cast<size_t>(b) * d_model;
    float* yb = y + static_cast<size_t>(b) * d_model;
    float local = 0.0f;
    for (uint32_t c = tid; c < d_model; c += blockDim.x) {
        const float v = xb[c];
        local += v * v;
    }
    s_sum[tid] = local;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(d_model) + eps);
    __syncthreads();
    for (uint32_t c = tid; c < d_model; c += blockDim.x) {
        yb[c] = xb[c] * inv_rms * g[c];
    }
}

__global__ inline void mxfp6_e2m3_gemm_kernel(const uint8_t* __restrict__ w_data,
                                              const uint8_t* __restrict__ w_scales,
                                              const float* __restrict__ x,
                                              float* __restrict__ y,
                                              uint32_t batch,
                                              uint32_t out_dim,
                                              uint32_t in_dim,
                                              int accumulate) {
    const uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t total = batch * out_dim;
    if (warp_id >= total) {
        return;
    }
    const uint32_t b = warp_id / out_dim;
    const uint32_t row = warp_id % out_dim;
    const float* xb = x + static_cast<size_t>(b) * in_dim;
    const size_t row_base = static_cast<size_t>(row) * static_cast<size_t>(in_dim);
    float acc = 0.0f;
    for (uint32_t k = lane; k < in_dim; k += 32u) {
        acc += unpack_mxfp6_e2m3_dev(w_data, w_scales, row_base + k) * xb[k];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        float* yb = y + static_cast<size_t>(b) * out_dim;
        yb[row] = accumulate ? (yb[row] + acc) : acc;
    }
}

__global__ inline void rope_kv_cache_batch_kernel(const float* __restrict__ qkv,
                                                  const float* __restrict__ rope_cos,
                                                  const float* __restrict__ rope_sin,
                                                  float* __restrict__ q_out,
                                                  float* __restrict__ k_cache,
                                                  float* __restrict__ v_cache,
                                                  const uint32_t* __restrict__ pos,
                                                  uint32_t d_model,
                                                  uint32_t n_heads,
                                                  uint32_t head_dim,
                                                  uint32_t seq_len,
                                                  uint32_t n_layers,
                                                  uint32_t layer,
                                                  uint32_t batch) {
    const uint32_t half = head_dim >> 1;
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t per = n_heads * half;
    if (gid >= batch * per) {
        return;
    }
    const uint32_t b = gid / per;
    const uint32_t local = gid % per;
    const uint32_t h = local / half;
    const uint32_t pair = local % half;
    const uint32_t p = pos[b];
    const float cs = rope_cos[p * half + pair];
    const float sn = rope_sin[p * half + pair];
    const float* qkv_b = qkv + static_cast<size_t>(b) * 3u * d_model;
    float* q_b = q_out + static_cast<size_t>(b) * d_model;
    const uint32_t off_h = h * head_dim + 2u * pair;
    const float q0 = qkv_b[off_h];
    const float q1 = qkv_b[off_h + 1u];
    q_b[off_h] = q0 * cs - q1 * sn;
    q_b[off_h + 1u] = q0 * sn + q1 * cs;
    const float k0 = qkv_b[d_model + off_h];
    const float k1 = qkv_b[d_model + off_h + 1u];
    const size_t kv_dst =
        ((((static_cast<size_t>(b) * n_layers + layer) * n_heads + h) * seq_len + p) * head_dim) + 2u * pair;
    k_cache[kv_dst] = k0 * cs - k1 * sn;
    k_cache[kv_dst + 1u] = k0 * sn + k1 * cs;
    v_cache[kv_dst] = qkv_b[2u * d_model + off_h];
    v_cache[kv_dst + 1u] = qkv_b[2u * d_model + off_h + 1u];
}

__global__ inline void causal_mha_decode_batch_kernel(const float* __restrict__ q,
                                                      const float* __restrict__ k_cache,
                                                      const float* __restrict__ v_cache,
                                                      float* __restrict__ att_scores,
                                                      float* __restrict__ attn_out,
                                                      const uint32_t* __restrict__ pos,
                                                      uint32_t n_heads,
                                                      uint32_t head_dim,
                                                      uint32_t seq_len,
                                                      uint32_t n_layers,
                                                      uint32_t layer,
                                                      float scale) {
    const uint32_t bh = blockIdx.x;
    const uint32_t b = bh / n_heads;
    const uint32_t h = bh % n_heads;
    __shared__ float s_buf[128];
    const uint32_t tid = threadIdx.x;
    const uint32_t p = pos[b];
    const uint32_t len = p + 1u;
    const float* qh = q + static_cast<size_t>(b) * n_heads * head_dim + h * head_dim;
    const float* kh = k_cache + (((static_cast<size_t>(b) * n_layers + layer) * n_heads + h) * seq_len) * head_dim;
    const float* vh = v_cache + (((static_cast<size_t>(b) * n_layers + layer) * n_heads + h) * seq_len) * head_dim;
    float* scores = att_scores + static_cast<size_t>(bh) * seq_len;

    float local_max = -INFINITY;
    for (uint32_t j = tid; j < len; j += blockDim.x) {
        const float* kj = kh + static_cast<size_t>(j) * head_dim;
        float dot = 0.0f;
        for (uint32_t c = 0u; c < head_dim; ++c) {
            dot += qh[c] * kj[c];
        }
        const float sc = dot * scale;
        scores[j] = sc;
        if (sc > local_max) {
            local_max = sc;
        }
    }
    s_buf[tid] = local_max;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0u; off >>= 1) {
        if (tid < off && s_buf[tid + off] > s_buf[tid]) {
            s_buf[tid] = s_buf[tid + off];
        }
        __syncthreads();
    }
    const float max_val = s_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (uint32_t j = tid; j < len; j += blockDim.x) {
        const float e = expf(scores[j] - max_val);
        scores[j] = e;
        local_sum += e;
    }
    s_buf[tid] = local_sum;
    __syncthreads();
    for (uint32_t off = blockDim.x >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_buf[tid] += s_buf[tid + off];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_buf[0];
    __syncthreads();
    for (uint32_t j = tid; j < len; j += blockDim.x) {
        scores[j] *= inv_sum;
    }
    __syncthreads();

    float* out_h = attn_out + static_cast<size_t>(b) * n_heads * head_dim + h * head_dim;
    for (uint32_t c = tid; c < head_dim; c += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t j = 0u; j < len; ++j) {
            acc += scores[j] * vh[static_cast<size_t>(j) * head_dim + c];
        }
        out_h[c] = acc;
    }
}

}  // namespace cuda_infer_kernels

// Ultra-lightweight, KV-cached, fused OCP MXFP6 E2M3 CUDA inference engine.
// Loads AXINO6M relics directly into GPU VRAM at 6.25 bits/weight (~1.67 MiB for axino-1m!).
class CudaInferEngine {
  public:
    explicit CudaInferEngine(const std::filesystem::path& relic_path) {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        load_mxfp6_relic(relic_path);
        allocate_runtime();
    }

    ~CudaInferEngine() {
        cudaFree(d_blogits_);
        cudaFree(d_bmlp_);
        cudaFree(d_battn_out_);
        cudaFree(d_batt_scores_);
        cudaFree(d_bv_cache_);
        cudaFree(d_bk_cache_);
        cudaFree(d_bq_);
        cudaFree(d_bqkv_);
        cudaFree(d_bnorm_);
        cudaFree(d_bx_);
        cudaFree(d_batch_pos_);
        cudaFree(d_batch_tokens_);
        cudaFree(d_v_snap_);
        cudaFree(d_k_snap_);
        cudaFree(d_logits_);
        cudaFree(d_mlp_);
        cudaFree(d_attn_out_);
        cudaFree(d_att_scores_);
        cudaFree(d_v_cache_);
        cudaFree(d_k_cache_);
        cudaFree(d_q_);
        cudaFree(d_qkv_);
        cudaFree(d_norm_);
        cudaFree(d_x_);
        cudaFree(d_rope_sin_);
        cudaFree(d_rope_cos_);

        lm_head_.free();
        cudaFree(d_final_norm_);
        for (auto& l : layers_) {
            l.mlp_proj.free();
            l.mlp_fc.free();
            cudaFree(l.mlp_norm);
            l.attn_proj.free();
            l.qkv.free();
            cudaFree(l.attn_norm);
        }
        embed_.free();
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
    }

    CudaInferEngine(const CudaInferEngine&) = delete;
    CudaInferEngine& operator=(const CudaInferEngine&) = delete;

    [[nodiscard]] const Axino6MHeader& header() const { return hdr_; }
    [[nodiscard]] size_t total_vram_bytes() const { return total_vram_bytes_; }
    [[nodiscard]] size_t weight_vram_bytes() const { return weight_vram_bytes_; }

    void save_cache() {
        const size_t n = k_cache_elems();
        CUDA_CHECK(cudaMemcpyAsync(d_k_snap_, d_k_cache_, n * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_v_snap_, d_v_cache_, n * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        logits_snap_ = h_logits_;
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    void save_prompt_snapshot(int&) { save_cache(); }
    void restore_prompt_snapshot(int&) { restore_cache(); }

    void restore_cache() {
        const size_t n = k_cache_elems();
        CUDA_CHECK(cudaMemcpyAsync(d_k_cache_, d_k_snap_, n * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_v_cache_, d_v_snap_, n * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        h_logits_ = logits_snap_;
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    // Runs one KV-cached forward token step on GPU and returns logits[vocab_size].
    const std::vector<float>& forward_token(uint32_t token_id, uint32_t pos) {
        if (pos >= hdr_.seq_len) {
            throw std::runtime_error("position exceeded model seq_len");
        }
        if (token_id >= hdr_.vocab_size) {
            throw std::invalid_argument("token id " + std::to_string(token_id) + " is >= vocab_size " +
                                        std::to_string(hdr_.vocab_size));
        }
        const uint32_t d = hdr_.d_model;
        const uint32_t ff = hdr_.d_ff;
        const uint32_t H = hdr_.n_heads;
        const uint32_t Dh = d / H;
        const uint32_t V = hdr_.vocab_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        using namespace cuda_infer_kernels;
        constexpr uint32_t kThreads = 128u;
        constexpr uint32_t kWarpsPerBlk = kThreads / 32u;

        auto gemv = [&](const MxFp6DeviceBuffer& w, const float* x, float* y, uint32_t out_dim, uint32_t in_dim, int accum) {
            const uint32_t blocks = (out_dim + kWarpsPerBlk - 1u) / kWarpsPerBlk;
            mxfp6_e2m3_gemv_kernel<<<blocks, kThreads, 0, stream_>>>(
                w.d_data, w.d_scales, x, y, out_dim, in_dim, accum);
        };

        embed_mxfp6_kernel<<<(d + kThreads - 1u) / kThreads, kThreads, 0, stream_>>>(
            embed_.d_data, embed_.d_scales, d_x_, token_id, d);

        const uint32_t rope_threads = H * (Dh >> 1);
        for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
            const auto& layer = layers_[l];
            rmsnorm_1tok_kernel<<<1, kThreads, 0, stream_>>>(d_x_, layer.attn_norm, d_norm_, d, 1e-6f);
            gemv(layer.qkv, d_norm_, d_qkv_, 3u * d, d, 0);
            rope_kv_cache_kernel<<<(rope_threads + kThreads - 1u) / kThreads, kThreads, 0, stream_>>>(
                d_qkv_, d_rope_cos_, d_rope_sin_, d_q_, d_k_cache_, d_v_cache_, d, H, Dh, hdr_.seq_len, l, pos);
            causal_mha_decode_kernel<<<H, kThreads, 0, stream_>>>(
                d_q_, d_k_cache_, d_v_cache_, d_att_scores_, d_attn_out_, H, Dh, hdr_.seq_len, l, pos, attn_scale);
            gemv(layer.attn_proj, d_attn_out_, d_x_, d, d, 1);

            rmsnorm_1tok_kernel<<<1, kThreads, 0, stream_>>>(d_x_, layer.mlp_norm, d_norm_, d, 1e-6f);
            gemv(layer.mlp_fc, d_norm_, d_mlp_, ff, d, 0);
            gelu_inplace_kernel<<<(ff + kThreads - 1u) / kThreads, kThreads, 0, stream_>>>(d_mlp_, ff);
            gemv(layer.mlp_proj, d_mlp_, d_x_, d, ff, 1);
        }

        rmsnorm_1tok_kernel<<<1, kThreads, 0, stream_>>>(d_x_, d_final_norm_, d_norm_, d, 1e-6f);
        gemv(lm_head_, d_norm_, d_logits_, V, d, 0);
        CUDA_CHECK(cudaGetLastError());  // launch-configuration errors are not reported by the sync

        CUDA_CHECK(cudaMemcpyAsync(
            h_logits_.data(), d_logits_, static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return h_logits_;
    }

    // Batched KV-cached decode. tokens[b] is consumed at positions[b] for each sequence.
    // Returns host logits laid out as [batch, vocab_size]. One sync for the whole batch.
    const std::vector<float>& forward_batch(const uint32_t* tokens, const uint32_t* positions, uint32_t batch) {
        if (batch == 0u) {
            throw std::invalid_argument("forward_batch batch must be > 0");
        }
        ensure_batch_capacity(batch);
        const uint32_t d = hdr_.d_model;
        const uint32_t ff = hdr_.d_ff;
        const uint32_t H = hdr_.n_heads;
        const uint32_t Dh = d / H;
        const uint32_t V = hdr_.vocab_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
        for (uint32_t b = 0; b < batch; ++b) {
            if (positions[b] >= hdr_.seq_len) {
                throw std::runtime_error("position exceeded model seq_len");
            }
            if (tokens[b] >= hdr_.vocab_size) {
                throw std::invalid_argument("token id is >= vocab_size");
            }
        }

        using namespace cuda_infer_kernels;
        constexpr uint32_t kThreads = 128u;
        CUDA_CHECK(cudaMemcpyAsync(d_batch_tokens_, tokens, batch * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_batch_pos_, positions, batch * sizeof(uint32_t), cudaMemcpyHostToDevice, stream_));

        auto gemm = [&](const MxFp6DeviceBuffer& w, const float* x, float* y, uint32_t out_dim, uint32_t in_dim, int accum) {
            const uint32_t warps = batch * out_dim;
            const uint32_t blocks = (warps * 32u + kThreads - 1u) / kThreads;
            mxfp6_e2m3_gemm_kernel<<<blocks, kThreads, 0, stream_>>>(
                w.d_data, w.d_scales, x, y, batch, out_dim, in_dim, accum);
        };

        const uint32_t embed_n = batch * d;
        embed_mxfp6_batch_kernel<<<(embed_n + kThreads - 1u) / kThreads, kThreads, 0, stream_>>>(
            embed_.d_data, embed_.d_scales, d_bx_, d_batch_tokens_, d, batch);

        const uint32_t rope_n = batch * H * (Dh >> 1);
        for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
            const auto& layer = layers_[l];
            rmsnorm_batch_kernel<<<batch, kThreads, 0, stream_>>>(d_bx_, layer.attn_norm, d_bnorm_, d, 1e-6f);
            gemm(layer.qkv, d_bnorm_, d_bqkv_, 3u * d, d, 0);
            rope_kv_cache_batch_kernel<<<(rope_n + kThreads - 1u) / kThreads, kThreads, 0, stream_>>>(
                d_bqkv_, d_rope_cos_, d_rope_sin_, d_bq_, d_bk_cache_, d_bv_cache_, d_batch_pos_,
                d, H, Dh, hdr_.seq_len, hdr_.n_layers, l, batch);
            causal_mha_decode_batch_kernel<<<batch * H, kThreads, 0, stream_>>>(
                d_bq_, d_bk_cache_, d_bv_cache_, d_batt_scores_, d_battn_out_, d_batch_pos_,
                H, Dh, hdr_.seq_len, hdr_.n_layers, l, attn_scale);
            gemm(layer.attn_proj, d_battn_out_, d_bx_, d, d, 1);

            rmsnorm_batch_kernel<<<batch, kThreads, 0, stream_>>>(d_bx_, layer.mlp_norm, d_bnorm_, d, 1e-6f);
            gemm(layer.mlp_fc, d_bnorm_, d_bmlp_, ff, d, 0);
            gelu_inplace_kernel<<<(batch * ff + kThreads - 1u) / kThreads, kThreads, 0, stream_>>>(d_bmlp_, batch * ff);
            gemm(layer.mlp_proj, d_bmlp_, d_bx_, d, ff, 1);
        }

        rmsnorm_batch_kernel<<<batch, kThreads, 0, stream_>>>(d_bx_, d_final_norm_, d_bnorm_, d, 1e-6f);
        gemm(lm_head_, d_bnorm_, d_blogits_, V, d, 0);
        CUDA_CHECK(cudaGetLastError());
        h_batch_logits_.resize(static_cast<size_t>(batch) * V);
        CUDA_CHECK(cudaMemcpyAsync(h_batch_logits_.data(), d_blogits_,
                                   static_cast<size_t>(batch) * V * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return h_batch_logits_;
    }

    [[nodiscard]] uint32_t vocab_size() const { return hdr_.vocab_size; }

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

        cudaEvent_t ev0{}, ev1{};
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        CUDA_CHECK(cudaEventRecord(ev0, stream_));

        for (int i = 0; i < max_new_tokens && pos < hdr_.seq_len; ++i) {
            const float* row = h_logits_.data();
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

        CUDA_CHECK(cudaEventRecord(ev1, stream_));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaEventDestroy(ev0));
        if (out_decode_ms != nullptr) {
            *out_decode_ms = static_cast<double>(ms);
        }
        return tokens;
    }

  private:
    struct LayerWeights {
        float* attn_norm = nullptr;
        MxFp6DeviceBuffer qkv{};
        MxFp6DeviceBuffer attn_proj{};
        float* mlp_norm = nullptr;
        MxFp6DeviceBuffer mlp_fc{};
        MxFp6DeviceBuffer mlp_proj{};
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

        auto read_fp32 = [&](size_t count) -> float* {
            std::vector<float> tmp(count);
            in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(count * sizeof(float)));
            float* d_ptr = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ptr, count * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_ptr, tmp.data(), count * sizeof(float), cudaMemcpyHostToDevice));
            weight_vram_bytes_ += count * sizeof(float);
            total_vram_bytes_ += count * sizeof(float);
            return d_ptr;
        };
        auto read_mxfp6 = [&](MxFp6DeviceBuffer& dst, size_t count) {
            dst.allocate(count);
            const size_t d_bytes = mxfp6_data_bytes(count);
            const size_t s_bytes = mxfp6_num_blocks(count);
            std::vector<uint8_t> h_d(d_bytes), h_s(s_bytes);
            in.read(reinterpret_cast<char*>(h_d.data()), static_cast<std::streamsize>(d_bytes));
            in.read(reinterpret_cast<char*>(h_s.data()), static_cast<std::streamsize>(s_bytes));
            CUDA_CHECK(cudaMemcpy(dst.d_data, h_d.data(), d_bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dst.d_scales, h_s.data(), s_bytes, cudaMemcpyHostToDevice));
            weight_vram_bytes_ += dst.bytes();
            total_vram_bytes_ += dst.bytes();
        };

        const size_t v = hdr_.vocab_size;
        const size_t d = hdr_.d_model;
        const size_t ff = hdr_.d_ff;
        read_mxfp6(embed_, v * d);
        layers_.resize(hdr_.n_layers);
        for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
            layers_[l].attn_norm = read_fp32(d);
            read_mxfp6(layers_[l].qkv, 3 * d * d);
            read_mxfp6(layers_[l].attn_proj, d * d);
            layers_[l].mlp_norm = read_fp32(d);
            read_mxfp6(layers_[l].mlp_fc, ff * d);
            read_mxfp6(layers_[l].mlp_proj, d * ff);
        }
        d_final_norm_ = read_fp32(d);
        read_mxfp6(lm_head_, v * d);
        if (!in) {
            throw std::runtime_error("truncated AXINO6M relic: " + path.string());
        }
    }

    void allocate_runtime() {
        auto alloc_f = [&](float** p, size_t n) {
            CUDA_CHECK(cudaMalloc(p, n * sizeof(float)));
            CUDA_CHECK(cudaMemset(*p, 0, n * sizeof(float)));
            total_vram_bytes_ += n * sizeof(float);
        };
        const size_t d = hdr_.d_model;
        const size_t ff = hdr_.d_ff;
        const size_t H = hdr_.n_heads;
        const size_t Dh = d / H;
        const size_t S = hdr_.seq_len;
        const size_t half = Dh / 2;

        std::vector<float> h_cos(S * half), h_sin(S * half);
        for (size_t s = 0; s < S; ++s) {
            for (size_t p = 0; p < half; ++p) {
                const double inv_f = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta),
                                                    static_cast<double>(2 * p) / static_cast<double>(Dh));
                const double ang = static_cast<double>(s) * inv_f;
                h_cos[s * half + p] = static_cast<float>(std::cos(ang));
                h_sin[s * half + p] = static_cast<float>(std::sin(ang));
            }
        }
        alloc_f(&d_rope_cos_, h_cos.size());
        alloc_f(&d_rope_sin_, h_sin.size());
        CUDA_CHECK(cudaMemcpy(d_rope_cos_, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rope_sin_, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

        alloc_f(&d_x_, d);
        alloc_f(&d_norm_, d);
        alloc_f(&d_qkv_, 3 * d);
        alloc_f(&d_q_, d);
        alloc_f(&d_k_cache_, static_cast<size_t>(hdr_.n_layers) * H * S * Dh);
        alloc_f(&d_v_cache_, static_cast<size_t>(hdr_.n_layers) * H * S * Dh);
        alloc_f(&d_att_scores_, H * S);
        alloc_f(&d_attn_out_, d);
        alloc_f(&d_mlp_, ff);
        alloc_f(&d_logits_, hdr_.vocab_size);
        alloc_f(&d_k_snap_, static_cast<size_t>(hdr_.n_layers) * H * S * Dh);
        alloc_f(&d_v_snap_, static_cast<size_t>(hdr_.n_layers) * H * S * Dh);
        h_logits_.resize(hdr_.vocab_size);
        logits_snap_.resize(hdr_.vocab_size);
    }

    [[nodiscard]] size_t k_cache_elems() const {
        return static_cast<size_t>(hdr_.n_layers) * hdr_.n_heads * hdr_.seq_len * (hdr_.d_model / hdr_.n_heads);
    }

    void ensure_batch_capacity(uint32_t batch) {
        if (batch <= batch_capacity_) {
            return;
        }
        auto free_f = [](float*& p) {
            if (p != nullptr) {
                cudaFree(p);
                p = nullptr;
            }
        };
        free_f(d_bx_);
        free_f(d_bnorm_);
        free_f(d_bqkv_);
        free_f(d_bq_);
        free_f(d_bk_cache_);
        free_f(d_bv_cache_);
        free_f(d_batt_scores_);
        free_f(d_battn_out_);
        free_f(d_bmlp_);
        free_f(d_blogits_);
        if (d_batch_tokens_ != nullptr) cudaFree(d_batch_tokens_);
        if (d_batch_pos_ != nullptr) cudaFree(d_batch_pos_);
        d_batch_tokens_ = nullptr;
        d_batch_pos_ = nullptr;

        const size_t d = hdr_.d_model;
        const size_t ff = hdr_.d_ff;
        const size_t H = hdr_.n_heads;
        const size_t Dh = d / H;
        const size_t S = hdr_.seq_len;
        auto alloc_f = [&](float** p, size_t n) {
            CUDA_CHECK(cudaMalloc(p, n * sizeof(float)));
        };
        alloc_f(&d_bx_, static_cast<size_t>(batch) * d);
        alloc_f(&d_bnorm_, static_cast<size_t>(batch) * d);
        alloc_f(&d_bqkv_, static_cast<size_t>(batch) * 3u * d);
        alloc_f(&d_bq_, static_cast<size_t>(batch) * d);
        alloc_f(&d_bk_cache_, static_cast<size_t>(batch) * hdr_.n_layers * H * S * Dh);
        alloc_f(&d_bv_cache_, static_cast<size_t>(batch) * hdr_.n_layers * H * S * Dh);
        alloc_f(&d_batt_scores_, static_cast<size_t>(batch) * H * S);
        alloc_f(&d_battn_out_, static_cast<size_t>(batch) * d);
        alloc_f(&d_bmlp_, static_cast<size_t>(batch) * ff);
        alloc_f(&d_blogits_, static_cast<size_t>(batch) * hdr_.vocab_size);
        CUDA_CHECK(cudaMalloc(&d_batch_tokens_, static_cast<size_t>(batch) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_batch_pos_, static_cast<size_t>(batch) * sizeof(uint32_t)));
        batch_capacity_ = batch;
    }

    Axino6MHeader hdr_{};
    cudaStream_t stream_ = nullptr;
    size_t weight_vram_bytes_ = 0;
    size_t total_vram_bytes_ = 0;

    MxFp6DeviceBuffer embed_{};
    std::vector<LayerWeights> layers_;
    float* d_final_norm_ = nullptr;
    MxFp6DeviceBuffer lm_head_{};

    float* d_rope_cos_ = nullptr;
    float* d_rope_sin_ = nullptr;
    float* d_x_ = nullptr;
    float* d_norm_ = nullptr;
    float* d_qkv_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_cache_ = nullptr;
    float* d_v_cache_ = nullptr;
    float* d_att_scores_ = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_mlp_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_k_snap_ = nullptr;
    float* d_v_snap_ = nullptr;
    std::vector<float> h_logits_;
    std::vector<float> logits_snap_;

    uint32_t batch_capacity_ = 0;
    float* d_bx_ = nullptr;
    float* d_bnorm_ = nullptr;
    float* d_bqkv_ = nullptr;
    float* d_bq_ = nullptr;
    float* d_bk_cache_ = nullptr;
    float* d_bv_cache_ = nullptr;
    float* d_batt_scores_ = nullptr;
    float* d_battn_out_ = nullptr;
    float* d_bmlp_ = nullptr;
    float* d_blogits_ = nullptr;
    uint32_t* d_batch_tokens_ = nullptr;
    uint32_t* d_batch_pos_ = nullptr;
    std::vector<float> h_batch_logits_;
};

}  // namespace axino
