#include "model_1m.cuh"
#include "cuda_check.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

#define CUBLAS_CHECK(expr)                                                     \
    do {                                                                       \
        cublasStatus_t _st = (expr);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n",            \
                         __FILE__, __LINE__, static_cast<int>(_st));           \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace axino {

ParamLayout build_param_layout(const Model1MConfig& cfg) {
    ParamLayout layout{};
    size_t off = 0;
    const auto v = static_cast<size_t>(cfg.vocab_size);
    const auto d = static_cast<size_t>(cfg.d_model);
    const auto ff = static_cast<size_t>(cfg.d_ff);

    layout.embed = off;
    off += v * d;

    layout.layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        auto& lo = layout.layers[static_cast<size_t>(l)];
        lo.attn_norm = off;
        off += d;
        lo.qkv = off;
        off += 3 * d * d;
        lo.attn_proj = off;
        off += d * d;
        lo.mlp_norm = off;
        off += d;
        lo.mlp_fc = off;
        off += ff * d;
        lo.mlp_proj = off;
        off += d * ff;
    }

    layout.final_norm = off;
    off += d;
    layout.lm_head = off;
    off += v * d;
    layout.total = off;
    return layout;
}

namespace {

constexpr int kBlockSize = 256;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kInvSqrt2Pi = 0.39894228040143267794f;

struct Model1MRelicHeader {
    char magic[8] = {'A', 'X', 'I', 'N', 'O', '1', 'M', '\0'};
    uint32_t version = 1;
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t d_ff = 0;
    uint32_t seq_len = 0;
    float rope_theta = 10000.0f;
    uint64_t step = 0;
};

struct Model1MMxFp6RelicHeader {
    char magic[8] = {'A', 'X', 'I', 'N', 'O', '6', 'M', '\0'};
    uint32_t version = 1;
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t d_ff = 0;
    uint32_t seq_len = 0;
    float rope_theta = 10000.0f;
    uint8_t weight_format = static_cast<uint8_t>(Fp6Format::E2M3);
    uint8_t mx_block_size = static_cast<uint8_t>(kMxBlockSize);
    uint16_t reserved = 0;
    uint64_t step = 0;
};

// Resumable training checkpoint: header, then FP32 params, AdamW m, AdamW v ([total] each).
struct Model1MCheckpointHeader {
    char magic[8] = {'A', 'X', 'I', 'N', 'O', 'C', 'K', '\0'};
    uint32_t version = 1;
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t d_ff = 0;
    uint32_t seq_len = 0;
    float rope_theta = 0.0f;
    uint32_t precision = 0;
    uint32_t sr_rng_state = 0;
    uint32_t total_steps = 0;
    uint32_t micro_batch = 0;
    uint32_t n_microbatches = 0;
    uint32_t data_seed = 0;
    uint32_t reserved0 = 0;
    uint32_t reserved1 = 0;
    uint64_t step = 0;
    uint64_t skipped_steps = 0;
    uint64_t total_params = 0;
};
static_assert(sizeof(Model1MCheckpointHeader) == 96, "checkpoint header must have no implicit padding");
static_assert(std::is_trivially_copyable_v<Model1MCheckpointHeader>);

struct ByteChunk {
    const void* data;
    size_t size;
};

// Writes `path.tmp`, fsyncs it, renames over `path`, then fsyncs the directory so the new
// file survives a crash or power loss (rename alone only makes the swap atomic).
void write_file_durably(const std::filesystem::path& path, std::initializer_list<ByteChunk> chunks) {
    const std::filesystem::path dir = path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    std::filesystem::create_directories(dir);
    const std::filesystem::path tmp = path.string() + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        throw std::runtime_error("failed to open checkpoint temp file: " + tmp.string());
    }
    bool ok = true;
    for (const auto& chunk : chunks) {
        ok = ok && std::fwrite(chunk.data, 1, chunk.size, f) == chunk.size;
    }
    ok = ok && std::fflush(f) == 0 && ::fsync(::fileno(f)) == 0;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        throw std::runtime_error("failed to write checkpoint: " + tmp.string());
    }
    std::filesystem::rename(tmp, path);
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
}

__device__ __forceinline__ float to_float(float v) {
    return v;
}

__device__ __forceinline__ float to_float(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ float warp_allreduce_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_allreduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__global__ void embed_fwd_kernel(const float* __restrict__ w_emb,
                                 const uint32_t* __restrict__ x,
                                 float* __restrict__ out,
                                 int N,
                                 int d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * d) {
        return;
    }
    const int n = idx / d;
    const int c = idx % d;
    const uint32_t tok = x[n];
    out[idx] = w_emb[static_cast<size_t>(tok) * d + c];
}

__global__ void embed_bwd_kernel(const float* __restrict__ d_out,
                                 const uint32_t* __restrict__ x,
                                 float* __restrict__ d_w_emb,
                                 int N,
                                 int d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * d) {
        return;
    }
    const int n = idx / d;
    const int c = idx % d;
    const uint32_t tok = x[n];
    atomicAdd(&d_w_emb[static_cast<size_t>(tok) * d + c], d_out[idx]);
}

__global__ void rmsnorm_fwd_kernel(const float* __restrict__ x,
                                   const float* __restrict__ g,
                                   float* __restrict__ y,
                                   float* __restrict__ rstd,
                                   int N,
                                   int d,
                                   float eps) {
    const int n = blockIdx.x;
    if (n >= N) {
        return;
    }
    __shared__ float s_sum[kBlockSize];
    const int tid = threadIdx.x;
    const float* xn = x + static_cast<size_t>(n) * d;
    float* yn = y + static_cast<size_t>(n) * d;

    float local = 0.0f;
    for (int c = tid; c < d; c += kBlockSize) {
        const float v = xn[c];
        local += v * v;
    }
    s_sum[tid] = local;
    __syncthreads();
    for (int off = kBlockSize / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(d) + eps);
    if (tid == 0) {
        rstd[n] = inv_rms;
    }
    __syncthreads();

    for (int c = tid; c < d; c += kBlockSize) {
        yn[c] = xn[c] * inv_rms * g[c];
    }
}

__global__ void rmsnorm_bwd_kernel(const float* __restrict__ d_y,
                                   const float* __restrict__ x,
                                   const float* __restrict__ g,
                                   const float* __restrict__ rstd,
                                   float* __restrict__ d_x,
                                   float* __restrict__ d_g,
                                   int N,
                                   int d) {
    const int n = blockIdx.x;
    if (n >= N) {
        return;
    }
    __shared__ float s_dot[kBlockSize];
    const int tid = threadIdx.x;
    const float* dyn = d_y + static_cast<size_t>(n) * d;
    const float* xn = x + static_cast<size_t>(n) * d;
    float* dxn = d_x + static_cast<size_t>(n) * d;
    const float r = rstd[n];

    float local = 0.0f;
    for (int c = tid; c < d; c += kBlockSize) {
        const float u = xn[c] * r;
        const float dtilde = dyn[c] * g[c];
        local += dtilde * u;
    }
    s_dot[tid] = local;
    __syncthreads();
    for (int off = kBlockSize / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_dot[tid] += s_dot[tid + off];
        }
        __syncthreads();
    }
    const float mean_dot = s_dot[0] / static_cast<float>(d);
    __syncthreads();

    for (int c = tid; c < d; c += kBlockSize) {
        const float u = xn[c] * r;
        const float dtilde = dyn[c] * g[c];
        dxn[c] += r * (dtilde - u * mean_dot);
        atomicAdd(&d_g[c], dyn[c] * u);
    }
}

// Split qkv [B, S, 3, H, Dh] into Q, K, V [B, H, S, Dh] and apply interleaved even/odd RoPE to Q & K.
__global__ void qkv_split_rope_fwd_kernel(const float* __restrict__ qkv,
                                          const float* __restrict__ cos_tab,
                                          const float* __restrict__ sin_tab,
                                          float* __restrict__ Q,
                                          float* __restrict__ K,
                                          float* __restrict__ V,
                                          int B,
                                          int S,
                                          int H,
                                          int Dh) {
    const int half = Dh / 2;
    const int total = B * H * S * half;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int p = idx % half;
    const int s = (idx / half) % S;
    const int h = (idx / (half * S)) % H;
    const int b = idx / (half * S * H);

    const int d = H * Dh;
    const float c = cos_tab[s * half + p];
    const float sn = sin_tab[s * half + p];

    const size_t base_qkv = (static_cast<size_t>(b) * S + s) * (3 * d);
    const size_t dst = ((static_cast<size_t>(b) * H + h) * S + s) * Dh + 2 * p;

    const float q0 = qkv[base_qkv + h * Dh + 2 * p];
    const float q1 = qkv[base_qkv + h * Dh + 2 * p + 1];
    Q[dst] = q0 * c - q1 * sn;
    Q[dst + 1] = q0 * sn + q1 * c;

    const float k0 = qkv[base_qkv + d + h * Dh + 2 * p];
    const float k1 = qkv[base_qkv + d + h * Dh + 2 * p + 1];
    K[dst] = k0 * c - k1 * sn;
    K[dst + 1] = k0 * sn + k1 * c;

    V[dst] = qkv[base_qkv + 2 * d + h * Dh + 2 * p];
    V[dst + 1] = qkv[base_qkv + 2 * d + h * Dh + 2 * p + 1];
}

// Inverse interleaved RoPE + merge dQ, dK, dV [B, H, S, Dh] back into d_qkv [B, S, 3, H, Dh].
__global__ void qkv_merge_rope_bwd_kernel(const float* __restrict__ dQ,
                                          const float* __restrict__ dK,
                                          const float* __restrict__ dV,
                                          const float* __restrict__ cos_tab,
                                          const float* __restrict__ sin_tab,
                                          float* __restrict__ d_qkv,
                                          int B,
                                          int S,
                                          int H,
                                          int Dh) {
    const int half = Dh / 2;
    const int total = B * H * S * half;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int p = idx % half;
    const int s = (idx / half) % S;
    const int h = (idx / (half * S)) % H;
    const int b = idx / (half * S * H);

    const int d = H * Dh;
    const float c = cos_tab[s * half + p];
    const float sn = sin_tab[s * half + p];

    const size_t base_qkv = (static_cast<size_t>(b) * S + s) * (3 * d);
    const size_t src = ((static_cast<size_t>(b) * H + h) * S + s) * Dh + 2 * p;

    const float dq0 = dQ[src];
    const float dq1 = dQ[src + 1];
    d_qkv[base_qkv + h * Dh + 2 * p] = dq0 * c + dq1 * sn;
    d_qkv[base_qkv + h * Dh + 2 * p + 1] = -dq0 * sn + dq1 * c;

    const float dk0 = dK[src];
    const float dk1 = dK[src + 1];
    d_qkv[base_qkv + d + h * Dh + 2 * p] = dk0 * c + dk1 * sn;
    d_qkv[base_qkv + d + h * Dh + 2 * p + 1] = -dk0 * sn + dk1 * c;

    d_qkv[base_qkv + 2 * d + h * Dh + 2 * p] = dV[src];
    d_qkv[base_qkv + 2 * d + h * Dh + 2 * p + 1] = dV[src + 1];
}

// ---------------------------------------------------------------------------------------------
// Fused causal attention (FlashAttention-style, FP32).
//
// Nothing of size S x S is stored. The forward pass keeps a running max / sum per query row
// (online softmax) and saves only the row log-sum-exp. The backward pass recomputes
// P = exp(scale * q.k - lse) tile by tile.
//
// Tiles are 32 rows (one per lane). A 256-thread block holds 8 warps; each warp owns 4 rows,
// so every block covers 32 query rows (forward, dQ) or 32 key rows (dK/dV). Each lane keeps
// CH = ceil(Dh / 32) output channels in registers (Dh <= kMaxHeadDim).
// ---------------------------------------------------------------------------------------------
constexpr int kAttnTile = 32;
constexpr int kAttnWarps = 8;
constexpr int kAttnRows = kAttnTile / kAttnWarps;  // rows per warp
constexpr int kAttnThreads = kAttnWarps * 32;
static_assert(kAttnWarps * kAttnRows == kAttnTile, "attention tile must split evenly across warps");

[[nodiscard]] constexpr size_t flash_fwd_smem_bytes(int Dh) {
    // Q [32][Dh] + K [32][Dh + 1] + V [32][Dh]
    return static_cast<size_t>(kAttnTile) * static_cast<size_t>(3 * Dh + 1) * sizeof(float);
}

[[nodiscard]] constexpr size_t flash_bwd_dkdv_smem_bytes(int Dh) {
    // K, V [32][Dh] + Q, dO [32][Dh + 1] + lse, dvec [32]
    return static_cast<size_t>(kAttnTile) * static_cast<size_t>(4 * Dh + 4) * sizeof(float);
}

[[nodiscard]] constexpr size_t flash_bwd_dq_smem_bytes(int Dh) {
    // Q, dO [32][Dh] + K, V [32][Dh + 1]
    return static_cast<size_t>(kAttnTile) * static_cast<size_t>(4 * Dh + 2) * sizeof(float);
}

// O[b, t, h*Dh + c] = softmax_j<=t(scale * q_t . k_j) @ V. Optional BF16 copy of O. LSE[bh, t].
template <int CH>
__global__ void __launch_bounds__(kAttnThreads)
flash_attn_fwd_kernel(const float* __restrict__ Q,
                      const float* __restrict__ K,
                      const float* __restrict__ V,
                      float* __restrict__ O,
                      __nv_bfloat16* __restrict__ O_bf16,
                      float* __restrict__ LSE,
                      int H,
                      int S,
                      int Dh,
                      float scale) {
    extern __shared__ float smem[];
    const int ldk = Dh + 1;  // odd stride: lane-indexed K rows are bank-conflict free
    float* Qs = smem;
    float* Ks = Qs + kAttnTile * Dh;
    float* Vs = Ks + kAttnTile * ldk;

    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh % H;
    const int q0 = blockIdx.x * kAttnTile;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row0 = (tid >> 5) * kAttnRows;
    const size_t head_off = static_cast<size_t>(bh) * S * Dh;
    const float* Qh = Q + head_off;
    const float* Kh = K + head_off;
    const float* Vh = V + head_off;

    for (int i = tid; i < kAttnTile * Dh; i += kAttnThreads) {
        const int r = i / Dh;
        const int t = q0 + r;
        Qs[i] = (t < S) ? Qh[static_cast<size_t>(t) * Dh + (i - r * Dh)] : 0.0f;
    }

    float m[kAttnRows];
    float l[kAttnRows];
    float acc[kAttnRows][CH];
#pragma unroll
    for (int r = 0; r < kAttnRows; ++r) {
        m[r] = -INFINITY;
        l[r] = 0.0f;
#pragma unroll
        for (int ch = 0; ch < CH; ++ch) {
            acc[r][ch] = 0.0f;
        }
    }

    const int q_end = min(q0 + kAttnTile, S);
    const int warp_last = min(q0 + row0 + kAttnRows, S) - 1;  // last valid query row of this warp

    for (int k0 = 0; k0 < q_end; k0 += kAttnTile) {
        __syncthreads();
        for (int i = tid; i < kAttnTile * Dh; i += kAttnThreads) {
            const int r = i / Dh;
            const int c = i - r * Dh;
            const int j = k0 + r;
            const bool ok = j < S;
            Ks[r * ldk + c] = ok ? Kh[static_cast<size_t>(j) * Dh + c] : 0.0f;
            Vs[r * Dh + c] = ok ? Vh[static_cast<size_t>(j) * Dh + c] : 0.0f;
        }
        __syncthreads();
        if (k0 > warp_last) {
            continue;  // every key in this tile is in the future for this warp's rows
        }

        // Scores: lane = key, R query rows at once.
        float s[kAttnRows];
#pragma unroll
        for (int r = 0; r < kAttnRows; ++r) {
            s[r] = 0.0f;
        }
        const float* krow = Ks + lane * ldk;
        for (int c = 0; c < Dh; ++c) {
            const float kv = krow[c];
#pragma unroll
            for (int r = 0; r < kAttnRows; ++r) {
                s[r] = fmaf(Qs[(row0 + r) * Dh + c], kv, s[r]);
            }
        }

        // Online softmax update per row.
        const int kj = k0 + lane;
        float p[kAttnRows];
#pragma unroll
        for (int r = 0; r < kAttnRows; ++r) {
            const int t = q0 + row0 + r;
            const bool valid = (t < S) && (kj <= t);
            const float sc = valid ? s[r] * scale : -INFINITY;
            const float tile_max = warp_allreduce_max(sc);
            if (tile_max == -INFINITY) {
                p[r] = 0.0f;  // warp-uniform: no visible key in this tile
                continue;
            }
            const float m_new = fmaxf(m[r], tile_max);
            const float corr = expf(m[r] - m_new);
            p[r] = valid ? expf(sc - m_new) : 0.0f;
            l[r] = l[r] * corr + warp_allreduce_sum(p[r]);
            m[r] = m_new;
#pragma unroll
            for (int ch = 0; ch < CH; ++ch) {
                acc[r][ch] *= corr;
            }
        }

        // acc += P @ V: lane = output channel, broadcast p_j with shuffles.
        const int jn = min(kAttnTile, warp_last - k0 + 1);
        for (int j = 0; j < jn; ++j) {
            float pj[kAttnRows];
#pragma unroll
            for (int r = 0; r < kAttnRows; ++r) {
                pj[r] = __shfl_sync(0xFFFFFFFFu, p[r], j);
            }
#pragma unroll
            for (int ch = 0; ch < CH; ++ch) {
                const int c = lane + 32 * ch;
                if (c < Dh) {
                    const float vv = Vs[j * Dh + c];
#pragma unroll
                    for (int r = 0; r < kAttnRows; ++r) {
                        acc[r][ch] = fmaf(pj[r], vv, acc[r][ch]);
                    }
                }
            }
        }
    }

    const int d = H * Dh;
#pragma unroll
    for (int r = 0; r < kAttnRows; ++r) {
        const int t = q0 + row0 + r;
        if (t >= S) {
            continue;
        }
        const float inv_l = 1.0f / l[r];
        const size_t base = (static_cast<size_t>(b) * S + t) * d + static_cast<size_t>(h) * Dh;
#pragma unroll
        for (int ch = 0; ch < CH; ++ch) {
            const int c = lane + 32 * ch;
            if (c < Dh) {
                const float o = acc[r][ch] * inv_l;
                O[base + c] = o;
                if (O_bf16 != nullptr) {
                    O_bf16[base + c] = __float2bfloat16(o);
                }
            }
        }
        if (lane == 0) {
            LSE[static_cast<size_t>(bh) * S + t] = m[r] + logf(l[r]);
        }
    }
}

// Dvec[bh, t] = dO_t . O_t (= sum_j P_tj dP_tj), one warp per attention row.
template <typename OT>
__global__ void flash_attn_bwd_dvec_kernel(const float* __restrict__ dO,
                                           const OT* __restrict__ O,
                                           float* __restrict__ Dvec,
                                           int rows,
                                           int H,
                                           int S,
                                           int Dh) {
    const int row = static_cast<int>((static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) {
        return;  // warp-uniform
    }
    const int bh = row / S;
    const int t = row - bh * S;
    const int b = bh / H;
    const int h = bh - b * H;
    const size_t base = (static_cast<size_t>(b) * S + t) * static_cast<size_t>(H * Dh) +
                        static_cast<size_t>(h) * Dh;
    float acc = 0.0f;
    for (int c = lane; c < Dh; c += 32) {
        acc = fmaf(dO[base + c], to_float(O[base + c]), acc);
    }
    acc = warp_allreduce_sum(acc);
    if (lane == 0) {
        Dvec[row] = acc;
    }
}

// dK, dV for 32 keys per block: loop over query tiles t >= k0, recompute P and dS.
//   dV_j += sum_t P_tj dO_t,   dK_j += sum_t dS_tj q_t,   dS_tj = P_tj (dO_t . v_j - Dvec_t) * scale
template <int CH>
__global__ void __launch_bounds__(kAttnThreads)
flash_attn_bwd_dkdv_kernel(const float* __restrict__ Q,
                           const float* __restrict__ K,
                           const float* __restrict__ V,
                           const float* __restrict__ dO,
                           const float* __restrict__ LSE,
                           const float* __restrict__ Dvec,
                           float* __restrict__ dK,
                           float* __restrict__ dV,
                           int H,
                           int S,
                           int Dh,
                           float scale) {
    extern __shared__ float smem[];
    const int ldq = Dh + 1;
    float* Ks = smem;                   // [32][Dh]   (row-broadcast reads)
    float* Vs = Ks + kAttnTile * Dh;    // [32][Dh]
    float* Qs = Vs + kAttnTile * Dh;    // [32][Dh+1] (lane-indexed reads)
    float* dOs = Qs + kAttnTile * ldq;  // [32][Dh+1]
    float* Ls = dOs + kAttnTile * ldq;  // [32]
    float* Ds = Ls + kAttnTile;         // [32]

    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh % H;
    const int k0 = blockIdx.x * kAttnTile;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row0 = (tid >> 5) * kAttnRows;
    const int kfirst = k0 + row0;
    const int d = H * Dh;
    const size_t head_off = static_cast<size_t>(bh) * S * Dh;
    const float* Qh = Q + head_off;

    for (int i = tid; i < kAttnTile * Dh; i += kAttnThreads) {
        const int r = i / Dh;
        const int j = k0 + r;
        const bool ok = j < S;
        Ks[i] = ok ? K[head_off + static_cast<size_t>(j) * Dh + (i - r * Dh)] : 0.0f;
        Vs[i] = ok ? V[head_off + static_cast<size_t>(j) * Dh + (i - r * Dh)] : 0.0f;
    }

    float acc_k[kAttnRows][CH];
    float acc_v[kAttnRows][CH];
#pragma unroll
    for (int r = 0; r < kAttnRows; ++r) {
#pragma unroll
        for (int ch = 0; ch < CH; ++ch) {
            acc_k[r][ch] = 0.0f;
            acc_v[r][ch] = 0.0f;
        }
    }

    for (int q0 = k0; q0 < S; q0 += kAttnTile) {
        __syncthreads();
        for (int i = tid; i < kAttnTile * Dh; i += kAttnThreads) {
            const int r = i / Dh;
            const int c = i - r * Dh;
            const int t = q0 + r;
            const bool ok = t < S;
            Qs[r * ldq + c] = ok ? Qh[static_cast<size_t>(t) * Dh + c] : 0.0f;
            dOs[r * ldq + c] =
                ok ? dO[(static_cast<size_t>(b) * S + t) * d + static_cast<size_t>(h) * Dh + c] : 0.0f;
        }
        if (tid < kAttnTile) {
            const int t = q0 + tid;
            const bool ok = t < S;
            Ls[tid] = ok ? LSE[static_cast<size_t>(bh) * S + t] : 0.0f;
            Ds[tid] = ok ? Dvec[static_cast<size_t>(bh) * S + t] : 0.0f;
        }
        __syncthreads();
        if (kfirst >= S) {
            continue;  // this warp owns no valid keys
        }

        // lane = query row t; R keys at once.
        const int t = q0 + lane;
        float s[kAttnRows];
        float dp[kAttnRows];
#pragma unroll
        for (int r = 0; r < kAttnRows; ++r) {
            s[r] = 0.0f;
            dp[r] = 0.0f;
        }
        const float* qrow = Qs + lane * ldq;
        const float* dorow = dOs + lane * ldq;
        for (int c = 0; c < Dh; ++c) {
            const float qv = qrow[c];
            const float dov = dorow[c];
#pragma unroll
            for (int r = 0; r < kAttnRows; ++r) {
                s[r] = fmaf(qv, Ks[(row0 + r) * Dh + c], s[r]);
                dp[r] = fmaf(dov, Vs[(row0 + r) * Dh + c], dp[r]);
            }
        }
        const float lse_t = Ls[lane];
        const float dvec_t = Ds[lane];
        float p[kAttnRows];
        float ds[kAttnRows];
#pragma unroll
        for (int r = 0; r < kAttnRows; ++r) {
            const bool valid = (t < S) && (kfirst + r <= t);
            p[r] = valid ? expf(s[r] * scale - lse_t) : 0.0f;
            ds[r] = valid ? p[r] * (dp[r] - dvec_t) * scale : 0.0f;
        }

        // lane = output channel; broadcast p / ds of query row i.
        const int tn = min(kAttnTile, S - q0);
        for (int i = 0; i < tn; ++i) {
            float pi[kAttnRows];
            float dsi[kAttnRows];
#pragma unroll
            for (int r = 0; r < kAttnRows; ++r) {
                pi[r] = __shfl_sync(0xFFFFFFFFu, p[r], i);
                dsi[r] = __shfl_sync(0xFFFFFFFFu, ds[r], i);
            }
#pragma unroll
            for (int ch = 0; ch < CH; ++ch) {
                const int c = lane + 32 * ch;
                if (c < Dh) {
                    const float dov = dOs[i * ldq + c];
                    const float qv = Qs[i * ldq + c];
#pragma unroll
                    for (int r = 0; r < kAttnRows; ++r) {
                        acc_v[r][ch] = fmaf(pi[r], dov, acc_v[r][ch]);
                        acc_k[r][ch] = fmaf(dsi[r], qv, acc_k[r][ch]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kAttnRows; ++r) {
        const int j = kfirst + r;
        if (j >= S) {
            continue;
        }
        const size_t base = head_off + static_cast<size_t>(j) * Dh;
#pragma unroll
        for (int ch = 0; ch < CH; ++ch) {
            const int c = lane + 32 * ch;
            if (c < Dh) {
                dK[base + c] = acc_k[r][ch];
                dV[base + c] = acc_v[r][ch];
            }
        }
    }
}

// dQ for 32 query rows per block: dQ_t = sum_j<=t dS_tj k_j (no atomics, deterministic).
template <int CH>
__global__ void __launch_bounds__(kAttnThreads)
flash_attn_bwd_dq_kernel(const float* __restrict__ Q,
                         const float* __restrict__ K,
                         const float* __restrict__ V,
                         const float* __restrict__ dO,
                         const float* __restrict__ LSE,
                         const float* __restrict__ Dvec,
                         float* __restrict__ dQ,
                         int H,
                         int S,
                         int Dh,
                         float scale) {
    extern __shared__ float smem[];
    const int ldk = Dh + 1;
    float* Qs = smem;                   // [32][Dh]   (row-broadcast reads)
    float* dOs = Qs + kAttnTile * Dh;   // [32][Dh]
    float* Ks = dOs + kAttnTile * Dh;   // [32][Dh+1] (lane-indexed reads)
    float* Vs = Ks + kAttnTile * ldk;   // [32][Dh+1]

    const int bh = blockIdx.y;
    const int b = bh / H;
    const int h = bh % H;
    const int q0 = blockIdx.x * kAttnTile;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row0 = (tid >> 5) * kAttnRows;
    const int d = H * Dh;
    const size_t head_off = static_cast<size_t>(bh) * S * Dh;
    const float* Kh = K + head_off;
    const float* Vh = V + head_off;

    for (int i = tid; i < kAttnTile * Dh; i += kAttnThreads) {
        const int r = i / Dh;
        const int c = i - r * Dh;
        const int t = q0 + r;
        const bool ok = t < S;
        Qs[i] = ok ? Q[head_off + static_cast<size_t>(t) * Dh + c] : 0.0f;
        dOs[i] = ok ? dO[(static_cast<size_t>(b) * S + t) * d + static_cast<size_t>(h) * Dh + c] : 0.0f;
    }

    float lse[kAttnRows];
    float dvec[kAttnRows];
    float acc[kAttnRows][CH];
#pragma unroll
    for (int r = 0; r < kAttnRows; ++r) {
        const int t = q0 + row0 + r;
        lse[r] = (t < S) ? LSE[static_cast<size_t>(bh) * S + t] : 0.0f;
        dvec[r] = (t < S) ? Dvec[static_cast<size_t>(bh) * S + t] : 0.0f;
#pragma unroll
        for (int ch = 0; ch < CH; ++ch) {
            acc[r][ch] = 0.0f;
        }
    }

    const int q_end = min(q0 + kAttnTile, S);
    const int warp_last = min(q0 + row0 + kAttnRows, S) - 1;

    for (int k0 = 0; k0 < q_end; k0 += kAttnTile) {
        __syncthreads();
        for (int i = tid; i < kAttnTile * Dh; i += kAttnThreads) {
            const int r = i / Dh;
            const int c = i - r * Dh;
            const int j = k0 + r;
            const bool ok = j < S;
            Ks[r * ldk + c] = ok ? Kh[static_cast<size_t>(j) * Dh + c] : 0.0f;
            Vs[r * ldk + c] = ok ? Vh[static_cast<size_t>(j) * Dh + c] : 0.0f;
        }
        __syncthreads();
        if (k0 > warp_last) {
            continue;
        }

        // lane = key j; R query rows at once.
        float s[kAttnRows];
        float dp[kAttnRows];
#pragma unroll
        for (int r = 0; r < kAttnRows; ++r) {
            s[r] = 0.0f;
            dp[r] = 0.0f;
        }
        const float* krow = Ks + lane * ldk;
        const float* vrow = Vs + lane * ldk;
        for (int c = 0; c < Dh; ++c) {
            const float kv = krow[c];
            const float vv = vrow[c];
#pragma unroll
            for (int r = 0; r < kAttnRows; ++r) {
                s[r] = fmaf(Qs[(row0 + r) * Dh + c], kv, s[r]);
                dp[r] = fmaf(dOs[(row0 + r) * Dh + c], vv, dp[r]);
            }
        }
        const int kj = k0 + lane;
        float ds[kAttnRows];
#pragma unroll
        for (int r = 0; r < kAttnRows; ++r) {
            const int t = q0 + row0 + r;
            const bool valid = (t < S) && (kj <= t);
            const float p = valid ? expf(s[r] * scale - lse[r]) : 0.0f;
            ds[r] = valid ? p * (dp[r] - dvec[r]) * scale : 0.0f;
        }

        // lane = output channel; broadcast ds of key j.
        const int jn = min(kAttnTile, warp_last - k0 + 1);
        for (int j = 0; j < jn; ++j) {
            float dsj[kAttnRows];
#pragma unroll
            for (int r = 0; r < kAttnRows; ++r) {
                dsj[r] = __shfl_sync(0xFFFFFFFFu, ds[r], j);
            }
#pragma unroll
            for (int ch = 0; ch < CH; ++ch) {
                const int c = lane + 32 * ch;
                if (c < Dh) {
                    const float kv = Ks[j * ldk + c];
#pragma unroll
                    for (int r = 0; r < kAttnRows; ++r) {
                        acc[r][ch] = fmaf(dsj[r], kv, acc[r][ch]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < kAttnRows; ++r) {
        const int t = q0 + row0 + r;
        if (t >= S) {
            continue;
        }
        const size_t base = head_off + static_cast<size_t>(t) * Dh;
#pragma unroll
        for (int ch = 0; ch < CH; ++ch) {
            const int c = lane + 32 * ch;
            if (c < Dh) {
                dQ[base + c] = acc[r][ch];
            }
        }
    }
}

// Runs `fn(std::integral_constant<int, CH>{})` with CH = channels per lane for head_dim.
template <typename Fn>
void dispatch_head_channels(int head_dim, Fn&& fn) {
    if (head_dim <= 32) {
        fn(std::integral_constant<int, 1>{});
    } else if (head_dim <= 64) {
        fn(std::integral_constant<int, 2>{});
    } else {
        fn(std::integral_constant<int, 4>{});
    }
}

void launch_flash_attn_fwd(const float* Q,
                           const float* K,
                           const float* V,
                           float* O,
                           __nv_bfloat16* O_bf16,
                           float* LSE,
                           int B,
                           int H,
                           int S,
                           int Dh,
                           float scale) {
    const dim3 grid(static_cast<unsigned>((S + kAttnTile - 1) / kAttnTile), static_cast<unsigned>(B * H));
    dispatch_head_channels(Dh, [&](auto ch) {
        constexpr int CH = decltype(ch)::value;
        flash_attn_fwd_kernel<CH><<<grid, kAttnThreads, flash_fwd_smem_bytes(Dh)>>>(
            Q, K, V, O, O_bf16, LSE, H, S, Dh, scale);
    });
    CUDA_CHECK(cudaGetLastError());
}

template <typename OT>
void launch_flash_attn_bwd(const float* Q,
                           const float* K,
                           const float* V,
                           const float* dO,
                           const OT* O,
                           const float* LSE,
                           float* Dvec,
                           float* dQ,
                           float* dK,
                           float* dV,
                           int B,
                           int H,
                           int S,
                           int Dh,
                           float scale) {
    const int rows = B * H * S;
    constexpr int kDvecThreads = 256;
    const auto dvec_blocks =
        static_cast<unsigned>((static_cast<size_t>(rows) * 32 + kDvecThreads - 1) / kDvecThreads);
    flash_attn_bwd_dvec_kernel<OT><<<dvec_blocks, kDvecThreads>>>(dO, O, Dvec, rows, H, S, Dh);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid(static_cast<unsigned>((S + kAttnTile - 1) / kAttnTile), static_cast<unsigned>(B * H));
    dispatch_head_channels(Dh, [&](auto ch) {
        constexpr int CH = decltype(ch)::value;
        flash_attn_bwd_dkdv_kernel<CH><<<grid, kAttnThreads, flash_bwd_dkdv_smem_bytes(Dh)>>>(
            Q, K, V, dO, LSE, Dvec, dK, dV, H, S, Dh, scale);
        flash_attn_bwd_dq_kernel<CH><<<grid, kAttnThreads, flash_bwd_dq_smem_bytes(Dh)>>>(
            Q, K, V, dO, LSE, Dvec, dQ, H, S, Dh, scale);
    });
    CUDA_CHECK(cudaGetLastError());
}

// Host-side guard: token IDs index embedding/LM-head rows inside the flat parameter buffer.
void check_token_ids(std::span<const uint32_t> tokens, int vocab_size, const char* what) {
    const auto v = static_cast<uint32_t>(vocab_size);
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] >= v) {
            throw std::invalid_argument(std::string(what) + " token id " + std::to_string(tokens[i]) +
                                        " at index " + std::to_string(i) + " is >= vocab_size " +
                                        std::to_string(vocab_size));
        }
    }
}

// Exact erf GELU matching PyTorch F.gelu(x).
__global__ void gelu_fwd_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float x = in[i];
    out[i] = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

__global__ void gelu_bwd_kernel(const float* __restrict__ d_out,
                                const float* __restrict__ in,
                                float* __restrict__ d_in,
                                size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float x = in[i];
    const float cdf = 0.5f * (1.0f + erff(x * kInvSqrt2));
    const float pdf = kInvSqrt2Pi * expf(-0.5f * x * x);
    d_in[i] = d_out[i] * (cdf + x * pdf);
}

__global__ void cross_entropy_fwd_bwd_kernel(const float* __restrict__ logits,
                                             const uint32_t* __restrict__ targets,
                                             float* __restrict__ d_logits,
                                             float* __restrict__ loss_out,
                                             int N,
                                             int V,
                                             float inv_n,
                                             float grad_scale,
                                             bool compute_grad) {
    const int n = blockIdx.x;
    if (n >= N) {
        return;
    }
    __shared__ float s_buf[kBlockSize];
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(n) * V;
    const uint32_t target = targets[n];

    float local_max = -INFINITY;
    for (int j = tid; j < V; j += kBlockSize) {
        if (row[j] > local_max) {
            local_max = row[j];
        }
    }
    s_buf[tid] = local_max;
    __syncthreads();
    for (int off = kBlockSize / 2; off > 0; off >>= 1) {
        if (tid < off && s_buf[tid + off] > s_buf[tid]) {
            s_buf[tid] = s_buf[tid + off];
        }
        __syncthreads();
    }
    const float max_val = s_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int j = tid; j < V; j += kBlockSize) {
        local_sum += expf(row[j] - max_val);
    }
    s_buf[tid] = local_sum;
    __syncthreads();
    for (int off = kBlockSize / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_buf[tid] += s_buf[tid + off];
        }
        __syncthreads();
    }
    const float sum_exp = s_buf[0];
    const float inv_sum = 1.0f / sum_exp;
    __syncthreads();

    if (tid == 0) {
        const float nll = -(row[target] - max_val - logf(sum_exp));
        atomicAdd(loss_out, nll * inv_n);
    }

    if (compute_grad) {
        float* drow = d_logits + static_cast<size_t>(n) * V;
        const float scale = inv_n * grad_scale;
        for (int j = tid; j < V; j += kBlockSize) {
            const float p = expf(row[j] - max_val) * inv_sum;
            const float ind = (static_cast<uint32_t>(j) == target) ? 1.0f : 0.0f;
            drow[j] = (p - ind) * scale;
        }
    }
}

__global__ void l2_norm_sq_1m_kernel(const float* __restrict__ vec,
                                     float* __restrict__ out_sum_sq,
                                     size_t n) {
    __shared__ float s_sum[kBlockSize];
    const int tid = threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
    float local = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + tid; i < n; i += stride) {
        const float g = vec[i];
        local += g * g;
    }
    s_sum[tid] = local;
    __syncthreads();
    for (int off = kBlockSize / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_sum_sq, s_sum[0]);
    }
}

__global__ void adamw_1m_kernel(float* __restrict__ w,
                                const float* __restrict__ g,
                                float* __restrict__ m,
                                float* __restrict__ v,
                                size_t n,
                                float lr,
                                float weight_decay,
                                float beta1,
                                float beta2,
                                float eps,
                                float bias_corr1,
                                float bias_corr2,
                                float clip_scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float gi = g[i] * clip_scale;
    const float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    const float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;

    float wi = w[i];
    wi -= lr * weight_decay * wi;
    wi -= lr * (mi / bias_corr1) / (sqrtf(vi / bias_corr2) + eps);
    w[i] = wi;
}

}  // namespace

Model1M::Model1M(const Model1MConfig& cfg, int max_batch_size, uint32_t seed)
    : cfg_(cfg),
      layout_(build_param_layout(cfg)),
      max_batch_size_(max_batch_size),
      head_dim_(cfg.n_heads > 0 ? cfg.d_model / cfg.n_heads : 0),
      sr_rng_state_(seed ^ 0xA5A55A5Au) {
    if (cfg_.d_model <= 0 || cfg_.n_heads <= 0 || (cfg_.d_model % cfg_.n_heads) != 0) {
        throw std::invalid_argument("d_model must be divisible by n_heads");
    }
    if ((head_dim_ % 2) != 0) {
        throw std::invalid_argument("head_dim must be even for interleaved RoPE");
    }
    if (head_dim_ > kMaxHeadDim) {
        throw std::invalid_argument("head_dim must be <= " + std::to_string(kMaxHeadDim) +
                                    " for the fused attention kernels");
    }
    if (max_batch_size_ <= 0 || cfg_.seq_len <= 0) {
        throw std::invalid_argument("max_batch_size and seq_len must be > 0");
    }
    if (cfg_.vocab_size <= 0 || cfg_.d_ff <= 0 || cfg_.n_layers < 0) {
        throw std::invalid_argument("vocab_size and d_ff must be > 0 and n_layers >= 0");
    }

    // Fused attention kernels use dynamic shared memory; head_dim > 96 needs more than the
    // default 48 KiB per block (opt-in up to the device limit).
    {
        const size_t need = std::max({flash_fwd_smem_bytes(head_dim_),
                                      flash_bwd_dkdv_smem_bytes(head_dim_),
                                      flash_bwd_dq_smem_bytes(head_dim_)});
        int device = 0;
        int optin = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        if (need > static_cast<size_t>(optin)) {
            throw std::invalid_argument("head_dim " + std::to_string(head_dim_) +
                                        " needs more shared memory than this GPU allows per block");
        }
        dispatch_head_channels(head_dim_, [&](auto ch) {
            constexpr int CH = decltype(ch)::value;
            CUDA_CHECK(cudaFuncSetAttribute(flash_attn_fwd_kernel<CH>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(flash_fwd_smem_bytes(head_dim_))));
            CUDA_CHECK(cudaFuncSetAttribute(flash_attn_bwd_dkdv_kernel<CH>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(flash_bwd_dkdv_smem_bytes(head_dim_))));
            CUDA_CHECK(cudaFuncSetAttribute(flash_attn_bwd_dq_kernel<CH>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(flash_bwd_dq_smem_bytes(head_dim_))));
        });
    }

    CUBLAS_CHECK(cublasCreate(&cublas_));
    if (cfg_.precision != Precision::FP32) {
        CUBLAS_CHECK(cublasSetMathMode(cublas_, CUBLAS_DEFAULT_MATH));
    }

    auto alloc_bytes = [&](auto** ptr, size_t bytes, bool is_activation = false) {
        CUDA_CHECK(cudaMalloc(ptr, bytes));
        total_vram_bytes_ += bytes;
        if (is_activation) {
            activation_vram_bytes_ += bytes;
        }
    };

    const size_t param_bytes = layout_.total * sizeof(float);
    alloc_bytes(&d_params_, param_bytes);
    alloc_bytes(&d_grads_, param_bytes);
    alloc_bytes(&d_m_, param_bytes);
    alloc_bytes(&d_v_, param_bytes);
    CUDA_CHECK(cudaMemset(d_grads_, 0, param_bytes));
    CUDA_CHECK(cudaMemset(d_m_, 0, param_bytes));
    CUDA_CHECK(cudaMemset(d_v_, 0, param_bytes));

    // misalignment_init matching src/axion/model.py
    std::mt19937 rng(seed);
    std::normal_distribution<float> base_dist(0.0f, 0.02f);
    const float resid_std = 0.02f / std::sqrt(2.0f * static_cast<float>(cfg_.n_layers));
    std::normal_distribution<float> resid_dist(0.0f, resid_std);

    std::vector<float> h_p(layout_.total, 1.0f);
    const auto fill_range = [&](size_t offset, size_t count, std::normal_distribution<float>& dist) {
        for (size_t i = 0; i < count; ++i) {
            h_p[offset + i] = dist(rng);
        }
    };

    const auto v = static_cast<size_t>(cfg_.vocab_size);
    const auto d = static_cast<size_t>(cfg_.d_model);
    const auto ff = static_cast<size_t>(cfg_.d_ff);

    fill_range(layout_.embed, v * d, base_dist);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lo = layout_.layers[static_cast<size_t>(l)];
        fill_range(lo.qkv, 3 * d * d, base_dist);
        fill_range(lo.attn_proj, d * d, resid_dist);
        fill_range(lo.mlp_fc, ff * d, (ff == d) ? resid_dist : base_dist);
        fill_range(lo.mlp_proj, d * ff, (ff == d) ? resid_dist : base_dist);
    }
    fill_range(layout_.lm_head, v * d, base_dist);
    set_params_from_host(h_p);

    // Precompute interleaved RoPE cos/sin tables [seq_len, head_dim / 2].
    const int half = head_dim_ / 2;
    std::vector<float> h_cos(static_cast<size_t>(cfg_.seq_len) * half);
    std::vector<float> h_sin(static_cast<size_t>(cfg_.seq_len) * half);
    for (int s = 0; s < cfg_.seq_len; ++s) {
        for (int p = 0; p < half; ++p) {
            const double inv_freq =
                1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                               static_cast<double>(2 * p) / static_cast<double>(head_dim_));
            const double angle = static_cast<double>(s) * inv_freq;
            h_cos[static_cast<size_t>(s) * half + p] = static_cast<float>(std::cos(angle));
            h_sin[static_cast<size_t>(s) * half + p] = static_cast<float>(std::sin(angle));
        }
    }
    alloc_bytes(&d_rope_cos_, h_cos.size() * sizeof(float));
    alloc_bytes(&d_rope_sin_, h_sin.size() * sizeof(float));
    CUDA_CHECK(cudaMemcpy(d_rope_cos_, h_cos.data(), h_cos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rope_sin_, h_sin.data(), h_sin.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Allocate token buffers, per-layer activations, and backward scratch.
    const size_t max_n = static_cast<size_t>(max_batch_size_) * static_cast<size_t>(cfg_.seq_len);
    const size_t att_rows = max_n * static_cast<size_t>(cfg_.n_heads);  // [B, H, S]
    const bool is_mx = (cfg_.precision == Precision::MXFP6);

    alloc_bytes(&d_x_, max_n * sizeof(uint32_t));
    alloc_bytes(&d_y_, max_n * sizeof(uint32_t));
    alloc_bytes(&d_loss_, sizeof(float));
    alloc_bytes(&d_grad_norm_sq_, sizeof(float));

    acts_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& a = acts_[static_cast<size_t>(l)];
        alloc_bytes(&a.x_in, max_n * d * sizeof(float), true);
        alloc_bytes(&a.rstd1, max_n * sizeof(float), true);
        if (is_mx) {
            a.norm1_mx.allocate(max_n * d);
            activation_vram_bytes_ += a.norm1_mx.bytes();
            total_vram_bytes_ += a.norm1_mx.bytes();
        } else {
            alloc_bytes(&a.norm1, max_n * d * sizeof(float), true);
        }
        alloc_bytes(&a.q, max_n * d * sizeof(float), true);
        alloc_bytes(&a.k, max_n * d * sizeof(float), true);
        alloc_bytes(&a.v, max_n * d * sizeof(float), true);
        alloc_bytes(&a.lse, att_rows * sizeof(float), true);
        if (is_mx) {
            a.attn_out_mx.allocate(max_n * d);
            activation_vram_bytes_ += a.attn_out_mx.bytes();
            total_vram_bytes_ += a.attn_out_mx.bytes();
            alloc_bytes(&a.attn_o_bf16, max_n * d * sizeof(__nv_bfloat16), true);
        } else {
            alloc_bytes(&a.attn_out, max_n * d * sizeof(float), true);
        }
        alloc_bytes(&a.x_mid, max_n * d * sizeof(float), true);
        alloc_bytes(&a.rstd2, max_n * sizeof(float), true);
        if (is_mx) {
            a.norm2_mx.allocate(max_n * d);
            activation_vram_bytes_ += a.norm2_mx.bytes();
            total_vram_bytes_ += a.norm2_mx.bytes();
        } else {
            alloc_bytes(&a.norm2, max_n * d * sizeof(float), true);
        }
        alloc_bytes(&a.mlp_pre, max_n * ff * sizeof(float), true);
        if (is_mx) {
            a.mlp_act_mx.allocate(max_n * ff);
            activation_vram_bytes_ += a.mlp_act_mx.bytes();
            total_vram_bytes_ += a.mlp_act_mx.bytes();
        } else {
            alloc_bytes(&a.mlp_act, max_n * ff * sizeof(float), true);
        }
    }

    alloc_bytes(&d_final_in_, max_n * d * sizeof(float), true);
    alloc_bytes(&d_final_rstd_, max_n * sizeof(float), true);
    if (is_mx) {
        final_norm_mx_.allocate(max_n * d);
        activation_vram_bytes_ += final_norm_mx_.bytes();
        total_vram_bytes_ += final_norm_mx_.bytes();
    } else {
        alloc_bytes(&d_final_norm_, max_n * d * sizeof(float), true);
    }
    alloc_bytes(&d_logits_, max_n * v * sizeof(float));

    // Shared forward/backward scratch (reused across all layers)
    alloc_bytes(&d_qkv_scratch_, max_n * 3 * d * sizeof(float));
    alloc_bytes(&d_act_scratch_, max_n * std::max(d, ff) * sizeof(float));

    if (cfg_.precision != Precision::FP32) {
        const size_t max_a = max_n * std::max({3 * d, ff, v});
        const size_t max_b = std::max({3 * d * d, ff * d, v * d});
        const size_t max_c = max_n * std::max(d, ff);
        alloc_bytes(&d_bf16_a_, max_a * sizeof(__nv_bfloat16));
        alloc_bytes(&d_bf16_b_, max_b * sizeof(__nv_bfloat16));
        alloc_bytes(&d_bf16_c_, max_c * sizeof(__nv_bfloat16));
    }

    alloc_bytes(&d_dlogits_, max_n * v * sizeof(float));
    alloc_bytes(&d_dx_, max_n * d * sizeof(float));
    alloc_bytes(&d_dx_tmp_, max_n * d * sizeof(float));
    alloc_bytes(&d_dnorm_, max_n * d * sizeof(float));
    alloc_bytes(&d_dqkv_, max_n * 3 * d * sizeof(float));
    alloc_bytes(&d_dq_, max_n * d * sizeof(float));
    alloc_bytes(&d_dk_, max_n * d * sizeof(float));
    alloc_bytes(&d_dv_, max_n * d * sizeof(float));
    alloc_bytes(&d_attn_dvec_, att_rows * sizeof(float));
    alloc_bytes(&d_dmlp_, max_n * ff * sizeof(float));
    alloc_bytes(&d_dmlp_pre_, max_n * ff * sizeof(float));
}

Model1M::~Model1M() {
    cudaFree(d_dmlp_pre_);
    cudaFree(d_dmlp_);
    cudaFree(d_attn_dvec_);
    cudaFree(d_dv_);
    cudaFree(d_dk_);
    cudaFree(d_dq_);
    cudaFree(d_dqkv_);
    cudaFree(d_dnorm_);
    cudaFree(d_dx_tmp_);
    cudaFree(d_dx_);
    cudaFree(d_dlogits_);

    cudaFree(d_bf16_c_);
    cudaFree(d_bf16_b_);
    cudaFree(d_bf16_a_);
    cudaFree(d_act_scratch_);
    cudaFree(d_qkv_scratch_);

    cudaFree(d_logits_);
    final_norm_mx_.free();
    cudaFree(d_final_norm_);
    cudaFree(d_final_rstd_);
    cudaFree(d_final_in_);

    for (auto& a : acts_) {
        a.mlp_act_mx.free();
        cudaFree(a.mlp_act);
        cudaFree(a.mlp_pre);
        a.norm2_mx.free();
        cudaFree(a.norm2);
        cudaFree(a.rstd2);
        cudaFree(a.x_mid);
        cudaFree(a.attn_o_bf16);
        a.attn_out_mx.free();
        cudaFree(a.attn_out);
        cudaFree(a.lse);
        cudaFree(a.v);
        cudaFree(a.k);
        cudaFree(a.q);
        a.norm1_mx.free();
        cudaFree(a.norm1);
        cudaFree(a.rstd1);
        cudaFree(a.x_in);
    }

    cudaFree(d_grad_norm_sq_);
    cudaFree(d_loss_);
    cudaFree(d_y_);
    cudaFree(d_x_);
    cudaFree(d_rope_sin_);
    cudaFree(d_rope_cos_);
    cudaFree(d_v_);
    cudaFree(d_m_);
    cudaFree(d_grads_);
    cudaFree(d_params_);

    if (cublas_ != nullptr) {
        cublasDestroy(cublas_);
    }
}

void Model1M::zero_grad() {
    CUDA_CHECK(cudaMemset(d_grads_, 0, layout_.total * sizeof(float)));
}

void Model1M::linear_fwd_op(const float* X,
                            MxFp6DeviceBuffer* save_x_mx,
                            const float* W,
                            float* Y,
                            int M,
                            int N,
                            int K,
                            float beta) {
    const float alpha = 1.0f;
    if (cfg_.precision == Precision::FP32) {
        CUBLAS_CHECK(cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, K, X, K, &beta, Y, N));
        return;
    }

    const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t w_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    if (cfg_.precision == Precision::MXFP6) {
        // Quantize activation X -> OCP MXFP6 E3M2 (saved packed in VRAM for backward) + BF16 for Tensor Cores.
        uint8_t* x_data = (save_x_mx != nullptr) ? save_x_mx->d_data : nullptr;
        uint8_t* x_scales = (save_x_mx != nullptr) ? save_x_mx->d_scales : nullptr;
        launch_mxfp6_quantize_pack<Fp6Format::E3M2>(X, x_data, x_scales, d_bf16_a_, x_elems, false, 0u);
        // Quantize weight W -> OCP MXFP6 E2M3 + BF16 for Tensor Cores.
        launch_mxfp6_quantize_pack<Fp6Format::E2M3>(W, nullptr, nullptr, d_bf16_b_, w_elems, false, 0u);
    } else {
        launch_fp32_to_bf16(X, d_bf16_a_, x_elems);
        launch_fp32_to_bf16(W, d_bf16_b_, w_elems);
    }

    CUBLAS_CHECK(cublasGemmEx(cublas_,
                              CUBLAS_OP_T,
                              CUBLAS_OP_N,
                              N,
                              M,
                              K,
                              &alpha,
                              d_bf16_b_,
                              CUDA_R_16BF,
                              K,
                              d_bf16_a_,
                              CUDA_R_16BF,
                              K,
                              &beta,
                              Y,
                              CUDA_R_32F,
                              N,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Model1M::linear_bwd_op(const float* dY,
                            const float* X_fp32,
                            const MxFp6DeviceBuffer* X_mx,
                            const float* W,
                            float* dX,
                            float* dW,
                            int M,
                            int N,
                            int K,
                            float beta_dx) {
    const float alpha = 1.0f;
    const float one = 1.0f;
    if (cfg_.precision == Precision::FP32) {
        CUBLAS_CHECK(cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_N, K, M, N, &alpha, W, K, dY, N, &beta_dx, dX, K));
        CUBLAS_CHECK(cublasSgemm(cublas_, CUBLAS_OP_N, CUBLAS_OP_T, K, N, M, &alpha, X_fp32, K, dY, N, &one, dW, K));
        return;
    }

    const size_t dy_elems = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t w_elems = static_cast<size_t>(N) * static_cast<size_t>(K);
    const size_t x_elems = static_cast<size_t>(M) * static_cast<size_t>(K);

    if (cfg_.precision == Precision::MXFP6) {
        // Backward gradient dY -> OCP MXFP6 E3M2 with stochastic rounding (unbiased updates).
        sr_rng_state_ = mx_hash32(sr_rng_state_ + 1u);
        launch_mxfp6_quantize_pack<Fp6Format::E3M2>(
            dY, nullptr, nullptr, d_bf16_a_, dy_elems, /*stochastic=*/true, sr_rng_state_);
        // Weight W -> OCP MXFP6 E2M3 (RNE).
        launch_mxfp6_quantize_pack<Fp6Format::E2M3>(
            W, nullptr, nullptr, d_bf16_b_, w_elems, /*stochastic=*/false, 0u);
        // Unpack saved activation X from physically bit-packed MXFP6 E3M2 directly into BF16.
        launch_mxfp6_unpack<Fp6Format::E3M2>(X_mx->d_data, X_mx->d_scales, d_bf16_c_, x_elems);
    } else {
        launch_fp32_to_bf16(dY, d_bf16_a_, dy_elems);
        launch_fp32_to_bf16(W, d_bf16_b_, w_elems);
        launch_fp32_to_bf16(X_fp32, d_bf16_c_, x_elems);
    }

    CUBLAS_CHECK(cublasGemmEx(cublas_,
                              CUBLAS_OP_N,
                              CUBLAS_OP_N,
                              K,
                              M,
                              N,
                              &alpha,
                              d_bf16_b_,
                              CUDA_R_16BF,
                              K,
                              d_bf16_a_,
                              CUDA_R_16BF,
                              N,
                              &beta_dx,
                              dX,
                              CUDA_R_32F,
                              K,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUBLAS_CHECK(cublasGemmEx(cublas_,
                              CUBLAS_OP_N,
                              CUBLAS_OP_T,
                              K,
                              N,
                              M,
                              &alpha,
                              d_bf16_c_,
                              CUDA_R_16BF,
                              K,
                              d_bf16_a_,
                              CUDA_R_16BF,
                              N,
                              &one,
                              dW,
                              CUDA_R_32F,
                              K,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Model1M::forward_internal(std::span<const uint32_t> h_x, int batch_size, int seq_len) {
    if (batch_size <= 0 || batch_size > max_batch_size_ || seq_len <= 0 || seq_len > cfg_.seq_len) {
        throw std::invalid_argument("batch_size or seq_len out of configured bounds");
    }
    const int N = batch_size * seq_len;
    if (h_x.size() != static_cast<size_t>(N)) {
        throw std::invalid_argument("h_x span length must equal batch_size * seq_len");
    }
    check_token_ids(h_x, cfg_.vocab_size, "input");
    const int d = cfg_.d_model;
    const int ff = cfg_.d_ff;
    const int H = cfg_.n_heads;
    const int V = cfg_.vocab_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const bool is_mx = (cfg_.precision == Precision::MXFP6);

    CUDA_CHECK(cudaMemcpy(d_x_, h_x.data(), h_x.size_bytes(), cudaMemcpyHostToDevice));

    float* cur_x = (cfg_.n_layers > 0) ? acts_[0].x_in : d_final_in_;
    embed_fwd_kernel<<<(N * d + kBlockSize - 1) / kBlockSize, kBlockSize>>>(
        d_params_ + layout_.embed, d_x_, cur_x, N, d);
    CUDA_CHECK(cudaGetLastError());

    const int rope_elems = batch_size * H * seq_len * (head_dim_ / 2);
    const int rope_blocks = (rope_elems + kBlockSize - 1) / kBlockSize;
    const size_t mlp_elems = static_cast<size_t>(N) * static_cast<size_t>(ff);
    const int mlp_blocks = static_cast<int>((mlp_elems + kBlockSize - 1) / kBlockSize);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lo = layout_.layers[static_cast<size_t>(l)];
        auto& a = acts_[static_cast<size_t>(l)];
        float* next_x = (l + 1 < cfg_.n_layers) ? acts_[static_cast<size_t>(l + 1)].x_in : d_final_in_;

        // Attention block
        float* norm1_dst = is_mx ? d_act_scratch_ : a.norm1;
        rmsnorm_fwd_kernel<<<N, kBlockSize>>>(
            a.x_in, d_params_ + lo.attn_norm, norm1_dst, a.rstd1, N, d, cfg_.rms_eps);
        CUDA_CHECK(cudaGetLastError());

        linear_fwd_op(norm1_dst, is_mx ? &a.norm1_mx : nullptr, d_params_ + lo.qkv, d_qkv_scratch_, N, 3 * d, d, 0.0f);

        qkv_split_rope_fwd_kernel<<<rope_blocks, kBlockSize>>>(
            d_qkv_scratch_, d_rope_cos_, d_rope_sin_, a.q, a.k, a.v, batch_size, seq_len, H, head_dim_);
        CUDA_CHECK(cudaGetLastError());

        // MXFP6 mode feeds FP32 O to the quantizing GEMM via scratch and keeps a BF16 copy of O
        // for the dO·O term of the attention backward.
        float* attn_out_dst = is_mx ? d_act_scratch_ : a.attn_out;
        launch_flash_attn_fwd(a.q,
                              a.k,
                              a.v,
                              attn_out_dst,
                              is_mx ? a.attn_o_bf16 : nullptr,
                              a.lse,
                              batch_size,
                              H,
                              seq_len,
                              head_dim_,
                              attn_scale);

        CUDA_CHECK(cudaMemcpy(a.x_mid, a.x_in, static_cast<size_t>(N) * d * sizeof(float),
                              cudaMemcpyDeviceToDevice));
        linear_fwd_op(
            attn_out_dst, is_mx ? &a.attn_out_mx : nullptr, d_params_ + lo.attn_proj, a.x_mid, N, d, d, 1.0f);

        // MLP block
        float* norm2_dst = is_mx ? d_act_scratch_ : a.norm2;
        rmsnorm_fwd_kernel<<<N, kBlockSize>>>(
            a.x_mid, d_params_ + lo.mlp_norm, norm2_dst, a.rstd2, N, d, cfg_.rms_eps);
        CUDA_CHECK(cudaGetLastError());

        linear_fwd_op(norm2_dst, is_mx ? &a.norm2_mx : nullptr, d_params_ + lo.mlp_fc, a.mlp_pre, N, ff, d, 0.0f);

        float* mlp_act_dst = is_mx ? d_act_scratch_ : a.mlp_act;
        gelu_fwd_kernel<<<mlp_blocks, kBlockSize>>>(a.mlp_pre, mlp_act_dst, mlp_elems);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(next_x, a.x_mid, static_cast<size_t>(N) * d * sizeof(float),
                              cudaMemcpyDeviceToDevice));
        linear_fwd_op(
            mlp_act_dst, is_mx ? &a.mlp_act_mx : nullptr, d_params_ + lo.mlp_proj, next_x, N, d, ff, 1.0f);
    }

    // Final RMSNorm + untied LM head
    float* final_norm_dst = is_mx ? d_act_scratch_ : d_final_norm_;
    rmsnorm_fwd_kernel<<<N, kBlockSize>>>(
        d_final_in_, d_params_ + layout_.final_norm, final_norm_dst, d_final_rstd_, N, d, cfg_.rms_eps);
    CUDA_CHECK(cudaGetLastError());

    linear_fwd_op(
        final_norm_dst, is_mx ? &final_norm_mx_ : nullptr, d_params_ + layout_.lm_head, d_logits_, N, V, d, 0.0f);
}

float Model1M::forward_backward(std::span<const uint32_t> h_x,
                                std::span<const uint32_t> h_y,
                                int batch_size,
                                int seq_len,
                                float grad_scale) {
    const int N = batch_size * seq_len;
    if (h_y.size() != static_cast<size_t>(N)) {
        throw std::invalid_argument("h_y span length must equal batch_size * seq_len");
    }
    check_token_ids(h_y, cfg_.vocab_size, "target");
    forward_internal(h_x, batch_size, seq_len);

    const int d = cfg_.d_model;
    const int ff = cfg_.d_ff;
    const int H = cfg_.n_heads;
    const int V = cfg_.vocab_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    const bool is_mx = (cfg_.precision == Precision::MXFP6);

    CUDA_CHECK(cudaMemcpy(d_y_, h_y.data(), h_y.size_bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_loss_, 0, sizeof(float)));

    const float inv_n = 1.0f / static_cast<float>(N);
    cross_entropy_fwd_bwd_kernel<<<N, kBlockSize>>>(
        d_logits_, d_y_, d_dlogits_, d_loss_, N, V, inv_n, grad_scale, true);
    CUDA_CHECK(cudaGetLastError());

    linear_bwd_op(d_dlogits_,
                  d_final_norm_,
                  is_mx ? &final_norm_mx_ : nullptr,
                  d_params_ + layout_.lm_head,
                  d_dnorm_,
                  d_grads_ + layout_.lm_head,
                  N,
                  V,
                  d,
                  0.0f);

    CUDA_CHECK(cudaMemset(d_dx_, 0, static_cast<size_t>(N) * d * sizeof(float)));
    rmsnorm_bwd_kernel<<<N, kBlockSize>>>(d_dnorm_,
                                          d_final_in_,
                                          d_params_ + layout_.final_norm,
                                          d_final_rstd_,
                                          d_dx_,
                                          d_grads_ + layout_.final_norm,
                                          N,
                                          d);
    CUDA_CHECK(cudaGetLastError());

    const int rope_elems = batch_size * H * seq_len * (head_dim_ / 2);
    const int rope_blocks = (rope_elems + kBlockSize - 1) / kBlockSize;
    const size_t mlp_elems = static_cast<size_t>(N) * static_cast<size_t>(ff);
    const int mlp_blocks = static_cast<int>((mlp_elems + kBlockSize - 1) / kBlockSize);

    for (int l = cfg_.n_layers - 1; l >= 0; --l) {
        const auto& lo = layout_.layers[static_cast<size_t>(l)];
        const auto& a = acts_[static_cast<size_t>(l)];

        // --- MLP residual branch ---
        linear_bwd_op(d_dx_,
                      a.mlp_act,
                      is_mx ? &a.mlp_act_mx : nullptr,
                      d_params_ + lo.mlp_proj,
                      d_dmlp_,
                      d_grads_ + lo.mlp_proj,
                      N,
                      d,
                      ff,
                      0.0f);

        gelu_bwd_kernel<<<mlp_blocks, kBlockSize>>>(d_dmlp_, a.mlp_pre, d_dmlp_pre_, mlp_elems);
        CUDA_CHECK(cudaGetLastError());

        linear_bwd_op(d_dmlp_pre_,
                      a.norm2,
                      is_mx ? &a.norm2_mx : nullptr,
                      d_params_ + lo.mlp_fc,
                      d_dnorm_,
                      d_grads_ + lo.mlp_fc,
                      N,
                      ff,
                      d,
                      0.0f);

        rmsnorm_bwd_kernel<<<N, kBlockSize>>>(d_dnorm_,
                                              a.x_mid,
                                              d_params_ + lo.mlp_norm,
                                              a.rstd2,
                                              d_dx_,
                                              d_grads_ + lo.mlp_norm,
                                              N,
                                              d);
        CUDA_CHECK(cudaGetLastError());

        // --- Attention residual branch ---
        linear_bwd_op(d_dx_,
                      a.attn_out,
                      is_mx ? &a.attn_out_mx : nullptr,
                      d_params_ + lo.attn_proj,
                      d_dx_tmp_,
                      d_grads_ + lo.attn_proj,
                      N,
                      d,
                      d,
                      0.0f);

        // d_dx_tmp_ holds dO (gradient w.r.t. the attention output, [B, S, H * Dh]).
        if (is_mx) {
            launch_flash_attn_bwd(a.q, a.k, a.v, d_dx_tmp_, a.attn_o_bf16, a.lse, d_attn_dvec_,
                                  d_dq_, d_dk_, d_dv_, batch_size, H, seq_len, head_dim_, attn_scale);
        } else {
            launch_flash_attn_bwd(a.q, a.k, a.v, d_dx_tmp_, a.attn_out, a.lse, d_attn_dvec_,
                                  d_dq_, d_dk_, d_dv_, batch_size, H, seq_len, head_dim_, attn_scale);
        }

        qkv_merge_rope_bwd_kernel<<<rope_blocks, kBlockSize>>>(
            d_dq_, d_dk_, d_dv_, d_rope_cos_, d_rope_sin_, d_dqkv_, batch_size, seq_len, H, head_dim_);
        CUDA_CHECK(cudaGetLastError());

        linear_bwd_op(d_dqkv_,
                      a.norm1,
                      is_mx ? &a.norm1_mx : nullptr,
                      d_params_ + lo.qkv,
                      d_dnorm_,
                      d_grads_ + lo.qkv,
                      N,
                      3 * d,
                      d,
                      0.0f);

        rmsnorm_bwd_kernel<<<N, kBlockSize>>>(d_dnorm_,
                                              a.x_in,
                                              d_params_ + lo.attn_norm,
                                              a.rstd1,
                                              d_dx_,
                                              d_grads_ + lo.attn_norm,
                                              N,
                                              d);
        CUDA_CHECK(cudaGetLastError());
    }

    embed_bwd_kernel<<<(N * d + kBlockSize - 1) / kBlockSize, kBlockSize>>>(
        d_dx_, d_x_, d_grads_ + layout_.embed, N, d);
    CUDA_CHECK(cudaGetLastError());

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_loss, d_loss_, sizeof(float), cudaMemcpyDeviceToHost));
    return h_loss;
}

float Model1M::eval_loss(std::span<const uint32_t> h_x,
                         std::span<const uint32_t> h_y,
                         int batch_size,
                         int seq_len) {
    const int N = batch_size * seq_len;
    if (h_y.size() != static_cast<size_t>(N)) {
        throw std::invalid_argument("h_y span length must equal batch_size * seq_len");
    }
    check_token_ids(h_y, cfg_.vocab_size, "target");
    forward_internal(h_x, batch_size, seq_len);
    CUDA_CHECK(cudaMemcpy(d_y_, h_y.data(), h_y.size_bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_loss_, 0, sizeof(float)));

    cross_entropy_fwd_bwd_kernel<<<N, kBlockSize>>>(
        d_logits_, d_y_, nullptr, d_loss_, N, cfg_.vocab_size, 1.0f / static_cast<float>(N), 1.0f, false);
    CUDA_CHECK(cudaGetLastError());

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_loss, d_loss_, sizeof(float), cudaMemcpyDeviceToHost));
    return h_loss;
}

std::vector<float> Model1M::forward_logits(std::span<const uint32_t> h_x,
                                           int batch_size,
                                           int seq_len) {
    forward_internal(h_x, batch_size, seq_len);
    const size_t count =
        static_cast<size_t>(batch_size) * static_cast<size_t>(seq_len) * static_cast<size_t>(cfg_.vocab_size);
    std::vector<float> out(count);
    CUDA_CHECK(cudaMemcpy(out.data(), d_logits_, count * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

float Model1M::compute_grad_norm() {
    CUDA_CHECK(cudaMemset(d_grad_norm_sq_, 0, sizeof(float)));
    const int norm_blocks =
        static_cast<int>(std::min<size_t>((layout_.total + kBlockSize - 1) / kBlockSize, 1024));
    l2_norm_sq_1m_kernel<<<norm_blocks, kBlockSize>>>(d_grads_, d_grad_norm_sq_, layout_.total);
    CUDA_CHECK(cudaGetLastError());

    float norm_sq = 0.0f;
    CUDA_CHECK(cudaMemcpy(&norm_sq, d_grad_norm_sq_, sizeof(float), cudaMemcpyDeviceToHost));
    return std::sqrt(norm_sq);
}

float Model1M::adamw_step(float lr,
                          float weight_decay,
                          float grad_clip,
                          int step_1based,
                          float beta1,
                          float beta2,
                          float eps) {
    const float grad_norm = compute_grad_norm();
    (void)apply_adamw(grad_norm, lr, weight_decay, grad_clip, step_1based, beta1, beta2, eps);
    return grad_norm;
}

bool Model1M::apply_adamw(float grad_norm,
                          float lr,
                          float weight_decay,
                          float grad_clip,
                          int step_1based,
                          float beta1,
                          float beta2,
                          float eps) {
    // A NaN norm fails every comparison below and would disable clipping, writing NaN into
    // every parameter and both moment buffers. Skip the update instead.
    if (!std::isfinite(grad_norm)) {
        return false;
    }

    float clip_scale = 1.0f;
    if (grad_clip > 0.0f && grad_norm > grad_clip) {
        clip_scale = grad_clip / (grad_norm + 1e-6f);
    }

    const float bias_corr1 = 1.0f - std::pow(beta1, static_cast<float>(step_1based));
    const float bias_corr2 = 1.0f - std::pow(beta2, static_cast<float>(step_1based));
    const int upd_blocks = static_cast<int>((layout_.total + kBlockSize - 1) / kBlockSize);
    adamw_1m_kernel<<<upd_blocks, kBlockSize>>>(d_params_,
                                                d_grads_,
                                                d_m_,
                                                d_v_,
                                                layout_.total,
                                                lr,
                                                weight_decay,
                                                beta1,
                                                beta2,
                                                eps,
                                                bias_corr1,
                                                bias_corr2,
                                                clip_scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

std::vector<uint32_t> Model1M::sample(std::span<const uint32_t> prompt,
                                      int max_new_tokens,
                                      float temperature,
                                      int top_k,
                                      uint32_t seed) {
    std::vector<uint32_t> tokens(prompt.begin(), prompt.end());
    if (tokens.empty()) {
        tokens.push_back(0u);
    }
    std::mt19937 rng(seed);
    const float inv_temp = temperature > 1e-5f ? (1.0f / temperature) : 1.0f;
    const int V = cfg_.vocab_size;
    const int k = (top_k > 0 && top_k < V) ? top_k : V;
    std::vector<int> idx(static_cast<size_t>(V));
    std::vector<double> probs(static_cast<size_t>(k));

    for (int step = 0; step < max_new_tokens; ++step) {
        const size_t start = tokens.size() > static_cast<size_t>(cfg_.seq_len)
                                 ? (tokens.size() - static_cast<size_t>(cfg_.seq_len))
                                 : 0;
        const int cur_len = static_cast<int>(tokens.size() - start);
        const std::span<const uint32_t> window(tokens.data() + start, static_cast<size_t>(cur_len));
        const auto logits = forward_logits(window, 1, cur_len);
        const float* last_row = logits.data() + static_cast<size_t>(cur_len - 1) * V;

        std::iota(idx.begin(), idx.end(), 0);
        if (k < V) {
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [last_row](int a, int b) { return last_row[a] > last_row[b]; });
        }
        float max_l = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < k; ++i) {
            max_l = std::max(max_l, last_row[idx[static_cast<size_t>(i)]] * inv_temp);
        }
        for (int i = 0; i < k; ++i) {
            probs[static_cast<size_t>(i)] = std::exp(
                static_cast<double>(last_row[idx[static_cast<size_t>(i)]] * inv_temp - max_l));
        }
        std::discrete_distribution<int> cat(probs.begin(), probs.end());
        tokens.push_back(static_cast<uint32_t>(idx[static_cast<size_t>(cat(rng))]));
    }
    return tokens;
}

void Model1M::save_relic(const std::filesystem::path& path, uint64_t step) const {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::vector<float> h_p = copy_params_to_host();
    Model1MRelicHeader hdr{};
    hdr.vocab_size = static_cast<uint32_t>(cfg_.vocab_size);
    hdr.d_model = static_cast<uint32_t>(cfg_.d_model);
    hdr.n_layers = static_cast<uint32_t>(cfg_.n_layers);
    hdr.n_heads = static_cast<uint32_t>(cfg_.n_heads);
    hdr.d_ff = static_cast<uint32_t>(cfg_.d_ff);
    hdr.seq_len = static_cast<uint32_t>(cfg_.seq_len);
    hdr.rope_theta = cfg_.rope_theta;
    hdr.step = step;

    const std::filesystem::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("failed to open axino-1m relic temp file: " + tmp.string());
        }
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(h_p.data()),
                  static_cast<std::streamsize>(h_p.size() * sizeof(float)));
        if (!out) {
            throw std::runtime_error("failed to write axino-1m relic: " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

uint64_t Model1M::load_relic(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open axino-1m relic: " + path.string());
    }
    Model1MRelicHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const Model1MRelicHeader expected{};
    if (!in || std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0) {
        throw std::runtime_error("invalid axino-1m relic magic: " + path.string());
    }
    if (hdr.version != expected.version ||
        static_cast<int>(hdr.vocab_size) != cfg_.vocab_size ||
        static_cast<int>(hdr.d_model) != cfg_.d_model ||
        static_cast<int>(hdr.n_layers) != cfg_.n_layers ||
        static_cast<int>(hdr.n_heads) != cfg_.n_heads ||
        static_cast<int>(hdr.d_ff) != cfg_.d_ff) {
        throw std::runtime_error("axino-1m relic architecture mismatch: " + path.string());
    }
    std::vector<float> h_p(layout_.total);
    in.read(reinterpret_cast<char*>(h_p.data()),
            static_cast<std::streamsize>(h_p.size() * sizeof(float)));
    if (!in) {
        throw std::runtime_error("truncated axino-1m relic weights: " + path.string());
    }
    set_params_from_host(h_p);
    return hdr.step;
}

void Model1M::save_relic_mxfp6(const std::filesystem::path& path, uint64_t step) const {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::vector<float> h_p = copy_params_to_host();
    Model1MMxFp6RelicHeader hdr{};
    hdr.vocab_size = static_cast<uint32_t>(cfg_.vocab_size);
    hdr.d_model = static_cast<uint32_t>(cfg_.d_model);
    hdr.n_layers = static_cast<uint32_t>(cfg_.n_layers);
    hdr.n_heads = static_cast<uint32_t>(cfg_.n_heads);
    hdr.d_ff = static_cast<uint32_t>(cfg_.d_ff);
    hdr.seq_len = static_cast<uint32_t>(cfg_.seq_len);
    hdr.rope_theta = cfg_.rope_theta;
    hdr.step = step;

    const auto v = static_cast<size_t>(cfg_.vocab_size);
    const auto d = static_cast<size_t>(cfg_.d_model);
    const auto ff = static_cast<size_t>(cfg_.d_ff);

    const std::filesystem::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("failed to open mxfp6 relic temp file: " + tmp.string());
        }
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

        auto write_fp32 = [&](size_t off, size_t count) {
            out.write(reinterpret_cast<const char*>(h_p.data() + off),
                      static_cast<std::streamsize>(count * sizeof(float)));
        };
        auto write_mxfp6 = [&](size_t off, size_t count) {
            std::vector<uint8_t> data;
            std::vector<uint8_t> scales;
            mxfp6_pack_host(std::span<const float>(h_p.data() + off, count), Fp6Format::E2M3, data, scales);
            out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            out.write(reinterpret_cast<const char*>(scales.data()), static_cast<std::streamsize>(scales.size()));
        };

        // Pack all 2D weight tensors in OCP MXFP6 E2M3 (6.25 bits/param); keep tiny 1D norms in FP32.
        write_mxfp6(layout_.embed, v * d);
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& lo = layout_.layers[static_cast<size_t>(l)];
            write_fp32(lo.attn_norm, d);
            write_mxfp6(lo.qkv, 3 * d * d);
            write_mxfp6(lo.attn_proj, d * d);
            write_fp32(lo.mlp_norm, d);
            write_mxfp6(lo.mlp_fc, ff * d);
            write_mxfp6(lo.mlp_proj, d * ff);
        }
        write_fp32(layout_.final_norm, d);
        write_mxfp6(layout_.lm_head, v * d);

        if (!out) {
            throw std::runtime_error("failed to write mxfp6 relic: " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

uint64_t Model1M::load_relic_mxfp6(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open mxfp6 relic: " + path.string());
    }
    Model1MMxFp6RelicHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const Model1MMxFp6RelicHeader expected{};
    if (!in || std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0) {
        throw std::runtime_error("invalid mxfp6 relic magic: " + path.string());
    }
    if (hdr.version != expected.version ||
        hdr.weight_format != expected.weight_format ||
        hdr.mx_block_size != expected.mx_block_size ||
        static_cast<int>(hdr.vocab_size) != cfg_.vocab_size ||
        static_cast<int>(hdr.d_model) != cfg_.d_model ||
        static_cast<int>(hdr.n_layers) != cfg_.n_layers ||
        static_cast<int>(hdr.n_heads) != cfg_.n_heads ||
        static_cast<int>(hdr.d_ff) != cfg_.d_ff) {
        throw std::runtime_error("mxfp6 relic architecture mismatch: " + path.string());
    }

    const auto v = static_cast<size_t>(cfg_.vocab_size);
    const auto d = static_cast<size_t>(cfg_.d_model);
    const auto ff = static_cast<size_t>(cfg_.d_ff);

    std::vector<float> h_p(layout_.total, 0.0f);
    auto read_fp32 = [&](size_t off, size_t count) {
        in.read(reinterpret_cast<char*>(h_p.data() + off),
                static_cast<std::streamsize>(count * sizeof(float)));
    };
    auto read_mxfp6 = [&](size_t off, size_t count) {
        std::vector<uint8_t> data(mxfp6_data_bytes(count));
        std::vector<uint8_t> scales(mxfp6_num_blocks(count));
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        in.read(reinterpret_cast<char*>(scales.data()), static_cast<std::streamsize>(scales.size()));
        std::vector<float> unpacked;
        mxfp6_unpack_host(data, scales, count, Fp6Format::E2M3, unpacked);
        std::copy(unpacked.begin(), unpacked.end(), h_p.begin() + static_cast<std::ptrdiff_t>(off));
    };

    read_mxfp6(layout_.embed, v * d);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lo = layout_.layers[static_cast<size_t>(l)];
        read_fp32(lo.attn_norm, d);
        read_mxfp6(lo.qkv, 3 * d * d);
        read_mxfp6(lo.attn_proj, d * d);
        read_fp32(lo.mlp_norm, d);
        read_mxfp6(lo.mlp_fc, ff * d);
        read_mxfp6(lo.mlp_proj, d * ff);
    }
    read_fp32(layout_.final_norm, d);
    read_mxfp6(layout_.lm_head, v * d);

    if (!in) {
        throw std::runtime_error("truncated mxfp6 relic: " + path.string());
    }
    set_params_from_host(h_p);
    return hdr.step;
}

uint64_t Model1M::load_relic_auto(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open relic: " + path.string());
    }
    char magic[8]{};
    in.read(magic, sizeof(magic));
    in.close();
    if (std::memcmp(magic, "AXINO6M", 8) == 0) {
        return load_relic_mxfp6(path);
    }
    if (std::memcmp(magic, "AXINO1M", 8) == 0) {
        return load_relic(path);
    }
    throw std::runtime_error("unrecognized Axino-1M relic magic: " + path.string());
}

void Model1M::save_checkpoint(const std::filesystem::path& path, const CheckpointMeta& meta) const {
    Model1MCheckpointHeader hdr{};
    hdr.vocab_size = static_cast<uint32_t>(cfg_.vocab_size);
    hdr.d_model = static_cast<uint32_t>(cfg_.d_model);
    hdr.n_layers = static_cast<uint32_t>(cfg_.n_layers);
    hdr.n_heads = static_cast<uint32_t>(cfg_.n_heads);
    hdr.d_ff = static_cast<uint32_t>(cfg_.d_ff);
    hdr.seq_len = static_cast<uint32_t>(cfg_.seq_len);
    hdr.rope_theta = cfg_.rope_theta;
    hdr.precision = static_cast<uint32_t>(cfg_.precision);
    hdr.sr_rng_state = sr_rng_state_;
    hdr.total_steps = meta.total_steps;
    hdr.micro_batch = meta.micro_batch;
    hdr.n_microbatches = meta.n_microbatches;
    hdr.data_seed = meta.data_seed;
    hdr.step = meta.step;
    hdr.skipped_steps = meta.skipped_steps;
    hdr.total_params = layout_.total;

    const std::vector<float> params = copy_params_to_host();
    const std::vector<float> m = copy_adam_m_to_host();
    const std::vector<float> v = copy_adam_v_to_host();
    const size_t bytes = layout_.total * sizeof(float);
    write_file_durably(path,
                       {{&hdr, sizeof(hdr)}, {params.data(), bytes}, {m.data(), bytes}, {v.data(), bytes}});
}

CheckpointMeta Model1M::load_checkpoint(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open axino-1m checkpoint: " + path.string());
    }
    Model1MCheckpointHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const Model1MCheckpointHeader expected{};
    if (!in || std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0) {
        throw std::runtime_error("invalid axino-1m checkpoint magic: " + path.string());
    }
    if (hdr.version != expected.version) {
        throw std::runtime_error("unsupported axino-1m checkpoint version: " + path.string());
    }
    if (static_cast<int>(hdr.vocab_size) != cfg_.vocab_size || static_cast<int>(hdr.d_model) != cfg_.d_model ||
        static_cast<int>(hdr.n_layers) != cfg_.n_layers || static_cast<int>(hdr.n_heads) != cfg_.n_heads ||
        static_cast<int>(hdr.d_ff) != cfg_.d_ff || hdr.total_params != layout_.total) {
        throw std::runtime_error("axino-1m checkpoint architecture mismatch: " + path.string());
    }
    if (static_cast<int>(hdr.seq_len) != cfg_.seq_len || hdr.rope_theta != cfg_.rope_theta) {
        throw std::runtime_error("axino-1m checkpoint seq_len/rope_theta mismatch: " + path.string());
    }
    if (hdr.precision != static_cast<uint32_t>(cfg_.precision)) {
        throw std::runtime_error(std::string("axino-1m checkpoint precision mismatch (run uses ") +
                                 precision_name(cfg_.precision) + "): " + path.string());
    }
    const size_t bytes = layout_.total * sizeof(float);
    if (std::filesystem::file_size(path) != sizeof(hdr) + 3 * bytes) {
        throw std::runtime_error("axino-1m checkpoint has the wrong size (truncated?): " + path.string());
    }

    std::vector<float> params(layout_.total);
    std::vector<float> m(layout_.total);
    std::vector<float> v(layout_.total);
    in.read(reinterpret_cast<char*>(params.data()), static_cast<std::streamsize>(bytes));
    in.read(reinterpret_cast<char*>(m.data()), static_cast<std::streamsize>(bytes));
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(bytes));
    if (!in) {
        throw std::runtime_error("truncated axino-1m checkpoint: " + path.string());
    }

    set_params_from_host(params);
    CUDA_CHECK(cudaMemcpy(d_m_, m.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_, v.data(), bytes, cudaMemcpyHostToDevice));
    sr_rng_state_ = hdr.sr_rng_state;

    return CheckpointMeta{
        .step = hdr.step,
        .skipped_steps = hdr.skipped_steps,
        .total_steps = hdr.total_steps,
        .micro_batch = hdr.micro_batch,
        .n_microbatches = hdr.n_microbatches,
        .data_seed = hdr.data_seed,
    };
}

std::vector<float> Model1M::copy_params_to_host() const {
    std::vector<float> out(layout_.total);
    CUDA_CHECK(cudaMemcpy(out.data(), d_params_, layout_.total * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float> Model1M::copy_grads_to_host() const {
    std::vector<float> out(layout_.total);
    CUDA_CHECK(cudaMemcpy(out.data(), d_grads_, layout_.total * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float> Model1M::copy_adam_m_to_host() const {
    std::vector<float> out(layout_.total);
    CUDA_CHECK(cudaMemcpy(out.data(), d_m_, layout_.total * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float> Model1M::copy_adam_v_to_host() const {
    std::vector<float> out(layout_.total);
    CUDA_CHECK(cudaMemcpy(out.data(), d_v_, layout_.total * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

void Model1M::set_params_from_host(std::span<const float> params) {
    if (params.size() != layout_.total) {
        throw std::invalid_argument("params span length mismatch");
    }
    CUDA_CHECK(cudaMemcpy(d_params_, params.data(), params.size_bytes(), cudaMemcpyHostToDevice));
}

}  // namespace axino
