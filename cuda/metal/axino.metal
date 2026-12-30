#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Axino Apple GPU (Metal) Inference Kernels
// Exact architectural parity with CUDA/CPU axino-1m:
//   - OCP MXFP6 E2M3 weights + E8M0 block-32 scales (unpacked in registers)
//   - Pre-norm RMSNorm (eps=1e-6)
//   - Interleaved even/odd RoPE + on-GPU KV cache
//   - Causal Multi-Head Attention
//   - Exact-erf GELU (Abramowitz & Stegun 7.1.26, max error < 1.5e-7)
// ---------------------------------------------------------------------------

constant uint kMxBlockSize = 32u;
constant uint kMxPackedBytesPerBlock = 24u;
constant uint kTgSize = 128u;
constant float kInvSqrt2 = 0.70710678118654752440f;

inline float fp6_e2m3_decode(uint code) {
    uint e = (code >> 3) & 0x3u;
    uint m = code & 0x7u;
    float mag = (e == 0u) ? (float(m) * 0.125f) : as_type<float>(((e + 126u) << 23) | (m << 20));
    return (code & 0x20u) ? -mag : mag;
}

inline float e8m0_to_scale(uint e8m0) {
    return as_type<float>(e8m0 << 23);
}

inline float unpack_mxfp6_e2m3(device const uchar* data,
                               device const uchar* scales,
                               uint elem_idx) {
    uint blk = elem_idx >> 5;
    uint local = elem_idx & 31u;
    uint group = local >> 2;
    uint lane4 = local & 3u;
    uint byte_off = blk * kMxPackedBytesPerBlock + group * 3u;
    uint w = uint(data[byte_off]) |
             (uint(data[byte_off + 1u]) << 8) |
             (uint(data[byte_off + 2u]) << 16);
    uint code = (w >> (lane4 * 6u)) & 0x3Fu;
    return fp6_e2m3_decode(code) * e8m0_to_scale(uint(scales[blk]));
}

// Abramowitz & Stegun 7.1.26 rational erf approximation (max abs error <= 1.5e-7 on R).
inline float erf_exact(float x) {
    float sign = x < 0.0f ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                   - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * exp(-ax * ax));
}

struct EmbedParams {
    uint token_id;
    uint d_model;
};

kernel void embed_mxfp6_kernel(device const uchar* emb_data [[buffer(0)]],
                               device const uchar* emb_scales [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant EmbedParams& p [[buffer(3)]],
                               uint tid [[thread_position_in_grid]]) {
    if (tid >= p.d_model) {
        return;
    }
    uint elem = p.token_id * p.d_model + tid;
    out[tid] = unpack_mxfp6_e2m3(emb_data, emb_scales, elem);
}

kernel void embed_fp32_kernel(device const float* emb [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              constant EmbedParams& p [[buffer(2)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= p.d_model) {
        return;
    }
    out[tid] = emb[p.token_id * p.d_model + tid];
}

struct RmsNormParams {
    uint d_model;
    float eps;
};

kernel void rmsnorm_kernel(device const float* x [[buffer(0)]],
                           device const float* g [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           constant RmsNormParams& p [[buffer(3)]],
                           uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float s_sum[kTgSize];
    float local = 0.0f;
    for (uint c = tid; c < p.d_model; c += kTgSize) {
        float v = x[c];
        local += v * v;
    }
    s_sum[tid] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = kTgSize >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_rms = rsqrt(s_sum[0] / float(p.d_model) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < p.d_model; c += kTgSize) {
        y[c] = x[c] * inv_rms * g[c];
    }
}

struct MatvecParams {
    uint out_dim;     // N
    uint in_dim;      // K
    uint accumulate;  // 0 = overwrite y, 1 = y += W @ x
};

// Fused OCP MXFP6 E2M3 register-dequantize + matvec: y[N] = W_mxfp6[N, K] @ x[K].
// Cuts Apple Silicon unified-memory weight bandwidth by ~5.1x vs FP32!
kernel void mxfp6_e2m3_matvec_kernel(device const uchar* w_data [[buffer(0)]],
                                     device const uchar* w_scales [[buffer(1)]],
                                     device const float* x [[buffer(2)]],
                                     device float* y [[buffer(3)]],
                                     constant MatvecParams& p [[buffer(4)]],
                                     uint row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]]) {
    if (row >= p.out_dim) {
        return;
    }
    threadgroup float s_sum[kTgSize];
    uint row_base = row * p.in_dim;
    float acc = 0.0f;
    for (uint k = tid; k < p.in_dim; k += kTgSize) {
        float w = unpack_mxfp6_e2m3(w_data, w_scales, row_base + k);
        acc += w * x[k];
    }
    s_sum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = kTgSize >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        y[row] = (p.accumulate != 0u) ? (y[row] + s_sum[0]) : s_sum[0];
    }
}

kernel void fp32_matvec_kernel(device const float* W [[buffer(0)]],
                               device const float* x [[buffer(1)]],
                               device float* y [[buffer(2)]],
                               constant MatvecParams& p [[buffer(3)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
    if (row >= p.out_dim) {
        return;
    }
    threadgroup float s_sum[kTgSize];
    device const float* w_row = W + row * p.in_dim;
    float acc = 0.0f;
    for (uint k = tid; k < p.in_dim; k += kTgSize) {
        acc += w_row[k] * x[k];
    }
    s_sum[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = kTgSize >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_sum[tid] += s_sum[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        y[row] = (p.accumulate != 0u) ? (y[row] + s_sum[0]) : s_sum[0];
    }
}

struct RopeKvParams {
    uint d_model;
    uint n_heads;
    uint head_dim;
    uint seq_len;
    uint layer;
    uint pos;
    float rope_theta;
};

// Splits qkv[3*d], applies interleaved even/odd RoPE to Q & K, and appends K/V to KV cache.
kernel void rope_kv_cache_kernel(device const float* qkv [[buffer(0)]],
                                 device float* q_out [[buffer(1)]],
                                 device float* k_cache [[buffer(2)]],
                                 device float* v_cache [[buffer(3)]],
                                 constant RopeKvParams& p [[buffer(4)]],
                                 uint gid [[thread_position_in_grid]]) {
    uint half = p.head_dim >> 1;
    uint total = p.n_heads * half;
    if (gid >= total) {
        return;
    }
    uint h = gid / half;
    uint pair = gid % half;
    float inv_freq = 1.0f / pow(p.rope_theta, float(2u * pair) / float(p.head_dim));
    float angle = float(p.pos) * inv_freq;
    float cs = cos(angle);
    float sn = sin(angle);

    uint off_h = h * p.head_dim + 2u * pair;
    float q0 = qkv[off_h];
    float q1 = qkv[off_h + 1u];
    q_out[off_h] = q0 * cs - q1 * sn;
    q_out[off_h + 1u] = q0 * sn + q1 * cs;

    float k0 = qkv[p.d_model + off_h];
    float k1 = qkv[p.d_model + off_h + 1u];
    uint kv_dst = ((p.layer * p.n_heads + h) * p.seq_len + p.pos) * p.head_dim + 2u * pair;
    k_cache[kv_dst] = k0 * cs - k1 * sn;
    k_cache[kv_dst + 1u] = k0 * sn + k1 * cs;

    v_cache[kv_dst] = qkv[2u * p.d_model + off_h];
    v_cache[kv_dst + 1u] = qkv[2u * p.d_model + off_h + 1u];
}

struct AttnDecodeParams {
    uint n_heads;
    uint head_dim;
    uint seq_len;
    uint layer;
    uint pos;
    float scale;
};

// One threadgroup per attention head h in [0..n_heads).
kernel void causal_mha_decode_kernel(device const float* q [[buffer(0)]],
                                     device const float* k_cache [[buffer(1)]],
                                     device const float* v_cache [[buffer(2)]],
                                     device float* att_scores [[buffer(3)]],
                                     device float* attn_out [[buffer(4)]],
                                     constant AttnDecodeParams& p [[buffer(5)]],
                                     uint h [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]]) {
    if (h >= p.n_heads) {
        return;
    }
    threadgroup float s_buf[kTgSize];
    uint len = p.pos + 1u;
    device const float* qh = q + h * p.head_dim;
    device const float* kh = k_cache + (p.layer * p.n_heads + h) * p.seq_len * p.head_dim;
    device const float* vh = v_cache + (p.layer * p.n_heads + h) * p.seq_len * p.head_dim;
    device float* scores = att_scores + h * p.seq_len;

    // 1. Dot products & max score over [0..pos]
    float local_max = -INFINITY;
    for (uint j = tid; j < len; j += kTgSize) {
        device const float* kj = kh + j * p.head_dim;
        float dot = 0.0f;
        for (uint c = 0u; c < p.head_dim; ++c) {
            dot += qh[c] * kj[c];
        }
        float sc = dot * p.scale;
        scores[j] = sc;
        if (sc > local_max) {
            local_max = sc;
        }
    }
    s_buf[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = kTgSize >> 1; off > 0u; off >>= 1) {
        if (tid < off && s_buf[tid + off] > s_buf[tid]) {
            s_buf[tid] = s_buf[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_val = s_buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Softmax over [0..pos]
    float local_sum = 0.0f;
    for (uint j = tid; j < len; j += kTgSize) {
        float e = exp(scores[j] - max_val);
        scores[j] = e;
        local_sum += e;
    }
    s_buf[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = kTgSize >> 1; off > 0u; off >>= 1) {
        if (tid < off) {
            s_buf[tid] += s_buf[tid + off];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / s_buf[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < len; j += kTgSize) {
        scores[j] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Weighted sum of cached V
    device float* out_h = attn_out + h * p.head_dim;
    for (uint c = tid; c < p.head_dim; c += kTgSize) {
        float acc = 0.0f;
        for (uint j = 0u; j < len; ++j) {
            acc += scores[j] * vh[j * p.head_dim + c];
        }
        out_h[c] = acc;
    }
}

kernel void gelu_kernel(device float* x [[buffer(0)]],
                        constant uint& n [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    float v = x[gid];
    x[gid] = 0.5f * v * (1.0f + erf_exact(v * kInvSqrt2));
}
