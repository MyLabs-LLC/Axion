#include "cpu_models.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace axino::cpu {

namespace {

constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr float kInvSqrt2Pi = 0.39894228040143267794f;

struct BigramRelicHeader {
    char magic[8] = {'A', 'X', 'I', 'N', 'O', 'B', 'G', '\0'};
    uint32_t version = 1;
    uint32_t vocab_size = 0;
    uint64_t step = 0;
};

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

// ---------------------------------------------------------------------------
// Fast OpenMP + AVX2/FMA auto-vectorized row-major GEMM kernels
// ---------------------------------------------------------------------------

// Y[M, N] = (accumulate ? Y : 0) + X[M, K] @ W[N, K]^T
// 4x4 register-blocked micro-kernel over contiguous K dot products (vectorizes to vfmadd231ps).
void gemm_nt(const float* __restrict__ X,
             const float* __restrict__ W,
             float* __restrict__ Y,
             int M,
             int N,
             int K,
             bool accumulate) {
    const int m_blocks = (M + 3) / 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<size_t>(M) * N * K >= 32768)
#endif
    for (int mb = 0; mb < m_blocks; ++mb) {
        const int m0 = mb * 4;
        const int m_end = std::min(m0 + 4, M);
        const bool full_m = (m_end - m0) == 4;

        int n = 0;
        if (full_m) {
            const float* x0 = X + static_cast<size_t>(m0 + 0) * K;
            const float* x1 = X + static_cast<size_t>(m0 + 1) * K;
            const float* x2 = X + static_cast<size_t>(m0 + 2) * K;
            const float* x3 = X + static_cast<size_t>(m0 + 3) * K;

            for (; n + 3 < N; n += 4) {
                const float* w0 = W + static_cast<size_t>(n + 0) * K;
                const float* w1 = W + static_cast<size_t>(n + 1) * K;
                const float* w2 = W + static_cast<size_t>(n + 2) * K;
                const float* w3 = W + static_cast<size_t>(n + 3) * K;

                float c00 = 0, c01 = 0, c02 = 0, c03 = 0;
                float c10 = 0, c11 = 0, c12 = 0, c13 = 0;
                float c20 = 0, c21 = 0, c22 = 0, c23 = 0;
                float c30 = 0, c31 = 0, c32 = 0, c33 = 0;

                for (int k = 0; k < K; ++k) {
                    const float a0 = x0[k], a1 = x1[k], a2 = x2[k], a3 = x3[k];
                    const float b0 = w0[k], b1 = w1[k], b2 = w2[k], b3 = w3[k];
                    c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3;
                    c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3;
                    c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3;
                    c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3;
                }

                float* y0 = Y + static_cast<size_t>(m0 + 0) * N + n;
                float* y1 = Y + static_cast<size_t>(m0 + 1) * N + n;
                float* y2 = Y + static_cast<size_t>(m0 + 2) * N + n;
                float* y3 = Y + static_cast<size_t>(m0 + 3) * N + n;
                if (accumulate) {
                    y0[0] += c00; y0[1] += c01; y0[2] += c02; y0[3] += c03;
                    y1[0] += c10; y1[1] += c11; y1[2] += c12; y1[3] += c13;
                    y2[0] += c20; y2[1] += c21; y2[2] += c22; y2[3] += c23;
                    y3[0] += c30; y3[1] += c31; y3[2] += c32; y3[3] += c33;
                } else {
                    y0[0] = c00; y0[1] = c01; y0[2] = c02; y0[3] = c03;
                    y1[0] = c10; y1[1] = c11; y1[2] = c12; y1[3] = c13;
                    y2[0] = c20; y2[1] = c21; y2[2] = c22; y2[3] = c23;
                    y3[0] = c30; y3[1] = c31; y3[2] = c32; y3[3] = c33;
                }
            }
        }

        for (int m = m0; m < m_end; ++m) {
            const float* xm = X + static_cast<size_t>(m) * K;
            float* ym = Y + static_cast<size_t>(m) * N;
            const int n_start = full_m ? n : 0;
            for (int nj = n_start; nj < N; ++nj) {
                const float* wn = W + static_cast<size_t>(nj) * K;
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += xm[k] * wn[k];
                }
                ym[nj] = accumulate ? (ym[nj] + acc) : acc;
            }
        }
    }
}

// dX[M, K] = dY[M, N] @ W[N, K]
void gemm_nn(const float* __restrict__ dY,
             const float* __restrict__ W,
             float* __restrict__ dX,
             int M,
             int N,
             int K) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<size_t>(M) * N * K >= 32768)
#endif
    for (int m = 0; m < M; ++m) {
        const float* dym = dY + static_cast<size_t>(m) * N;
        float* dxm = dX + static_cast<size_t>(m) * K;
        std::memset(dxm, 0, static_cast<size_t>(K) * sizeof(float));
        for (int n = 0; n < N; ++n) {
            const float dy_mn = dym[n];
            const float* wn = W + static_cast<size_t>(n) * K;
            for (int k = 0; k < K; ++k) {
                dxm[k] += dy_mn * wn[k];
            }
        }
    }
}

// dW[N, K] += dY[M, N]^T @ X[M, K]  (parallelized over N -> zero atomics!)
void gemm_tn_accum(const float* __restrict__ dY,
                   const float* __restrict__ X,
                   float* __restrict__ dW,
                   int M,
                   int N,
                   int K) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (static_cast<size_t>(M) * N * K >= 32768)
#endif
    for (int n = 0; n < N; ++n) {
        float* dwn = dW + static_cast<size_t>(n) * K;
        for (int m = 0; m < M; ++m) {
            const float dy_mn = dY[static_cast<size_t>(m) * N + n];
            const float* xm = X + static_cast<size_t>(m) * K;
            for (int k = 0; k < K; ++k) {
                dwn[k] += dy_mn * xm[k];
            }
        }
    }
}

float adamw_update_cpu(std::vector<float>& w,
                       const std::vector<float>& g,
                       std::vector<float>& m,
                       std::vector<float>& v,
                       float lr,
                       float weight_decay,
                       float grad_clip,
                       int step_1based,
                       float beta1,
                       float beta2,
                       float eps) {
    const size_t n = w.size();
    double norm_sq = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : norm_sq) schedule(static) if (n >= 16384)
#endif
    for (size_t i = 0; i < n; ++i) {
        const double gi = static_cast<double>(g[i]);
        norm_sq += gi * gi;
    }
    const float grad_norm = static_cast<float>(std::sqrt(norm_sq));
    float clip_scale = 1.0f;
    if (grad_clip > 0.0f && grad_norm > grad_clip) {
        clip_scale = grad_clip / (grad_norm + 1e-6f);
    }

    const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(step_1based));
    const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(step_1based));
    const float inv_bc1 = 1.0f / bc1;
    const float inv_bc2 = 1.0f / bc2;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 16384)
#endif
    for (size_t i = 0; i < n; ++i) {
        const float gi = g[i] * clip_scale;
        const float mi = beta1 * m[i] + (1.0f - beta1) * gi;
        const float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
        m[i] = mi;
        v[i] = vi;
        float wi = w[i];
        wi -= lr * weight_decay * wi;
        wi -= lr * (mi * inv_bc1) / (std::sqrt(vi * inv_bc2) + eps);
        w[i] = wi;
    }
    return grad_norm;
}

}  // namespace

// ===========================================================================
// Rung 0 (CPU): Model1PCpu
// ===========================================================================

Model1PCpu::Model1PCpu(int n_samples, float init_weight)
    : n_samples_(n_samples), w_(init_weight), x_(n_samples), y_(n_samples) {
    if (n_samples_ <= 0) {
        throw std::invalid_argument("n_samples must be > 0");
    }
}

void Model1PCpu::generate_synthetic_batch(float target_weight, uint32_t seed, int step) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n_samples_ >= 16384)
#endif
    for (int i = 0; i < n_samples_; ++i) {
        const uint32_t h = mx_hash32(seed ^ (static_cast<uint32_t>(step) * 2654435761u) ^
                                     static_cast<uint32_t>(i));
        const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
        const float xi = 2.0f * u - 1.0f;
        x_[static_cast<size_t>(i)] = xi;
        y_[static_cast<size_t>(i)] = target_weight * xi;
    }
}

void Model1PCpu::upload_batch(std::span<const float> x, std::span<const float> y) {
    if (x.size() != static_cast<size_t>(n_samples_) || y.size() != static_cast<size_t>(n_samples_)) {
        throw std::invalid_argument("batch span size mismatch");
    }
    std::copy(x.begin(), x.end(), x_.begin());
    std::copy(y.begin(), y.end(), y_.begin());
}

void Model1PCpu::forward_backward(float* loss_out, float* grad_out) const {
    double loss_sum = 0.0;
    double grad_sum = 0.0;
    const float w = w_;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : loss_sum, grad_sum) schedule(static) if (n_samples_ >= 16384)
#endif
    for (int i = 0; i < n_samples_; ++i) {
        const float xi = x_[static_cast<size_t>(i)];
        const float err = w * xi - y_[static_cast<size_t>(i)];
        loss_sum += static_cast<double>(err * err);
        grad_sum += static_cast<double>(2.0f * err * xi);
    }
    const double inv_n = 1.0 / static_cast<double>(n_samples_);
    *loss_out = static_cast<float>(loss_sum * inv_n);
    *grad_out = static_cast<float>(grad_sum * inv_n);
}

Step1PResult Model1PCpu::train_step(float lr, float grad_clip) {
    const auto t0 = std::chrono::steady_clock::now();
    float loss = 0.0f;
    float grad = 0.0f;
    forward_backward(&loss, &grad);
    if (grad_clip > 0.0f) {
        grad = std::clamp(grad, -grad_clip, grad_clip);
    }
    w_ -= lr * grad;
    const auto t1 = std::chrono::steady_clock::now();
    return Step1PResult{
        .loss = loss,
        .grad = grad,
        .weight = w_,
        .step_ms = std::chrono::duration<double, std::milli>(t1 - t0).count(),
    };
}

// ===========================================================================
// Rung 1 (CPU): ModelBigramCpu
// ===========================================================================

ModelBigramCpu::ModelBigramCpu(int vocab_size, uint32_t seed)
    : vocab_size_(vocab_size),
      w_(static_cast<size_t>(vocab_size) * vocab_size),
      g_(w_.size(), 0.0f),
      m_(w_.size(), 0.0f),
      v_(w_.size(), 0.0f) {
    if (vocab_size_ <= 1) {
        throw std::invalid_argument("vocab_size must be > 1");
    }
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    for (float& val : w_) {
        val = dist(rng);
    }
}

float ModelBigramCpu::forward_backward(std::span<const uint32_t> x,
                                       std::span<const uint32_t> y,
                                       bool zero_grad,
                                       float grad_scale) {
    if (x.size() != y.size() || x.empty()) {
        throw std::invalid_argument("invalid batch for ModelBigramCpu");
    }
    if (zero_grad) {
        std::fill(g_.begin(), g_.end(), 0.0f);
    }
    const int V = vocab_size_;
    const size_t N = x.size();
    const float inv_n = 1.0f / static_cast<float>(N);
    const float scale = inv_n * grad_scale;

    // Group token positions by source row x[i] so each row's softmax is computed ONCE!
    // Massive CPU speedup: O(active_rows * V) instead of O(N * V) — zero atomics!
    std::vector<uint32_t> row_counts(static_cast<size_t>(V), 0u);
    for (size_t i = 0; i < N; ++i) {
        row_counts[x[i]] += 1u;
    }
    std::vector<size_t> row_offsets(static_cast<size_t>(V) + 1, 0u);
    for (int r = 0; r < V; ++r) {
        row_offsets[static_cast<size_t>(r) + 1] = row_offsets[static_cast<size_t>(r)] + row_counts[static_cast<size_t>(r)];
    }
    std::vector<uint32_t> targets_by_row(N);
    std::vector<size_t> cursor = row_offsets;
    for (size_t i = 0; i < N; ++i) {
        const uint32_t r = x[i];
        targets_by_row[cursor[r]++] = y[i];
    }

    double loss_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : loss_sum) schedule(dynamic, 8) if (V >= 64)
#endif
    for (int r = 0; r < V; ++r) {
        const size_t begin = row_offsets[static_cast<size_t>(r)];
        const size_t end = row_offsets[static_cast<size_t>(r) + 1];
        if (begin == end) {
            continue;
        }
        const float* row_w = w_.data() + static_cast<size_t>(r) * V;
        float* row_g = g_.data() + static_cast<size_t>(r) * V;

        float max_l = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < V; ++j) {
            if (row_w[j] > max_l) {
                max_l = row_w[j];
            }
        }
        double sum_exp = 0.0;
        for (int j = 0; j < V; ++j) {
            sum_exp += std::exp(static_cast<double>(row_w[j] - max_l));
        }
        const float log_z = max_l + static_cast<float>(std::log(sum_exp));
        const float count_f = static_cast<float>(end - begin);
        const float inv_sum = static_cast<float>(1.0 / sum_exp);

        for (size_t k = begin; k < end; ++k) {
            const uint32_t t = targets_by_row[k];
            loss_sum += static_cast<double>(log_z - row_w[t]);
            row_g[t] -= scale;
        }
        const float p_scale = count_f * scale * inv_sum;
        for (int j = 0; j < V; ++j) {
            row_g[j] += std::exp(row_w[j] - max_l) * p_scale;
        }
    }

    return static_cast<float>(loss_sum * static_cast<double>(inv_n));
}

float ModelBigramCpu::eval_loss(std::span<const uint32_t> x, std::span<const uint32_t> y) const {
    const int V = vocab_size_;
    const size_t N = x.size();
    std::vector<float> log_z(static_cast<size_t>(V), 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (V >= 64)
#endif
    for (int r = 0; r < V; ++r) {
        const float* row_w = w_.data() + static_cast<size_t>(r) * V;
        float max_l = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < V; ++j) {
            if (row_w[j] > max_l) {
                max_l = row_w[j];
            }
        }
        double sum_exp = 0.0;
        for (int j = 0; j < V; ++j) {
            sum_exp += std::exp(static_cast<double>(row_w[j] - max_l));
        }
        log_z[static_cast<size_t>(r)] = max_l + static_cast<float>(std::log(sum_exp));
    }
    double loss_sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        loss_sum += static_cast<double>(log_z[x[i]] - w_[static_cast<size_t>(x[i]) * V + y[i]]);
    }
    return static_cast<float>(loss_sum / static_cast<double>(N));
}

float ModelBigramCpu::adamw_step(float lr,
                                 float weight_decay,
                                 float grad_clip,
                                 int step_1based,
                                 float beta1,
                                 float beta2,
                                 float eps) {
    return adamw_update_cpu(w_, g_, m_, v_, lr, weight_decay, grad_clip, step_1based, beta1, beta2, eps);
}

std::vector<uint32_t> ModelBigramCpu::sample(uint32_t start_token,
                                             int max_new_tokens,
                                             float temperature,
                                             int top_k,
                                             uint32_t seed) const {
    std::mt19937 rng(seed);
    std::vector<uint32_t> out;
    out.reserve(static_cast<size_t>(max_new_tokens) + 1);
    uint32_t cur = start_token % static_cast<uint32_t>(vocab_size_);
    out.push_back(cur);

    const float inv_temp = temperature > 1e-5f ? (1.0f / temperature) : 1.0f;
    const int k = (top_k > 0 && top_k < vocab_size_) ? top_k : vocab_size_;
    std::vector<int> idx(static_cast<size_t>(vocab_size_));
    std::vector<double> probs(static_cast<size_t>(k));

    for (int t = 0; t < max_new_tokens; ++t) {
        const float* row = w_.data() + static_cast<size_t>(cur) * vocab_size_;
        std::iota(idx.begin(), idx.end(), 0);
        if (k < vocab_size_) {
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [row](int a, int b) { return row[a] > row[b]; });
        }
        float max_l = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < k; ++i) {
            max_l = std::max(max_l, row[idx[static_cast<size_t>(i)]] * inv_temp);
        }
        for (int i = 0; i < k; ++i) {
            probs[static_cast<size_t>(i)] =
                std::exp(static_cast<double>(row[idx[static_cast<size_t>(i)]] * inv_temp - max_l));
        }
        std::discrete_distribution<int> cat(probs.begin(), probs.end());
        cur = static_cast<uint32_t>(idx[static_cast<size_t>(cat(rng))]);
        out.push_back(cur);
    }
    return out;
}

void ModelBigramCpu::save_relic(const std::filesystem::path& path, uint64_t step) const {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    BigramRelicHeader hdr{};
    hdr.vocab_size = static_cast<uint32_t>(vocab_size_);
    hdr.step = step;

    const std::filesystem::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("failed to open bigram relic temp file: " + tmp.string());
        }
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(w_.data()),
                  static_cast<std::streamsize>(w_.size() * sizeof(float)));
        if (!out) {
            throw std::runtime_error("failed to write bigram relic: " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

uint64_t ModelBigramCpu::load_relic(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open bigram relic: " + path.string());
    }
    BigramRelicHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const BigramRelicHeader expected{};
    if (!in || std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0 ||
        hdr.version != expected.version || static_cast<int>(hdr.vocab_size) != vocab_size_) {
        throw std::runtime_error("invalid bigram relic: " + path.string());
    }
    in.read(reinterpret_cast<char*>(w_.data()),
            static_cast<std::streamsize>(w_.size() * sizeof(float)));
    if (!in) {
        throw std::runtime_error("truncated bigram relic: " + path.string());
    }
    return hdr.step;
}

// ===========================================================================
// Rung 2 (CPU): Model1MCpu
// ===========================================================================

CpuParamLayout build_cpu_param_layout(const Model1MCpuConfig& cfg) {
    CpuParamLayout layout{};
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

Model1MCpu::Model1MCpu(const Model1MCpuConfig& cfg, int max_batch_size, uint32_t seed)
    : cfg_(cfg),
      layout_(build_cpu_param_layout(cfg)),
      max_batch_size_(max_batch_size),
      head_dim_(cfg.d_model / cfg.n_heads),
      sr_rng_state_(seed ^ 0xA5A55A5Au),
      params_(layout_.total, 1.0f),
      grads_(layout_.total, 0.0f),
      m_(layout_.total, 0.0f),
      v_(layout_.total, 0.0f) {
    if (cfg_.d_model <= 0 || cfg_.n_heads <= 0 || (cfg_.d_model % cfg_.n_heads) != 0) {
        throw std::invalid_argument("d_model must be divisible by n_heads");
    }
    if ((head_dim_ % 2) != 0) {
        throw std::invalid_argument("head_dim must be even for interleaved RoPE");
    }

    // misalignment_init matching AxionModel & GPU Model1M
    std::mt19937 rng(seed);
    std::normal_distribution<float> base_dist(0.0f, 0.02f);
    const float resid_std = 0.02f / std::sqrt(2.0f * static_cast<float>(cfg_.n_layers));
    std::normal_distribution<float> resid_dist(0.0f, resid_std);

    auto fill_range = [&](size_t off, size_t count, std::normal_distribution<float>& dist) {
        for (size_t i = 0; i < count; ++i) {
            params_[off + i] = dist(rng);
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

    // Precompute interleaved RoPE tables
    const int half = head_dim_ / 2;
    rope_cos_.resize(static_cast<size_t>(cfg_.seq_len) * half);
    rope_sin_.resize(static_cast<size_t>(cfg_.seq_len) * half);
    for (int s = 0; s < cfg_.seq_len; ++s) {
        for (int p = 0; p < half; ++p) {
            const double inv_freq =
                1.0 / std::pow(static_cast<double>(cfg_.rope_theta),
                               static_cast<double>(2 * p) / static_cast<double>(head_dim_));
            const double ang = static_cast<double>(s) * inv_freq;
            rope_cos_[static_cast<size_t>(s) * half + p] = static_cast<float>(std::cos(ang));
            rope_sin_[static_cast<size_t>(s) * half + p] = static_cast<float>(std::sin(ang));
        }
    }

    const size_t max_n = static_cast<size_t>(max_batch_size_) * cfg_.seq_len;
    const size_t att_sz = static_cast<size_t>(max_batch_size_) * cfg_.n_heads * cfg_.seq_len * cfg_.seq_len;
    const bool is_mx = (cfg_.precision == CpuPrecision::MXFP6);

    acts_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int l = 0; l < cfg_.n_layers; ++l) {
        auto& a = acts_[static_cast<size_t>(l)];
        a.x_in.resize(max_n * d);
        a.rstd1.resize(max_n);
        if (is_mx) {
            a.norm1_mx.resize(max_n * d);
            activation_ram_bytes_ += a.norm1_mx.bytes();
        } else {
            a.norm1.resize(max_n * d);
            activation_ram_bytes_ += a.norm1.size() * sizeof(float);
        }
        a.q.resize(max_n * d);
        a.k.resize(max_n * d);
        a.v.resize(max_n * d);
        a.att_p.resize(att_sz);
        if (is_mx) {
            a.attn_out_mx.resize(max_n * d);
            activation_ram_bytes_ += a.attn_out_mx.bytes();
        } else {
            a.attn_out.resize(max_n * d);
            activation_ram_bytes_ += a.attn_out.size() * sizeof(float);
        }
        a.x_mid.resize(max_n * d);
        a.rstd2.resize(max_n);
        if (is_mx) {
            a.norm2_mx.resize(max_n * d);
            activation_ram_bytes_ += a.norm2_mx.bytes();
        } else {
            a.norm2.resize(max_n * d);
            activation_ram_bytes_ += a.norm2.size() * sizeof(float);
        }
        a.mlp_pre.resize(max_n * ff);
        if (is_mx) {
            a.mlp_act_mx.resize(max_n * ff);
            activation_ram_bytes_ += a.mlp_act_mx.bytes();
        } else {
            a.mlp_act.resize(max_n * ff);
            activation_ram_bytes_ += a.mlp_act.size() * sizeof(float);
        }
        activation_ram_bytes_ +=
            (a.x_in.size() + a.rstd1.size() + a.q.size() + a.k.size() + a.v.size() +
             a.att_p.size() + a.x_mid.size() + a.rstd2.size() + a.mlp_pre.size()) *
            sizeof(float);
    }

    final_in_.resize(max_n * d);
    final_rstd_.resize(max_n);
    if (is_mx) {
        final_norm_mx_.resize(max_n * d);
        activation_ram_bytes_ += final_norm_mx_.bytes();
    } else {
        final_norm_.resize(max_n * d);
        activation_ram_bytes_ += final_norm_.size() * sizeof(float);
    }
    activation_ram_bytes_ += (final_in_.size() + final_rstd_.size()) * sizeof(float);

    logits_.resize(max_n * v);
    qkv_scratch_.resize(max_n * 3 * d);
    act_scratch_.resize(max_n * std::max(d, ff));
    dlogits_.resize(max_n * v);
    dx_.resize(max_n * d);
    dx_tmp_.resize(max_n * d);
    dnorm_.resize(max_n * d);
    dqkv_.resize(max_n * 3 * d);
    dq_.resize(max_n * d);
    dk_.resize(max_n * d);
    dv_.resize(max_n * d);
    att_ds_.resize(att_sz);
    dmlp_.resize(max_n * ff);
    dmlp_pre_.resize(max_n * ff);
}

void Model1MCpu::zero_grad() {
    std::fill(grads_.begin(), grads_.end(), 0.0f);
}

void Model1MCpu::linear_fwd_op(const float* X,
                               MxFp6HostBuffer* save_x_mx,
                               const float* W,
                               float* Y,
                               int M,
                               int N,
                               int K,
                               bool accumulate) {
    if (cfg_.precision == CpuPrecision::FP32) {
        gemm_nt(X, W, Y, M, N, K, accumulate);
        return;
    }
    // OCP MXFP6: quantize X -> E3M2 (saved packed in RAM for backward) and W -> E2M3.
    const size_t x_elems = static_cast<size_t>(M) * K;
    const size_t w_elems = static_cast<size_t>(N) * K;
    mxfp6_quant_dequant_host(std::span<const float>(X, x_elems), Fp6Format::E3M2, q_a_scratch_, save_x_mx, false, 0u);
    mxfp6_quant_dequant_host(std::span<const float>(W, w_elems), Fp6Format::E2M3, q_b_scratch_, nullptr, false, 0u);
    gemm_nt(q_a_scratch_.data(), q_b_scratch_.data(), Y, M, N, K, accumulate);
}

void Model1MCpu::linear_bwd_op(const float* dY,
                               const float* X_fp32,
                               const MxFp6HostBuffer* X_mx,
                               const float* W,
                               float* dX,
                               float* dW,
                               int M,
                               int N,
                               int K) {
    if (cfg_.precision == CpuPrecision::FP32) {
        gemm_nn(dY, W, dX, M, N, K);
        gemm_tn_accum(dY, X_fp32, dW, M, N, K);
        return;
    }
    const size_t dy_elems = static_cast<size_t>(M) * N;
    const size_t w_elems = static_cast<size_t>(N) * K;
    const size_t x_elems = static_cast<size_t>(M) * K;

    sr_rng_state_ = mx_hash32(sr_rng_state_ + 1u);
    mxfp6_quant_dequant_host(std::span<const float>(dY, dy_elems), Fp6Format::E3M2, q_a_scratch_, nullptr, true, sr_rng_state_);
    mxfp6_quant_dequant_host(std::span<const float>(W, w_elems), Fp6Format::E2M3, q_b_scratch_, nullptr, false, 0u);
    mxfp6_unpack_host(X_mx->data, X_mx->scales, x_elems, Fp6Format::E3M2, q_c_scratch_);

    gemm_nn(q_a_scratch_.data(), q_b_scratch_.data(), dX, M, N, K);
    gemm_tn_accum(q_a_scratch_.data(), q_c_scratch_.data(), dW, M, N, K);
}

void Model1MCpu::forward_internal(std::span<const uint32_t> x, int batch_size, int seq_len) {
    const int N = batch_size * seq_len;
    const int d = cfg_.d_model;
    const int ff = cfg_.d_ff;
    const int H = cfg_.n_heads;
    const int Dh = head_dim_;
    const int half = Dh / 2;
    const int V = cfg_.vocab_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    const bool is_mx = (cfg_.precision == CpuPrecision::MXFP6);

    auto rmsnorm_fwd = [&](const float* in, const float* g, float* out, float* rstd) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 64)
#endif
        for (int n = 0; n < N; ++n) {
            const float* xn = in + static_cast<size_t>(n) * d;
            float* yn = out + static_cast<size_t>(n) * d;
            float ss = 0.0f;
            for (int c = 0; c < d; ++c) {
                ss += xn[c] * xn[c];
            }
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + cfg_.rms_eps);
            rstd[n] = inv;
            for (int c = 0; c < d; ++c) {
                yn[c] = xn[c] * inv * g[c];
            }
        }
    };

    float* cur_x = (cfg_.n_layers > 0) ? acts_[0].x_in.data() : final_in_.data();
    const float* emb = params_.data() + layout_.embed;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (N >= 64)
#endif
    for (int n = 0; n < N; ++n) {
        std::memcpy(cur_x + static_cast<size_t>(n) * d,
                    emb + static_cast<size_t>(x[static_cast<size_t>(n)]) * d,
                    static_cast<size_t>(d) * sizeof(float));
    }

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const auto& lo = layout_.layers[static_cast<size_t>(l)];
        auto& a = acts_[static_cast<size_t>(l)];
        float* next_x = (l + 1 < cfg_.n_layers) ? acts_[static_cast<size_t>(l + 1)].x_in.data() : final_in_.data();

        float* norm1_dst = is_mx ? act_scratch_.data() : a.norm1.data();
        rmsnorm_fwd(a.x_in.data(), params_.data() + lo.attn_norm, norm1_dst, a.rstd1.data());

        linear_fwd_op(norm1_dst, is_mx ? &a.norm1_mx : nullptr, params_.data() + lo.qkv, qkv_scratch_.data(), N, 3 * d, d, false);

        // Split QKV + interleaved RoPE into [B, H, S, Dh]
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (batch_size * H >= 4)
#endif
        for (int b = 0; b < batch_size; ++b) {
            for (int h = 0; h < H; ++h) {
                for (int s = 0; s < seq_len; ++s) {
                    const float* qkv_s = qkv_scratch_.data() + (static_cast<size_t>(b) * seq_len + s) * (3 * d);
                    const size_t dst = ((static_cast<size_t>(b) * H + h) * seq_len + s) * Dh;
                    for (int p = 0; p < half; ++p) {
                        const float cs = rope_cos_[static_cast<size_t>(s) * half + p];
                        const float sn = rope_sin_[static_cast<size_t>(s) * half + p];
                        const float q0 = qkv_s[h * Dh + 2 * p];
                        const float q1 = qkv_s[h * Dh + 2 * p + 1];
                        a.q[dst + 2 * p] = q0 * cs - q1 * sn;
                        a.q[dst + 2 * p + 1] = q0 * sn + q1 * cs;

                        const float k0 = qkv_s[d + h * Dh + 2 * p];
                        const float k1 = qkv_s[d + h * Dh + 2 * p + 1];
                        a.k[dst + 2 * p] = k0 * cs - k1 * sn;
                        a.k[dst + 2 * p + 1] = k0 * sn + k1 * cs;

                        a.v[dst + 2 * p] = qkv_s[2 * d + h * Dh + 2 * p];
                        a.v[dst + 2 * p + 1] = qkv_s[2 * d + h * Dh + 2 * p + 1];
                    }
                }
            }
        }

        // Causal MHA forward
        float* attn_out_dst = is_mx ? act_scratch_.data() : a.attn_out.data();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (batch_size * H >= 2)
#endif
        for (int b = 0; b < batch_size; ++b) {
            for (int h = 0; h < H; ++h) {
                const int bh = b * H + h;
                const float* q_bh = a.q.data() + static_cast<size_t>(bh) * seq_len * Dh;
                const float* k_bh = a.k.data() + static_cast<size_t>(bh) * seq_len * Dh;
                const float* v_bh = a.v.data() + static_cast<size_t>(bh) * seq_len * Dh;
                float* p_bh = a.att_p.data() + static_cast<size_t>(bh) * seq_len * seq_len;

                for (int t = 0; t < seq_len; ++t) {
                    const float* qt = q_bh + static_cast<size_t>(t) * Dh;
                    float* p_row = p_bh + static_cast<size_t>(t) * seq_len;
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j <= t; ++j) {
                        const float* kj = k_bh + static_cast<size_t>(j) * Dh;
                        float dot = 0.0f;
                        for (int c = 0; c < Dh; ++c) {
                            dot += qt[c] * kj[c];
                        }
                        const float s_val = dot * scale;
                        p_row[j] = s_val;
                        if (s_val > max_s) {
                            max_s = s_val;
                        }
                    }
                    for (int j = t + 1; j < seq_len; ++j) {
                        p_row[j] = 0.0f;
                    }
                    float sum_e = 0.0f;
                    for (int j = 0; j <= t; ++j) {
                        const float e = std::exp(p_row[j] - max_s);
                        p_row[j] = e;
                        sum_e += e;
                    }
                    const float inv_sum = 1.0f / sum_e;
                    for (int j = 0; j <= t; ++j) {
                        p_row[j] *= inv_sum;
                    }
                    float* out_t = attn_out_dst + (static_cast<size_t>(b) * seq_len + t) * d + h * Dh;
                    std::memset(out_t, 0, static_cast<size_t>(Dh) * sizeof(float));
                    for (int j = 0; j <= t; ++j) {
                        const float pj = p_row[j];
                        const float* vj = v_bh + static_cast<size_t>(j) * Dh;
                        for (int c = 0; c < Dh; ++c) {
                            out_t[c] += pj * vj[c];
                        }
                    }
                }
            }
        }

        std::memcpy(a.x_mid.data(), a.x_in.data(), static_cast<size_t>(N) * d * sizeof(float));
        linear_fwd_op(attn_out_dst, is_mx ? &a.attn_out_mx : nullptr, params_.data() + lo.attn_proj, a.x_mid.data(), N, d, d, true);

        // MLP block
        float* norm2_dst = is_mx ? act_scratch_.data() : a.norm2.data();
        rmsnorm_fwd(a.x_mid.data(), params_.data() + lo.mlp_norm, norm2_dst, a.rstd2.data());

        linear_fwd_op(norm2_dst, is_mx ? &a.norm2_mx : nullptr, params_.data() + lo.mlp_fc, a.mlp_pre.data(), N, ff, d, false);

        float* mlp_act_dst = is_mx ? act_scratch_.data() : a.mlp_act.data();
        const size_t mlp_n = static_cast<size_t>(N) * ff;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (mlp_n >= 16384)
#endif
        for (size_t i = 0; i < mlp_n; ++i) {
            const float v_in = a.mlp_pre[i];
            mlp_act_dst[i] = 0.5f * v_in * (1.0f + std::erf(v_in * kInvSqrt2));
        }

        std::memcpy(next_x, a.x_mid.data(), static_cast<size_t>(N) * d * sizeof(float));
        linear_fwd_op(mlp_act_dst, is_mx ? &a.mlp_act_mx : nullptr, params_.data() + lo.mlp_proj, next_x, N, d, ff, true);
    }

    float* final_norm_dst = is_mx ? act_scratch_.data() : final_norm_.data();
    rmsnorm_fwd(final_in_.data(), params_.data() + layout_.final_norm, final_norm_dst, final_rstd_.data());
    linear_fwd_op(final_norm_dst, is_mx ? &final_norm_mx_ : nullptr, params_.data() + layout_.lm_head, logits_.data(), N, V, d, false);
}

float Model1MCpu::forward_backward(std::span<const uint32_t> x,
                                   std::span<const uint32_t> y,
                                   int batch_size,
                                   int seq_len,
                                   float grad_scale) {
    forward_internal(x, batch_size, seq_len);

    const int N = batch_size * seq_len;
    const int d = cfg_.d_model;
    const int ff = cfg_.d_ff;
    const int H = cfg_.n_heads;
    const int Dh = head_dim_;
    const int half = Dh / 2;
    const int V = cfg_.vocab_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    const bool is_mx = (cfg_.precision == CpuPrecision::MXFP6);

    // Cross-entropy forward + backward
    double loss_sum = 0.0;
    const float inv_n = 1.0f / static_cast<float>(N);
    const float ce_scale = inv_n * grad_scale;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : loss_sum) schedule(static) if (N >= 32)
#endif
    for (int n = 0; n < N; ++n) {
        const float* row = logits_.data() + static_cast<size_t>(n) * V;
        float* drow = dlogits_.data() + static_cast<size_t>(n) * V;
        const uint32_t target = y[static_cast<size_t>(n)];
        float max_l = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < V; ++j) {
            if (row[j] > max_l) {
                max_l = row[j];
            }
        }
        double sum_e = 0.0;
        for (int j = 0; j < V; ++j) {
            const float e = std::exp(row[j] - max_l);
            drow[j] = e;
            sum_e += static_cast<double>(e);
        }
        loss_sum += -(static_cast<double>(row[target] - max_l) - std::log(sum_e));
        const float inv_sum = static_cast<float>(1.0 / sum_e);
        for (int j = 0; j < V; ++j) {
            drow[j] = (drow[j] * inv_sum - (static_cast<uint32_t>(j) == target ? 1.0f : 0.0f)) * ce_scale;
        }
    }

    auto rmsnorm_bwd = [&](const float* dy, const float* in, const float* g, const float* rstd, float* dx_acc, float* dg_acc) {
        std::vector<float> dg_local(static_cast<size_t>(d), 0.0f);
#ifdef _OPENMP
#pragma omp parallel
        {
            std::vector<float> tls(static_cast<size_t>(d), 0.0f);
#pragma omp for schedule(static)
            for (int n = 0; n < N; ++n) {
                const float* dyn = dy + static_cast<size_t>(n) * d;
                const float* xn = in + static_cast<size_t>(n) * d;
                float* dxn = dx_acc + static_cast<size_t>(n) * d;
                const float r = rstd[n];
                float dot = 0.0f;
                for (int c = 0; c < d; ++c) {
                    dot += (dyn[c] * g[c]) * (xn[c] * r);
                }
                const float mean_dot = dot / static_cast<float>(d);
                for (int c = 0; c < d; ++c) {
                    const float u = xn[c] * r;
                    dxn[c] += r * (dyn[c] * g[c] - u * mean_dot);
                    tls[static_cast<size_t>(c)] += dyn[c] * u;
                }
            }
#pragma omp critical
            {
                for (int c = 0; c < d; ++c) {
                    dg_local[static_cast<size_t>(c)] += tls[static_cast<size_t>(c)];
                }
            }
        }
#else
        for (int n = 0; n < N; ++n) {
            const float* dyn = dy + static_cast<size_t>(n) * d;
            const float* xn = in + static_cast<size_t>(n) * d;
            float* dxn = dx_acc + static_cast<size_t>(n) * d;
            const float r = rstd[n];
            float dot = 0.0f;
            for (int c = 0; c < d; ++c) {
                dot += (dyn[c] * g[c]) * (xn[c] * r);
            }
            const float mean_dot = dot / static_cast<float>(d);
            for (int c = 0; c < d; ++c) {
                const float u = xn[c] * r;
                dxn[c] += r * (dyn[c] * g[c] - u * mean_dot);
                dg_local[static_cast<size_t>(c)] += dyn[c] * u;
            }
        }
#endif
        for (int c = 0; c < d; ++c) {
            dg_acc[c] += dg_local[static_cast<size_t>(c)];
        }
    };

    linear_bwd_op(dlogits_.data(),
                  final_norm_.data(),
                  is_mx ? &final_norm_mx_ : nullptr,
                  params_.data() + layout_.lm_head,
                  dnorm_.data(),
                  grads_.data() + layout_.lm_head,
                  N,
                  V,
                  d);

    std::fill(dx_.begin(), dx_.begin() + static_cast<std::ptrdiff_t>(N) * d, 0.0f);
    rmsnorm_bwd(dnorm_.data(),
                final_in_.data(),
                params_.data() + layout_.final_norm,
                final_rstd_.data(),
                dx_.data(),
                grads_.data() + layout_.final_norm);

    for (int l = cfg_.n_layers - 1; l >= 0; --l) {
        const auto& lo = layout_.layers[static_cast<size_t>(l)];
        const auto& a = acts_[static_cast<size_t>(l)];

        // MLP backward
        linear_bwd_op(dx_.data(),
                      a.mlp_act.data(),
                      is_mx ? &a.mlp_act_mx : nullptr,
                      params_.data() + lo.mlp_proj,
                      dmlp_.data(),
                      grads_.data() + lo.mlp_proj,
                      N,
                      d,
                      ff);

        const size_t mlp_n = static_cast<size_t>(N) * ff;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (mlp_n >= 16384)
#endif
        for (size_t i = 0; i < mlp_n; ++i) {
            const float v_in = a.mlp_pre[i];
            const float cdf = 0.5f * (1.0f + std::erf(v_in * kInvSqrt2));
            const float pdf = kInvSqrt2Pi * std::exp(-0.5f * v_in * v_in);
            dmlp_pre_[i] = dmlp_[i] * (cdf + v_in * pdf);
        }

        linear_bwd_op(dmlp_pre_.data(),
                      a.norm2.data(),
                      is_mx ? &a.norm2_mx : nullptr,
                      params_.data() + lo.mlp_fc,
                      dnorm_.data(),
                      grads_.data() + lo.mlp_fc,
                      N,
                      ff,
                      d);

        rmsnorm_bwd(dnorm_.data(),
                    a.x_mid.data(),
                    params_.data() + lo.mlp_norm,
                    a.rstd2.data(),
                    dx_.data(),
                    grads_.data() + lo.mlp_norm);

        // Attention backward
        linear_bwd_op(dx_.data(),
                      a.attn_out.data(),
                      is_mx ? &a.attn_out_mx : nullptr,
                      params_.data() + lo.attn_proj,
                      dx_tmp_.data(),
                      grads_.data() + lo.attn_proj,
                      N,
                      d,
                      d);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (batch_size * H >= 2)
#endif
        for (int b = 0; b < batch_size; ++b) {
            for (int h = 0; h < H; ++h) {
                const int bh = b * H + h;
                const float* q_bh = a.q.data() + static_cast<size_t>(bh) * seq_len * Dh;
                const float* k_bh = a.k.data() + static_cast<size_t>(bh) * seq_len * Dh;
                const float* v_bh = a.v.data() + static_cast<size_t>(bh) * seq_len * Dh;
                const float* p_bh = a.att_p.data() + static_cast<size_t>(bh) * seq_len * seq_len;
                float* ds_bh = att_ds_.data() + static_cast<size_t>(bh) * seq_len * seq_len;
                float* dq_bh = dq_.data() + static_cast<size_t>(bh) * seq_len * Dh;
                float* dk_bh = dk_.data() + static_cast<size_t>(bh) * seq_len * Dh;
                float* dv_bh = dv_.data() + static_cast<size_t>(bh) * seq_len * Dh;

                std::memset(dk_bh, 0, static_cast<size_t>(seq_len) * Dh * sizeof(float));
                std::memset(dv_bh, 0, static_cast<size_t>(seq_len) * Dh * sizeof(float));

                for (int t = 0; t < seq_len; ++t) {
                    const float* dout_t = dx_tmp_.data() + (static_cast<size_t>(b) * seq_len + t) * d + h * Dh;
                    const float* p_row = p_bh + static_cast<size_t>(t) * seq_len;
                    float* ds_row = ds_bh + static_cast<size_t>(t) * seq_len;

                    float dot_p_dp = 0.0f;
                    for (int j = 0; j <= t; ++j) {
                        const float* vj = v_bh + static_cast<size_t>(j) * Dh;
                        float dp = 0.0f;
                        for (int c = 0; c < Dh; ++c) {
                            dp += dout_t[c] * vj[c];
                        }
                        ds_row[j] = dp;
                        dot_p_dp += p_row[j] * dp;
                    }
                    float* dq_t = dq_bh + static_cast<size_t>(t) * Dh;
                    std::memset(dq_t, 0, static_cast<size_t>(Dh) * sizeof(float));
                    const float* q_t = q_bh + static_cast<size_t>(t) * Dh;
                    for (int j = 0; j <= t; ++j) {
                        const float ds_tj = p_row[j] * (ds_row[j] - dot_p_dp) * scale;
                        const float pj = p_row[j];
                        const float* kj = k_bh + static_cast<size_t>(j) * Dh;
                        float* dkj = dk_bh + static_cast<size_t>(j) * Dh;
                        float* dvj = dv_bh + static_cast<size_t>(j) * Dh;
                        for (int c = 0; c < Dh; ++c) {
                            dq_t[c] += ds_tj * kj[c];
                            dkj[c] += ds_tj * q_t[c];
                            dvj[c] += pj * dout_t[c];
                        }
                    }
                }
            }
        }

        // Inverse interleaved RoPE + merge dQ, dK, dV -> d_qkv
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (batch_size * H >= 4)
#endif
        for (int b = 0; b < batch_size; ++b) {
            for (int h = 0; h < H; ++h) {
                for (int s = 0; s < seq_len; ++s) {
                    float* dqkv_s = dqkv_.data() + (static_cast<size_t>(b) * seq_len + s) * (3 * d);
                    const size_t src = ((static_cast<size_t>(b) * H + h) * seq_len + s) * Dh;
                    for (int p = 0; p < half; ++p) {
                        const float cs = rope_cos_[static_cast<size_t>(s) * half + p];
                        const float sn = rope_sin_[static_cast<size_t>(s) * half + p];
                        const float dq0 = dq_[src + 2 * p];
                        const float dq1 = dq_[src + 2 * p + 1];
                        dqkv_s[h * Dh + 2 * p] = dq0 * cs + dq1 * sn;
                        dqkv_s[h * Dh + 2 * p + 1] = -dq0 * sn + dq1 * cs;

                        const float dk0 = dk_[src + 2 * p];
                        const float dk1 = dk_[src + 2 * p + 1];
                        dqkv_s[d + h * Dh + 2 * p] = dk0 * cs + dk1 * sn;
                        dqkv_s[d + h * Dh + 2 * p + 1] = -dk0 * sn + dk1 * cs;

                        dqkv_s[2 * d + h * Dh + 2 * p] = dv_[src + 2 * p];
                        dqkv_s[2 * d + h * Dh + 2 * p + 1] = dv_[src + 2 * p + 1];
                    }
                }
            }
        }

        linear_bwd_op(dqkv_.data(),
                      a.norm1.data(),
                      is_mx ? &a.norm1_mx : nullptr,
                      params_.data() + lo.qkv,
                      dnorm_.data(),
                      grads_.data() + lo.qkv,
                      N,
                      3 * d,
                      d);

        rmsnorm_bwd(dnorm_.data(),
                    a.x_in.data(),
                    params_.data() + lo.attn_norm,
                    a.rstd1.data(),
                    dx_.data(),
                    grads_.data() + lo.attn_norm);
    }

    // Embedding backward
    float* demb = grads_.data() + layout_.embed;
    for (int n = 0; n < N; ++n) {
        float* row = demb + static_cast<size_t>(x[static_cast<size_t>(n)]) * d;
        const float* dxn = dx_.data() + static_cast<size_t>(n) * d;
        for (int c = 0; c < d; ++c) {
            row[c] += dxn[c];
        }
    }

    return static_cast<float>(loss_sum * static_cast<double>(inv_n));
}

float Model1MCpu::eval_loss(std::span<const uint32_t> x,
                            std::span<const uint32_t> y,
                            int batch_size,
                            int seq_len) {
    forward_internal(x, batch_size, seq_len);
    const int N = batch_size * seq_len;
    const int V = cfg_.vocab_size;
    double loss_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : loss_sum) schedule(static) if (N >= 32)
#endif
    for (int n = 0; n < N; ++n) {
        const float* row = logits_.data() + static_cast<size_t>(n) * V;
        float max_l = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < V; ++j) {
            if (row[j] > max_l) {
                max_l = row[j];
            }
        }
        double sum_e = 0.0;
        for (int j = 0; j < V; ++j) {
            sum_e += std::exp(static_cast<double>(row[j] - max_l));
        }
        loss_sum += -(static_cast<double>(row[y[static_cast<size_t>(n)]] - max_l) - std::log(sum_e));
    }
    return static_cast<float>(loss_sum / static_cast<double>(N));
}

std::vector<float> Model1MCpu::forward_logits(std::span<const uint32_t> x, int batch_size, int seq_len) {
    forward_internal(x, batch_size, seq_len);
    const size_t count = static_cast<size_t>(batch_size) * seq_len * cfg_.vocab_size;
    return std::vector<float>(logits_.begin(), logits_.begin() + static_cast<std::ptrdiff_t>(count));
}

float Model1MCpu::adamw_step(float lr,
                             float weight_decay,
                             float grad_clip,
                             int step_1based,
                             float beta1,
                             float beta2,
                             float eps) {
    return adamw_update_cpu(params_, grads_, m_, v_, lr, weight_decay, grad_clip, step_1based, beta1, beta2, eps);
}

std::vector<uint32_t> Model1MCpu::sample(std::span<const uint32_t> prompt,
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
        forward_internal(std::span<const uint32_t>(tokens.data() + start, static_cast<size_t>(cur_len)), 1, cur_len);
        const float* last_row = logits_.data() + static_cast<size_t>(cur_len - 1) * V;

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
            probs[static_cast<size_t>(i)] =
                std::exp(static_cast<double>(last_row[idx[static_cast<size_t>(i)]] * inv_temp - max_l));
        }
        std::discrete_distribution<int> cat(probs.begin(), probs.end());
        tokens.push_back(static_cast<uint32_t>(idx[static_cast<size_t>(cat(rng))]));
    }
    return tokens;
}

void Model1MCpu::save_relic(const std::filesystem::path& path, uint64_t step) const {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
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
            throw std::runtime_error("failed to open relic temp file: " + tmp.string());
        }
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(params_.data()),
                  static_cast<std::streamsize>(params_.size() * sizeof(float)));
        if (!out) {
            throw std::runtime_error("failed to write relic: " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

uint64_t Model1MCpu::load_relic(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open relic: " + path.string());
    }
    Model1MRelicHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const Model1MRelicHeader expected{};
    if (!in || std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0 ||
        hdr.version != expected.version ||
        static_cast<int>(hdr.vocab_size) != cfg_.vocab_size ||
        static_cast<int>(hdr.d_model) != cfg_.d_model ||
        static_cast<int>(hdr.n_layers) != cfg_.n_layers ||
        static_cast<int>(hdr.n_heads) != cfg_.n_heads ||
        static_cast<int>(hdr.d_ff) != cfg_.d_ff) {
        throw std::runtime_error("axino-1m relic mismatch: " + path.string());
    }
    in.read(reinterpret_cast<char*>(params_.data()),
            static_cast<std::streamsize>(params_.size() * sizeof(float)));
    if (!in) {
        throw std::runtime_error("truncated relic: " + path.string());
    }
    return hdr.step;
}

void Model1MCpu::save_relic_mxfp6(const std::filesystem::path& path, uint64_t step) const {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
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
            out.write(reinterpret_cast<const char*>(params_.data() + off),
                      static_cast<std::streamsize>(count * sizeof(float)));
        };
        auto write_mxfp6 = [&](size_t off, size_t count) {
            std::vector<uint8_t> data, scales;
            mxfp6_pack_host(std::span<const float>(params_.data() + off, count), Fp6Format::E2M3, data, scales);
            out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            out.write(reinterpret_cast<const char*>(scales.data()), static_cast<std::streamsize>(scales.size()));
        };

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

uint64_t Model1MCpu::load_relic_mxfp6(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open mxfp6 relic: " + path.string());
    }
    Model1MMxFp6RelicHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const Model1MMxFp6RelicHeader expected{};
    if (!in || std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0 ||
        hdr.version != expected.version ||
        hdr.weight_format != expected.weight_format ||
        hdr.mx_block_size != expected.mx_block_size ||
        static_cast<int>(hdr.vocab_size) != cfg_.vocab_size ||
        static_cast<int>(hdr.d_model) != cfg_.d_model ||
        static_cast<int>(hdr.n_layers) != cfg_.n_layers ||
        static_cast<int>(hdr.n_heads) != cfg_.n_heads ||
        static_cast<int>(hdr.d_ff) != cfg_.d_ff) {
        throw std::runtime_error("mxfp6 relic mismatch: " + path.string());
    }
    const auto v = static_cast<size_t>(cfg_.vocab_size);
    const auto d = static_cast<size_t>(cfg_.d_model);
    const auto ff = static_cast<size_t>(cfg_.d_ff);

    auto read_fp32 = [&](size_t off, size_t count) {
        in.read(reinterpret_cast<char*>(params_.data() + off),
                static_cast<std::streamsize>(count * sizeof(float)));
    };
    auto read_mxfp6 = [&](size_t off, size_t count) {
        std::vector<uint8_t> data(mxfp6_data_bytes(count));
        std::vector<uint8_t> scales(mxfp6_num_blocks(count));
        in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        in.read(reinterpret_cast<char*>(scales.data()), static_cast<std::streamsize>(scales.size()));
        std::vector<float> unpacked;
        mxfp6_unpack_host(data, scales, count, Fp6Format::E2M3, unpacked);
        std::copy(unpacked.begin(), unpacked.end(), params_.begin() + static_cast<std::ptrdiff_t>(off));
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
    return hdr.step;
}

uint64_t Model1MCpu::load_relic_auto(const std::filesystem::path& path) {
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

void Model1MCpu::set_params(std::span<const float> p) {
    if (p.size() != layout_.total) {
        throw std::invalid_argument("params span length mismatch");
    }
    std::copy(p.begin(), p.end(), params_.begin());
}

}  // namespace axino::cpu
