#include "model_bigram.cuh"
#include "cuda_check.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace axino {

namespace {

constexpr int kBlockSize = 256;

struct BigramRelicHeader {
    char magic[8] = {'A', 'X', 'I', 'N', 'O', 'B', 'G', '\0'};
    uint32_t version = 1;
    uint32_t vocab_size = 0;
    uint64_t step = 0;
};

// One CUDA block per token position in the batch.
// Computes numerically stable softmax + cross-entropy loss and optionally accumulates dL/dW.
__global__ void bigram_fwd_bwd_kernel(const float* __restrict__ weight,
                                      float* __restrict__ grad,
                                      const uint32_t* __restrict__ x,
                                      const uint32_t* __restrict__ y,
                                      float* __restrict__ loss_out,
                                      int vocab_size,
                                      int n_tokens,
                                      float inv_n,
                                      float grad_scale,
                                      bool compute_grad) {
    const int pos = blockIdx.x;
    if (pos >= n_tokens) {
        return;
    }

    __shared__ float s_buf[kBlockSize];
    const int tid = threadIdx.x;
    const uint32_t row = x[pos];
    const uint32_t target = y[pos];
    const float* row_w = weight + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);

    // 1. Row max for numerical stability.
    float local_max = -INFINITY;
    for (int j = tid; j < vocab_size; j += kBlockSize) {
        const float v = row_w[j];
        if (v > local_max) {
            local_max = v;
        }
    }
    s_buf[tid] = local_max;
    __syncthreads();
    for (int offset = kBlockSize / 2; offset > 0; offset >>= 1) {
        if (tid < offset && s_buf[tid + offset] > s_buf[tid]) {
            s_buf[tid] = s_buf[tid + offset];
        }
        __syncthreads();
    }
    const float max_val = s_buf[0];
    __syncthreads();

    // 2. Partition function sum(exp(logit - max)).
    float local_sum = 0.0f;
    for (int j = tid; j < vocab_size; j += kBlockSize) {
        local_sum += expf(row_w[j] - max_val);
    }
    s_buf[tid] = local_sum;
    __syncthreads();
    for (int offset = kBlockSize / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_buf[tid] += s_buf[tid + offset];
        }
        __syncthreads();
    }
    const float sum_exp = s_buf[0];
    __syncthreads();
    const float inv_sum_exp = 1.0f / sum_exp;

    if (tid == 0) {
        const float nll = -(row_w[target] - max_val - logf(sum_exp));
        atomicAdd(loss_out, nll * inv_n);
    }

    // 3. Softmax cross-entropy gradient: dL/dW[row, j] += (p_j - 1_{j == target}) * inv_n * grad_scale.
    if (compute_grad) {
        float* row_g = grad + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
        const float scale = inv_n * grad_scale;
        for (int j = tid; j < vocab_size; j += kBlockSize) {
            const float p = expf(row_w[j] - max_val) * inv_sum_exp;
            const float target_ind = (static_cast<uint32_t>(j) == target) ? 1.0f : 0.0f;
            atomicAdd(&row_g[j], (p - target_ind) * scale);
        }
    }
}

__global__ void l2_norm_sq_kernel(const float* __restrict__ vec,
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
    for (int offset = kBlockSize / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_sum[tid] += s_sum[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_sum_sq, s_sum[0]);
    }
}

__global__ void adamw_step_kernel(float* __restrict__ w,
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
                                  float grad_clip_scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const float gi = g[i] * grad_clip_scale;
    const float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    const float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;

    const float m_hat = mi / bias_corr1;
    const float v_hat = vi / bias_corr2;
    float wi = w[i];
    wi -= lr * weight_decay * wi;
    wi -= lr * m_hat / (sqrtf(v_hat) + eps);
    w[i] = wi;
}

// Token IDs select W rows/columns; reject anything outside [0, vocab_size) before the kernel.
void check_bigram_tokens(std::span<const uint32_t> h_x, std::span<const uint32_t> h_y, int vocab_size) {
    const auto v = static_cast<uint32_t>(vocab_size);
    for (size_t i = 0; i < h_x.size(); ++i) {
        if (h_x[i] >= v || h_y[i] >= v) {
            throw std::invalid_argument("bigram token id at index " + std::to_string(i) + " (" +
                                        std::to_string(h_x[i]) + " -> " + std::to_string(h_y[i]) +
                                        ") is >= vocab_size " + std::to_string(vocab_size));
        }
    }
}

}  // namespace

ModelBigram::ModelBigram(int vocab_size, int max_batch_tokens, uint32_t seed)
    : vocab_size_(vocab_size),
      max_batch_tokens_(max_batch_tokens),
      n_params_(static_cast<size_t>(vocab_size) * static_cast<size_t>(vocab_size)) {
    if (vocab_size_ <= 1) {
        throw std::invalid_argument("vocab_size must be > 1");
    }
    if (max_batch_tokens_ <= 0) {
        throw std::invalid_argument("max_batch_tokens must be > 0");
    }

    const size_t param_bytes = n_params_ * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_weight_, param_bytes));
    CUDA_CHECK(cudaMalloc(&d_grad_, param_bytes));
    CUDA_CHECK(cudaMalloc(&d_m_, param_bytes));
    CUDA_CHECK(cudaMalloc(&d_v_, param_bytes));
    CUDA_CHECK(cudaMalloc(&d_x_, static_cast<size_t>(max_batch_tokens_) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_y_, static_cast<size_t>(max_batch_tokens_) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_loss_, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_norm_sq_, sizeof(float)));

    CUDA_CHECK(cudaMemset(d_grad_, 0, param_bytes));
    CUDA_CHECK(cudaMemset(d_m_, 0, param_bytes));
    CUDA_CHECK(cudaMemset(d_v_, 0, param_bytes));

    // Misalignment init: N(0, 0.02) so step-0 loss ~= ln(vocab_size).
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.02f);
    std::vector<float> h_w(n_params_);
    for (float& val : h_w) {
        val = dist(rng);
    }
    set_weights_from_host(h_w);
}

ModelBigram::~ModelBigram() {
    cudaFree(d_grad_norm_sq_);
    cudaFree(d_loss_);
    cudaFree(d_y_);
    cudaFree(d_x_);
    cudaFree(d_v_);
    cudaFree(d_m_);
    cudaFree(d_grad_);
    cudaFree(d_weight_);
}

float ModelBigram::forward_backward(std::span<const uint32_t> h_x,
                                    std::span<const uint32_t> h_y,
                                    bool zero_grad,
                                    float loss_scale) {
    if (h_x.size() != h_y.size() || h_x.empty() ||
        h_x.size() > static_cast<size_t>(max_batch_tokens_)) {
        throw std::invalid_argument("invalid batch size for ModelBigram::forward_backward");
    }
    check_bigram_tokens(h_x, h_y, vocab_size_);
    const int n_tokens = static_cast<int>(h_x.size());
    CUDA_CHECK(cudaMemcpy(d_x_, h_x.data(), h_x.size_bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_, h_y.data(), h_y.size_bytes(), cudaMemcpyHostToDevice));

    if (zero_grad) {
        CUDA_CHECK(cudaMemset(d_grad_, 0, n_params_ * sizeof(float)));
    }
    CUDA_CHECK(cudaMemset(d_loss_, 0, sizeof(float)));

    const float inv_n = 1.0f / static_cast<float>(n_tokens);
    bigram_fwd_bwd_kernel<<<n_tokens, kBlockSize>>>(
        d_weight_, d_grad_, d_x_, d_y_, d_loss_, vocab_size_, n_tokens, inv_n, loss_scale, true);
    CUDA_CHECK(cudaGetLastError());

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_loss, d_loss_, sizeof(float), cudaMemcpyDeviceToHost));
    return h_loss;
}

float ModelBigram::eval_loss(std::span<const uint32_t> h_x, std::span<const uint32_t> h_y) {
    if (h_x.size() != h_y.size() || h_x.empty() ||
        h_x.size() > static_cast<size_t>(max_batch_tokens_)) {
        throw std::invalid_argument("invalid batch size for ModelBigram::eval_loss");
    }
    check_bigram_tokens(h_x, h_y, vocab_size_);
    const int n_tokens = static_cast<int>(h_x.size());
    CUDA_CHECK(cudaMemcpy(d_x_, h_x.data(), h_x.size_bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_, h_y.data(), h_y.size_bytes(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_loss_, 0, sizeof(float)));

    const float inv_n = 1.0f / static_cast<float>(n_tokens);
    bigram_fwd_bwd_kernel<<<n_tokens, kBlockSize>>>(
        d_weight_, nullptr, d_x_, d_y_, d_loss_, vocab_size_, n_tokens, inv_n, 1.0f, false);
    CUDA_CHECK(cudaGetLastError());

    float h_loss = 0.0f;
    CUDA_CHECK(cudaMemcpy(&h_loss, d_loss_, sizeof(float), cudaMemcpyDeviceToHost));
    return h_loss;
}

float ModelBigram::adamw_step(float lr,
                              float weight_decay,
                              float grad_clip,
                              int step_1based,
                              float beta1,
                              float beta2,
                              float eps) {
    CUDA_CHECK(cudaMemset(d_grad_norm_sq_, 0, sizeof(float)));
    const int norm_blocks =
        static_cast<int>(std::min<size_t>((n_params_ + kBlockSize - 1) / kBlockSize, 1024));
    l2_norm_sq_kernel<<<norm_blocks, kBlockSize>>>(d_grad_, d_grad_norm_sq_, n_params_);
    CUDA_CHECK(cudaGetLastError());

    float norm_sq = 0.0f;
    CUDA_CHECK(cudaMemcpy(&norm_sq, d_grad_norm_sq_, sizeof(float), cudaMemcpyDeviceToHost));
    const float grad_norm = std::sqrt(norm_sq);

    float clip_scale = 1.0f;
    if (grad_clip > 0.0f && grad_norm > grad_clip) {
        clip_scale = grad_clip / (grad_norm + 1e-6f);
    }

    const float bias_corr1 = 1.0f - std::pow(beta1, static_cast<float>(step_1based));
    const float bias_corr2 = 1.0f - std::pow(beta2, static_cast<float>(step_1based));
    const int upd_blocks = static_cast<int>((n_params_ + kBlockSize - 1) / kBlockSize);
    adamw_step_kernel<<<upd_blocks, kBlockSize>>>(d_weight_,
                                                  d_grad_,
                                                  d_m_,
                                                  d_v_,
                                                  n_params_,
                                                  lr,
                                                  weight_decay,
                                                  beta1,
                                                  beta2,
                                                  eps,
                                                  bias_corr1,
                                                  bias_corr2,
                                                  clip_scale);
    CUDA_CHECK(cudaGetLastError());
    return grad_norm;
}

std::vector<uint32_t> ModelBigram::sample(uint32_t start_token,
                                          int max_new_tokens,
                                          float temperature,
                                          int top_k,
                                          uint32_t seed) const {
    const std::vector<float> h_w = copy_weights_to_host();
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
        const float* row = h_w.data() + static_cast<size_t>(cur) * static_cast<size_t>(vocab_size_);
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

void ModelBigram::save_relic(const std::filesystem::path& path, uint64_t step) const {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const std::vector<float> h_w = copy_weights_to_host();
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
        out.write(reinterpret_cast<const char*>(h_w.data()),
                  static_cast<std::streamsize>(h_w.size() * sizeof(float)));
        if (!out) {
            throw std::runtime_error("failed to write bigram relic: " + tmp.string());
        }
    }
    std::filesystem::rename(tmp, path);
}

uint64_t ModelBigram::load_relic(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open bigram relic: " + path.string());
    }
    BigramRelicHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    const BigramRelicHeader expected{};
    if (!in || std::memcmp(hdr.magic, expected.magic, sizeof(expected.magic)) != 0) {
        throw std::runtime_error("invalid bigram relic magic: " + path.string());
    }
    if (hdr.version != expected.version || static_cast<int>(hdr.vocab_size) != vocab_size_) {
        throw std::runtime_error("bigram relic vocab/version mismatch: " + path.string());
    }
    std::vector<float> h_w(n_params_);
    in.read(reinterpret_cast<char*>(h_w.data()),
            static_cast<std::streamsize>(h_w.size() * sizeof(float)));
    if (!in) {
        throw std::runtime_error("truncated bigram relic weights: " + path.string());
    }
    set_weights_from_host(h_w);
    return hdr.step;
}

std::vector<float> ModelBigram::copy_weights_to_host() const {
    std::vector<float> h_w(n_params_);
    CUDA_CHECK(cudaMemcpy(h_w.data(), d_weight_, n_params_ * sizeof(float), cudaMemcpyDeviceToHost));
    return h_w;
}

std::vector<float> ModelBigram::copy_grads_to_host() const {
    std::vector<float> h_g(n_params_);
    CUDA_CHECK(cudaMemcpy(h_g.data(), d_grad_, n_params_ * sizeof(float), cudaMemcpyDeviceToHost));
    return h_g;
}

void ModelBigram::set_weights_from_host(std::span<const float> weights) {
    if (weights.size() != n_params_) {
        throw std::invalid_argument("weight span size mismatch");
    }
    CUDA_CHECK(cudaMemcpy(d_weight_, weights.data(), weights.size_bytes(), cudaMemcpyHostToDevice));
}

}  // namespace axino
