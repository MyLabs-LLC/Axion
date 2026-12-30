#pragma once

#include "fp6.cuh"
#include "relic.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino CPU track requires C++20");

namespace axino::cpu {

enum class CpuPrecision : uint8_t {
    FP32 = 0,
    MXFP6 = 1,
};

[[nodiscard]] inline CpuPrecision parse_cpu_precision(std::string_view s) {
    if (s == "fp32" || s == "f32") {
        return CpuPrecision::FP32;
    }
    if (s == "fp6" || s == "mxfp6") {
        return CpuPrecision::MXFP6;
    }
    throw std::invalid_argument("unsupported CPU precision (expected fp6 or fp32): " +
                                std::string(s));
}

[[nodiscard]] inline const char* cpu_precision_name(CpuPrecision p) {
    return (p == CpuPrecision::MXFP6) ? "mxfp6" : "fp32";
}

// ---------------------------------------------------------------------------
// Rung 0 (CPU): Model1PCpu — 1-parameter scalar model (AXINO1P compatible)
// ---------------------------------------------------------------------------
struct Step1PResult {
    float loss = 0.0f;
    float grad = 0.0f;
    float weight = 0.0f;
    double step_ms = 0.0;
};

class Model1PCpu {
  public:
    Model1PCpu(int n_samples, float init_weight);

    [[nodiscard]] static consteval int parameter_count() { return 1; }
    [[nodiscard]] float weight() const { return w_; }
    void set_weight(float w) { w_ = w; }

    void generate_synthetic_batch(float target_weight, uint32_t seed, int step);
    void upload_batch(std::span<const float> x, std::span<const float> y);
    void forward_backward(float* loss_out, float* grad_out) const;
    [[nodiscard]] Step1PResult train_step(float lr, float grad_clip);

  private:
    int n_samples_;
    float w_;
    std::vector<float> x_;
    std::vector<float> y_;
};

// ---------------------------------------------------------------------------
// Rung 1 (CPU): ModelBigramCpu — V x V next-token LM (AXINOBG compatible)
// ---------------------------------------------------------------------------
class ModelBigramCpu {
  public:
    ModelBigramCpu(int vocab_size, uint32_t seed = 1337);

    [[nodiscard]] int vocab_size() const { return vocab_size_; }
    [[nodiscard]] size_t parameter_count() const { return w_.size(); }

    [[nodiscard]] float forward_backward(std::span<const uint32_t> x,
                                         std::span<const uint32_t> y,
                                         bool zero_grad = true,
                                         float grad_scale = 1.0f);
    [[nodiscard]] float eval_loss(std::span<const uint32_t> x,
                                  std::span<const uint32_t> y) const;
    [[nodiscard]] float adamw_step(float lr,
                                   float weight_decay,
                                   float grad_clip,
                                   int step_1based,
                                   float beta1 = 0.9f,
                                   float beta2 = 0.95f,
                                   float eps = 1e-8f);
    [[nodiscard]] std::vector<uint32_t> sample(uint32_t start_token,
                                               int max_new_tokens,
                                               float temperature = 0.9f,
                                               int top_k = 40,
                                               uint32_t seed = 1337) const;

    void save_relic(const std::filesystem::path& path, uint64_t step) const;
    uint64_t load_relic(const std::filesystem::path& path);

    [[nodiscard]] const std::vector<float>& weights() const { return w_; }
    [[nodiscard]] const std::vector<float>& grads() const { return g_; }

  private:
    int vocab_size_;
    std::vector<float> w_;
    std::vector<float> g_;
    std::vector<float> m_;
    std::vector<float> v_;
};

// ---------------------------------------------------------------------------
// Rung 2 (CPU): Model1MCpu — Full Axion-1M Transformer (FP32 & OCP MXFP6)
// OpenMP multi-core + cache/register-tiled AVX2/FMA GEMMs.
// Binary-compatible with GPU AXINO1M and AXINO6M relics.
// ---------------------------------------------------------------------------
struct Model1MCpuConfig {
    int vocab_size = 4096;
    int d_model = 128;
    int n_layers = 6;
    int n_heads = 4;
    int d_ff = 512;
    int seq_len = 512;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-6f;
    CpuPrecision precision = CpuPrecision::MXFP6;

    [[nodiscard]] size_t per_layer_params() const {
        const auto d = static_cast<size_t>(d_model);
        const auto ff = static_cast<size_t>(d_ff);
        return 4 * d * d + 2 * d * ff + 2 * d;
    }

    [[nodiscard]] size_t total_params() const {
        const auto v = static_cast<size_t>(vocab_size);
        const auto d = static_cast<size_t>(d_model);
        return v * d + static_cast<size_t>(n_layers) * per_layer_params() + d + v * d;
    }
};

struct CpuLayerOffsets {
    size_t attn_norm = 0;
    size_t qkv = 0;
    size_t attn_proj = 0;
    size_t mlp_norm = 0;
    size_t mlp_fc = 0;
    size_t mlp_proj = 0;
};

struct CpuParamLayout {
    size_t embed = 0;
    std::vector<CpuLayerOffsets> layers;
    size_t final_norm = 0;
    size_t lm_head = 0;
    size_t total = 0;
};

[[nodiscard]] CpuParamLayout build_cpu_param_layout(const Model1MCpuConfig& cfg);

class Model1MCpu {
  public:
    Model1MCpu(const Model1MCpuConfig& cfg, int max_batch_size, uint32_t seed = 1337);

    [[nodiscard]] const Model1MCpuConfig& config() const { return cfg_; }
    [[nodiscard]] const CpuParamLayout& layout() const { return layout_; }
    [[nodiscard]] size_t parameter_count() const { return layout_.total; }
    [[nodiscard]] size_t activation_ram_bytes() const { return activation_ram_bytes_; }

    void zero_grad();

    [[nodiscard]] float forward_backward(std::span<const uint32_t> x,
                                         std::span<const uint32_t> y,
                                         int batch_size,
                                         int seq_len,
                                         float grad_scale = 1.0f);

    [[nodiscard]] float eval_loss(std::span<const uint32_t> x,
                                  std::span<const uint32_t> y,
                                  int batch_size,
                                  int seq_len);

    [[nodiscard]] std::vector<float> forward_logits(std::span<const uint32_t> x,
                                                    int batch_size,
                                                    int seq_len);

    [[nodiscard]] float adamw_step(float lr,
                                   float weight_decay,
                                   float grad_clip,
                                   int step_1based,
                                   float beta1 = 0.9f,
                                   float beta2 = 0.95f,
                                   float eps = 1e-8f);

    [[nodiscard]] std::vector<uint32_t> sample(std::span<const uint32_t> prompt,
                                               int max_new_tokens,
                                               float temperature = 0.9f,
                                               int top_k = 40,
                                               uint32_t seed = 1337);

    // Exact binary format compatibility with GPU Model1M relics (AXINO1M & AXINO6M).
    void save_relic(const std::filesystem::path& path, uint64_t step) const;
    uint64_t load_relic(const std::filesystem::path& path);
    void save_relic_mxfp6(const std::filesystem::path& path, uint64_t step) const;
    uint64_t load_relic_mxfp6(const std::filesystem::path& path);

    // Auto-detects AXINO1M (FP32) vs AXINO6M (MXFP6) magic header when loading a relic.
    uint64_t load_relic_auto(const std::filesystem::path& path);

    [[nodiscard]] const std::vector<float>& params() const { return params_; }
    [[nodiscard]] const std::vector<float>& grads() const { return grads_; }
    void set_params(std::span<const float> p);

  private:
    struct LayerActs {
        std::vector<float> x_in;
        std::vector<float> rstd1;
        std::vector<float> norm1;
        MxFp6HostBuffer norm1_mx;
        std::vector<float> q;
        std::vector<float> k;
        std::vector<float> v;
        std::vector<float> att_p;
        std::vector<float> attn_out;
        MxFp6HostBuffer attn_out_mx;
        std::vector<float> x_mid;
        std::vector<float> rstd2;
        std::vector<float> norm2;
        MxFp6HostBuffer norm2_mx;
        std::vector<float> mlp_pre;
        std::vector<float> mlp_act;
        MxFp6HostBuffer mlp_act_mx;
    };

    void forward_internal(std::span<const uint32_t> x, int batch_size, int seq_len);
    void linear_fwd_op(const float* X,
                       MxFp6HostBuffer* save_x_mx,
                       const float* W,
                       float* Y,
                       int M,
                       int N,
                       int K,
                       bool accumulate);
    void linear_bwd_op(const float* dY,
                       const float* X_fp32,
                       const MxFp6HostBuffer* X_mx,
                       const float* W,
                       float* dX,
                       float* dW,
                       int M,
                       int N,
                       int K);

    Model1MCpuConfig cfg_;
    CpuParamLayout layout_;
    int max_batch_size_;
    int head_dim_;
    uint32_t sr_rng_state_ = 1337u;
    size_t activation_ram_bytes_ = 0;

    std::vector<float> params_;
    std::vector<float> grads_;
    std::vector<float> m_;
    std::vector<float> v_;

    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;

    std::vector<LayerActs> acts_;
    std::vector<float> final_in_;
    std::vector<float> final_rstd_;
    std::vector<float> final_norm_;
    MxFp6HostBuffer final_norm_mx_;
    std::vector<float> logits_;

    // Shared forward/backward scratch buffers
    std::vector<float> qkv_scratch_;
    std::vector<float> act_scratch_;
    std::vector<float> q_a_scratch_;
    std::vector<float> q_b_scratch_;
    std::vector<float> q_c_scratch_;

    std::vector<float> dlogits_;
    std::vector<float> dx_;
    std::vector<float> dx_tmp_;
    std::vector<float> dnorm_;
    std::vector<float> dqkv_;
    std::vector<float> dq_;
    std::vector<float> dk_;
    std::vector<float> dv_;
    std::vector<float> att_ds_;
    std::vector<float> dmlp_;
    std::vector<float> dmlp_pre_;
};

}  // namespace axino::cpu
