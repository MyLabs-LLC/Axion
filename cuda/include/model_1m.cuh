#pragma once

#include "fp6.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino CUDA track requires C++20");

namespace axino {

// Attention (QK^T, softmax, PV and their gradients) runs in fused FP32 kernels in every mode.
enum class Precision : uint8_t {
    FP32 = 0,   // Reference FP32 cuBLAS GEMMs & FP32 activations
    BF16 = 1,   // Ampere BF16 Tensor Core GEMMs
    MXFP6 = 2,  // OCP MXFP6 (E2M3 weights, E3M2 acts/grads + E8M0 block-32) + BF16 Tensor Cores
};

// Fused attention kernels keep one query/key row per lane and up to 4 channels per lane.
inline constexpr int kMaxHeadDim = 128;

[[nodiscard]] inline Precision parse_precision(std::string_view s) {
    if (s == "fp32" || s == "f32") {
        return Precision::FP32;
    }
    if (s == "bf16") {
        return Precision::BF16;
    }
    if (s == "fp6" || s == "mxfp6") {
        return Precision::MXFP6;
    }
    throw std::invalid_argument("unsupported precision (expected fp6, bf16, or fp32): " +
                                std::string(s));
}

[[nodiscard]] inline const char* precision_name(Precision p) {
    switch (p) {
        case Precision::FP32:
            return "fp32";
        case Precision::BF16:
            return "bf16";
        case Precision::MXFP6:
            return "mxfp6";
    }
    return "unknown";
}

// Architecture matching configs/axion_1m.yaml & src/axion/model.py:
//   Pre-norm RMSNorm (eps=1e-6), interleaved even/odd RoPE, fused-QKV standard MHA,
//   2-layer bias-free exact-erf GELU MLP, untied embed & lm_head, misalignment_init.
struct Model1MConfig {
    int vocab_size = 4096;
    int d_model = 128;
    int n_layers = 6;
    int n_heads = 4;
    int d_ff = 512;
    int seq_len = 512;
    float rope_theta = 10000.0f;
    float rms_eps = 1e-6f;
    Precision precision = Precision::FP32;

    [[nodiscard]] size_t per_layer_params() const {
        const auto d = static_cast<size_t>(d_model);
        const auto ff = static_cast<size_t>(d_ff);
        // attn_norm(d) + qkv(3d*d) + attn_proj(d*d) + mlp_norm(d) + mlp_fc(ff*d) + mlp_proj(d*ff)
        return 4 * d * d + 2 * d * ff + 2 * d;
    }

    [[nodiscard]] size_t total_params() const {
        const auto v = static_cast<size_t>(vocab_size);
        const auto d = static_cast<size_t>(d_model);
        return v * d + static_cast<size_t>(n_layers) * per_layer_params() + d + v * d;
    }
};

struct LayerParamOffsets {
    size_t attn_norm = 0;  // [d]
    size_t qkv = 0;        // [3d, d]
    size_t attn_proj = 0;  // [d, d]
    size_t mlp_norm = 0;   // [d]
    size_t mlp_fc = 0;     // [d_ff, d]
    size_t mlp_proj = 0;   // [d, d_ff]
};

struct ParamLayout {
    size_t embed = 0;       // [V, d]
    std::vector<LayerParamOffsets> layers;
    size_t final_norm = 0;  // [d]
    size_t lm_head = 0;     // [V, d]
    size_t total = 0;
};

[[nodiscard]] ParamLayout build_param_layout(const Model1MConfig& cfg);

// Training position stored in a resumable checkpoint alongside params, AdamW m/v and the
// stochastic-rounding RNG. Trainers validate the batch fields before resuming.
struct CheckpointMeta {
    uint64_t step = 0;           // completed optimizer steps (index of the next step to run)
    uint64_t skipped_steps = 0;  // updates skipped because of non-finite loss/gradients
    uint32_t total_steps = 0;    // --steps of the run (drives the LR schedule)
    uint32_t micro_batch = 0;
    uint32_t n_microbatches = 0;
    uint32_t data_seed = 0;
};

// Pure C++20 + CUDA (+ cuBLAS Tensor Cores) decoder-only Transformer matching AxionModel.
// Supports FP32 reference, BF16 Tensor Core, and OCP MXFP6 (E2M3/E3M2 + E8M0) training.
class Model1M {
  public:
    Model1M(const Model1MConfig& cfg, int max_batch_size, uint32_t seed = 1337);
    ~Model1M();

    Model1M(const Model1M&) = delete;
    Model1M& operator=(const Model1M&) = delete;

    [[nodiscard]] const Model1MConfig& config() const { return cfg_; }
    [[nodiscard]] const ParamLayout& layout() const { return layout_; }
    [[nodiscard]] size_t parameter_count() const { return layout_.total; }
    [[nodiscard]] size_t activation_vram_bytes() const { return activation_vram_bytes_; }
    [[nodiscard]] size_t total_vram_bytes() const { return total_vram_bytes_; }

    void zero_grad();

    // Forward + backward over a [B, S] batch (B <= max_batch_size, S <= cfg.seq_len).
    // Accumulates gradients scaled by `grad_scale` (use 1.0f / n_microbatches for grad accum).
    // Returns unscaled mean cross-entropy loss over B * S tokens.
    [[nodiscard]] float forward_backward(std::span<const uint32_t> h_x,
                                         std::span<const uint32_t> h_y,
                                         int batch_size,
                                         int seq_len,
                                         float grad_scale = 1.0f);

    // Forward-only cross-entropy evaluation (does not touch gradients).
    [[nodiscard]] float eval_loss(std::span<const uint32_t> h_x,
                                  std::span<const uint32_t> h_y,
                                  int batch_size,
                                  int seq_len);

    // Forward-only returning host logits [B * S * V] (used for parity tests & sampling).
    [[nodiscard]] std::vector<float> forward_logits(std::span<const uint32_t> h_x,
                                                    int batch_size,
                                                    int seq_len);

    // Global L2 norm of the accumulated gradients (may be NaN/Inf).
    [[nodiscard]] float compute_grad_norm();

    // Global L2 gradient clip + AdamW update using a norm from compute_grad_norm().
    // Returns false and leaves params, m and v untouched when grad_norm is not finite.
    bool apply_adamw(float grad_norm,
                     float lr,
                     float weight_decay,
                     float grad_clip,
                     int step_1based,
                     float beta1 = 0.9f,
                     float beta2 = 0.95f,
                     float eps = 1e-8f);

    // compute_grad_norm() + apply_adamw(); returns the pre-clip global grad norm.
    float adamw_step(float lr,
                     float weight_decay,
                     float grad_clip,
                     int step_1based,
                     float beta1 = 0.9f,
                     float beta2 = 0.95f,
                     float eps = 1e-8f);

    // Built-in haloscope: autoregressive temperature + top-k sampling.
    [[nodiscard]] std::vector<uint32_t> sample(std::span<const uint32_t> prompt,
                                               int max_new_tokens,
                                               float temperature = 0.9f,
                                               int top_k = 40,
                                               uint32_t seed = 1337);

    // Atomic binary FP32 relic save/load (.tmp -> rename, AXINO1M magic header).
    void save_relic(const std::filesystem::path& path, uint64_t step) const;
    uint64_t load_relic(const std::filesystem::path& path);

    // Atomic bit-packed OCP MXFP6 (E2M3) relic save/load (AXINO6M magic header, ~5x smaller).
    void save_relic_mxfp6(const std::filesystem::path& path, uint64_t step) const;
    uint64_t load_relic_mxfp6(const std::filesystem::path& path);
    uint64_t load_relic_auto(const std::filesystem::path& path);

    // Durable resumable checkpoint (AXINOCK): FP32 params + AdamW m/v + SR RNG + CheckpointMeta.
    // Written to `path.tmp`, fsynced, then renamed. Loading requires the same architecture,
    // seq_len and precision.
    void save_checkpoint(const std::filesystem::path& path, const CheckpointMeta& meta) const;
    CheckpointMeta load_checkpoint(const std::filesystem::path& path);

    [[nodiscard]] std::vector<float> copy_params_to_host() const;
    [[nodiscard]] std::vector<float> copy_grads_to_host() const;
    [[nodiscard]] std::vector<float> copy_adam_m_to_host() const;
    [[nodiscard]] std::vector<float> copy_adam_v_to_host() const;
    void set_params_from_host(std::span<const float> params);

  private:
    struct LayerActs {
        float* x_in = nullptr;            // [N, d]
        float* rstd1 = nullptr;           // [N]
        float* norm1 = nullptr;           // [N, d] (FP32/BF16 modes)
        MxFp6DeviceBuffer norm1_mx{};     // [N, d] packed MXFP6 E3M2 (MXFP6 mode)
        float* q = nullptr;               // [B, H, S, Dh]
        float* k = nullptr;               // [B, H, S, Dh]
        float* v = nullptr;               // [B, H, S, Dh]
        float* lse = nullptr;             // [B, H, S] softmax log-sum-exp (attention is recomputed in backward)
        float* attn_out = nullptr;        // [N, d] (FP32/BF16 modes)
        MxFp6DeviceBuffer attn_out_mx{};  // [N, d] packed MXFP6 E3M2 (MXFP6 mode)
        __nv_bfloat16* attn_o_bf16 = nullptr;  // [N, d] attention output for dO·O in backward (MXFP6 mode)
        float* x_mid = nullptr;           // [N, d]
        float* rstd2 = nullptr;           // [N]
        float* norm2 = nullptr;           // [N, d] (FP32/BF16 modes)
        MxFp6DeviceBuffer norm2_mx{};     // [N, d] packed MXFP6 E3M2 (MXFP6 mode)
        float* mlp_pre = nullptr;         // [N, d_ff]
        float* mlp_act = nullptr;         // [N, d_ff] (FP32/BF16 modes)
        MxFp6DeviceBuffer mlp_act_mx{};   // [N, d_ff] packed MXFP6 E3M2 (MXFP6 mode)
    };

    void forward_internal(std::span<const uint32_t> h_x, int batch_size, int seq_len);
    void linear_fwd_op(const float* X,
                       MxFp6DeviceBuffer* save_x_mx,
                       const float* W,
                       float* Y,
                       int M,
                       int N,
                       int K,
                       float beta = 0.0f);
    void linear_bwd_op(const float* dY,
                       const float* X_fp32,
                       const MxFp6DeviceBuffer* X_mx,
                       const float* W,
                       float* dX,
                       float* dW,
                       int M,
                       int N,
                       int K,
                       float beta_dx = 0.0f);

    Model1MConfig cfg_;
    ParamLayout layout_;
    int max_batch_size_;
    int head_dim_;
    uint32_t sr_rng_state_ = 1337u;
    size_t activation_vram_bytes_ = 0;
    size_t total_vram_bytes_ = 0;

    cublasHandle_t cublas_ = nullptr;

    // Flat FP32 master parameter + gradient + AdamW buffers
    float* d_params_ = nullptr;
    float* d_grads_ = nullptr;
    float* d_m_ = nullptr;
    float* d_v_ = nullptr;

    // Precomputed RoPE tables [seq_len, head_dim / 2]
    float* d_rope_cos_ = nullptr;
    float* d_rope_sin_ = nullptr;

    // Input/target token IDs + scalar outputs
    uint32_t* d_x_ = nullptr;
    uint32_t* d_y_ = nullptr;
    float* d_loss_ = nullptr;
    float* d_grad_norm_sq_ = nullptr;

    // Per-layer forward activations (compact MXFP6 + BF16 in MXFP6 mode)
    std::vector<LayerActs> acts_;

    // Final norm & logits + shared forward/backward scratch buffers
    float* d_final_in_ = nullptr;       // [N, d]
    float* d_final_rstd_ = nullptr;     // [N]
    float* d_final_norm_ = nullptr;     // [N, d] (FP32/BF16 modes)
    MxFp6DeviceBuffer final_norm_mx_{}; // [N, d] packed MXFP6 E3M2 (MXFP6 mode)
    float* d_logits_ = nullptr;         // [N, V]

    float* d_qkv_scratch_ = nullptr;    // [N, 3d] shared across all layers!
    float* d_act_scratch_ = nullptr;    // [N, max(d, d_ff)] temporary FP32 before MXFP6 pack

    // BF16 Tensor Core GEMM operand scratch buffers (used in BF16 & MXFP6 modes)
    __nv_bfloat16* d_bf16_a_ = nullptr;
    __nv_bfloat16* d_bf16_b_ = nullptr;
    __nv_bfloat16* d_bf16_c_ = nullptr;

    float* d_dlogits_ = nullptr;      // [N, V]
    float* d_dx_ = nullptr;           // [N, d]
    float* d_dx_tmp_ = nullptr;       // [N, d]
    float* d_dnorm_ = nullptr;        // [N, d]
    float* d_dqkv_ = nullptr;         // [N, 3d]
    float* d_dq_ = nullptr;           // [B, H, S, Dh]
    float* d_dk_ = nullptr;           // [B, H, S, Dh]
    float* d_dv_ = nullptr;           // [B, H, S, Dh]
    float* d_attn_dvec_ = nullptr;    // [B, H, S] rowwise dO·O for the attention backward
    float* d_dmlp_ = nullptr;         // [N, d_ff]
    float* d_dmlp_pre_ = nullptr;     // [N, d_ff]
};

}  // namespace axino
