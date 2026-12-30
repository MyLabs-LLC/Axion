#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino CUDA track requires C++20");

namespace axino {

// Smallest true next-token language model (axino-bigram):
//   logits(x_t) = W[x_t, :]  where W has shape [vocab_size, vocab_size]
//   loss = mean CrossEntropy(logits(x_t), y_t)
// Trained on GPU with fused softmax+CE backward and AdamW.
class ModelBigram {
  public:
    ModelBigram(int vocab_size, int max_batch_tokens, uint32_t seed = 1337);
    ~ModelBigram();

    ModelBigram(const ModelBigram&) = delete;
    ModelBigram& operator=(const ModelBigram&) = delete;

    [[nodiscard]] int vocab_size() const { return vocab_size_; }
    [[nodiscard]] size_t parameter_count() const {
        return static_cast<size_t>(vocab_size_) * static_cast<size_t>(vocab_size_);
    }

    // Computes mean cross-entropy loss and accumulates dL/dW on GPU.
    [[nodiscard]] float forward_backward(std::span<const uint32_t> h_x,
                                         std::span<const uint32_t> h_y,
                                         bool zero_grad = true,
                                         float loss_scale = 1.0f);

    // Evaluates mean cross-entropy loss on GPU without modifying gradients or weights.
    [[nodiscard]] float eval_loss(std::span<const uint32_t> h_x,
                                  std::span<const uint32_t> h_y);

    // Applies global L2 gradient clipping and one AdamW step on GPU; returns pre-clip grad norm.
    [[nodiscard]] float adamw_step(float lr,
                                   float weight_decay,
                                   float grad_clip,
                                   int step_1based,
                                   float beta1 = 0.9f,
                                   float beta2 = 0.95f,
                                   float eps = 1e-8f);

    // Built-in haloscope: autoregressive sampling from learned bigram logits.
    [[nodiscard]] std::vector<uint32_t> sample(uint32_t start_token,
                                               int max_new_tokens,
                                               float temperature = 0.9f,
                                               int top_k = 40,
                                               uint32_t seed = 1337) const;

    // Atomic binary relic save/load (.tmp -> rename, AXINOBG magic header).
    void save_relic(const std::filesystem::path& path, uint64_t step) const;
    uint64_t load_relic(const std::filesystem::path& path);

    // Host transfer helpers for exact CPU-reference parity tests.
    [[nodiscard]] std::vector<float> copy_weights_to_host() const;
    [[nodiscard]] std::vector<float> copy_grads_to_host() const;
    void set_weights_from_host(std::span<const float> weights);

  private:
    int vocab_size_;
    int max_batch_tokens_;
    size_t n_params_;

    float* d_weight_ = nullptr;
    float* d_grad_ = nullptr;
    float* d_m_ = nullptr;
    float* d_v_ = nullptr;
    uint32_t* d_x_ = nullptr;
    uint32_t* d_y_ = nullptr;
    float* d_loss_ = nullptr;
    float* d_grad_norm_sq_ = nullptr;
};

}  // namespace axino
