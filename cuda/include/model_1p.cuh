#pragma once

#include <cstdint>
#include <span>

static_assert(__cplusplus >= 202002L, "Axino CUDA track requires C++20");

namespace axino {

struct StepResult {
    float loss = 0.0f;
    float grad = 0.0f;
    float weight = 0.0f;
    float step_ms = 0.0f;
};

// Minimal 1-parameter GPU model (axino-1p): y_hat = w * x, trained with MSE loss.
// All parameters, activations/data, loss reduction, backward gradient,
// and optimizer updates execute on the CUDA device.
class Model1P {
  public:
    Model1P(int n_samples, float init_weight);
    ~Model1P();

    Model1P(const Model1P&) = delete;
    Model1P& operator=(const Model1P&) = delete;

    [[nodiscard]] static consteval int parameter_count() { return 1; }

    // Populates deterministic synthetic (x, y = target_weight * x) pairs on GPU.
    void generate_synthetic_batch(float target_weight, uint32_t seed, int step);

    // Uploads caller-provided host (x, y) spans to GPU (used for exact parity tests).
    void upload_batch(std::span<const float> h_x, std::span<const float> h_y);

    // Computes mean MSE loss and dL/dw on GPU without mutating weight.
    void forward_backward(float* h_loss_out, float* h_grad_out);

    // Runs forward + backward + clipped SGD update on GPU and returns step stats.
    [[nodiscard]] StepResult train_step(float lr, float grad_clip);

    [[nodiscard]] float weight() const;
    void set_weight(float w);

  private:
    int n_samples_;
    float* d_weight_ = nullptr;
    float* d_grad_ = nullptr;
    float* d_loss_ = nullptr;
    float* d_x_ = nullptr;
    float* d_y_ = nullptr;
};

}  // namespace axino
