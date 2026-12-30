#include "cuda_check.cuh"
#include "metrics.hpp"
#include "model_1p.cuh"
#include "relic.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
    }
}

void test_parameter_count_and_weight_roundtrip() {
    expect(axion_cuda::Model1P::parameter_count() == 1, "model must have exactly 1 parameter");
    axion_cuda::Model1P model(64, 0.25f);
    expect(std::fabs(model.weight() - 0.25f) == 0.0f, "initial weight must match");
    model.set_weight(-1.5f);
    expect(std::fabs(model.weight() - (-1.5f)) == 0.0f, "updated weight must match");
}

void test_gpu_forward_backward_matches_cpu_exact() {
    constexpr int kN = 1024;
    const float w = 0.75f;
    const float target_w = 2.5f;

    std::vector<float> h_x(kN);
    std::vector<float> h_y(kN);
    double ref_loss = 0.0;
    double ref_grad = 0.0;
    for (int i = 0; i < kN; ++i) {
        const float xi = -1.0f + 2.0f * (static_cast<float>(i) / static_cast<float>(kN - 1));
        const float yi = target_w * xi;
        h_x[i] = xi;
        h_y[i] = yi;
        const double err = static_cast<double>(w) * xi - yi;
        ref_loss += err * err;
        ref_grad += 2.0 * err * xi;
    }
    ref_loss /= static_cast<double>(kN);
    ref_grad /= static_cast<double>(kN);

    axion_cuda::Model1P model(kN, w);
    model.upload_batch(h_x, h_y);
    float gpu_loss = 0.0f;
    float gpu_grad = 0.0f;
    model.forward_backward(&gpu_loss, &gpu_grad);

    expect(std::fabs(static_cast<double>(gpu_loss) - ref_loss) < 1e-5,
           "GPU MSE loss must match CPU reference");
    expect(std::fabs(static_cast<double>(gpu_grad) - ref_grad) < 1e-5,
           "GPU dL/dw gradient must match CPU reference");
}

void test_training_converges_to_target_weight() {
    const float target_w = 3.14159f;
    axion_cuda::Model1P model(8192, 0.02f);
    for (int step = 0; step < 120; ++step) {
        model.generate_synthetic_batch(target_w, 1337u, step);
        (void)model.train_step(0.25f, 10.0f);
    }
    expect(std::fabs(model.weight() - target_w) < 1e-4f,
           "1-parameter model must converge to target_weight");
}

void test_relic_checkpoint_and_big_rip() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axion_cuda_test_1p";
    std::filesystem::remove_all(tmp_dir);

    const auto relic_path = tmp_dir / "relic-0-PQ.bin";
    axion_cuda::save_relic_1p(relic_path, 42, 1.234567f);
    const auto loaded = axion_cuda::load_relic_1p(relic_path);
    expect(loaded.step == 42, "loaded relic step mismatch");
    expect(loaded.param_count == 1, "loaded relic param_count mismatch");
    expect(loaded.weight == 1.234567f, "loaded relic weight must be bit-exact");

    axion_cuda::JsonlLogger logger(tmp_dir / "run", 3.0);
    bool caught_nan = false;
    try {
        logger.log(axion_cuda::StepMetrics{
            .optimizer_step = 1,
            .loss = std::numeric_limits<double>::quiet_NaN(),
        });
    } catch (const std::runtime_error&) {
        caught_nan = true;
    }
    expect(caught_nan, "Big Rip guard must reject NaN loss");

    std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main() {
    try {
        axion_cuda::print_device_banner(0);
        test_parameter_count_and_weight_roundtrip();
        test_gpu_forward_backward_matches_cpu_exact();
        test_training_converges_to_target_weight();
        test_relic_checkpoint_and_big_rip();
        std::printf("ALL CUDA 1P TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
