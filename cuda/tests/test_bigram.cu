#include "cuda_check.cuh"
#include "model_bigram.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
    }
}

void test_init_loss_and_exact_cpu_parity() {
    constexpr int kV = 64;
    const std::vector<uint32_t> x = {0, 5, 5, 17, 63, 12, 5, 0, 31, 42};
    const std::vector<uint32_t> y = {5, 17, 63, 12, 0, 5, 17, 31, 42, 0};

    axino::ModelBigram model(kV, 64, 1337u);
    expect(model.parameter_count() == static_cast<size_t>(kV * kV), "param count mismatch");

    const std::vector<float> h_w = model.copy_weights_to_host();
    const float gpu_loss = model.forward_backward(x, y, true, 1.0f);
    const std::vector<float> gpu_g = model.copy_grads_to_host();

    // Check initial loss is near ln(V).
    const double expected_init = std::log(static_cast<double>(kV));
    expect(std::fabs(static_cast<double>(gpu_loss) - expected_init) < 0.15,
           "step-0 bigram loss should be near ln(vocab_size)");

    // Exact double-precision CPU reference for CE loss and every element of dL/dW.
    double cpu_loss = 0.0;
    std::vector<double> cpu_g(static_cast<size_t>(kV * kV), 0.0);
    const double inv_n = 1.0 / static_cast<double>(x.size());

    for (size_t i = 0; i < x.size(); ++i) {
        const size_t row = static_cast<size_t>(x[i]) * kV;
        double max_l = -1e300;
        for (int j = 0; j < kV; ++j) {
            max_l = std::max(max_l, static_cast<double>(h_w[row + j]));
        }
        double sum_exp = 0.0;
        for (int j = 0; j < kV; ++j) {
            sum_exp += std::exp(static_cast<double>(h_w[row + j]) - max_l);
        }
        cpu_loss += -(static_cast<double>(h_w[row + y[i]]) - max_l - std::log(sum_exp)) * inv_n;
        for (int j = 0; j < kV; ++j) {
            const double p = std::exp(static_cast<double>(h_w[row + j]) - max_l) / sum_exp;
            const double ind = (static_cast<uint32_t>(j) == y[i]) ? 1.0 : 0.0;
            cpu_g[row + j] += (p - ind) * inv_n;
        }
    }

    expect(std::fabs(static_cast<double>(gpu_loss) - cpu_loss) < 1e-5,
           "GPU bigram CE loss must match CPU reference");

    double max_grad_err = 0.0;
    for (size_t i = 0; i < cpu_g.size(); ++i) {
        max_grad_err = std::max(max_grad_err, std::fabs(static_cast<double>(gpu_g[i]) - cpu_g[i]));
    }
    expect(max_grad_err < 1e-5, "GPU bigram dL/dW must match CPU reference across all weights");
}

void test_bigram_converges_and_saves_relic() {
    const std::string text = "The universe is mostly dark matter. Axino runs fast on CUDA. ";
    std::vector<uint32_t> x;
    std::vector<uint32_t> y;
    for (int rep = 0; rep < 16; ++rep) {
        for (size_t i = 0; i + 1 < text.size(); ++i) {
            x.push_back(static_cast<uint8_t>(text[i]));
            y.push_back(static_cast<uint8_t>(text[i + 1]));
        }
    }

    // Compute exact Bayes-optimal bigram conditional entropy H(Y | X) for this corpus.
    std::vector<int> row_counts(256, 0);
    std::vector<int> pair_counts(256 * 256, 0);
    for (size_t i = 0; i < x.size(); ++i) {
        row_counts[x[i]] += 1;
        pair_counts[x[i] * 256 + y[i]] += 1;
    }
    double bayes_opt = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double p = static_cast<double>(pair_counts[x[i] * 256 + y[i]]) /
                         static_cast<double>(row_counts[x[i]]);
        bayes_opt += -std::log(p);
    }
    bayes_opt /= static_cast<double>(x.size());

    axino::ModelBigram model(256, static_cast<int>(x.size()), 42u);
    const float init_loss = model.eval_loss(x, y);
    float last_loss = init_loss;
    for (int step = 0; step < 200; ++step) {
        last_loss = model.forward_backward(x, y, true, 1.0f);
        (void)model.adamw_step(0.1f, 0.0f, 1.0f, step + 1);
    }
    expect(static_cast<double>(last_loss) < bayes_opt + 0.05 && last_loss < init_loss * 0.25f,
           "bigram model must converge to near Bayes-optimal conditional entropy");

    // Relic bit-exact roundtrip
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axino_bigram_test";
    std::filesystem::remove_all(tmp_dir);
    const auto relic = tmp_dir / "final.bin";
    model.save_relic(relic, 120);

    axino::ModelBigram reloaded(256, static_cast<int>(x.size()), 999u);
    const uint64_t step = reloaded.load_relic(relic);
    expect(step == 120, "reloaded bigram step mismatch");
    const float reloaded_loss = reloaded.eval_loss(x, y);
    expect(std::fabs(reloaded_loss - model.eval_loss(x, y)) < 1e-6f,
           "reloaded bigram relic must produce identical loss");

    const auto sample = reloaded.sample(static_cast<uint8_t>('T'), 16, 0.8f, 10, 7u);
    expect(sample.size() == 17, "haloscope sample length mismatch");
    std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main() {
    try {
        axino::print_device_banner(0);
        test_init_loss_and_exact_cpu_parity();
        test_bigram_converges_and_saves_relic();
        std::printf("ALL AXINO-BIGRAM CUDA TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
