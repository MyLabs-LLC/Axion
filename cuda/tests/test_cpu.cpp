#include "cpu_models.hpp"
#include "export_targets.hpp"
#include "infer_intel_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
    }
}

void test_cpu_1p() {
    axino::cpu::Model1PCpu model(8192, 0.02f);
    expect(axino::cpu::Model1PCpu::parameter_count() == 1, "CPU 1p param count must be 1");
    for (int step = 0; step < 120; ++step) {
        model.generate_synthetic_batch(3.14159f, 1337u, step);
        (void)model.train_step(0.25f, 10.0f);
    }
    expect(std::fabs(model.weight() - 3.14159f) < 1e-4f, "CPU 1p model must converge to target");
}

void test_cpu_bigram() {
    const std::string text = "Axino runs blazingly fast on both RTX 3090 GPU and local CPU! ";
    std::vector<uint32_t> x, y;
    for (int rep = 0; rep < 8; ++rep) {
        for (size_t i = 0; i + 1 < text.size(); ++i) {
            x.push_back(static_cast<uint8_t>(text[i]));
            y.push_back(static_cast<uint8_t>(text[i + 1]));
        }
    }
    axino::cpu::ModelBigramCpu model(256, 42u);
    const float init_loss = model.eval_loss(x, y);
    float last_loss = init_loss;
    for (int step = 0; step < 150; ++step) {
        last_loss = model.forward_backward(x, y, true, 1.0f);
        (void)model.adamw_step(0.1f, 0.0f, 1.0f, step + 1);
    }
    expect(last_loss < init_loss * 0.25f, "CPU bigram must converge sharply");
}

void test_cpu_1m_parity_and_mxfp6() {
    // 1. Exact 2,229,888 param count
    axino::cpu::Model1MCpuConfig default_cfg{};
    expect(default_cfg.total_params() == 2'229'888ull, "CPU axino-1m param count must match 2,229,888");

    // 2. Finite-difference gradient parity in FP32 across all layer families
    axino::cpu::Model1MCpuConfig tiny_fp32{
        .vocab_size = 24,
        .d_model = 16,
        .n_layers = 2,
        .n_heads = 2,
        .d_ff = 32,
        .seq_len = 8,
        .precision = axino::cpu::CpuPrecision::FP32,
    };
    const int B = 2, S = 6;
    const std::vector<uint32_t> x = {1, 5, 12, 3, 7, 20,  2, 19, 4, 11, 0, 8};
    const std::vector<uint32_t> y = {5, 12, 3, 7, 20, 4,  19, 4, 11, 0, 8, 15};

    axino::cpu::Model1MCpu m_fp32(tiny_fp32, B, 77u);
    const auto base_params = m_fp32.params();
    m_fp32.zero_grad();
    (void)m_fp32.forward_backward(x, y, B, S, 1.0f);
    const auto grads = m_fp32.grads();

    const auto& lo0 = m_fp32.layout().layers[0];
    const auto& lo1 = m_fp32.layout().layers[1];
    const std::vector<size_t> probes = {
        m_fp32.layout().embed + 1 * 16 + 3,
        lo0.attn_norm + 4,
        lo0.qkv + 2 * 16 + 5,
        lo0.attn_proj + 3 * 16 + 6,
        lo0.mlp_norm + 7,
        lo0.mlp_fc + 5 * 16 + 4,
        lo0.mlp_proj + 2 * 32 + 11,
        lo1.qkv + 4 * 16 + 8,
        m_fp32.layout().final_norm + 5,
        m_fp32.layout().lm_head + 5 * 16 + 2,
    };
    const float eps = 1e-3f;
    double max_err = 0.0;
    for (size_t idx : probes) {
        auto pp = base_params;
        auto pm = base_params;
        pp[idx] += eps;
        pm[idx] -= eps;
        m_fp32.set_params(pp);
        const float lp = m_fp32.eval_loss(x, y, B, S);
        m_fp32.set_params(pm);
        const float lm = m_fp32.eval_loss(x, y, B, S);
        const double num_g = static_cast<double>(lp - lm) / (2.0 * static_cast<double>(eps));
        max_err = std::max(max_err, std::fabs(static_cast<double>(grads[idx]) - num_g));
    }
    expect(max_err < 2e-3, "CPU Model1MCpu analytical gradients must match finite differences");

    // 3. MXFP6 convergence + packed AXINO6M relic (~5x smaller) + auto-load
    axino::cpu::Model1MCpuConfig tiny_mx{
        .vocab_size = 256,
        .d_model = 32,
        .n_layers = 2,
        .n_heads = 4,
        .d_ff = 64,
        .seq_len = 64,
        .precision = axino::cpu::CpuPrecision::MXFP6,
    };
    const std::string text = "Axino MXFP6 runs natively on CPU with OpenMP and AVX2 FMA!      ";
    const int seq = static_cast<int>(text.size() - 1);
    std::vector<uint32_t> tx(static_cast<size_t>(seq)), ty(static_cast<size_t>(seq));
    for (int i = 0; i < seq; ++i) {
        tx[static_cast<size_t>(i)] = static_cast<uint8_t>(text[static_cast<size_t>(i)]);
        ty[static_cast<size_t>(i)] = static_cast<uint8_t>(text[static_cast<size_t>(i + 1)]);
    }

    axino::cpu::Model1MCpu m_mx(tiny_mx, 1, 1337u);
    const float init_l = m_mx.eval_loss(tx, ty, 1, seq);
    float last_l = init_l;
    for (int step = 0; step < 120; ++step) {
        m_mx.zero_grad();
        last_l = m_mx.forward_backward(tx, ty, 1, seq, 1.0f);
        (void)m_mx.adamw_step(1e-2f, 0.0f, 1.0f, step + 1);
    }
    expect(last_l < 0.35f && last_l < init_l * 0.08f, "CPU MXFP6 transformer must converge cleanly");

    const auto tmp = std::filesystem::temp_directory_path() / "axino_cpu_test";
    std::filesystem::remove_all(tmp);
    const auto p32 = tmp / "final-fp32.bin";
    const auto p6 = tmp / "final-mxfp6.bin";
    m_mx.save_relic(p32, 120);
    m_mx.save_relic_mxfp6(p6, 120);
    const double ratio = static_cast<double>(std::filesystem::file_size(p32)) /
                         static_cast<double>(std::filesystem::file_size(p6));
    expect(ratio > 4.5, "CPU MXFP6 relic must be >4.5x smaller than FP32 relic");

    axino::cpu::Model1MCpu reloaded(tiny_mx, 1, 999u);
    expect(reloaded.load_relic_auto(p6) == 120, "load_relic_auto must detect AXINO6M");
    expect(reloaded.eval_loss(tx, ty, 1, seq) < 0.45f, "reloaded CPU MXFP6 relic must retain low loss");

    // Verify dedicated AVX2+FMA3 KV-cached Intel CPU engine matches full-sequence logits on AXINO6M.
    const auto exported = axino::export_three_target_relics(p6, tmp / "targets", "axino-cpu-tiny");
    axino::IntelCpuInferEngine intel_eng(exported.intel_cpu_path);
    const std::vector<uint32_t> probe_seq(tx.begin(), tx.begin() + 8);
    axino::cpu::Model1MCpuConfig fp32_ref_cfg = tiny_mx;
    fp32_ref_cfg.precision = axino::cpu::CpuPrecision::FP32;
    axino::cpu::Model1MCpu ref_cpu(fp32_ref_cfg, 1, 1u);
    expect(ref_cpu.load_relic_mxfp6(exported.intel_cpu_path) == 120, "ref_cpu reload mismatch");
    const auto full_ref = ref_cpu.forward_logits(probe_seq, 1, static_cast<int>(probe_seq.size()));
    double max_intel_err = 0.0;
    for (uint32_t pos = 0; pos < probe_seq.size(); ++pos) {
        const auto& kv_log = intel_eng.forward_token(probe_seq[pos], pos);
        const float* ref_row = full_ref.data() + static_cast<size_t>(pos) * tiny_mx.vocab_size;
        for (int v = 0; v < tiny_mx.vocab_size; ++v) {
            max_intel_err = std::max(max_intel_err, std::fabs(static_cast<double>(kv_log[v] - ref_row[v])));
        }
    }
    expect(max_intel_err < 1e-4, "Intel AVX2+FMA3 KV-cached MXFP6 engine must match reference logits");
    std::filesystem::remove_all(tmp);
}

}  // namespace

int main() {
    try {
        int threads = 1;
#ifdef _OPENMP
        threads = omp_get_max_threads();
#endif
        std::printf("Axino CPU test suite (OpenMP threads=%d)\n", threads);
        test_cpu_1p();
        test_cpu_bigram();
        test_cpu_1m_parity_and_mxfp6();
        std::printf("ALL AXINO CPU C++20 TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
