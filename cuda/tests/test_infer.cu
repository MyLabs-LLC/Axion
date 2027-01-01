#include "export_targets.hpp"
#include "infer_cuda.cuh"
#include "infer_intel_cpu.hpp"
#include "model_1m.cuh"

#include <algorithm>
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

void test_three_target_export_and_kv_cache_parity() {
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path() / "axino_three_target_infer_test";
    std::filesystem::remove_all(tmp);

    axino::Model1MConfig cfg{
        .vocab_size = 64,
        .d_model = 64,
        .n_layers = 2,
        .n_heads = 4,
        .d_ff = 128,
        .seq_len = 16,
        .rope_theta = 10000.0f,
        .rms_eps = 1e-6f,
        .precision = axino::Precision::FP32,
    };

    // 1. Train/init a model, save AXINO6M relic, and export all 3 target artifacts.
    axino::Model1M ref_model(cfg, 1, 2026u);
    const auto base_relic = tmp / "final-mxfp6.bin";
    ref_model.save_relic_mxfp6(base_relic, 77);
    const auto exported = axino::export_three_target_relics(base_relic, tmp / "targets", "axino-tiny");

    expect(std::filesystem::exists(exported.cuda_path), "CUDA target relic missing");
    expect(std::filesystem::exists(exported.apple_path), "Apple Silicon target relic missing");
    expect(std::filesystem::exists(exported.intel_cpu_path), "Intel Linux CPU target relic missing");

    // Reload unpacked MXFP6 weights into FP32 reference Model1M to get ground-truth full-sequence logits.
    expect(ref_model.load_relic_mxfp6(exported.cuda_path) == 77, "ref reload step mismatch");

    // 2. Instantiate both specialized KV-cached MXFP6 inference engines.
    axino::CudaInferEngine cuda_eng(exported.cuda_path);
    axino::IntelCpuInferEngine intel_eng(exported.intel_cpu_path);

    expect(cuda_eng.header().target_id == static_cast<uint8_t>(axino::InferTarget::Cuda),
           "CUDA target_id tag mismatch");
    expect(intel_eng.header().target_id == static_cast<uint8_t>(axino::InferTarget::IntelLinuxCpu),
           "Intel CPU target_id tag mismatch");

    // Also inspect Apple Silicon target_id tag directly.
    {
        std::ifstream in(exported.apple_path, std::ios::binary);
        axino::Axino6MHeader ahdr{};
        in.read(reinterpret_cast<char*>(&ahdr), sizeof(ahdr));
        expect(ahdr.target_id == static_cast<uint8_t>(axino::InferTarget::AppleSilicon),
               "Apple Silicon target_id tag mismatch");
    }

    // 3. Compare logits at EVERY sequence position (pos = 0..9):
    //    CUDA KV-cached MXFP6 vs Intel AVX2+FMA KV-cached MXFP6 vs Full-Sequence FP32 Reference!
    const std::vector<uint32_t> seq = {3, 17, 42, 0, 63, 12, 29, 8, 55, 1};
    const auto full_logits = ref_model.forward_logits(seq, 1, static_cast<int>(seq.size()));

    double max_cuda_vs_ref = 0.0;
    double max_intel_vs_ref = 0.0;
    double max_cuda_vs_intel = 0.0;

    for (uint32_t pos = 0; pos < seq.size(); ++pos) {
        const auto& c_log = cuda_eng.forward_token(seq[pos], pos);
        const auto& i_log = intel_eng.forward_token(seq[pos], pos);
        const float* ref_row = full_logits.data() + static_cast<size_t>(pos) * cfg.vocab_size;

        for (int v = 0; v < cfg.vocab_size; ++v) {
            max_cuda_vs_ref = std::max(max_cuda_vs_ref, std::fabs(static_cast<double>(c_log[v] - ref_row[v])));
            max_intel_vs_ref = std::max(max_intel_vs_ref, std::fabs(static_cast<double>(i_log[v] - ref_row[v])));
            max_cuda_vs_intel = std::max(max_cuda_vs_intel, std::fabs(static_cast<double>(c_log[v] - i_log[v])));
        }
    }

    std::printf("  [parity] max logit err: cuda_vs_ref=%.2e intel_vs_ref=%.2e cuda_vs_intel=%.2e\n",
                max_cuda_vs_ref, max_intel_vs_ref, max_cuda_vs_intel);
    expect(max_cuda_vs_ref < 1e-4, "CUDA KV-cached MXFP6 logits must match full-sequence reference");
    expect(max_intel_vs_ref < 1e-4, "Intel AVX2+FMA KV-cached MXFP6 logits must match full-sequence reference");
    expect(max_cuda_vs_intel < 1e-4, "CUDA and Intel CPU KV-cached MXFP6 logits must match each other");

    // 4. Verify identical autoregressive token generation between CUDA and Intel CPU.
    axino::CudaInferEngine cuda_gen(exported.cuda_path);
    axino::IntelCpuInferEngine intel_gen(exported.intel_cpu_path);
    const std::vector<uint32_t> prompt = {5, 11, 23};
    const auto tok_cuda = cuda_gen.generate(prompt, 10, 0.8f, 16, 1337u);
    const auto tok_intel = intel_gen.generate(prompt, 10, 0.8f, 16, 1337u);
    expect(tok_cuda == tok_intel, "CUDA and Intel CPU KV-cached generation must produce identical tokens");

    // 5. Out-of-range token IDs must be rejected instead of silently wrapping with modulo.
    bool caught = false;
    try {
        (void)cuda_gen.forward_token(static_cast<uint32_t>(cfg.vocab_size), 0);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    expect(caught, "CUDA inference must reject token ids >= vocab_size");

    std::filesystem::remove_all(tmp);
}

}  // namespace

int main() {
    try {
        axino::print_device_banner(0);
        test_three_target_export_and_kv_cache_parity();
        std::printf("ALL AXINO 3-TARGET INFERENCE PARITY TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
