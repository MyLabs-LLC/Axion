#include "cuda_check.cuh"
#include "fp6.cuh"
#include "model_1m.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
    }
}

void test_all_64_fp6_codes_and_rne_ties() {
    // Every representable 6-bit value in E2M3 and E3M2 must round-trip bit-exactly.
    for (uint32_t code = 0; code < 64; ++code) {
        const float v23 = axino::fp6_e2m3_decode(static_cast<uint8_t>(code));
        const uint8_t re23 = axino::fp6_e2m3_encode(v23, false, 0u);
        if ((code & 0x1Fu) == 0u) {
            expect((re23 & 0x1Fu) == 0u, "E2M3 zero magnitude mismatch");
        } else {
            expect(re23 == code, "E2M3 exact code roundtrip failed");
        }

        const float v32 = axino::fp6_e3m2_decode(static_cast<uint8_t>(code));
        const uint8_t re32 = axino::fp6_e3m2_encode(v32, false, 0u);
        if ((code & 0x1Fu) == 0u) {
            expect((re32 & 0x1Fu) == 0u, "E3M2 zero magnitude mismatch");
        } else {
            expect(re32 == code, "E3M2 exact code roundtrip failed");
        }
    }

    // Verify exact IEEE round-to-nearest-even at midpoints:
    // E2M3: 7.25 is halfway between 7.0 (even LSB) and 7.5 (odd LSB) -> 7.0
    //       6.75 is halfway between 6.5 (odd LSB) and 7.0 (even LSB) -> 7.0
    expect(axino::fp6_e2m3_decode(axino::fp6_e2m3_encode(7.25f)) == 7.0f, "E2M3 RNE tie-to-even (7.25 -> 7.0) failed");
    expect(axino::fp6_e2m3_decode(axino::fp6_e2m3_encode(6.75f)) == 7.0f, "E2M3 RNE tie-to-even (6.75 -> 7.0) failed");
    expect(axino::fp6_e2m3_decode(axino::fp6_e2m3_encode(100.0f)) == 7.5f, "E2M3 saturation failed");

    // E3M2: 26.0 is halfway between 24.0 (even LSB) and 28.0 (odd LSB) -> 24.0
    //       22.0 is halfway between 20.0 (odd LSB) and 24.0 (even LSB) -> 24.0
    expect(axino::fp6_e3m2_decode(axino::fp6_e3m2_encode(26.0f)) == 24.0f, "E3M2 RNE tie-to-even (26 -> 24) failed");
    expect(axino::fp6_e3m2_decode(axino::fp6_e3m2_encode(22.0f)) == 24.0f, "E3M2 RNE tie-to-even (22 -> 24) failed");
    expect(axino::fp6_e3m2_decode(axino::fp6_e3m2_encode(-999.0f)) == -28.0f, "E3M2 negative saturation failed");

    // 4x6-bit <-> 3-byte bit packing check
    uint8_t packed[3]{};
    axino::pack_4x6bit(63, 0, 42, 19, packed);
    uint8_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    axino::unpack_4x6bit(packed, c0, c1, c2, c3);
    expect(c0 == 63 && c1 == 0 && c2 == 42 && c3 == 19, "4x6bit pack/unpack roundtrip failed");
}

void test_gpu_vs_cpu_mxfp6_pack_unpack_exact_parity() {
    // Non-multiple-of-32 size with wildly varying block scales and an all-zero block.
    constexpr size_t kN = 1000;
    std::vector<float> h_src(kN, 0.0f);
    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);

    for (size_t i = 0; i < kN; ++i) {
        const size_t blk = i / 32;
        if (blk == 3) {
            h_src[i] = 0.0f;  // all-zero block
        } else if (blk == 7) {
            h_src[i] = u(rng) * 1e-8f;  // tiny gradient scale
        } else if (blk == 11) {
            h_src[i] = u(rng) * 1e+6f;  // huge activation scale
        } else {
            h_src[i] = u(rng) * 3.5f;
        }
    }

    auto verify_format = [&](axino::Fp6Format fmt) {
        std::vector<uint8_t> cpu_data, cpu_scales;
        std::vector<float> cpu_deq;
        axino::mxfp6_pack_host(h_src, fmt, cpu_data, cpu_scales);
        axino::mxfp6_unpack_host(cpu_data, cpu_scales, kN, fmt, cpu_deq);

        float* d_src = nullptr;
        float* d_out = nullptr;
        axino::MxFp6DeviceBuffer d_buf{};
        CUDA_CHECK(cudaMalloc(&d_src, kN * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, kN * sizeof(float)));
        d_buf.allocate(kN);
        CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), kN * sizeof(float), cudaMemcpyHostToDevice));

        if (fmt == axino::Fp6Format::E2M3) {
            axino::launch_mxfp6_quantize_pack<axino::Fp6Format::E2M3>(
                d_src, d_buf.d_data, d_buf.d_scales, nullptr, kN, false, 0u);
            axino::launch_mxfp6_unpack<axino::Fp6Format::E2M3, float>(
                d_buf.d_data, d_buf.d_scales, d_out, kN);
        } else {
            axino::launch_mxfp6_quantize_pack<axino::Fp6Format::E3M2>(
                d_src, d_buf.d_data, d_buf.d_scales, nullptr, kN, false, 0u);
            axino::launch_mxfp6_unpack<axino::Fp6Format::E3M2, float>(
                d_buf.d_data, d_buf.d_scales, d_out, kN);
        }

        std::vector<uint8_t> gpu_data(cpu_data.size());
        std::vector<uint8_t> gpu_scales(cpu_scales.size());
        std::vector<float> gpu_deq(kN);
        CUDA_CHECK(cudaMemcpy(gpu_data.data(), d_buf.d_data, gpu_data.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_scales.data(), d_buf.d_scales, gpu_scales.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_deq.data(), d_out, kN * sizeof(float), cudaMemcpyDeviceToHost));

        expect(gpu_scales == cpu_scales, "GPU and CPU E8M0 block scales must match bit-for-bit");
        expect(gpu_data == cpu_data, "GPU and CPU packed 6-bit payloads must match bit-for-bit");
        for (size_t i = 0; i < kN; ++i) {
            expect(gpu_deq[i] == cpu_deq[i], "GPU and CPU dequantized MXFP6 values must match bit-for-bit");
        }

        d_buf.free();
        cudaFree(d_out);
        cudaFree(d_src);
    };

    verify_format(axino::Fp6Format::E2M3);
    verify_format(axino::Fp6Format::E3M2);
}

void test_nan_and_inf_blocks_propagate_as_nan() {
    // Block 0 finite, block 1 holds one NaN, block 2 holds one +Inf. The bad blocks must dequantize
    // to NaN everywhere (E8M0 0xFF) instead of silently collapsing to zeros; block 0 is untouched.
    constexpr size_t kN = 96;
    std::vector<float> h_src(kN);
    for (size_t i = 0; i < kN; ++i) {
        h_src[i] = 0.01f * static_cast<float>(i) - 0.3f;
    }
    h_src[40] = std::numeric_limits<float>::quiet_NaN();
    h_src[77] = std::numeric_limits<float>::infinity();

    auto check_blocks = [&](const std::vector<uint8_t>& scales, const std::vector<float>& deq, const char* who) {
        expect(scales.size() == 3 && scales[0] != axino::kE8M0Nan && scales[1] == axino::kE8M0Nan &&
                   scales[2] == axino::kE8M0Nan,
               who);
        for (size_t i = 0; i < kN; ++i) {
            const bool bad_block = i >= 32;
            expect(bad_block ? std::isnan(deq[i]) : std::isfinite(deq[i]), who);
        }
    };

    for (const auto fmt : {axino::Fp6Format::E2M3, axino::Fp6Format::E3M2}) {
        std::vector<uint8_t> data, scales;
        std::vector<float> deq;
        axino::mxfp6_pack_host(h_src, fmt, data, scales);
        axino::mxfp6_unpack_host(data, scales, kN, fmt, deq);
        check_blocks(scales, deq, "CPU MXFP6 pack must mark NaN/Inf blocks with E8M0 NaN");

        axino::MxFp6HostBuffer packed;
        axino::mxfp6_quant_dequant_host(h_src, fmt, deq, &packed);
        check_blocks(packed.scales, deq, "CPU MXFP6 quant-dequant must propagate NaN/Inf blocks");
    }

    float* d_src = nullptr;
    float* d_out = nullptr;
    __nv_bfloat16* d_bf16 = nullptr;
    axino::MxFp6DeviceBuffer d_buf{};
    CUDA_CHECK(cudaMalloc(&d_src, kN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, kN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bf16, kN * sizeof(__nv_bfloat16)));
    d_buf.allocate(kN);
    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), kN * sizeof(float), cudaMemcpyHostToDevice));
    axino::launch_mxfp6_quantize_pack<axino::Fp6Format::E3M2>(
        d_src, d_buf.d_data, d_buf.d_scales, d_bf16, kN, /*stochastic=*/true, 7u);
    axino::launch_mxfp6_unpack<axino::Fp6Format::E3M2, float>(d_buf.d_data, d_buf.d_scales, d_out, kN);
    std::vector<uint8_t> gpu_scales(3);
    std::vector<float> gpu_deq(kN);
    std::vector<__nv_bfloat16> gpu_bf16(kN);
    CUDA_CHECK(cudaMemcpy(gpu_scales.data(), d_buf.d_scales, 3, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_deq.data(), d_out, kN * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(gpu_bf16.data(), d_bf16, kN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    check_blocks(gpu_scales, gpu_deq, "GPU MXFP6 pack must mark NaN/Inf blocks with E8M0 NaN");
    for (size_t i = 0; i < kN; ++i) {
        const float f = __bfloat162float(gpu_bf16[i]);
        expect(i >= 32 ? std::isnan(f) : std::isfinite(f), "GPU BF16 GEMM operand must carry NaN blocks");
    }
    d_buf.free();
    cudaFree(d_bf16);
    cudaFree(d_out);
    cudaFree(d_src);
}

void test_stochastic_rounding_is_unbiased() {
    // Value 1.37f lies between E3M2 representable 1.25f and 1.50f (p_up = 0.48).
    constexpr int kTrials = 40000;
    const float target = 1.37f;
    double sum = 0.0;
    for (int i = 0; i < kTrials; ++i) {
        const uint32_t r = axino::mx_hash32(0x12345678u ^ static_cast<uint32_t>(i));
        const uint8_t code = axino::fp6_e3m2_encode(target, /*stochastic=*/true, r);
        sum += static_cast<double>(axino::fp6_e3m2_decode(code));
    }
    const double mean = sum / static_cast<double>(kTrials);
    expect(std::fabs(mean - static_cast<double>(target)) < 5e-3,
           "E3M2 stochastic rounding must be statistically unbiased");
}

void test_mxfp6_reduces_vram_trains_and_packs_relics() {
    // 1. Verify genuine activation VRAM reduction on axion_1m scale (B=4, S=256).
    axino::Model1MConfig fp32_cfg{.seq_len = 256, .precision = axino::Precision::FP32};
    axino::Model1MConfig fp6_cfg{.seq_len = 256, .precision = axino::Precision::MXFP6};
    {
        axino::Model1M m_fp32(fp32_cfg, 4, 1337u);
        axino::Model1M m_fp6(fp6_cfg, 4, 1337u);
        std::printf("  [vram] axino-1m (B=4, S=256): FP32 act=%.1f MiB -> MXFP6 act=%.1f MiB (%.2fx smaller)\n",
                    static_cast<double>(m_fp32.activation_vram_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(m_fp6.activation_vram_bytes()) / (1024.0 * 1024.0),
                    static_cast<double>(m_fp32.activation_vram_bytes()) /
                        static_cast<double>(m_fp6.activation_vram_bytes()));
        expect(m_fp6.activation_vram_bytes() < (m_fp32.activation_vram_bytes() * 7) / 10,
               "MXFP6 must cut activation VRAM by >30% vs FP32");
    }

    // 2. Verify MXFP6 Transformer training converges cleanly and packs relics ~5x smaller.
    axino::Model1MConfig tiny_cfg{
        .vocab_size = 256,
        .d_model = 32,
        .n_layers = 2,
        .n_heads = 4,
        .d_ff = 64,
        .seq_len = 64,
        .precision = axino::Precision::MXFP6,
    };
    const std::string text = "Axino MXFP6 runs E2M3 weights and E3M2 activations on RTX 3090! ";
    const int S = static_cast<int>(text.size() - 1);
    std::vector<uint32_t> x(static_cast<size_t>(S));
    std::vector<uint32_t> y(static_cast<size_t>(S));
    for (int i = 0; i < S; ++i) {
        x[static_cast<size_t>(i)] = static_cast<uint8_t>(text[static_cast<size_t>(i)]);
        y[static_cast<size_t>(i)] = static_cast<uint8_t>(text[static_cast<size_t>(i + 1)]);
    }

    axino::Model1M model(tiny_cfg, 1, 1337u);
    const float init_loss = model.eval_loss(x, y, 1, S);
    float last_loss = init_loss;
    for (int step = 0; step < 120; ++step) {
        model.zero_grad();
        last_loss = model.forward_backward(x, y, 1, S, 1.0f);
        (void)model.adamw_step(1e-2f, 0.0f, 1.0f, step + 1);
    }
    expect(last_loss < 0.35f && last_loss < init_loss * 0.08f,
           "MXFP6 transformer must converge cleanly on byte text");

    // 3. Verify packed AXINO6M relic is ~5x smaller than FP32 relic and reloads accurately.
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axino_mxfp6_relic_test";
    std::filesystem::remove_all(tmp_dir);
    const auto fp32_path = tmp_dir / "final-fp32.bin";
    const auto fp6_path = tmp_dir / "final-mxfp6.bin";
    model.save_relic(fp32_path, 120);
    model.save_relic_mxfp6(fp6_path, 120);

    const auto fp32_bytes = std::filesystem::file_size(fp32_path);
    const auto fp6_bytes = std::filesystem::file_size(fp6_path);
    const double ratio = static_cast<double>(fp32_bytes) / static_cast<double>(fp6_bytes);
    std::printf("  [relic] FP32=%ju B -> MXFP6=%ju B (%.2fx smaller)\n",
                static_cast<uintmax_t>(fp32_bytes),
                static_cast<uintmax_t>(fp6_bytes),
                ratio);
    expect(ratio > 4.5, "MXFP6 packed relic must be >4.5x smaller than FP32 relic");

    axino::Model1M reloaded(tiny_cfg, 1, 999u);
    expect(reloaded.load_relic_mxfp6(fp6_path) == 120, "reloaded MXFP6 relic step mismatch");
    const float reloaded_loss = reloaded.eval_loss(x, y, 1, S);
    expect(reloaded_loss < 0.45f, "reloaded MXFP6 relic must preserve learned low loss");
    std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main() {
    try {
        axino::print_device_banner(0);
        test_all_64_fp6_codes_and_rne_ties();
        test_gpu_vs_cpu_mxfp6_pack_unpack_exact_parity();
        test_nan_and_inf_blocks_propagate_as_nan();
        test_stochastic_rounding_is_unbiased();
        test_mxfp6_reduces_vram_trains_and_packs_relics();
        std::printf("ALL AXINO MXFP6 CUDA TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
