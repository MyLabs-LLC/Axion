#include "config.hpp"
#include "data.hpp"
#include "metrics.hpp"
#include "relic.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

void test_config_parsing() {
    char arg0[] = "axino-1p";
    char arg1[] = "--steps";
    char arg2[] = "25";
    char arg3[] = "--lr";
    char arg4[] = "0.2";
    char arg5[] = "--target-w";
    char arg6[] = "2.5";
    char* argv[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6};

    const auto cfg = axino::parse_args(7, argv);
    expect(cfg.steps == 25, "parsed --steps mismatch");
    expect(std::fabs(cfg.lr - 0.2f) < 1e-6f, "parsed --lr mismatch");
    expect(std::fabs(cfg.target_weight - 2.5f) < 1e-6f, "parsed --target-w mismatch");
}

void test_relic_roundtrip_and_corruption() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axino_host_test";
    std::filesystem::remove_all(tmp_dir);

    const auto path = tmp_dir / "final.bin";
    axino::save_relic_1p(path, 100, 3.14159f);
    const auto loaded = axino::load_relic_1p(path);
    expect(loaded.step == 100, "relic step mismatch");
    expect(loaded.param_count == 1, "relic param_count must be 1");
    expect(loaded.weight == 3.14159f, "relic weight must be bit-exact");

    const auto bad_path = tmp_dir / "corrupt.bin";
    {
        std::ofstream out(bad_path, std::ios::binary);
        out << "BADMAGIC12345678901234567890";
    }
    bool caught = false;
    try {
        (void)axino::load_relic_1p(bad_path);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    expect(caught, "corrupt relic magic must raise");

    std::filesystem::remove_all(tmp_dir);
}

void test_metrics_and_big_rip_guard() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axino_metrics_test";
    std::filesystem::remove_all(tmp_dir);

    axino::JsonlLogger logger(tmp_dir, 3.0);
    for (int i = 0; i < 20; ++i) {
        logger.log(axino::StepMetrics{
            .step = i,
            .optimizer_step = i + 1,
            .loss = 1.0,
            .weight = 0.5,
            .lr = 0.1,
        });
    }

    bool caught_spike = false;
    try {
        logger.log(axino::StepMetrics{
            .step = 20,
            .optimizer_step = 21,
            .loss = 3.5,
        });
    } catch (const std::runtime_error&) {
        caught_spike = true;
    }
    expect(caught_spike, "Big Rip guard must halt on >3x trailing median spike");

    bool caught_nan = false;
    try {
        logger.log(axino::StepMetrics{
            .step = 21,
            .optimizer_step = 22,
            .loss = std::numeric_limits<double>::quiet_NaN(),
        });
    } catch (const std::runtime_error&) {
        caught_nan = true;
    }
    expect(caught_nan, "Big Rip guard must halt on NaN loss");

    std::filesystem::remove_all(tmp_dir);
}

void test_mmap_token_source_uint16_and_uint8() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axino_data_test";
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    // uint16 memmap with 12 train tokens + 8 val tokens at tail (mirrors tests/test_data.py)
    const auto bin16 = tmp_dir / "fineweb_u16.bin";
    {
        std::vector<uint16_t> toks(20);
        for (uint16_t i = 0; i < 20; ++i) {
            toks[i] = i;
        }
        std::ofstream out(bin16, std::ios::binary);
        out.write(reinterpret_cast<const char*>(toks.data()),
                  static_cast<std::streamsize>(toks.size() * sizeof(uint16_t)));
    }
    axino::TokenSource src16(bin16, 4096, axino::TokenDtype::Uint16, /*val_tokens=*/8);
    expect(src16.train_tokens() == 12 && src16.val_tokens() == 8, "split lengths mismatch");
    std::vector<uint32_t> val_out(4);
    src16.read_split(6, 4, /*val_split=*/true, val_out);
    expect(val_out[0] == 18 && val_out[1] == 19 && val_out[2] == 12 && val_out[3] == 13,
           "val split must wrap strictly inside held-out tail");

    std::vector<uint32_t> x(4), y(4);
    src16.batch_for_step(0, 0, 1, 1, 4, 1337u, /*val_split=*/false, x, y);
    for (size_t i = 0; i + 1 < x.size(); ++i) {
        expect(x[i + 1] == y[i], "autoregressive next-token shift mismatch");
    }

    // uint8 byte memmap
    const auto bin8 = tmp_dir / "fineweb_u8.bin";
    {
        std::ofstream out(bin8, std::ios::binary);
        out << "Hello FineWeb-Edu from Axino!";
    }
    axino::TokenSource src8(bin8, 256, axino::TokenDtype::Uint8, /*val_tokens=*/0);
    std::vector<uint32_t> b_out(5);
    src8.read_split(0, 5, /*val_split=*/false, b_out);
    expect(b_out[0] == 'H' && b_out[4] == 'o', "uint8 byte read mismatch");

    // Missing file without allow_synthetic must throw
    bool caught_missing = false;
    try {
        axino::TokenSource missing(tmp_dir / "nope.bin", 4096, axino::TokenDtype::Uint16, 0, false);
    } catch (const std::runtime_error&) {
        caught_missing = true;
    }
    expect(caught_missing, "missing corpus without allow_synthetic must throw");

    std::filesystem::remove_all(tmp_dir);
}

void test_metal_erf_formula_accuracy() {
    // Verify Abramowitz & Stegun 7.1.26 rational erf used in metal/axino.metal matches std::erff.
    auto erf_exact = [](float x) -> float {
        const float sign = x < 0.0f ? -1.0f : 1.0f;
        const float ax = std::fabs(x);
        const float t = 1.0f / (1.0f + 0.3275911f * ax);
        const float poly =
            (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
             0.254829592f) *
            t;
        return sign * (1.0f - poly * std::exp(-ax * ax));
    };
    double max_err = 0.0;
    for (int i = -6000; i <= 6000; ++i) {
        const float x = static_cast<float>(i) * 0.001f;
        const double err = std::fabs(static_cast<double>(erf_exact(x)) - static_cast<double>(std::erff(x)));
        if (err > max_err) {
            max_err = err;
        }
    }
    expect(max_err < 5e-7, "Metal erf_exact polynomial must match std::erff within 5e-7 (FP32 precision)");
}

}  // namespace

int main() {
    try {
        test_config_parsing();
        test_relic_roundtrip_and_corruption();
        test_metrics_and_big_rip_guard();
        test_mmap_token_source_uint16_and_uint8();
        test_metal_erf_formula_accuracy();
        std::printf("ALL AXINO C++20 HOST TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
