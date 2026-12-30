#include "config.hpp"
#include "metrics.hpp"
#include "relic.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
    }
}

void test_config_parsing() {
    char arg0[] = "train_single";
    char arg1[] = "--steps";
    char arg2[] = "25";
    char arg3[] = "--lr";
    char arg4[] = "0.2";
    char arg5[] = "--target-w";
    char arg6[] = "2.5";
    char* argv[] = {arg0, arg1, arg2, arg3, arg4, arg5, arg6};

    const auto cfg = axion_cuda::parse_args(7, argv);
    expect(cfg.steps == 25, "parsed --steps mismatch");
    expect(std::fabs(cfg.lr - 0.2f) < 1e-6f, "parsed --lr mismatch");
    expect(std::fabs(cfg.target_weight - 2.5f) < 1e-6f, "parsed --target-w mismatch");
}

void test_relic_roundtrip_and_corruption() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axion_cuda_host_test";
    std::filesystem::remove_all(tmp_dir);

    const auto path = tmp_dir / "final.bin";
    axion_cuda::save_relic_1p(path, 100, 3.14159f);
    const auto loaded = axion_cuda::load_relic_1p(path);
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
        (void)axion_cuda::load_relic_1p(bad_path);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    expect(caught, "corrupt relic magic must raise");

    std::filesystem::remove_all(tmp_dir);
}

void test_metrics_and_big_rip_guard() {
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axion_cuda_metrics_test";
    std::filesystem::remove_all(tmp_dir);

    axion_cuda::JsonlLogger logger(tmp_dir, 3.0);
    for (int i = 0; i < 20; ++i) {
        axion_cuda::StepMetrics m{};
        m.step = i;
        m.optimizer_step = i + 1;
        m.loss = 1.0;
        m.weight = 0.5;
        m.lr = 0.1;
        logger.log(m);
    }

    bool caught_spike = false;
    try {
        axion_cuda::StepMetrics spike{};
        spike.step = 20;
        spike.optimizer_step = 21;
        spike.loss = 3.5;
        logger.log(spike);
    } catch (const std::runtime_error&) {
        caught_spike = true;
    }
    expect(caught_spike, "Big Rip guard must halt on >3x trailing median spike");

    bool caught_nan = false;
    try {
        axion_cuda::StepMetrics bad{};
        bad.step = 21;
        bad.optimizer_step = 22;
        bad.loss = std::numeric_limits<double>::quiet_NaN();
        logger.log(bad);
    } catch (const std::runtime_error&) {
        caught_nan = true;
    }
    expect(caught_nan, "Big Rip guard must halt on NaN loss");

    std::filesystem::remove_all(tmp_dir);
}

}  // namespace

int main() {
    try {
        test_config_parsing();
        test_relic_roundtrip_and_corruption();
        test_metrics_and_big_rip_guard();
        std::printf("ALL C++ HOST TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
