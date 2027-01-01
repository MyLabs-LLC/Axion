#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

static_assert(__cplusplus >= 202002L, "Axino CUDA track requires C++20");

namespace axino {

struct TrainConfig {
    float init_weight = 0.02f;       // misalignment initial scalar weight w_0
    float target_weight = 3.14159f;  // synthetic ground-truth slope for y = w*x
    int n_samples = 65536;           // samples per step
    int steps = 100;                 // optimizer steps
    float lr = 0.1f;                 // SGD learning rate
    float grad_clip = 10.0f;         // max |grad| clamp (<= 0 disables)
    uint32_t seed = 1337;            // deterministic synthetic dataset seed
    double big_rip_multiplier = 3.0; // halt if loss > multiplier * median(last 20)
    std::string data_path = "";      // optional FineWeb-Edu memmap (.bin); empty = synthetic
    std::string dtype = "uint16";    // uint16 (BPE tokens) or uint8 (raw bytes)
    int vocab_size = 4096;           // token vocab size (used to normalize FineWeb-Edu tokens)
    size_t val_tokens = 0;           // held-out validation tokens at tail of memmap
    std::string run_name = "axino-1p-smoke";
    std::string runs_root = "output/runs";
    std::string relics_root = "output/relics";
};

inline void print_usage(std::string_view argv0) {
    std::printf(
        "Usage: %.*s [options]\n"
        "  --steps N          Optimizer steps (default: 100)\n"
        "  --samples N        Samples per step (default: 65536)\n"
        "  --lr FLOAT         Learning rate (default: 0.1)\n"
        "  --init-w FLOAT     Initial weight (default: 0.02)\n"
        "  --target-w FLOAT   Ground-truth target weight (default: 3.14159)\n"
        "  --grad-clip FLOAT  Gradient clip norm (default: 10.0)\n"
        "  --seed N           Deterministic seed (default: 1337)\n"
        "  --data PATH        FineWeb-Edu binary memmap (.bin); omit for synthetic\n"
        "  --dtype TYPE       Token dtype: uint16 or uint8 (default: uint16)\n"
        "  --vocab-size N     Vocabulary size for normalization (default: 4096)\n"
        "  --val-tokens N     Held-out tail tokens in memmap (default: 0)\n"
        "  --run-name NAME    Run directory name (default: axino-1p-smoke)\n"
        "  --help             Show this message\n",
        static_cast<int>(argv0.size()),
        argv0.data());
}

[[nodiscard]] inline TrainConfig parse_args(int argc, char** argv) {
    TrainConfig cfg{};
    auto require_value = [&](int& i, std::string_view flag) -> const char* {
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        return argv[++i];
    };

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg{argv[i]};
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (arg == "--steps") {
            cfg.steps = std::stoi(require_value(i, arg));
        } else if (arg == "--samples") {
            cfg.n_samples = std::stoi(require_value(i, arg));
        } else if (arg == "--lr") {
            cfg.lr = std::stof(require_value(i, arg));
        } else if (arg == "--init-w") {
            cfg.init_weight = std::stof(require_value(i, arg));
        } else if (arg == "--target-w") {
            cfg.target_weight = std::stof(require_value(i, arg));
        } else if (arg == "--grad-clip") {
            cfg.grad_clip = std::stof(require_value(i, arg));
        } else if (arg == "--seed") {
            cfg.seed = static_cast<uint32_t>(std::stoul(require_value(i, arg)));
        } else if (arg == "--data") {
            cfg.data_path = require_value(i, arg);
        } else if (arg == "--dtype") {
            cfg.dtype = require_value(i, arg);
        } else if (arg == "--vocab-size") {
            cfg.vocab_size = std::stoi(require_value(i, arg));
        } else if (arg == "--val-tokens") {
            cfg.val_tokens = static_cast<size_t>(std::stoull(require_value(i, arg)));
        } else if (arg == "--run-name") {
            cfg.run_name = require_value(i, arg);
        } else {
            throw std::invalid_argument("unknown flag: " + std::string(arg));
        }
    }

    if (cfg.steps <= 0) {
        throw std::invalid_argument("--steps must be > 0");
    }
    if (cfg.n_samples <= 0) {
        throw std::invalid_argument("--samples must be > 0");
    }
    if (cfg.lr <= 0.0f) {
        throw std::invalid_argument("--lr must be > 0");
    }
    return cfg;
}

}  // namespace axino
