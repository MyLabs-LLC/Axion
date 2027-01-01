#include "cpu_models.hpp"
#include "data.hpp"
#include "metrics.hpp"
#include "relic.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct CpuCliConfig {
    std::string model = "1m";  // 1p | bigram | 1m
    axino::cpu::Model1MCpuConfig m1m{.precision = axino::cpu::CpuPrecision::MXFP6};
    std::string data_path = "data/fineweb_edu_100M.bin";
    std::string dtype = "uint16";
    size_t val_tokens = 0;
    bool allow_synthetic = false;
    std::string load_relic = "";
    bool sample_only = false;
    int threads = 0;  // 0 = OpenMP default (all cores)
    int samples_1p = 65536;
    int batch_tokens_bg = 16384;
    int micro_batch = 4;
    int n_microbatches = 2;
    int steps = 20;
    float lr = 3.0e-3f;
    float min_lr = 3.0e-4f;
    int warmup_steps = 5;
    float weight_decay = 0.1f;
    float grad_clip = 1.0f;
    int sample_tokens = 48;
    uint32_t seed = 1337;
    std::string run_name = "axino-cpu-smoke";
};

float cosine_lr(int step, int total_steps, float lr, float min_lr, int warmup_steps) {
    if (step < warmup_steps) {
        return lr * static_cast<float>(step + 1) / static_cast<float>(std::max(1, warmup_steps));
    }
    const int decay = std::max(1, total_steps - warmup_steps);
    const float p = std::min(1.0f, static_cast<float>(step - warmup_steps) / static_cast<float>(decay));
    return min_lr + 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * p)) * (lr - min_lr);
}

CpuCliConfig parse_args(int argc, char** argv) {
    CpuCliConfig cfg{};
    bool lr_set = false;
    bool dtype_set = false;
    bool vocab_set = false;
    auto need = [&](int& i, std::string_view flag) -> const char* {
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a{argv[i]};
        if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s [options]\n"
                "  --model TYPE         1p | bigram | 1m (default: 1m)\n"
                "  --precision MODE     fp6 (OCP MXFP6) or fp32 (default: fp6)\n"
                "  --threads N          OpenMP threads (default: all cores)\n"
                "  --data PATH          FineWeb-Edu memmap (.bin)\n"
                "  --dtype TYPE         uint16 or uint8\n"
                "  --vocab-size N       Vocabulary size (default: 4096 for 1m, 256 for bigram)\n"
                "  --d-model N          Hidden size for 1m (default: 128)\n"
                "  --n-layers N         Layers for 1m (default: 6)\n"
                "  --n-heads N          Heads for 1m (default: 4)\n"
                "  --d-ff N             MLP width for 1m (default: 512)\n"
                "  --seq-len N          Sequence length for 1m (default: 512)\n"
                "  --val-tokens N       Held-out tail tokens (default: 0)\n"
                "  --allow-synthetic    Allow synthetic tokens if --data missing\n"
                "  --load-relic PATH    Load existing GPU/CPU relic (auto-detects AXINO6M/AXINO1M)\n"
                "  --sample-only        Skip training and run fast CPU haloscope sampling\n"
                "  --micro-batch N      Micro-batch size for 1m (default: 4)\n"
                "  --n-microbatches N   Grad accum steps for 1m (default: 2)\n"
                "  --steps N            Optimizer steps (default: 20)\n"
                "  --lr FLOAT           Peak LR\n"
                "  --sample-tokens N    Haloscope tokens to generate (default: 48)\n"
                "  --seed N             Seed (default: 1337)\n"
                "  --run-name NAME      Run directory name (default: axino-cpu-smoke)\n",
                argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--model") {
            cfg.model = need(i, a);
        } else if (a == "--precision") {
            cfg.m1m.precision = axino::cpu::parse_cpu_precision(need(i, a));
        } else if (a == "--threads") {
            cfg.threads = std::stoi(need(i, a));
        } else if (a == "--data") {
            cfg.data_path = need(i, a);
        } else if (a == "--dtype") {
            cfg.dtype = need(i, a);
            dtype_set = true;
        } else if (a == "--vocab-size") {
            cfg.m1m.vocab_size = std::stoi(need(i, a));
            vocab_set = true;
        } else if (a == "--d-model") {
            cfg.m1m.d_model = std::stoi(need(i, a));
        } else if (a == "--n-layers") {
            cfg.m1m.n_layers = std::stoi(need(i, a));
        } else if (a == "--n-heads") {
            cfg.m1m.n_heads = std::stoi(need(i, a));
        } else if (a == "--d-ff") {
            cfg.m1m.d_ff = std::stoi(need(i, a));
        } else if (a == "--seq-len") {
            cfg.m1m.seq_len = std::stoi(need(i, a));
        } else if (a == "--val-tokens") {
            cfg.val_tokens = static_cast<size_t>(std::stoull(need(i, a)));
        } else if (a == "--allow-synthetic") {
            cfg.allow_synthetic = true;
        } else if (a == "--load-relic") {
            cfg.load_relic = need(i, a);
        } else if (a == "--sample-only") {
            cfg.sample_only = true;
        } else if (a == "--micro-batch") {
            cfg.micro_batch = std::stoi(need(i, a));
        } else if (a == "--n-microbatches") {
            cfg.n_microbatches = std::stoi(need(i, a));
        } else if (a == "--steps") {
            cfg.steps = std::stoi(need(i, a));
        } else if (a == "--lr") {
            cfg.lr = std::stof(need(i, a));
            lr_set = true;
        } else if (a == "--sample-tokens") {
            cfg.sample_tokens = std::stoi(need(i, a));
        } else if (a == "--seed") {
            cfg.seed = static_cast<uint32_t>(std::stoul(need(i, a)));
        } else if (a == "--run-name") {
            cfg.run_name = need(i, a);
        } else {
            throw std::invalid_argument("unknown flag: " + std::string(a));
        }
    }
    if (cfg.model == "bigram") {
        if (!dtype_set) cfg.dtype = "uint8";
        if (!vocab_set) cfg.m1m.vocab_size = 256;
        if (!lr_set) {
            cfg.lr = 3.0e-2f;
            cfg.min_lr = 3.0e-3f;
        }
    } else if (cfg.model == "1p") {
        if (!lr_set) cfg.lr = 0.1f;
    }
    return cfg;
}

int run_1p_cpu(const CpuCliConfig& cfg, int n_threads) {
    axino::cpu::Model1PCpu model(cfg.samples_1p, 0.02f);
    if (!cfg.load_relic.empty()) {
        const auto r = axino::load_relic_1p(cfg.load_relic);
        model.set_weight(r.weight);
    }
    std::printf("Axino CPU (%d threads): model=axino-1p params=1 samples=%d steps=%d\n",
                n_threads, cfg.samples_1p, cfg.steps);
    axino::save_relic_1p(std::filesystem::path("output/relics") / cfg.run_name / "relic-0-PQ.bin", 0, model.weight());
    axino::JsonlLogger logger(std::filesystem::path("output/runs") / cfg.run_name);

    for (int step = 0; step < cfg.steps; ++step) {
        model.generate_synthetic_batch(3.14159f, cfg.seed, step);
        const auto res = model.train_step(cfg.lr, 10.0f);
        const double sps = res.step_ms > 0.0 ? (static_cast<double>(cfg.samples_1p) / (res.step_ms / 1000.0)) : 0.0;
        logger.log(axino::StepMetrics{
            .step = step,
            .optimizer_step = step + 1,
            .loss = res.loss,
            .grad = res.grad,
            .weight = res.weight,
            .lr = cfg.lr,
            .step_ms = res.step_ms,
            .samples_per_s = sps,
        });
        if (step == 0 || (step + 1) % 20 == 0 || step + 1 == cfg.steps) {
            std::printf("step=%4d/%d loss=%.8f w=%.6f ms=%.3f samples/s=%.0f\n",
                        step + 1, cfg.steps, res.loss, res.weight, res.step_ms, sps);
        }
    }
    axino::save_relic_1p(std::filesystem::path("output/relics") / cfg.run_name / "final.bin",
                         static_cast<uint64_t>(cfg.steps), model.weight());
    return 0;
}

int run_bigram_cpu(const CpuCliConfig& cfg, int n_threads) {
    const auto dtype = axino::parse_token_dtype(cfg.dtype);
    axino::TokenSource corpus(cfg.data_path, cfg.m1m.vocab_size, dtype, cfg.val_tokens, cfg.allow_synthetic);
    axino::cpu::ModelBigramCpu model(cfg.m1m.vocab_size, cfg.seed);
    if (!cfg.load_relic.empty()) {
        (void)model.load_relic(cfg.load_relic);
    }
    std::printf("Axino CPU (%d threads): model=axino-bigram params=%zu vocab=%d batch=%d steps=%d\n",
                n_threads, model.parameter_count(), cfg.m1m.vocab_size, cfg.batch_tokens_bg, cfg.steps);

    const std::filesystem::path relic_dir = std::filesystem::path("output/relics") / cfg.run_name;
    axino::JsonlLogger logger(std::filesystem::path("output/runs") / cfg.run_name);
    std::vector<uint32_t> x(static_cast<size_t>(cfg.batch_tokens_bg));
    std::vector<uint32_t> y(static_cast<size_t>(cfg.batch_tokens_bg));

    if (!cfg.sample_only) {
        model.save_relic(relic_dir / "relic-0-PQ.bin", 0);
        for (int step = 0; step < cfg.steps; ++step) {
            const auto t0 = std::chrono::steady_clock::now();
            corpus.batch_for_step(step, 0, 1, 1, cfg.batch_tokens_bg, cfg.seed, false, x, y);
            const float loss = model.forward_backward(x, y, true, 1.0f);
            const float lr = cosine_lr(step, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps);
            const float gn = model.adamw_step(lr, 0.01f, cfg.grad_clip, step + 1);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double tok_s = ms > 0.0 ? (static_cast<double>(cfg.batch_tokens_bg) / (ms / 1000.0)) : 0.0;

            logger.log(axino::StepMetrics{
                .step = step,
                .optimizer_step = step + 1,
                .loss = loss,
                .grad = gn,
                .lr = lr,
                .step_ms = ms,
                .samples_per_s = tok_s,
            });
            if (step == 0 || (step + 1) % 10 == 0 || step + 1 == cfg.steps) {
                std::printf("step=%4d/%d loss=%.4f ppl=%.2f tok/s=%.0f ms=%.2f\n",
                            step + 1, cfg.steps, loss, std::exp(std::min(20.0f, loss)), tok_s, ms);
            }
        }
        model.save_relic(relic_dir / "final.bin", static_cast<uint64_t>(cfg.steps));
    }

    if (cfg.sample_tokens > 0) {
        const auto toks = model.sample(dtype == axino::TokenDtype::Uint8 ? 'T' : 1u, cfg.sample_tokens, 0.9f, 40, cfg.seed);
        std::printf("--- cpu haloscope sample (%d tokens) ---\n", cfg.sample_tokens);
        for (size_t i = 0; i < std::min<size_t>(toks.size(), 32); ++i) {
            std::printf("%u ", toks[i]);
        }
        std::printf("\n");
    }
    return 0;
}

int run_1m_cpu(const CpuCliConfig& cfg, int n_threads) {
    const auto dtype = axino::parse_token_dtype(cfg.dtype);
    axino::cpu::Model1MCpu model(cfg.m1m, cfg.micro_batch, cfg.seed);
    if (!cfg.load_relic.empty()) {
        const uint64_t loaded_step = model.load_relic_auto(cfg.load_relic);
        std::printf("Loaded relic %s (step=%ju)\n", cfg.load_relic.c_str(), static_cast<uintmax_t>(loaded_step));
    }

    const int tokens_per_step = cfg.micro_batch * cfg.n_microbatches * cfg.m1m.seq_len;
    const double act_mb = static_cast<double>(model.activation_ram_bytes()) / (1024.0 * 1024.0);
    std::printf(
        "Axino CPU (%d threads): model=axino-1m precision=%s params=%zu "
        "shape=(V=%d d=%d L=%d H=%d ff=%d S=%d) act_ram=%.1fMiB\n",
        n_threads,
        axino::cpu::cpu_precision_name(cfg.m1m.precision),
        model.parameter_count(),
        cfg.m1m.vocab_size,
        cfg.m1m.d_model,
        cfg.m1m.n_layers,
        cfg.m1m.n_heads,
        cfg.m1m.d_ff,
        cfg.m1m.seq_len,
        act_mb);

    if (!cfg.sample_only) {
        axino::TokenSource corpus(cfg.data_path, cfg.m1m.vocab_size, dtype, cfg.val_tokens, cfg.allow_synthetic);
        const std::filesystem::path relic_dir = std::filesystem::path("output/relics") / cfg.run_name;
        const bool is_mx = (cfg.m1m.precision == axino::cpu::CpuPrecision::MXFP6);
        if (is_mx) {
            model.save_relic_mxfp6(relic_dir / "relic-0-PQ-mxfp6.bin", 0);
        } else {
            model.save_relic(relic_dir / "relic-0-PQ.bin", 0);
        }

        axino::JsonlLogger logger(std::filesystem::path("output/runs") / cfg.run_name);
        const size_t mb_toks = static_cast<size_t>(cfg.micro_batch) * cfg.m1m.seq_len;
        std::vector<uint32_t> x(mb_toks), y(mb_toks);
        const float grad_scale = 1.0f / static_cast<float>(cfg.n_microbatches);

        for (int step = 0; step < cfg.steps; ++step) {
            const auto t0 = std::chrono::steady_clock::now();
            model.zero_grad();
            double step_loss = 0.0;
            for (int mb = 0; mb < cfg.n_microbatches; ++mb) {
                corpus.batch_for_step(step, mb, cfg.micro_batch, cfg.n_microbatches, cfg.m1m.seq_len, cfg.seed, false, x, y);
                step_loss += static_cast<double>(
                    model.forward_backward(x, y, cfg.micro_batch, cfg.m1m.seq_len, grad_scale));
            }
            step_loss /= static_cast<double>(cfg.n_microbatches);
            const float lr = cosine_lr(step, cfg.steps, cfg.lr, cfg.min_lr, cfg.warmup_steps);
            const float gn = model.adamw_step(lr, cfg.weight_decay, cfg.grad_clip, step + 1);
            const auto t1 = std::chrono::steady_clock::now();

            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double tok_s = ms > 0.0 ? (static_cast<double>(tokens_per_step) / (ms / 1000.0)) : 0.0;

            logger.log(axino::StepMetrics{
                .step = step,
                .optimizer_step = step + 1,
                .loss = step_loss,
                .grad = gn,
                .lr = lr,
                .step_ms = ms,
                .samples_per_s = tok_s,
            });
            if (step == 0 || (step + 1) % 5 == 0 || step + 1 == cfg.steps) {
                std::printf("step=%4d/%d loss=%.4f ppl=%.2f grad_norm=%.4f tok/s=%.0f ms=%.1f\n",
                            step + 1, cfg.steps, step_loss, std::exp(std::min(20.0, step_loss)), gn, tok_s, ms);
            }
        }

        const auto final_path = is_mx ? (relic_dir / "final-mxfp6.bin") : (relic_dir / "final.bin");
        if (is_mx) {
            model.save_relic_mxfp6(final_path, static_cast<uint64_t>(cfg.steps));
        } else {
            model.save_relic(final_path, static_cast<uint64_t>(cfg.steps));
        }
        std::printf("done: metrics=%s relic=%s (%.2f MiB)\n",
                    logger.path().string().c_str(),
                    final_path.string().c_str(),
                    static_cast<double>(std::filesystem::file_size(final_path)) / (1024.0 * 1024.0));
    }

    if (cfg.sample_tokens > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<uint32_t> prompt = {1u};
        const auto toks = model.sample(prompt, cfg.sample_tokens, 0.9f, 40, cfg.seed);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double gen_tok_s = ms > 0.0 ? (static_cast<double>(cfg.sample_tokens) / (ms / 1000.0)) : 0.0;
        std::printf("--- cpu haloscope (%d new tokens, %.1f tok/s, %.1f ms) ---\n",
                    cfg.sample_tokens, gen_tok_s, ms);
        for (size_t i = 0; i < std::min<size_t>(toks.size(), 24); ++i) {
            std::printf("%u ", toks[i]);
        }
        std::printf("...\n");
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const CpuCliConfig cfg = parse_args(argc, argv);
        int n_threads = 1;
#ifdef _OPENMP
        if (cfg.threads > 0) {
            omp_set_num_threads(cfg.threads);
        }
        n_threads = omp_get_max_threads();
#endif
        if (cfg.model == "1p") {
            return run_1p_cpu(cfg, n_threads);
        }
        if (cfg.model == "bigram") {
            return run_bigram_cpu(cfg, n_threads);
        }
        if (cfg.model == "1m") {
            return run_1m_cpu(cfg, n_threads);
        }
        throw std::invalid_argument("unknown --model (expected 1p, bigram, or 1m): " + cfg.model);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
