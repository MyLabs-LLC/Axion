#include "cuda_check.cuh"
#include "data.hpp"
#include "metrics.hpp"
#include "model_bigram.cuh"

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

namespace {

struct BigramTrainConfig {
    std::string data_path = "data/fineweb_edu_100M.bin";
    std::string dtype = "uint8";
    int vocab_size = 256;
    size_t val_tokens = 0;
    bool allow_synthetic = false;
    int batch_tokens = 16384;
    int steps = 200;
    float lr = 3.0e-2f;
    float min_lr = 3.0e-3f;
    int warmup_steps = 20;
    float weight_decay = 0.01f;
    float grad_clip = 1.0f;
    int eval_every = 50;
    int val_batches = 4;
    int sample_tokens = 120;
    uint32_t seed = 1337;
    std::string run_name = "axino-bigram-smoke";
};

float cosine_lr(int step, int total_steps, const BigramTrainConfig& cfg) {
    if (step < cfg.warmup_steps) {
        return cfg.lr * static_cast<float>(step + 1) / static_cast<float>(std::max(1, cfg.warmup_steps));
    }
    const int decay_steps = std::max(1, total_steps - cfg.warmup_steps);
    const float progress =
        std::min(1.0f, static_cast<float>(step - cfg.warmup_steps) / static_cast<float>(decay_steps));
    const float cosine = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * progress));
    return cfg.min_lr + cosine * (cfg.lr - cfg.min_lr);
}

BigramTrainConfig parse_args(int argc, char** argv) {
    BigramTrainConfig cfg{};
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
                "  --data PATH          FineWeb-Edu memmap (.bin)\n"
                "  --dtype TYPE         uint8 (bytes, V=256) or uint16 (BPE) (default: uint8)\n"
                "  --vocab-size N       Vocabulary size (default: 256)\n"
                "  --val-tokens N       Held-out tail tokens in memmap (default: 0)\n"
                "  --allow-synthetic    Allow deterministic synthetic tokens if --data missing\n"
                "  --batch-tokens N     Tokens per step (default: 16384)\n"
                "  --steps N            Optimizer steps (default: 200)\n"
                "  --lr FLOAT           Peak learning rate (default: 0.03)\n"
                "  --min-lr FLOAT       Minimum cosine LR (default: 0.003)\n"
                "  --warmup-steps N     Linear warmup steps (default: 20)\n"
                "  --eval-every N       Eval interval (default: 50)\n"
                "  --val-batches N      Validation batches per eval (default: 4)\n"
                "  --sample-tokens N    Haloscope sample length after training (default: 120)\n"
                "  --seed N             Seed (default: 1337)\n"
                "  --run-name NAME      Run name (default: axino-bigram-smoke)\n",
                argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--data") {
            cfg.data_path = need(i, a);
        } else if (a == "--dtype") {
            cfg.dtype = need(i, a);
        } else if (a == "--vocab-size") {
            cfg.vocab_size = std::stoi(need(i, a));
        } else if (a == "--val-tokens") {
            cfg.val_tokens = static_cast<size_t>(std::stoull(need(i, a)));
        } else if (a == "--allow-synthetic") {
            cfg.allow_synthetic = true;
        } else if (a == "--batch-tokens") {
            cfg.batch_tokens = std::stoi(need(i, a));
        } else if (a == "--steps") {
            cfg.steps = std::stoi(need(i, a));
        } else if (a == "--lr") {
            cfg.lr = std::stof(need(i, a));
        } else if (a == "--min-lr") {
            cfg.min_lr = std::stof(need(i, a));
        } else if (a == "--warmup-steps") {
            cfg.warmup_steps = std::stoi(need(i, a));
        } else if (a == "--eval-every") {
            cfg.eval_every = std::stoi(need(i, a));
        } else if (a == "--val-batches") {
            cfg.val_batches = std::stoi(need(i, a));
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
    if (cfg.steps <= 0 || cfg.batch_tokens <= 0 || cfg.val_batches <= 0 || cfg.eval_every < 0) {
        throw std::invalid_argument(
            "--steps, --batch-tokens and --val-batches must be > 0; --eval-every must be >= 0");
    }
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const BigramTrainConfig cfg = parse_args(argc, argv);
        axino::print_device_banner(0);

        const auto dtype = axino::parse_token_dtype(cfg.dtype);
        axino::TokenSource corpus(
            cfg.data_path, cfg.vocab_size, dtype, cfg.val_tokens, cfg.allow_synthetic);
        axino::ModelBigram model(cfg.vocab_size, cfg.batch_tokens, cfg.seed);

        std::printf(
            "model=axino-bigram params=%zu vocab=%d source=%s train_tokens=%zu val_tokens=%zu "
            "batch_tokens=%d steps=%d\n",
            model.parameter_count(),
            cfg.vocab_size,
            corpus.is_synthetic() ? "synthetic" : cfg.data_path.c_str(),
            corpus.train_tokens(),
            corpus.val_tokens(),
            cfg.batch_tokens,
            cfg.steps);

        const std::filesystem::path run_dir = std::filesystem::path("output/runs") / cfg.run_name;
        const std::filesystem::path relic_dir = std::filesystem::path("output/relics") / cfg.run_name;
        model.save_relic(relic_dir / "relic-0-PQ.bin", 0);

        axino::JsonlLogger logger(run_dir);
        std::vector<uint32_t> h_x(static_cast<size_t>(cfg.batch_tokens));
        std::vector<uint32_t> h_y(static_cast<size_t>(cfg.batch_tokens));

        for (int step = 0; step < cfg.steps; ++step) {
            const auto t0 = std::chrono::steady_clock::now();
            corpus.batch_for_step(step, 0, 1, 1, cfg.batch_tokens, cfg.seed, false, h_x, h_y);
            const float loss = model.forward_backward(h_x, h_y, true, 1.0f);
            const float lr = cosine_lr(step, cfg.steps, cfg);
            const float grad_norm = model.adamw_step(lr, cfg.weight_decay, cfg.grad_clip, step + 1);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto t1 = std::chrono::steady_clock::now();

            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double tok_s = ms > 0.0 ? (static_cast<double>(cfg.batch_tokens) / (ms / 1000.0)) : 0.0;

            axino::StepMetrics metrics{
                .step = step,
                .optimizer_step = step + 1,
                .loss = static_cast<double>(loss),
                .grad = static_cast<double>(grad_norm),
                .weight = 0.0,
                .lr = static_cast<double>(lr),
                .step_ms = ms,
                .samples_per_s = tok_s,
            };
            logger.check(metrics);

            if (cfg.eval_every > 0 && corpus.val_tokens() > static_cast<size_t>(cfg.batch_tokens + 1) &&
                ((step + 1) % cfg.eval_every == 0 || step + 1 == cfg.steps)) {
                double val_sum = 0.0;
                for (int b = 0; b < cfg.val_batches; ++b) {
                    corpus.batch_for_step(b, 0, 1, 1, cfg.batch_tokens, cfg.seed, true, h_x, h_y);
                    val_sum += static_cast<double>(model.eval_loss(h_x, h_y));
                }
                const double val_ce = val_sum / static_cast<double>(cfg.val_batches);
                metrics.val_loss = val_ce;
                metrics.val_ppl = std::exp(std::min(20.0, val_ce));
                std::printf("  [val] step=%d val_ce=%.4f val_ppl=%.2f\n", step + 1, val_ce, *metrics.val_ppl);
            }
            logger.write(metrics);

            if (step == 0 || (step + 1) % 25 == 0 || step + 1 == cfg.steps) {
                std::printf("step=%4d/%d loss=%.4f ppl=%.2f grad_norm=%.4f lr=%.5f tok/s=%.0f\n",
                            step + 1,
                            cfg.steps,
                            loss,
                            std::exp(std::min(20.0f, loss)),
                            grad_norm,
                            lr,
                            tok_s);
            }
        }

        model.save_relic(relic_dir / "final.bin", static_cast<uint64_t>(cfg.steps));

        if (cfg.sample_tokens > 0) {
            const uint32_t start_tok = (dtype == axino::TokenDtype::Uint8) ? static_cast<uint32_t>('T') : 1u;
            const auto toks = model.sample(start_tok, cfg.sample_tokens, 0.9f, 40, cfg.seed);
            std::printf("--- haloscope sample (%d tokens) ---\n", cfg.sample_tokens);
            if (dtype == axino::TokenDtype::Uint8) {
                for (uint32_t tok : toks) {
                    const char c = (tok >= 32 && tok < 127) || tok == '\n' ? static_cast<char>(tok) : '.';
                    std::putchar(c);
                }
                std::putchar('\n');
            } else {
                for (size_t i = 0; i < std::min<size_t>(toks.size(), 32); ++i) {
                    std::printf("%u ", toks[i]);
                }
                std::printf("...\n");
            }
        }

        std::printf("done: metrics=%s relic=%s\n",
                    logger.path().string().c_str(),
                    (relic_dir / "final.bin").string().c_str());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
