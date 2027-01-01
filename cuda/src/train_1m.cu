#include "cuda_check.cuh"
#include "data.hpp"
#include "export_targets.hpp"
#include "metrics.hpp"
#include "model_1m.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

struct Train1MConfig {
    axino::Model1MConfig model{.precision = axino::Precision::MXFP6};
    std::string data_path = "data/fineweb_edu_100M.bin";
    std::string dtype = "uint16";
    size_t val_tokens = 0;
    bool allow_synthetic = false;
    std::string load_relic = "";
    bool sample_only = false;
    bool resume = false;
    int micro_batch = 8;
    int n_microbatches = 4;
    int steps = 200;
    float lr = 3.0e-3f;
    float min_lr = 3.0e-4f;
    int warmup_steps = 20;
    float weight_decay = 0.1f;
    float grad_clip = 1.0f;
    int eval_every = 50;
    int val_batches = 4;
    int checkpoint_every = 500;
    int keep_checkpoints = 2;
    int max_consecutive_skips = 5;
    int sample_tokens = 80;
    uint32_t seed = 1337;
    std::string run_name = "axino-1m-smoke";
};

// Set by SIGINT/SIGTERM; the training loop checkpoints at the next step boundary and exits.
std::atomic<int> g_stop_signal{0};

void handle_stop_signal(int sig) {
    g_stop_signal.store(sig);
}

float cosine_lr(int step, int total_steps, const Train1MConfig& cfg) {
    if (step < cfg.warmup_steps) {
        return cfg.lr * static_cast<float>(step + 1) / static_cast<float>(std::max(1, cfg.warmup_steps));
    }
    const int decay_steps = std::max(1, total_steps - cfg.warmup_steps);
    const float progress =
        std::min(1.0f, static_cast<float>(step - cfg.warmup_steps) / static_cast<float>(decay_steps));
    const float cosine = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * progress));
    return cfg.min_lr + cosine * (cfg.lr - cfg.min_lr);
}

Train1MConfig parse_args(int argc, char** argv) {
    Train1MConfig cfg{};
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
                "  --dtype TYPE         uint16 (BPE) or uint8 (bytes) (default: uint16)\n"
                "  --vocab-size N       Vocabulary size (default: 4096)\n"
                "  --d-model N          Hidden size (default: 128)\n"
                "  --n-layers N         Transformer layers (default: 6)\n"
                "  --n-heads N          Attention heads (default: 4)\n"
                "  --d-ff N             MLP inner width (default: 512)\n"
                "  --seq-len N          Sequence length (default: 512)\n"
                "  --precision MODE     fp6 (OCP MXFP6), bf16, or fp32 (default: fp6)\n"
                "  --val-tokens N       Held-out tail tokens in memmap (default: 0)\n"
                "  --allow-synthetic    Allow synthetic tokens if --data missing\n"
                "  --load-relic PATH    Load existing AXINO6M/AXINO1M relic before train/sample\n"
                "  --sample-only        Skip training and run CUDA haloscope inference\n"
                "  --resume             Continue from the newest output/relics/<run>/ckpt-step*.axinock\n"
                "                       (weights, AdamW state, step, LR schedule); starts fresh if none\n"
                "  --checkpoint-every N Save a resumable checkpoint every N steps, 0 = off (default: 500)\n"
                "  --keep-checkpoints N Newest checkpoints kept per run (default: 2)\n"
                "  --max-consecutive-skips N  Abort after N consecutive non-finite steps (default: 5)\n"
                "  --micro-batch N      Micro-batch sequences (default: 8)\n"
                "  --n-microbatches N   Gradient accumulation microbatches (default: 4)\n"
                "  --steps N            Optimizer steps (default: 200)\n"
                "  --lr FLOAT           Peak LR (default: 0.003)\n"
                "  --min-lr FLOAT       Min cosine LR (default: 0.0003)\n"
                "  --warmup-steps N     Linear warmup steps (default: 20)\n"
                "  --weight-decay F     AdamW weight decay (default: 0.1)\n"
                "  --grad-clip F        Global grad L2 clip (default: 1.0)\n"
                "  --eval-every N       Validation interval (default: 50)\n"
                "  --val-batches N      Validation micro-batches per eval (default: 4)\n"
                "  --sample-tokens N    Haloscope sample tokens after training (default: 80)\n"
                "  --seed N             Seed (default: 1337)\n"
                "  --run-name NAME      Run directory name (default: axino-1m-smoke)\n",
                argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--data") {
            cfg.data_path = need(i, a);
        } else if (a == "--dtype") {
            cfg.dtype = need(i, a);
        } else if (a == "--vocab-size") {
            cfg.model.vocab_size = std::stoi(need(i, a));
        } else if (a == "--d-model") {
            cfg.model.d_model = std::stoi(need(i, a));
        } else if (a == "--n-layers") {
            cfg.model.n_layers = std::stoi(need(i, a));
        } else if (a == "--n-heads") {
            cfg.model.n_heads = std::stoi(need(i, a));
        } else if (a == "--d-ff") {
            cfg.model.d_ff = std::stoi(need(i, a));
        } else if (a == "--seq-len") {
            cfg.model.seq_len = std::stoi(need(i, a));
        } else if (a == "--precision") {
            cfg.model.precision = axino::parse_precision(need(i, a));
        } else if (a == "--val-tokens") {
            cfg.val_tokens = static_cast<size_t>(std::stoull(need(i, a)));
        } else if (a == "--allow-synthetic") {
            cfg.allow_synthetic = true;
        } else if (a == "--load-relic") {
            cfg.load_relic = need(i, a);
        } else if (a == "--sample-only") {
            cfg.sample_only = true;
        } else if (a == "--resume") {
            cfg.resume = true;
        } else if (a == "--checkpoint-every") {
            cfg.checkpoint_every = std::stoi(need(i, a));
        } else if (a == "--keep-checkpoints") {
            cfg.keep_checkpoints = std::stoi(need(i, a));
        } else if (a == "--max-consecutive-skips") {
            cfg.max_consecutive_skips = std::stoi(need(i, a));
        } else if (a == "--micro-batch") {
            cfg.micro_batch = std::stoi(need(i, a));
        } else if (a == "--n-microbatches") {
            cfg.n_microbatches = std::stoi(need(i, a));
        } else if (a == "--steps") {
            cfg.steps = std::stoi(need(i, a));
        } else if (a == "--lr") {
            cfg.lr = std::stof(need(i, a));
        } else if (a == "--min-lr") {
            cfg.min_lr = std::stof(need(i, a));
        } else if (a == "--warmup-steps") {
            cfg.warmup_steps = std::stoi(need(i, a));
        } else if (a == "--weight-decay") {
            cfg.weight_decay = std::stof(need(i, a));
        } else if (a == "--grad-clip") {
            cfg.grad_clip = std::stof(need(i, a));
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

    if (cfg.steps <= 0 || cfg.micro_batch <= 0 || cfg.n_microbatches <= 0) {
        throw std::invalid_argument("--steps, --micro-batch and --n-microbatches must be > 0");
    }
    if (cfg.eval_every < 0 || cfg.val_batches <= 0 || cfg.checkpoint_every < 0 || cfg.keep_checkpoints <= 0 ||
        cfg.max_consecutive_skips < 0) {
        throw std::invalid_argument(
            "--eval-every, --checkpoint-every and --max-consecutive-skips must be >= 0; "
            "--val-batches and --keep-checkpoints must be > 0");
    }
    if (cfg.resume && !cfg.load_relic.empty()) {
        throw std::invalid_argument("--resume and --load-relic are mutually exclusive");
    }
    return cfg;
}

// ----------------------------------------------------------------------------------------------
// Checkpoint files: output/relics/<run>/ckpt-step00001234.axinock
// ----------------------------------------------------------------------------------------------
constexpr std::string_view kCkptPrefix = "ckpt-step";
constexpr std::string_view kCkptSuffix = ".axinock";

fs::path checkpoint_path(const fs::path& relic_dir, uint64_t step) {
    char name[64];
    std::snprintf(name, sizeof(name), "ckpt-step%08" PRIu64 ".axinock", step);
    return relic_dir / name;
}

// Checkpoints in `relic_dir`, newest step first.
std::vector<std::pair<uint64_t, fs::path>> list_checkpoints(const fs::path& relic_dir) {
    std::vector<std::pair<uint64_t, fs::path>> out;
    std::error_code ec;
    if (!fs::is_directory(relic_dir, ec)) {
        return out;
    }
    for (const auto& entry : fs::directory_iterator(relic_dir, ec)) {
        const std::string name = entry.path().filename().string();
        if (!entry.is_regular_file() || !name.starts_with(kCkptPrefix) || !name.ends_with(kCkptSuffix)) {
            continue;
        }
        const std::string digits =
            name.substr(kCkptPrefix.size(), name.size() - kCkptPrefix.size() - kCkptSuffix.size());
        if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos) {
            continue;
        }
        out.emplace_back(std::stoull(digits), entry.path());
    }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    return out;
}

void prune_checkpoints(const fs::path& relic_dir, int keep) {
    const auto ckpts = list_checkpoints(relic_dir);
    for (size_t i = static_cast<size_t>(keep); i < ckpts.size(); ++i) {
        std::error_code ec;
        fs::remove(ckpts[i].second, ec);
    }
}

// `prune` is false for emergency saves (Big Rip, repeated non-finite steps) so checkpoints from
// before the trouble started are never deleted.
void save_checkpoint(axino::Model1M& model,
                     const fs::path& relic_dir,
                     const Train1MConfig& cfg,
                     uint64_t completed_steps,
                     uint64_t skipped_steps,
                     bool prune = true) {
    const fs::path path = checkpoint_path(relic_dir, completed_steps);
    const auto t0 = std::chrono::steady_clock::now();
    model.save_checkpoint(path,
                          axino::CheckpointMeta{
                              .step = completed_steps,
                              .skipped_steps = skipped_steps,
                              .total_steps = static_cast<uint32_t>(cfg.steps),
                              .micro_batch = static_cast<uint32_t>(cfg.micro_batch),
                              .n_microbatches = static_cast<uint32_t>(cfg.n_microbatches),
                              .data_seed = cfg.seed,
                          });
    if (prune) {
        prune_checkpoints(relic_dir, cfg.keep_checkpoints);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  [ckpt] step=%" PRIu64 " %s (%.0f ms)\n", completed_steps, path.string().c_str(), ms);
    std::fflush(stdout);
}

// Loads the newest readable checkpoint; falls back to older ones if the newest is damaged.
std::optional<axino::CheckpointMeta> resume_from_checkpoint(axino::Model1M& model,
                                                            const fs::path& relic_dir,
                                                            const Train1MConfig& cfg) {
    for (const auto& [step, path] : list_checkpoints(relic_dir)) {
        axino::CheckpointMeta meta{};
        try {
            meta = model.load_checkpoint(path);
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "warning: skipping unreadable checkpoint %s: %s\n", path.string().c_str(), ex.what());
            continue;
        }
        if (meta.total_steps != static_cast<uint32_t>(cfg.steps) ||
            meta.micro_batch != static_cast<uint32_t>(cfg.micro_batch) ||
            meta.n_microbatches != static_cast<uint32_t>(cfg.n_microbatches) || meta.data_seed != cfg.seed) {
            throw std::invalid_argument(
                "checkpoint " + path.string() + " was written with --steps " + std::to_string(meta.total_steps) +
                " --micro-batch " + std::to_string(meta.micro_batch) + " --n-microbatches " +
                std::to_string(meta.n_microbatches) + " --seed " + std::to_string(meta.data_seed) +
                "; resume with the same values (they fix the LR schedule and data order)");
        }
        std::printf("Resumed %s at step %" PRIu64 "/%d (skipped so far: %" PRIu64 ")\n",
                    path.string().c_str(),
                    meta.step,
                    cfg.steps,
                    meta.skipped_steps);
        return meta;
    }
    return std::nullopt;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Train1MConfig cfg = parse_args(argc, argv);
        axino::print_device_banner(0);

        const auto dtype = axino::parse_token_dtype(cfg.dtype);
        axino::Model1M model(cfg.model, cfg.sample_only ? 1 : cfg.micro_batch, cfg.seed);
        if (!cfg.load_relic.empty()) {
            const uint64_t loaded_step = model.load_relic_auto(cfg.load_relic);
            std::printf("Loaded relic %s (step=%ju)\n",
                        cfg.load_relic.c_str(),
                        static_cast<uintmax_t>(loaded_step));
        }

        const int tokens_per_step = cfg.micro_batch * cfg.n_microbatches * cfg.model.seq_len;
        const double act_mb = static_cast<double>(model.activation_vram_bytes()) / (1024.0 * 1024.0);
        const double total_mb = static_cast<double>(model.total_vram_bytes()) / (1024.0 * 1024.0);

        if (!cfg.sample_only) {
            axino::TokenSource corpus(
                cfg.data_path, cfg.model.vocab_size, dtype, cfg.val_tokens, cfg.allow_synthetic);
            std::printf(
                "model=axino-1m precision=%s params=%zu shape=(V=%d d=%d L=%d H=%d ff=%d S=%d) "
                "vram=(act=%.1fMiB total=%.1fMiB) source=%s tok/step=%d steps=%d\n",
                axino::precision_name(cfg.model.precision),
                model.parameter_count(),
                cfg.model.vocab_size,
                cfg.model.d_model,
                cfg.model.n_layers,
                cfg.model.n_heads,
                cfg.model.d_ff,
                cfg.model.seq_len,
                act_mb,
                total_mb,
                corpus.is_synthetic() ? "synthetic" : cfg.data_path.c_str(),
                tokens_per_step,
                cfg.steps);

            const fs::path run_dir = fs::path("output/runs") / cfg.run_name;
            const fs::path relic_dir = fs::path("output/relics") / cfg.run_name;

            uint64_t start_step = 0;
            uint64_t skipped_total = 0;
            if (cfg.resume) {
                if (const auto meta = resume_from_checkpoint(model, relic_dir, cfg)) {
                    start_step = meta->step;
                    skipped_total = meta->skipped_steps;
                } else {
                    std::printf("No checkpoint under %s; starting a fresh run\n", relic_dir.string().c_str());
                }
            }
            if (start_step == 0) {
                // A fresh run owns this run directory: drop checkpoints and metrics of earlier runs
                // with the same name so --resume can never mix two runs.
                for (const auto& [step, path] : list_checkpoints(relic_dir)) {
                    std::error_code ec;
                    fs::remove(path, ec);
                }
                if (cfg.model.precision == axino::Precision::MXFP6) {
                    model.save_relic_mxfp6(relic_dir / "relic-0-PQ-mxfp6.bin", 0);
                } else {
                    model.save_relic(relic_dir / "relic-0-PQ.bin", 0);
                }
            }

            axino::JsonlLogger logger(run_dir);
            logger.resume_at(static_cast<int>(start_step));

            std::signal(SIGINT, handle_stop_signal);
            std::signal(SIGTERM, handle_stop_signal);

            const size_t mb_tokens =
                static_cast<size_t>(cfg.micro_batch) * static_cast<size_t>(cfg.model.seq_len);
            std::vector<uint32_t> h_x(mb_tokens);
            std::vector<uint32_t> h_y(mb_tokens);
            const float grad_scale = 1.0f / static_cast<float>(cfg.n_microbatches);
            const bool can_eval = corpus.val_tokens() > static_cast<size_t>(cfg.model.seq_len + 1);
            int consecutive_skips = 0;

            for (int step = static_cast<int>(start_step); step < cfg.steps; ++step) {
                const auto t0 = std::chrono::steady_clock::now();
                model.zero_grad();
                double step_loss = 0.0;

                for (int mb = 0; mb < cfg.n_microbatches; ++mb) {
                    corpus.batch_for_step(step,
                                          mb,
                                          cfg.micro_batch,
                                          cfg.n_microbatches,
                                          cfg.model.seq_len,
                                          cfg.seed,
                                          false,
                                          h_x,
                                          h_y);
                    step_loss += static_cast<double>(
                        model.forward_backward(h_x, h_y, cfg.micro_batch, cfg.model.seq_len, grad_scale));
                }
                step_loss /= static_cast<double>(cfg.n_microbatches);

                const float lr = cosine_lr(step, cfg.steps, cfg);
                const float grad_norm = model.compute_grad_norm();
                axino::StepMetrics metrics{
                    .step = step,
                    .optimizer_step = step + 1,
                    .loss = step_loss,
                    .grad = static_cast<double>(grad_norm),
                    .weight = 0.0,
                    .lr = static_cast<double>(lr),
                };

                if (!std::isfinite(step_loss) || !std::isfinite(grad_norm)) {
                    // Skip the update: params, AdamW moments and the Big Rip window stay untouched.
                    metrics.skipped = true;
                    ++skipped_total;
                    ++consecutive_skips;
                    std::printf("step=%4d/%d SKIPPED non-finite loss=%g grad_norm=%g (%d in a row, %" PRIu64
                                " total)\n",
                                step + 1,
                                cfg.steps,
                                step_loss,
                                static_cast<double>(grad_norm),
                                consecutive_skips,
                                skipped_total);
                    if (consecutive_skips > cfg.max_consecutive_skips) {
                        logger.write(metrics);
                        save_checkpoint(
                            model, relic_dir, cfg, static_cast<uint64_t>(step + 1), skipped_total, /*prune=*/false);
                        throw axino::BigRipError("Big Rip: " + std::to_string(consecutive_skips) +
                                                 " consecutive non-finite steps at optimizer_step=" +
                                                 std::to_string(step + 1));
                    }
                } else {
                    consecutive_skips = 0;
                    try {
                        logger.check(metrics);
                    } catch (const axino::BigRipError&) {
                        // The spike's gradient has not been applied: this state is the last good one.
                        save_checkpoint(
                            model, relic_dir, cfg, static_cast<uint64_t>(step), skipped_total, /*prune=*/false);
                        std::fprintf(stderr,
                                     "Big Rip at step %d; resume with --resume (optionally lower --lr)\n",
                                     step + 1);
                        throw;
                    }
                    (void)model.apply_adamw(grad_norm, lr, cfg.weight_decay, cfg.grad_clip, step + 1);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                metrics.step_ms = ms;
                metrics.samples_per_s =
                    ms > 0.0 ? (static_cast<double>(tokens_per_step) / (ms / 1000.0)) : 0.0;

                if (!metrics.skipped && (step == 0 || (step + 1) % 10 == 0 || step + 1 == cfg.steps)) {
                    std::printf("step=%4d/%d loss=%.4f ppl=%.2f grad_norm=%.4f lr=%.5f tok/s=%.0f ms=%.1f\n",
                                step + 1,
                                cfg.steps,
                                step_loss,
                                std::exp(std::min(20.0, step_loss)),
                                grad_norm,
                                lr,
                                metrics.samples_per_s,
                                ms);
                }

                if (cfg.eval_every > 0 && can_eval && ((step + 1) % cfg.eval_every == 0 || step + 1 == cfg.steps)) {
                    double val_sum = 0.0;
                    for (int b = 0; b < cfg.val_batches; ++b) {
                        corpus.batch_for_step(b,
                                              0,
                                              cfg.micro_batch,
                                              cfg.n_microbatches,
                                              cfg.model.seq_len,
                                              cfg.seed,
                                              true,
                                              h_x,
                                              h_y);
                        val_sum += static_cast<double>(
                            model.eval_loss(h_x, h_y, cfg.micro_batch, cfg.model.seq_len));
                    }
                    const double val_ce = val_sum / static_cast<double>(cfg.val_batches);
                    metrics.val_loss = val_ce;
                    metrics.val_ppl = std::exp(std::min(20.0, val_ce));
                    std::printf("  [val] step=%d val_ce=%.4f val_ppl=%.2f (%zu tokens)\n",
                                step + 1,
                                val_ce,
                                *metrics.val_ppl,
                                static_cast<size_t>(cfg.val_batches) * mb_tokens);
                }

                logger.write(metrics);

                const auto completed = static_cast<uint64_t>(step + 1);
                const int stop_signal = g_stop_signal.load();
                if (stop_signal != 0) {
                    save_checkpoint(model, relic_dir, cfg, completed, skipped_total);
                    std::printf("Stopped by signal %d after step %" PRIu64 "; continue with --resume\n",
                                stop_signal,
                                completed);
                    return 128 + stop_signal;
                }
                if (cfg.checkpoint_every > 0 && completed % static_cast<uint64_t>(cfg.checkpoint_every) == 0 &&
                    completed < static_cast<uint64_t>(cfg.steps)) {
                    save_checkpoint(model, relic_dir, cfg, completed, skipped_total);
                }
            }

            if (skipped_total > 0) {
                std::printf("warning: %" PRIu64 " of %d steps were skipped (non-finite loss/gradients)\n",
                            skipped_total,
                            cfg.steps);
            }

            const fs::path mxfp6_relic = relic_dir / "final-mxfp6.bin";
            model.save_relic_mxfp6(mxfp6_relic, static_cast<uint64_t>(cfg.steps));
            if (cfg.model.precision != axino::Precision::MXFP6) {
                model.save_relic(relic_dir / "final.bin", static_cast<uint64_t>(cfg.steps));
            }
            const auto exported =
                axino::export_three_target_relics(mxfp6_relic, relic_dir / "targets", cfg.run_name);
            const double relic_mb = static_cast<double>(exported.bytes_per_file) / (1024.0 * 1024.0);
            std::printf(
                "done: metrics=%s\n"
                "  3 inference targets exported (%.2f MiB each, OCP MXFP6 E2M3):\n"
                "    [cuda]      %s\n"
                "    [apple-gpu] %s\n"
                "    [intel-cpu] %s\n",
                logger.path().string().c_str(),
                relic_mb,
                exported.cuda_path.string().c_str(),
                exported.apple_path.string().c_str(),
                exported.intel_cpu_path.string().c_str());
        } else {
            std::printf(
                "model=axino-1m mode=cuda-infer precision=%s params=%zu vram=(total=%.1fMiB)\n",
                axino::precision_name(cfg.model.precision),
                model.parameter_count(),
                total_mb);
        }

        if (cfg.sample_tokens > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<uint32_t> prompt;
            if (dtype == axino::TokenDtype::Uint8) {
                const std::string p = "The ";
                for (char c : p) {
                    prompt.push_back(static_cast<uint8_t>(c));
                }
            } else {
                prompt.push_back(1u);
            }
            const auto toks = model.sample(prompt, cfg.sample_tokens, 0.9f, 40, cfg.seed);
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const double gen_tok_s = ms > 0.0 ? (static_cast<double>(cfg.sample_tokens) / (ms / 1000.0)) : 0.0;
            std::printf("--- cuda haloscope (%d new tokens, %.1f tok/s, %.1f ms) ---\n",
                        cfg.sample_tokens,
                        gen_tok_s,
                        ms);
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
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
