#include "config.hpp"
#include "cuda_check.cuh"
#include "data.hpp"
#include "metrics.hpp"
#include "model_1p.cuh"
#include "relic.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <vector>

int main(int argc, char** argv) {
    try {
        const axino::TrainConfig cfg = axino::parse_args(argc, argv);

        axino::print_device_banner(0);
        const bool use_corpus = !cfg.data_path.empty();
        std::unique_ptr<axino::TokenSource> corpus;
        if (use_corpus) {
            corpus = std::make_unique<axino::TokenSource>(
                cfg.data_path,
                cfg.vocab_size,
                axino::parse_token_dtype(cfg.dtype),
                cfg.val_tokens,
                /*allow_synthetic=*/false);
            std::printf(
                "model=axino-1p params=%d source=memmap(%s) dtype=%s vocab=%d "
                "train_tokens=%zu val_tokens=%zu samples=%d steps=%d lr=%.4f\n",
                axino::Model1P::parameter_count(),
                cfg.data_path.c_str(),
                cfg.dtype.c_str(),
                cfg.vocab_size,
                corpus->train_tokens(),
                corpus->val_tokens(),
                cfg.n_samples,
                cfg.steps,
                cfg.lr);
        } else {
            std::printf(
                "model=axino-1p params=%d source=synthetic init_w=%.6f target_w=%.6f "
                "samples=%d steps=%d lr=%.4f\n",
                axino::Model1P::parameter_count(),
                cfg.init_weight,
                cfg.target_weight,
                cfg.n_samples,
                cfg.steps,
                cfg.lr);
        }

        const std::filesystem::path run_dir =
            std::filesystem::path(cfg.runs_root) / cfg.run_name;
        const std::filesystem::path relic_dir =
            std::filesystem::path(cfg.relics_root) / cfg.run_name;

        axino::Model1P model(cfg.n_samples, cfg.init_weight);

        // Save relic-0-PQ (initialized, untrained scalar parameter).
        axino::save_relic_1p(relic_dir / "relic-0-PQ.bin", 0, model.weight());

        axino::JsonlLogger logger(run_dir, cfg.big_rip_multiplier);

        std::vector<uint32_t> tok_x;
        std::vector<uint32_t> tok_y;
        std::vector<float> h_x;
        std::vector<float> h_y;
        if (use_corpus) {
            tok_x.resize(static_cast<size_t>(cfg.n_samples));
            tok_y.resize(static_cast<size_t>(cfg.n_samples));
            h_x.resize(static_cast<size_t>(cfg.n_samples));
            h_y.resize(static_cast<size_t>(cfg.n_samples));
        }
        const float inv_vocab = 1.0f / static_cast<float>(cfg.vocab_size);

        axino::StepResult last{};
        for (int step = 0; step < cfg.steps; ++step) {
            if (use_corpus) {
                corpus->batch_for_step(step,
                                       /*microbatch=*/0,
                                       /*micro_batch=*/1,
                                       /*n_microbatches=*/1,
                                       /*seq_len=*/cfg.n_samples,
                                       cfg.seed,
                                       /*val_split=*/false,
                                       tok_x,
                                       tok_y);
                for (int i = 0; i < cfg.n_samples; ++i) {
                    const auto idx = static_cast<size_t>(i);
                    h_x[idx] = static_cast<float>(tok_x[idx]) * inv_vocab;
                    h_y[idx] = static_cast<float>(tok_y[idx]) * inv_vocab;
                }
                model.upload_batch(h_x, h_y);
            } else {
                model.generate_synthetic_batch(cfg.target_weight, cfg.seed, step);
            }

            last = model.train_step(cfg.lr, cfg.grad_clip);

            const double step_s = static_cast<double>(last.step_ms) / 1000.0;
            const double samples_per_s =
                step_s > 0.0 ? static_cast<double>(cfg.n_samples) / step_s : 0.0;

            logger.log(axino::StepMetrics{
                .step = step,
                .optimizer_step = step + 1,
                .loss = static_cast<double>(last.loss),
                .grad = static_cast<double>(last.grad),
                .weight = static_cast<double>(last.weight),
                .lr = static_cast<double>(cfg.lr),
                .step_ms = static_cast<double>(last.step_ms),
                .samples_per_s = samples_per_s,
            });

            if (step == 0 || (step + 1) % 20 == 0 || step + 1 == cfg.steps) {
                if (use_corpus) {
                    std::printf("step=%4d/%d loss=%.8f grad=%+.6f w=%.6f ms=%.3f\n",
                                step + 1,
                                cfg.steps,
                                last.loss,
                                last.grad,
                                last.weight,
                                last.step_ms);
                } else {
                    std::printf("step=%4d/%d loss=%.8f grad=%+.6f w=%.6f (err=%.6f) ms=%.3f\n",
                                step + 1,
                                cfg.steps,
                                last.loss,
                                last.grad,
                                last.weight,
                                std::fabs(last.weight - cfg.target_weight),
                                last.step_ms);
                }
            }
        }

        axino::save_relic_1p(
            relic_dir / "final.bin", static_cast<uint64_t>(cfg.steps), model.weight());

        std::printf("done: final_w=%.6f metrics=%s relic=%s\n",
                    model.weight(),
                    logger.path().string().c_str(),
                    (relic_dir / "final.bin").string().c_str());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
