#include "config.hpp"
#include "cuda_check.cuh"
#include "metrics.hpp"
#include "model_1p.cuh"
#include "relic.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>

int main(int argc, char** argv) {
    try {
        const axion_cuda::TrainConfig cfg = axion_cuda::parse_args(argc, argv);

        axion_cuda::print_device_banner(0);
        std::printf("model=1p params=%d init_w=%.6f target_w=%.6f samples=%d steps=%d lr=%.4f\n",
                    axion_cuda::Model1P::parameter_count(),
                    cfg.init_weight,
                    cfg.target_weight,
                    cfg.n_samples,
                    cfg.steps,
                    cfg.lr);

        const std::filesystem::path run_dir =
            std::filesystem::path(cfg.runs_root) / cfg.run_name;
        const std::filesystem::path relic_dir =
            std::filesystem::path(cfg.relics_root) / cfg.run_name;

        axion_cuda::Model1P model(cfg.n_samples, cfg.init_weight);

        // Save relic-0-PQ (initialized, untrained scalar parameter).
        axion_cuda::save_relic_1p(relic_dir / "relic-0-PQ.bin", 0, model.weight());

        axion_cuda::JsonlLogger logger(run_dir, cfg.big_rip_multiplier);

        axion_cuda::StepResult last{};
        for (int step = 0; step < cfg.steps; ++step) {
            model.generate_synthetic_batch(cfg.target_weight, cfg.seed, step);
            last = model.train_step(cfg.lr, cfg.grad_clip);

            const double step_s = static_cast<double>(last.step_ms) / 1000.0;
            const double samples_per_s =
                step_s > 0.0 ? static_cast<double>(cfg.n_samples) / step_s : 0.0;

            logger.log(axion_cuda::StepMetrics{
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

        axion_cuda::save_relic_1p(
            relic_dir / "final.bin", static_cast<uint64_t>(cfg.steps), model.weight());

        std::printf("done: final_w=%.6f target_w=%.6f metrics=%s relic=%s\n",
                    model.weight(),
                    cfg.target_weight,
                    logger.path().string().c_str(),
                    (relic_dir / "final.bin").string().c_str());
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
