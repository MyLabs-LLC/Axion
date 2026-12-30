#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace axion_cuda {

struct StepMetrics {
    int step = 0;
    int optimizer_step = 1;
    double loss = 0.0;
    double grad = 0.0;
    double weight = 0.0;
    double lr = 0.0;
    double step_ms = 0.0;
    double samples_per_s = 0.0;
};

// JSONL metrics logger with Axion's Big Rip divergence guard:
// halts on NaN/Inf loss or when loss exceeds `multiplier` * trailing 20-step median.
class JsonlLogger {
  public:
    explicit JsonlLogger(const std::filesystem::path& run_dir,
                         double big_rip_multiplier = 3.0)
        : path_(run_dir / "metrics.jsonl"),
          big_rip_multiplier_(big_rip_multiplier) {
        std::filesystem::create_directories(run_dir);
        out_.open(path_, std::ios::out | std::ios::app);
        if (!out_) {
            throw std::runtime_error("failed to open metrics file: " + path_.string());
        }
    }

    void log(const StepMetrics& m) {
        if (!std::isfinite(m.loss)) {
            throw std::runtime_error("Big Rip: non-finite loss at optimizer_step=" +
                                     std::to_string(m.optimizer_step));
        }
        if (losses_.size() >= 20) {
            std::vector<double> window(losses_.end() - 20, losses_.end());
            std::sort(window.begin(), window.end());
            const double median = window[10];
            if (median > 0.0 && m.loss > big_rip_multiplier_ * median) {
                throw std::runtime_error("Big Rip: loss spike (" +
                                         std::to_string(m.loss) + " > " +
                                         std::to_string(big_rip_multiplier_ * median) +
                                         ") at optimizer_step=" +
                                         std::to_string(m.optimizer_step));
            }
        }
        losses_.push_back(m.loss);

        std::ostringstream line;
        line << std::setprecision(9)
             << "{"
             << "\"grad\": " << m.grad << ", "
             << "\"loss\": " << m.loss << ", "
             << "\"lr\": " << m.lr << ", "
             << "\"optimizer_step\": " << m.optimizer_step << ", "
             << "\"samples_per_s\": " << m.samples_per_s << ", "
             << "\"step\": " << m.step << ", "
             << "\"step_ms\": " << m.step_ms << ", "
             << "\"weight\": " << m.weight
             << "}\n";
        out_ << line.str();
        out_.flush();
    }

    const std::filesystem::path& path() const { return path_; }

  private:
    std::filesystem::path path_;
    double big_rip_multiplier_;
    std::ofstream out_;
    std::vector<double> losses_;
};

}  // namespace axion_cuda
