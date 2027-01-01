#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace axino {

struct StepMetrics {
    int step = 0;
    int optimizer_step = 1;
    double loss = 0.0;
    double grad = 0.0;
    double weight = 0.0;
    double lr = 0.0;
    double step_ms = 0.0;
    double samples_per_s = 0.0;
    // Held-out evaluation attached to this optimizer step (same keys as src/axion/train_pipeline.py).
    std::optional<double> val_loss{};
    std::optional<double> val_ppl{};
    // The optimizer update was skipped because the loss or gradient norm was not finite.
    bool skipped = false;
};

// Thrown by the Big Rip divergence guard, so trainers can checkpoint before exiting.
class BigRipError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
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
        open_append();
    }

    // Throws BigRipError if this step's loss should stop training. Does not write anything.
    void check(const StepMetrics& m) const {
        if (!std::isfinite(m.loss)) {
            throw BigRipError("Big Rip: non-finite loss at optimizer_step=" +
                              std::to_string(m.optimizer_step));
        }
        if (losses_.size() >= kWindow) {
            std::vector<double> window(losses_.end() - kWindow, losses_.end());
            std::sort(window.begin(), window.end());
            const double median = window[kWindow / 2];
            if (median > 0.0 && m.loss > big_rip_multiplier_ * median) {
                throw BigRipError("Big Rip: loss spike (" + std::to_string(m.loss) + " > " +
                                  std::to_string(big_rip_multiplier_ * median) +
                                  ") at optimizer_step=" + std::to_string(m.optimizer_step));
            }
        }
    }

    // Appends one row. Skipped rows are recorded but never enter the Big Rip window.
    void write(const StepMetrics& m) {
        if (!m.skipped && std::isfinite(m.loss)) {
            losses_.push_back(m.loss);
        }
        out_ << format_row(m);
        out_.flush();
    }

    void log(const StepMetrics& m) {
        check(m);
        write(m);
    }

    // Keeps only rows with optimizer_step <= `completed_steps` (atomic rewrite) and refills the
    // Big Rip window from them, so a resumed run guards against spikes from its first step.
    void resume_at(int completed_steps) {
        out_.close();
        std::vector<std::string> kept;
        losses_.clear();
        {
            std::ifstream in(path_);
            std::string line;
            while (std::getline(in, line)) {
                const auto step = parse_field(line, "optimizer_step");
                if (!step || *step > static_cast<double>(completed_steps)) {
                    continue;
                }
                kept.push_back(line);
                const auto loss = parse_field(line, "loss");
                if (loss && std::isfinite(*loss) && line.find("\"skipped\": true") == std::string::npos) {
                    losses_.push_back(*loss);
                }
            }
        }
        const std::filesystem::path tmp = path_.string() + ".tmp";
        {
            std::ofstream out(tmp, std::ios::out | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("failed to rewrite metrics file: " + tmp.string());
            }
            for (const auto& line : kept) {
                out << line << '\n';
            }
            if (!out) {
                throw std::runtime_error("failed to rewrite metrics file: " + tmp.string());
            }
        }
        std::filesystem::rename(tmp, path_);
        open_append();
    }

    [[nodiscard]] const std::filesystem::path& path() const { return path_; }
    [[nodiscard]] size_t guard_window_size() const { return std::min(losses_.size(), kWindow); }

  private:
    static constexpr size_t kWindow = 20;

    void open_append() {
        out_.open(path_, std::ios::out | std::ios::app);
        if (!out_) {
            throw std::runtime_error("failed to open metrics file: " + path_.string());
        }
    }

    static void put_number(std::ostringstream& os, double v) {
        if (std::isfinite(v)) {
            os << v;
        } else {
            os << "null";  // JSON has no NaN/Inf
        }
    }

    static std::string format_row(const StepMetrics& m) {
        std::ostringstream line;
        line << std::setprecision(9) << "{\"grad\": ";
        put_number(line, m.grad);
        line << ", \"loss\": ";
        put_number(line, m.loss);
        line << ", \"lr\": ";
        put_number(line, m.lr);
        line << ", \"optimizer_step\": " << m.optimizer_step << ", \"samples_per_s\": ";
        put_number(line, m.samples_per_s);
        if (m.skipped) {
            line << ", \"skipped\": true";
        }
        line << ", \"step\": " << m.step << ", \"step_ms\": ";
        put_number(line, m.step_ms);
        if (m.val_loss) {
            line << ", \"val_loss\": ";
            put_number(line, *m.val_loss);
        }
        if (m.val_ppl) {
            line << ", \"val_ppl\": ";
            put_number(line, *m.val_ppl);
        }
        line << ", \"weight\": ";
        put_number(line, m.weight);
        line << "}\n";
        return line.str();
    }

    // Minimal reader for the flat rows written by format_row ("key": number|null).
    static std::optional<double> parse_field(const std::string& line, const char* key) {
        const std::string needle = std::string("\"") + key + "\": ";
        const auto at = line.find(needle);
        if (at == std::string::npos) {
            return std::nullopt;
        }
        const char* begin = line.c_str() + at + needle.size();
        char* end = nullptr;
        const double v = std::strtod(begin, &end);
        if (end == begin) {
            return std::nullopt;  // null or malformed
        }
        return v;
    }

    std::filesystem::path path_;
    double big_rip_multiplier_;
    std::ofstream out_;
    std::vector<double> losses_;
};

}  // namespace axino
