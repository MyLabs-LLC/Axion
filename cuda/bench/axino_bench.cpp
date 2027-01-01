// Axino Standard Candles Benchmark Suite (Pure C++20, AVX2+FMA3 + OpenMP)
// Benchmarks any AXINO6M relic (*-intel-cpu.axino or final-mxfp6.bin) on:
//   1. Held-out FineWeb-Edu validation CE / Perplexity (exact KV-cached CPU engine)
//   2. Fixed 32-item Standard Candles minimal-pair accuracy & log-prob margin
//   3. Intel x86-64 Linux CPU decode speed (tok/s), prefill speed (tok/s), TTFT (ms)
//   4. Packed MXFP6 relic size (MiB) & total CPU RAM footprint (MiB)
//   5. Composite CPU Pareto score for tuning layer depth & training data across 1M -> 128M.

#include "data.hpp"
#include "infer_intel_cpu.hpp"
#include "standard_candles.hpp"
#include "tokenizer_vocab.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct BenchConfig {
    std::string relic_path;
    std::string label;
    std::string data_path;
    std::string dtype = "uint16";
    size_t val_tokens = 0;
    std::string vocab_path;
    std::string out_jsonl = "output/cuda/reports/scaling_ladder.jsonl";
    std::string show_table_path;
    uint64_t trained_tokens = 0;
    int val_seqs = 8;
    int eval_seq_len = 128;
    int prefill_len = 64;
    int decode_tokens = 128;
    int threads = 0;
    uint32_t seed = 1337u;
};

struct BenchResult {
    std::string label;
    std::string relic_path;
    std::string simd;
    int threads = 1;
    uint64_t params = 0;
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t d_ff = 0;
    uint32_t seq_len = 0;
    uint64_t step = 0;
    uint64_t trained_tokens = 0;
    double relic_mb = 0.0;
    double cpu_ram_mb = 0.0;
    bool has_val = false;
    double val_ce = 0.0;
    double val_ppl = 0.0;
    bool has_candles = false;
    int candle_correct = 0;
    int candle_total = 0;
    double candle_acc = 0.0;
    double candle_margin = 0.0;
    double prefill_tok_s = 0.0;
    double ttft_ms = 0.0;
    double decode_tok_s = 0.0;
    double decode_ms_per_tok = 0.0;
    double cpu_pareto_score = 0.0;
};

double log_prob_of_target(const std::vector<float>& logits, uint32_t target) {
    float max_l = -std::numeric_limits<float>::infinity();
    for (float v : logits) {
        if (v > max_l) max_l = v;
    }
    double sum_e = 0.0;
    for (float v : logits) {
        sum_e += std::exp(static_cast<double>(v - max_l));
    }
    return static_cast<double>(logits[target] - max_l) - std::log(sum_e);
}

// Evaluates mean log-probability of `continuation` tokens given `prompt` tokens.
double score_continuation(axino::IntelCpuInferEngine& eng,
                          const std::vector<uint32_t>& prompt,
                          const std::vector<uint32_t>& cont) {
    if (prompt.empty() || cont.empty()) {
        return -100.0;
    }
    const uint32_t max_pos = eng.header().seq_len;
    uint32_t pos = 0;
    const std::vector<float>* logits = nullptr;
    for (uint32_t tok : prompt) {
        if (pos >= max_pos) break;
        logits = &eng.forward_token(tok, pos++);
    }
    double sum_lp = 0.0;
    int scored = 0;
    for (size_t i = 0; i < cont.size() && pos < max_pos; ++i) {
        sum_lp += log_prob_of_target(*logits, cont[i] % eng.header().vocab_size);
        ++scored;
        if (i + 1 < cont.size() && pos < max_pos) {
            logits = &eng.forward_token(cont[i], pos++);
        }
    }
    return scored > 0 ? (sum_lp / static_cast<double>(scored)) : -100.0;
}

uint64_t exact_param_count(const axino::Axino6MHeader& h) {
    const uint64_t v = h.vocab_size;
    const uint64_t d = h.d_model;
    const uint64_t ff = h.d_ff;
    const uint64_t per_l = 4 * d * d + 2 * d * ff + 2 * d;
    return 2 * v * d + static_cast<uint64_t>(h.n_layers) * per_l + d;
}

void print_table_from_jsonl(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open benchmark jsonl: " + path.string());
    }
    auto extract_str = [](const std::string& line, const std::string& key) -> std::string {
        const std::string pat = "\"" + key + "\": \"";
        const size_t p = line.find(pat);
        if (p == std::string::npos) return "-";
        const size_t s = p + pat.size();
        const size_t e = line.find('"', s);
        return (e == std::string::npos) ? "-" : line.substr(s, e - s);
    };
    auto extract_num = [](const std::string& line, const std::string& key) -> std::string {
        const std::string pat = "\"" + key + "\": ";
        const size_t p = line.find(pat);
        if (p == std::string::npos) return "-";
        const size_t s = p + pat.size();
        size_t e = s;
        while (e < line.size() && line[e] != ',' && line[e] != '}') ++e;
        return line.substr(s, e - s);
    };

    std::printf(
        "| Label | Params | Shape (d/L/H) | Train Tok | MXFP6 MiB | Val CE | Val PPL | Candles | CPU tok/s | TTFT ms | Score |\n"
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] != '{') continue;
        std::printf("| %s | %s | %s/%s/%s | %s | %s | %s | %s | %s%% | %s | %s | %s |\n",
                    extract_str(line, "label").c_str(),
                    extract_num(line, "params").c_str(),
                    extract_num(line, "d_model").c_str(),
                    extract_num(line, "n_layers").c_str(),
                    extract_num(line, "n_heads").c_str(),
                    extract_num(line, "trained_tokens").c_str(),
                    extract_num(line, "relic_mb").c_str(),
                    extract_num(line, "val_ce").c_str(),
                    extract_num(line, "val_ppl").c_str(),
                    extract_num(line, "candle_acc_pct").c_str(),
                    extract_num(line, "cpu_decode_tok_s").c_str(),
                    extract_num(line, "ttft_ms").c_str(),
                    extract_num(line, "cpu_pareto_score").c_str());
    }
}

BenchConfig parse_args(int argc, char** argv) {
    BenchConfig cfg{};
    auto need = [&](int& i, std::string_view flag) -> const char* {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(flag));
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a{argv[i]};
        if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s --relic PATH [options]\n"
                "  --relic PATH          AXINO6M relic (*-intel-cpu.axino or final-mxfp6.bin)\n"
                "  --label NAME          Run label for scaling report\n"
                "  --data PATH           FineWeb-Edu memmap (.bin) for held-out val CE/PPL\n"
                "  --dtype TYPE          uint16 or uint8 (default: uint16)\n"
                "  --val-tokens N        Held-out validation tail token count\n"
                "  --vocab PATH          SentencePiece .vocab file for Standard Candles scoring\n"
                "  --trained-tokens N    Total training tokens consumed (logged in report)\n"
                "  --val-seqs N          Number of held-out validation sequences (default: 8)\n"
                "  --eval-seq-len N      Validation sequence length (default: 128)\n"
                "  --prefill-len N       Prefill prompt length for TTFT benchmark (default: 64)\n"
                "  --decode-tokens N     KV-cached decode tokens for CPU tok/s (default: 128)\n"
                "  --threads N           OpenMP threads (default: all cores)\n"
                "  --out-jsonl PATH      Append JSONL benchmark row (default: output/cuda/reports/scaling_ladder.jsonl)\n"
                "  --show-table PATH     Print Markdown table from existing benchmark JSONL and exit\n",
                argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--relic") {
            cfg.relic_path = need(i, a);
        } else if (a == "--label") {
            cfg.label = need(i, a);
        } else if (a == "--data") {
            cfg.data_path = need(i, a);
        } else if (a == "--dtype") {
            cfg.dtype = need(i, a);
        } else if (a == "--val-tokens") {
            cfg.val_tokens = static_cast<size_t>(std::stoull(need(i, a)));
        } else if (a == "--vocab") {
            cfg.vocab_path = need(i, a);
        } else if (a == "--trained-tokens") {
            cfg.trained_tokens = static_cast<uint64_t>(std::stoull(need(i, a)));
        } else if (a == "--val-seqs") {
            cfg.val_seqs = std::stoi(need(i, a));
        } else if (a == "--eval-seq-len") {
            cfg.eval_seq_len = std::stoi(need(i, a));
        } else if (a == "--prefill-len") {
            cfg.prefill_len = std::stoi(need(i, a));
        } else if (a == "--decode-tokens") {
            cfg.decode_tokens = std::stoi(need(i, a));
        } else if (a == "--threads") {
            cfg.threads = std::stoi(need(i, a));
        } else if (a == "--out-jsonl") {
            cfg.out_jsonl = need(i, a);
        } else if (a == "--show-table") {
            cfg.show_table_path = need(i, a);
        } else {
            throw std::invalid_argument("unknown flag: " + std::string(a));
        }
    }
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const BenchConfig cfg = parse_args(argc, argv);
        if (!cfg.show_table_path.empty()) {
            print_table_from_jsonl(cfg.show_table_path);
            return 0;
        }
        if (cfg.relic_path.empty()) {
            throw std::invalid_argument("--relic PATH is required (or pass --show-table PATH)");
        }

        int n_threads = 1;
#ifdef _OPENMP
        if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
        n_threads = omp_get_max_threads();
#endif

        axino::IntelCpuInferEngine engine(cfg.relic_path);
        const auto& h = engine.header();

        BenchResult res{};
        res.label = cfg.label.empty() ? std::filesystem::path(cfg.relic_path).stem().string() : cfg.label;
        res.relic_path = cfg.relic_path;
        res.simd = axino::IntelCpuInferEngine::simd_backend();
        res.threads = n_threads;
        res.params = exact_param_count(h);
        res.vocab_size = h.vocab_size;
        res.d_model = h.d_model;
        res.n_layers = h.n_layers;
        res.n_heads = h.n_heads;
        res.d_ff = h.d_ff;
        res.seq_len = h.seq_len;
        res.step = h.step;
        res.trained_tokens = cfg.trained_tokens;
        res.relic_mb = static_cast<double>(std::filesystem::file_size(cfg.relic_path)) / (1024.0 * 1024.0);
        res.cpu_ram_mb = static_cast<double>(engine.total_ram_bytes()) / (1024.0 * 1024.0);

        // 1. Held-out FineWeb-Edu validation CE / Perplexity (if --data provided)
        if (!cfg.data_path.empty()) {
            axino::TokenSource corpus(cfg.data_path,
                                      static_cast<int>(h.vocab_size),
                                      axino::parse_token_dtype(cfg.dtype),
                                      cfg.val_tokens,
                                      /*allow_synthetic=*/false);
            const bool use_val = corpus.val_tokens() > static_cast<size_t>(cfg.eval_seq_len + 1);
            const int seq_len = std::min<int>(cfg.eval_seq_len, static_cast<int>(h.seq_len));
            std::vector<uint32_t> x(static_cast<size_t>(seq_len));
            std::vector<uint32_t> y(static_cast<size_t>(seq_len));

            double nll_sum = 0.0;
            size_t total_scored = 0;
            for (int s = 0; s < cfg.val_seqs; ++s) {
                corpus.batch_for_step(s, 0, 1, 1, seq_len, cfg.seed, use_val, x, y);
                for (int pos = 0; pos < seq_len; ++pos) {
                    const auto& logits = engine.forward_token(x[static_cast<size_t>(pos)], static_cast<uint32_t>(pos));
                    nll_sum += -log_prob_of_target(logits, y[static_cast<size_t>(pos)] % h.vocab_size);
                    ++total_scored;
                }
            }
            res.has_val = true;
            res.val_ce = nll_sum / static_cast<double>(std::max<size_t>(1, total_scored));
            res.val_ppl = std::exp(std::min(20.0, res.val_ce));
        }

        // 2. Fixed 32-item Standard Candles minimal-pair suite
        if (!cfg.vocab_path.empty() || h.vocab_size == 256u) {
            axino::VocabTokenizer tok =
                cfg.vocab_path.empty() ? axino::VocabTokenizer(256) : axino::VocabTokenizer(cfg.vocab_path);
            int correct = 0;
            double margin_sum = 0.0;
            for (const auto& item : axino::kStandardCandles) {
                const auto p_toks = tok.encode(item.prompt, /*prepend_space_marker=*/true);
                const auto g_toks = tok.encode(item.good, /*prepend_space_marker=*/false);
                const auto b_toks = tok.encode(item.bad, /*prepend_space_marker=*/false);
                const double lp_good = score_continuation(engine, p_toks, g_toks);
                const double lp_bad = score_continuation(engine, p_toks, b_toks);
                if (lp_good > lp_bad) {
                    ++correct;
                }
                margin_sum += (lp_good - lp_bad);
            }
            res.has_candles = true;
            res.candle_correct = correct;
            res.candle_total = static_cast<int>(axino::kStandardCandles.size());
            res.candle_acc = static_cast<double>(correct) / static_cast<double>(res.candle_total);
            res.candle_margin = margin_sum / static_cast<double>(res.candle_total);
        }

        // 3. Intel CPU Prefill (TTFT) & KV-Cached Decode Speed Benchmark
        const uint32_t prefill_n = std::min<uint32_t>(static_cast<uint32_t>(cfg.prefill_len), h.seq_len / 2u);
        const uint32_t decode_n =
            std::min<uint32_t>(static_cast<uint32_t>(cfg.decode_tokens), h.seq_len - prefill_n);

        // Warmup 4 tokens so CPU caches/clocks settle
        for (uint32_t i = 0; i < std::min<uint32_t>(4u, h.seq_len); ++i) {
            (void)engine.forward_token((i + 1u) % h.vocab_size, i);
        }

        const auto tp0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < prefill_n; ++i) {
            (void)engine.forward_token((i * 17u + 3u) % h.vocab_size, i);
        }
        const auto tp1 = std::chrono::steady_clock::now();
        res.ttft_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        res.prefill_tok_s = res.ttft_ms > 0.0 ? (static_cast<double>(prefill_n) / (res.ttft_ms / 1000.0)) : 0.0;

        uint32_t cur_tok = 1u;
        const auto td0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < decode_n; ++i) {
            const auto& logits = engine.forward_token(cur_tok, prefill_n + i);
            cur_tok = static_cast<uint32_t>(
                std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
        }
        const auto td1 = std::chrono::steady_clock::now();
        const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        res.decode_tok_s = dec_ms > 0.0 ? (static_cast<double>(decode_n) / (dec_ms / 1000.0)) : 0.0;
        res.decode_ms_per_tok = decode_n > 0u ? (dec_ms / static_cast<double>(decode_n)) : 0.0;

        // Composite CPU Quality-Speed Score: higher = lower perplexity AND faster CPU decode
        const double quality_term = res.has_val
                                        ? (100.0 / std::max(1.0, res.val_ppl))
                                        : (res.has_candles ? (res.candle_acc * 10.0) : 1.0);
        res.cpu_pareto_score = quality_term * std::sqrt(std::max(1.0, res.decode_tok_s));

        // Print summary
        std::printf(
            "=== Axino Standard Candles Benchmark [%s] ===\n"
            "  Engine : Intel Linux CPU (%s, %d threads) | Relic: %s\n"
            "  Model  : params=%ju (V=%u d=%u L=%u H=%u ff=%u S=%u) | step=%ju | train_tok=%ju\n"
            "  Memory : MXFP6 relic=%.2f MiB | total CPU RAM=%.2f MiB\n",
            res.label.c_str(),
            res.simd.c_str(),
            res.threads,
            res.relic_path.c_str(),
            static_cast<uintmax_t>(res.params),
            res.vocab_size,
            res.d_model,
            res.n_layers,
            res.n_heads,
            res.d_ff,
            res.seq_len,
            static_cast<uintmax_t>(res.step),
            static_cast<uintmax_t>(res.trained_tokens),
            res.relic_mb,
            res.cpu_ram_mb);
        if (res.has_val) {
            std::printf("  Quality: FineWeb-Edu val_ce=%.4f | val_ppl=%.2f\n", res.val_ce, res.val_ppl);
        }
        if (res.has_candles) {
            std::printf("  Candles: %d/%d (%.1f%%) | mean_margin=%+.4f nats\n",
                        res.candle_correct,
                        res.candle_total,
                        res.candle_acc * 100.0,
                        res.candle_margin);
        }
        std::printf(
            "  Speed  : CPU decode=%.1f tok/s (%.3f ms/tok) | prefill=%.1f tok/s | TTFT(%u)=%.2f ms\n"
            "  Score  : cpu_pareto_score=%.2f\n",
            res.decode_tok_s,
            res.decode_ms_per_tok,
            res.prefill_tok_s,
            prefill_n,
            res.ttft_ms,
            res.cpu_pareto_score);

        // Append JSONL record
        if (!cfg.out_jsonl.empty()) {
            const std::filesystem::path out_p(cfg.out_jsonl);
            if (out_p.has_parent_path()) {
                std::filesystem::create_directories(out_p.parent_path());
            }
            std::ofstream out(out_p, std::ios::out | std::ios::app);
            if (!out) {
                throw std::runtime_error("failed to append benchmark JSONL: " + out_p.string());
            }
            out << std::fixed << std::setprecision(4)
                << "{"
                << "\"label\": \"" << res.label << "\", "
                << "\"params\": " << res.params << ", "
                << "\"vocab_size\": " << res.vocab_size << ", "
                << "\"d_model\": " << res.d_model << ", "
                << "\"n_layers\": " << res.n_layers << ", "
                << "\"n_heads\": " << res.n_heads << ", "
                << "\"d_ff\": " << res.d_ff << ", "
                << "\"seq_len\": " << res.seq_len << ", "
                << "\"step\": " << res.step << ", "
                << "\"trained_tokens\": " << res.trained_tokens << ", "
                << "\"relic_mb\": " << std::setprecision(2) << res.relic_mb << ", "
                << "\"cpu_ram_mb\": " << res.cpu_ram_mb << ", "
                << "\"val_ce\": " << std::setprecision(4) << (res.has_val ? res.val_ce : 0.0) << ", "
                << "\"val_ppl\": " << std::setprecision(2) << (res.has_val ? res.val_ppl : 0.0) << ", "
                << "\"candle_acc_pct\": " << std::setprecision(1) << (res.has_candles ? res.candle_acc * 100.0 : 0.0) << ", "
                << "\"candle_margin\": " << std::setprecision(4) << (res.has_candles ? res.candle_margin : 0.0) << ", "
                << "\"cpu_decode_tok_s\": " << std::setprecision(1) << res.decode_tok_s << ", "
                << "\"cpu_prefill_tok_s\": " << res.prefill_tok_s << ", "
                << "\"ttft_ms\": " << std::setprecision(2) << res.ttft_ms << ", "
                << "\"cpu_pareto_score\": " << std::setprecision(2) << res.cpu_pareto_score << ", "
                << "\"simd\": \"" << res.simd << "\", "
                << "\"threads\": " << res.threads
                << "}\n";
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
