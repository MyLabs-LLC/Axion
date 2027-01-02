// Axino quality benchmark (Pure C++20, AVX2+FMA3 + OpenMP)
// Scores any AXINO6M relic (*-intel-cpu.axino or final-mxfp6.bin) on:
//   Exam 1. Held-out FineWeb-Edu CE / perplexity / bits-per-byte
//   Exam 2. Fixed 64-item harder minimal-pair quality probes
//   Exam 3. Deterministic generation: distinct-1/2, repetition, mean logprob
//   Exam 4. Official BLiMP linguistic minimal pairs
//   Exam 5. Official ARC-Easy multiple choice
// Plus Intel CPU decode/prefill speed, relic size, RAM, and composite scores.

#include "data.hpp"
#include "eval_sets.hpp"
#include "infer_intel_cpu.hpp"
#include "quality_eval.hpp"
#include "quality_probes.hpp"
#include "standard_candles.hpp"
#include "tokenizer_vocab.hpp"

#ifdef AXINO_BENCH_CUDA
#include "quality_cuda.hpp"
#endif

#include <algorithm>
#include <atomic>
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
#include <unordered_set>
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
    std::string blimp_path = "data/evals/blimp.jsonl";
    std::string arc_easy_path = "data/evals/arc_easy.jsonl";
    int blimp_limit = 0;
    int blimp_per_uid = 0;
    int arc_limit = 0;
    bool skip_third_party = false;
    bool force_cpu_quality = false;
    int cuda_batch = 128;
    std::string cuda_relic_path;
    std::string out_jsonl = "output/cuda/reports/scaling_ladder.jsonl";
    std::string show_table_path;
    uint64_t trained_tokens = 0;
    int val_seqs = 64;
    int eval_seq_len = 512;
    int gen_tokens = 64;
    int prefill_len = 128;
    int decode_tokens = 256;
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
    double val_bpb = 0.0;
    size_t val_tokens_scored = 0;
    size_t val_bytes_scored = 0;
    bool has_probes = false;
    int probe_correct = 0;
    int probe_total = 0;
    double probe_acc = 0.0;
    double probe_margin = 0.0;
    double probe_science_acc = 0.0;
    double probe_reasoning_acc = 0.0;
    double probe_grammar_acc = 0.0;
    double probe_math_acc = 0.0;
    bool has_gen = false;
    double gen_distinct1 = 0.0;
    double gen_distinct2 = 0.0;
    double gen_repeat_pct = 0.0;
    double gen_mean_logprob = 0.0;
    bool has_blimp = false;
    int blimp_correct = 0;
    int blimp_total = 0;
    int blimp_per_uid = 0;
    bool blimp_full = false;
    double blimp_acc = 0.0;
    double blimp_margin = 0.0;
    std::string quality_backend = "cpu";
    bool has_arc = false;
    int arc_correct = 0;
    int arc_norm_correct = 0;
    int arc_total = 0;
    double arc_acc = 0.0;
    double arc_acc_norm = 0.0;
    double quality_score = 0.0;
    bool has_candles = false;
    int candle_correct = 0;
    int candle_total = 0;
    double candle_acc = 0.0;
    double candle_margin = 0.0;
    double prefill_tok_s = 0.0;
    double ttft_ms = 0.0;
    double decode_tok_s = 0.0;
    double decode_ms_per_tok = 0.0;
    double cpu1_decode_tok_s = 0.0;
    double cpu4_decode_tok_s = 0.0;
    double cpu1_ttft_ms = 0.0;
    double cpu4_ttft_ms = 0.0;
    double cpu_pareto_score = 0.0;
};


PairExamScore score_blimp_cpu(const std::string& relic_path,
                              const axino::VocabTokenizer& tok,
                              const std::vector<axino::BlimpItem>& items,
                              int limit) {
    PairExamScore out{};
    const int n = limit > 0 ? std::min(limit, static_cast<int>(items.size())) : static_cast<int>(items.size());
    double margin_sum = 0.0;
    int correct = 0;
    std::atomic<int> done{0};
#ifdef _OPENMP
#pragma omp parallel reduction(+ : correct, margin_sum)
#endif
    {
        axino::IntelCpuInferEngine eng(relic_path);
        int begin = 0;
        int end = n;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        begin = (n * tid) / nt;
        end = (n * (tid + 1)) / nt;
#endif
        score_blimp_range(eng, tok, items, begin, end, correct, margin_sum, done, n);
    }
    out.correct = correct;
    out.total = n;
    out.margin = out.total > 0 ? margin_sum / static_cast<double>(out.total) : 0.0;
    return out;
}

ArcExamScore score_arc_easy_cpu(const std::string& relic_path,
                                const axino::VocabTokenizer& tok,
                                const std::vector<axino::ArcEasyItem>& items,
                                int limit) {
    ArcExamScore out{};
    const int n = limit > 0 ? std::min(limit, static_cast<int>(items.size())) : static_cast<int>(items.size());
    int correct = 0;
    int norm_correct = 0;
    int total = 0;
    std::atomic<int> done{0};
#ifdef _OPENMP
#pragma omp parallel reduction(+ : correct, norm_correct, total)
#endif
    {
        axino::IntelCpuInferEngine eng(relic_path);
        axino::IntelCpuInferEngine::CacheSnapshot snap;
        int begin = 0;
        int end = n;
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nt = omp_get_num_threads();
        begin = (n * tid) / nt;
        end = (n * (tid + 1)) / nt;
#endif
        for (int i = begin; i < end; ++i) {
            score_one_arc_item(eng, tok, items[static_cast<size_t>(i)], snap, correct, norm_correct, total);
            const int seen = done.fetch_add(1) + 1;
            if (seen % 200 == 0 || seen == n) {
                std::fprintf(stderr, "  ARC-Easy progress: %d/%d\n", seen, n);
            }
        }
    }
    out.correct = correct;
    out.norm_correct = norm_correct;
    out.total = total;
    return out;
}

double bits_per_byte(double nll_nats, size_t bytes) {
    if (bytes == 0) return 0.0;
    return (nll_nats / std::log(2.0)) / static_cast<double>(bytes);
}

std::string sibling_cuda_relic(const std::string& intel_path) {
    std::string path = intel_path;
    const std::string from_dir = "/intel-cpu/";
    const std::string to_dir = "/cuda/";
    const auto dir_pos = path.find(from_dir);
    if (dir_pos != std::string::npos) path.replace(dir_pos, from_dir.size(), to_dir);
    const std::string from_suf = "-intel-cpu.axino";
    const std::string to_suf = "-cuda.axino";
    if (path.size() >= from_suf.size() && path.compare(path.size() - from_suf.size(), from_suf.size(), from_suf) == 0) {
        path.replace(path.size() - from_suf.size(), from_suf.size(), to_suf);
    }
    return path;
}

bool cuda_quality_available(const std::string& cuda_relic) {
#ifdef AXINO_BENCH_CUDA
    if (cuda_relic.empty() || !std::filesystem::exists(cuda_relic)) return false;
    return cuda_quality_device_available();
#else
    (void)cuda_relic;
    return false;
#endif
}

double exam_quality_score(const BenchResult& res) {
    double sum = 0.0;
    int n = 0;
    if (res.has_val) {
        const double bpb = res.val_bpb > 0.0 ? res.val_bpb : (res.val_ce / std::log(2.0));
        sum += 100.0 / (1.0 + bpb);
        ++n;
    }
    if (res.has_probes) {
        sum += res.probe_acc * 100.0;
        ++n;
    }
    if (res.has_gen) {
        const double diversity = std::clamp(res.gen_distinct2, 0.0, 1.0);
        const double repeat = std::clamp(res.gen_repeat_pct / 100.0, 0.0, 1.0);
        sum += 100.0 * diversity * (1.0 - repeat);
        ++n;
    }
    return n > 0 ? sum / static_cast<double>(n) : 0.0;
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
        "| Label | Params | Shape (d/L/H) | Train Tok | Val CE | Val BPB | Probes | Gen D2 | BLiMP | ARC-Easy | 1 CPU tok/s | 4 CPU tok/s | Quality |\n"
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] != '{') continue;
        std::printf("| %s | %s | %s/%s/%s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
                    extract_str(line, "label").c_str(),
                    extract_num(line, "params").c_str(),
                    extract_num(line, "d_model").c_str(),
                    extract_num(line, "n_layers").c_str(),
                    extract_num(line, "n_heads").c_str(),
                    extract_num(line, "trained_tokens").c_str(),
                    extract_num(line, "val_ce").c_str(),
                    extract_num(line, "val_bpb").c_str(),
                    extract_num(line, "probe_acc_pct").c_str(),
                    extract_num(line, "gen_distinct2").c_str(),
                    extract_num(line, "blimp_acc_pct").c_str(),
                    extract_num(line, "arc_easy_acc_pct").c_str(),
                    extract_num(line, "cpu1_decode_tok_s").c_str(),
                    extract_num(line, "cpu4_decode_tok_s").c_str(),
                    extract_num(line, "quality_score").c_str());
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
                "  --val-seqs N          Number of held-out validation sequences (default: 64)\n"
                "  --eval-seq-len N      Validation sequence length (default: 512)\n"
                "  --gen-tokens N        Greedy tokens generated per fixed prompt (default: 64)\n"
                "  --blimp PATH          Official BLiMP JSONL (default: data/evals/blimp.jsonl)\n"
                "  --arc-easy PATH       Official ARC-Easy JSONL (default: data/evals/arc_easy.jsonl)\n"
                "  --blimp-limit N       Score only the first N BLiMP pairs (default: all)\n"
                "  --blimp-per-uid N     Keep the first N pairs of each BLiMP phenomenon (default: all)\n"
                "  --arc-limit N         Score only the first N ARC-Easy items (default: all)\n"
                "  --cuda-relic PATH     CUDA AXINO6M relic for quality exams (auto-detected if omitted)\n"
                "  --cpu-quality         Force CPU quality scoring even if a CUDA relic is available\n"
                "  --cuda-batch N        CUDA quality batch size (default: 128)\n"
                "  --skip-third-party    Skip BLiMP and ARC-Easy even if the JSONL files exist\n"
                "  --prefill-len N       Prefill prompt length for the CPU speed test (default: 128)\n"
                "  --decode-tokens N     KV-cached decode tokens for the CPU speed test (default: 256)\n"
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
        } else if (a == "--blimp") {
            cfg.blimp_path = need(i, a);
        } else if (a == "--arc-easy") {
            cfg.arc_easy_path = need(i, a);
        } else if (a == "--blimp-limit") {
            cfg.blimp_limit = std::stoi(need(i, a));
        } else if (a == "--blimp-per-uid") {
            cfg.blimp_per_uid = std::stoi(need(i, a));
        } else if (a == "--arc-limit") {
            cfg.arc_limit = std::stoi(need(i, a));
        } else if (a == "--cuda-relic") {
            cfg.cuda_relic_path = need(i, a);
        } else if (a == "--cpu-quality") {
            cfg.force_cpu_quality = true;
        } else if (a == "--cuda-batch") {
            cfg.cuda_batch = std::stoi(need(i, a));
        } else if (a == "--skip-third-party") {
            cfg.skip_third_party = true;
        } else if (a == "--trained-tokens") {
            cfg.trained_tokens = static_cast<uint64_t>(std::stoull(need(i, a)));
        } else if (a == "--val-seqs") {
            cfg.val_seqs = std::stoi(need(i, a));
        } else if (a == "--eval-seq-len") {
            cfg.eval_seq_len = std::stoi(need(i, a));
        } else if (a == "--gen-tokens") {
            cfg.gen_tokens = std::stoi(need(i, a));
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
        axino::intel_cpu_kernels::configure_intel_openmp_runtime();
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

        const bool have_tokenizer = !cfg.vocab_path.empty() || h.vocab_size == 256u;
        axino::VocabTokenizer tok = cfg.vocab_path.empty() ? axino::VocabTokenizer(256)
                                                          : axino::VocabTokenizer(cfg.vocab_path);

        std::string cuda_relic = cfg.cuda_relic_path.empty() ? sibling_cuda_relic(cfg.relic_path) : cfg.cuda_relic_path;
        const bool use_cuda_quality = !cfg.force_cpu_quality && cuda_quality_available(cuda_relic);
        if (!cfg.force_cpu_quality && !use_cuda_quality) {
            throw std::runtime_error("quality exams require a CUDA relic and GPU; pass --cpu-quality to override");
        }
        res.quality_backend = use_cuda_quality ? "cuda" : "cpu";
#ifdef AXINO_BENCH_CUDA
        if (use_cuda_quality) {
            cuda_quality_set_batch(static_cast<uint32_t>(std::max(1, cfg.cuda_batch)));
        }
#endif
        std::fprintf(stderr, "  quality backend: %s", res.quality_backend.c_str());
#ifdef AXINO_BENCH_CUDA
        if (use_cuda_quality) std::fprintf(stderr, " batch=%u", cuda_quality_batch());
#endif
        std::fprintf(stderr, "\n");

        auto score_val_cpu_parallel = [&]() {
            if (cfg.data_path.empty()) return;
            axino::TokenSource corpus(cfg.data_path,
                                      static_cast<int>(h.vocab_size),
                                      axino::parse_token_dtype(cfg.dtype),
                                      cfg.val_tokens,
                                      /*allow_synthetic=*/false);
            const bool use_val = corpus.val_tokens() > static_cast<size_t>(cfg.eval_seq_len + 1);
            const int seq_len = std::min<int>(cfg.eval_seq_len, static_cast<int>(h.seq_len));
            double nll_sum = 0.0;
            size_t total_scored = 0;
            size_t total_bytes = 0;
#ifdef _OPENMP
#pragma omp parallel reduction(+ : nll_sum, total_scored, total_bytes)
#endif
            {
                axino::IntelCpuInferEngine qeng(cfg.relic_path);
                std::vector<uint32_t> x(static_cast<size_t>(seq_len));
                std::vector<uint32_t> y(static_cast<size_t>(seq_len));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (int s = 0; s < cfg.val_seqs; ++s) {
                    corpus.batch_for_step(s, 0, 1, 1, seq_len, cfg.seed, use_val, x, y);
                    for (int pos = 0; pos < seq_len; ++pos) {
                        const auto& logits = qeng.forward_token(x[static_cast<size_t>(pos)], static_cast<uint32_t>(pos));
                        nll_sum += -log_prob_of_target(logits, y[static_cast<size_t>(pos)] % h.vocab_size);
                        ++total_scored;
                    }
                    if (have_tokenizer) total_bytes += tok.decode(y).size();
                }
            }
            res.has_val = true;
            res.val_tokens_scored = total_scored;
            res.val_bytes_scored = total_bytes;
            res.val_ce = nll_sum / static_cast<double>(std::max<size_t>(1, total_scored));
            res.val_ppl = std::exp(std::min(20.0, res.val_ce));
            res.val_bpb = have_tokenizer ? bits_per_byte(nll_sum, total_bytes) : (res.val_ce / std::log(2.0));
        };

        auto score_text_exams = [&](auto& qeng) {
            if (!have_tokenizer) return;
            int correct = 0;
            double margin_sum = 0.0;
            for (const auto& item : axino::kStandardCandles) {
                const auto p_toks = tok.encode(item.prompt, /*prepend_space_marker=*/true);
                const auto g_toks = tok.encode(item.good, /*prepend_space_marker=*/false);
                const auto b_toks = tok.encode(item.bad, /*prepend_space_marker=*/false);
                const double lp_good = score_continuation(qeng, p_toks, g_toks);
                const double lp_bad = score_continuation(qeng, p_toks, b_toks);
                if (lp_good > lp_bad) ++correct;
                margin_sum += (lp_good - lp_bad);
            }
            res.has_candles = true;
            res.candle_correct = correct;
            res.candle_total = static_cast<int>(axino::kStandardCandles.size());
            res.candle_acc = static_cast<double>(correct) / static_cast<double>(res.candle_total);
            res.candle_margin = margin_sum / static_cast<double>(res.candle_total);

            const ProbeSuiteScore probes = score_quality_probes(qeng, tok);
            res.has_probes = true;
            res.probe_correct = probes.correct;
            res.probe_total = probes.total;
            res.probe_acc = static_cast<double>(probes.correct) / static_cast<double>(std::max(1, probes.total));
            res.probe_margin = probes.margin;
            res.probe_science_acc = probes.science_acc;
            res.probe_reasoning_acc = probes.reasoning_acc;
            res.probe_grammar_acc = probes.grammar_acc;
            res.probe_math_acc = probes.math_acc;

            const GenerationScore gen = score_generation(qeng, tok, cfg.gen_tokens);
            res.has_gen = true;
            res.gen_distinct1 = gen.distinct1;
            res.gen_distinct2 = gen.distinct2;
            res.gen_repeat_pct = gen.repeat_pct;
            res.gen_mean_logprob = gen.mean_logprob;
        };

        auto score_third_party = [&](bool cuda_backend) {
            if (!have_tokenizer || cfg.skip_third_party) return;
#ifdef _OPENMP
            omp_set_max_active_levels(1);
#endif
            if (!cfg.blimp_path.empty() && std::filesystem::exists(cfg.blimp_path)) {
                auto items = axino::load_blimp_jsonl(cfg.blimp_path);
                items = axino::subset_blimp_per_uid(items, cfg.blimp_per_uid);
                PairExamScore blimp{};
#ifdef AXINO_BENCH_CUDA
                if (cuda_backend) blimp = cuda_score_blimp(cuda_relic, tok, items, cfg.blimp_limit);
                else
#endif
                    blimp = score_blimp_cpu(cfg.relic_path, tok, items, cfg.blimp_limit);
                res.has_blimp = blimp.total > 0;
                res.blimp_correct = blimp.correct;
                res.blimp_total = blimp.total;
                res.blimp_per_uid = cfg.blimp_per_uid;
                res.blimp_full = cfg.blimp_per_uid <= 0 && cfg.blimp_limit <= 0;
                res.blimp_acc = static_cast<double>(blimp.correct) / static_cast<double>(std::max(1, blimp.total));
                res.blimp_margin = blimp.margin;
            }
            if (!cfg.arc_easy_path.empty() && std::filesystem::exists(cfg.arc_easy_path)) {
                const auto items = axino::load_arc_easy_jsonl(cfg.arc_easy_path);
                ArcExamScore arc{};
#ifdef AXINO_BENCH_CUDA
                if (cuda_backend) arc = cuda_score_arc_easy(cuda_relic, tok, items, cfg.arc_limit);
                else
#endif
                    arc = score_arc_easy_cpu(cfg.relic_path, tok, items, cfg.arc_limit);
                res.has_arc = arc.total > 0;
                res.arc_correct = arc.correct;
                res.arc_norm_correct = arc.norm_correct;
                res.arc_total = arc.total;
                res.arc_acc = static_cast<double>(arc.correct) / static_cast<double>(std::max(1, arc.total));
                res.arc_acc_norm = static_cast<double>(arc.norm_correct) / static_cast<double>(std::max(1, arc.total));
            }
        };

#ifdef AXINO_BENCH_CUDA
        if (use_cuda_quality) {
            if (!cfg.data_path.empty()) {
                axino::TokenSource corpus(cfg.data_path,
                                          static_cast<int>(h.vocab_size),
                                          axino::parse_token_dtype(cfg.dtype),
                                          cfg.val_tokens,
                                          /*allow_synthetic=*/false);
                const bool use_val = corpus.val_tokens() > static_cast<size_t>(cfg.eval_seq_len + 1);
                const int seq_len = std::min<int>(cfg.eval_seq_len, static_cast<int>(h.seq_len));
                const CudaValScore val = cuda_score_val(cuda_relic, corpus, have_tokenizer ? &tok : nullptr,
                                                        cfg.val_seqs, seq_len, cfg.seed, use_val);
                res.has_val = val.has_val;
                res.val_tokens_scored = val.tokens;
                res.val_bytes_scored = val.bytes;
                res.val_ce = val.nll_sum / static_cast<double>(std::max<size_t>(1, val.tokens));
                res.val_ppl = std::exp(std::min(20.0, res.val_ce));
                res.val_bpb = have_tokenizer ? bits_per_byte(val.nll_sum, val.bytes) : (res.val_ce / std::log(2.0));
            }
            if (have_tokenizer) {
                const CudaTextScore text = cuda_score_text_exams(cuda_relic, tok, cfg.gen_tokens);
                res.has_candles = text.has_candles;
                res.candle_correct = text.candle_correct;
                res.candle_total = text.candle_total;
                res.candle_acc = static_cast<double>(text.candle_correct) / static_cast<double>(std::max(1, text.candle_total));
                res.candle_margin = text.candle_margin;
                res.has_probes = true;
                res.probe_correct = text.probes.correct;
                res.probe_total = text.probes.total;
                res.probe_acc = static_cast<double>(text.probes.correct) / static_cast<double>(std::max(1, text.probes.total));
                res.probe_margin = text.probes.margin;
                res.probe_science_acc = text.probes.science_acc;
                res.probe_reasoning_acc = text.probes.reasoning_acc;
                res.probe_grammar_acc = text.probes.grammar_acc;
                res.probe_math_acc = text.probes.math_acc;
                res.has_gen = true;
                res.gen_distinct1 = text.gen.distinct1;
                res.gen_distinct2 = text.gen.distinct2;
                res.gen_repeat_pct = text.gen.repeat_pct;
                res.gen_mean_logprob = text.gen.mean_logprob;
            }
            score_third_party(true);
        } else
#endif
        {
            score_val_cpu_parallel();
            score_text_exams(engine);
            score_third_party(false);
        }

        // Intel CPU speed test on 1 thread and 4 threads. Median of 3 timed passes.
        const uint32_t prefill_n = std::min<uint32_t>(static_cast<uint32_t>(cfg.prefill_len), h.seq_len / 2u);
        const uint32_t decode_n =
            std::min<uint32_t>(static_cast<uint32_t>(cfg.decode_tokens), h.seq_len - prefill_n);

        auto median3 = [](double a, double b, double c) {
            return std::max(std::min(a, b), std::min(std::max(a, b), c));
        };

        auto measure_cpu_speed = [&](int threads, double& decode_tok_s, double& ttft_ms, double& prefill_tok_s,
                                     double& decode_ms_per_tok) {
#ifdef _OPENMP
            omp_set_num_threads(threads);
#endif
            axino::intel_cpu_kernels::select_quiet_decode_cores(threads);
            axino::intel_cpu_kernels::pin_thread_to_physical_core(0);
            const uint32_t warm_n = std::min<uint32_t>(32u, h.seq_len);
            for (uint32_t i = 0; i < warm_n; ++i) {
                (void)engine.forward_token((i + 1u) % h.vocab_size, i);
            }

            double tok_s[3] = {0.0, 0.0, 0.0};
            double ttft[3] = {0.0, 0.0, 0.0};
            double pref[3] = {0.0, 0.0, 0.0};
            double ms_tok[3] = {0.0, 0.0, 0.0};
            for (int rep = 0; rep < 3; ++rep) {
                const auto tp0 = std::chrono::steady_clock::now();
                for (uint32_t i = 0; i < prefill_n; ++i) {
                    (void)engine.forward_token((i * 17u + 3u) % h.vocab_size, i);
                }
                const auto tp1 = std::chrono::steady_clock::now();
                ttft[rep] = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                pref[rep] = ttft[rep] > 0.0 ? (static_cast<double>(prefill_n) / (ttft[rep] / 1000.0)) : 0.0;

                uint32_t cur_tok = 1u;
                const auto td0 = std::chrono::steady_clock::now();
                for (uint32_t i = 0; i < decode_n; ++i) {
                    const auto& logits = engine.forward_token(cur_tok, prefill_n + i);
                    cur_tok = static_cast<uint32_t>(
                        std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
                }
                const auto td1 = std::chrono::steady_clock::now();
                const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                tok_s[rep] = dec_ms > 0.0 ? (static_cast<double>(decode_n) / (dec_ms / 1000.0)) : 0.0;
                ms_tok[rep] = decode_n > 0u ? (dec_ms / static_cast<double>(decode_n)) : 0.0;
            }
            decode_tok_s = median3(tok_s[0], tok_s[1], tok_s[2]);
            ttft_ms = median3(ttft[0], ttft[1], ttft[2]);
            prefill_tok_s = median3(pref[0], pref[1], pref[2]);
            decode_ms_per_tok = median3(ms_tok[0], ms_tok[1], ms_tok[2]);
        };

        measure_cpu_speed(1, res.cpu1_decode_tok_s, res.cpu1_ttft_ms, res.prefill_tok_s, res.decode_ms_per_tok);
        double cpu4_prefill = 0.0;
        double cpu4_ms = 0.0;
        measure_cpu_speed(4, res.cpu4_decode_tok_s, res.cpu4_ttft_ms, cpu4_prefill, cpu4_ms);
        res.decode_tok_s = res.cpu1_decode_tok_s;
        res.ttft_ms = res.cpu1_ttft_ms;
        res.threads = 1;

        // Composite CPU Quality-Speed Score: higher = lower perplexity AND faster CPU decode
        const double quality_term = res.has_val
                                        ? (100.0 / std::max(1.0, res.val_ppl))
                                        : (res.has_candles ? (res.candle_acc * 10.0) : 1.0);
        res.cpu_pareto_score = quality_term * std::sqrt(std::max(1.0, res.decode_tok_s));
        res.quality_score = exam_quality_score(res);

        // Print summary
        std::printf(
            "=== Axino Quality Benchmark [%s] ===\n"
            "  Engine : Intel Linux CPU (%s) | quality=%s | Relic: %s\n"
            "  Model  : params=%ju (V=%u d=%u L=%u H=%u ff=%u S=%u) | step=%ju | train_tok=%ju\n"
            "  Memory : MXFP6 relic=%.2f MiB | total CPU RAM=%.2f MiB\n",
            res.label.c_str(),
            res.simd.c_str(),
            res.quality_backend.c_str(),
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
            std::printf("  Exam 1 : FineWeb-Edu val_ce=%.4f | val_ppl=%.2f | val_bpb=%.4f | tokens=%zu | bytes=%zu\n",
                        res.val_ce,
                        res.val_ppl,
                        res.val_bpb,
                        res.val_tokens_scored,
                        res.val_bytes_scored);
        }
        if (res.has_probes) {
            std::printf("  Exam 2 : probes %d/%d (%.1f%%) | margin=%+.4f nats | sci=%.1f%% rea=%.1f%% gram=%.1f%% math=%.1f%%\n",
                        res.probe_correct,
                        res.probe_total,
                        res.probe_acc * 100.0,
                        res.probe_margin,
                        res.probe_science_acc * 100.0,
                        res.probe_reasoning_acc * 100.0,
                        res.probe_grammar_acc * 100.0,
                        res.probe_math_acc * 100.0);
        }
        if (res.has_gen) {
            std::printf("  Exam 3 : gen distinct1=%.3f distinct2=%.3f repeat=%.1f%% mean_logprob=%.4f\n",
                        res.gen_distinct1,
                        res.gen_distinct2,
                        res.gen_repeat_pct,
                        res.gen_mean_logprob);
        }
        if (res.has_blimp) {
            std::printf("  Exam 4 : BLiMP %d/%d (%.1f%%) | mean_margin=%+.4f nats | %s | chance=50.0%%\n",
                        res.blimp_correct,
                        res.blimp_total,
                        res.blimp_acc * 100.0,
                        res.blimp_margin,
                        res.blimp_full ? "full" : "subset");
        }
        if (res.has_arc) {
            std::printf("  Exam 5 : ARC-Easy acc %d/%d (%.1f%%) | acc_norm=%.1f%% | chance≈25.0%%\n",
                        res.arc_correct,
                        res.arc_total,
                        res.arc_acc * 100.0,
                        res.arc_acc_norm * 100.0);
        }
        if (res.has_candles) {
            std::printf("  Candles: %d/%d (%.1f%%) | mean_margin=%+.4f nats\n",
                        res.candle_correct,
                        res.candle_total,
                        res.candle_acc * 100.0,
                        res.candle_margin);
        }
        std::printf(
            "  Speed  : 1 CPU decode=%.1f tok/s (TTFT %.2f ms) | 4 CPU decode=%.1f tok/s (TTFT %.2f ms) | speedup=%.2fx | %u prefill + %u decode\n"
            "  Score  : quality_score=%.2f | cpu_pareto_score=%.2f\n",
            res.cpu1_decode_tok_s,
            res.cpu1_ttft_ms,
            res.cpu4_decode_tok_s,
            res.cpu4_ttft_ms,
            res.cpu1_decode_tok_s > 0.0 ? (res.cpu4_decode_tok_s / res.cpu1_decode_tok_s) : 0.0,
            prefill_n,
            decode_n,
            res.quality_score,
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
                << "\"val_bpb\": " << std::setprecision(4) << (res.has_val ? res.val_bpb : 0.0) << ", "
                << "\"val_tokens_scored\": " << res.val_tokens_scored << ", "
                << "\"val_bytes_scored\": " << res.val_bytes_scored << ", "
                << "\"probe_acc_pct\": " << std::setprecision(1) << (res.has_probes ? res.probe_acc * 100.0 : 0.0) << ", "
                << "\"probe_margin\": " << std::setprecision(4) << (res.has_probes ? res.probe_margin : 0.0) << ", "
                << "\"probe_science_acc_pct\": " << std::setprecision(1) << (res.has_probes ? res.probe_science_acc * 100.0 : 0.0) << ", "
                << "\"probe_reasoning_acc_pct\": " << (res.has_probes ? res.probe_reasoning_acc * 100.0 : 0.0) << ", "
                << "\"probe_grammar_acc_pct\": " << (res.has_probes ? res.probe_grammar_acc * 100.0 : 0.0) << ", "
                << "\"probe_math_acc_pct\": " << (res.has_probes ? res.probe_math_acc * 100.0 : 0.0) << ", "
                << "\"gen_distinct1\": " << std::setprecision(3) << (res.has_gen ? res.gen_distinct1 : 0.0) << ", "
                << "\"gen_distinct2\": " << (res.has_gen ? res.gen_distinct2 : 0.0) << ", "
                << "\"gen_repeat_pct\": " << std::setprecision(1) << (res.has_gen ? res.gen_repeat_pct : 0.0) << ", "
                << "\"gen_mean_logprob\": " << std::setprecision(4) << (res.has_gen ? res.gen_mean_logprob : 0.0) << ", "
                << "\"blimp_acc_pct\": " << std::setprecision(1) << (res.has_blimp ? res.blimp_acc * 100.0 : 0.0) << ", "
                << "\"blimp_margin\": " << std::setprecision(4) << (res.has_blimp ? res.blimp_margin : 0.0) << ", "
                << "\"blimp_total\": " << res.blimp_total << ", "
                << "\"blimp_per_uid\": " << res.blimp_per_uid << ", "
                << "\"blimp_full\": " << (res.blimp_full ? "true" : "false") << ", "
                << "\"quality_backend\": \"" << res.quality_backend << "\", "
                << "\"arc_easy_acc_pct\": " << std::setprecision(1) << (res.has_arc ? res.arc_acc * 100.0 : 0.0) << ", "
                << "\"arc_easy_acc_norm_pct\": " << (res.has_arc ? res.arc_acc_norm * 100.0 : 0.0) << ", "
                << "\"arc_easy_total\": " << res.arc_total << ", "
                << "\"quality_score\": " << std::setprecision(2) << res.quality_score << ", "
                << "\"candle_acc_pct\": " << std::setprecision(1) << (res.has_candles ? res.candle_acc * 100.0 : 0.0) << ", "
                << "\"candle_margin\": " << std::setprecision(4) << (res.has_candles ? res.candle_margin : 0.0) << ", "
                << "\"cpu_decode_tok_s\": " << std::setprecision(1) << res.decode_tok_s << ", "
                << "\"cpu1_decode_tok_s\": " << res.cpu1_decode_tok_s << ", "
                << "\"cpu4_decode_tok_s\": " << res.cpu4_decode_tok_s << ", "
                << "\"cpu_prefill_tok_s\": " << res.prefill_tok_s << ", "
                << "\"ttft_ms\": " << std::setprecision(2) << res.ttft_ms << ", "
                << "\"cpu1_ttft_ms\": " << res.cpu1_ttft_ms << ", "
                << "\"cpu4_ttft_ms\": " << res.cpu4_ttft_ms << ", "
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
