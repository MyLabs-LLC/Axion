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
#include "quality_probes.hpp"
#include "standard_candles.hpp"
#include "tokenizer_vocab.hpp"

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
    int arc_limit = 0;
    bool skip_third_party = false;
    std::string out_jsonl = "output/cuda/reports/scaling_ladder.jsonl";
    std::string show_table_path;
    uint64_t trained_tokens = 0;
    int val_seqs = 64;
    int eval_seq_len = 512;
    int gen_tokens = 64;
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
    double blimp_acc = 0.0;
    double blimp_margin = 0.0;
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

struct ContinuationScore {
    double sum_lp = -100.0;
    int scored = 0;
    [[nodiscard]] double mean() const {
        return scored > 0 ? (sum_lp / static_cast<double>(scored)) : -100.0;
    }
};

// Evaluates log-probability of `continuation` tokens given `prompt` tokens.
ContinuationScore score_continuation_stats(axino::IntelCpuInferEngine& eng,
                                           const std::vector<uint32_t>& prompt,
                                           const std::vector<uint32_t>& cont) {
    ContinuationScore out{};
    if (prompt.empty() || cont.empty()) {
        return out;
    }
    const uint32_t max_pos = eng.header().seq_len;
    uint32_t pos = 0;
    const std::vector<float>* logits = nullptr;
    for (uint32_t tok : prompt) {
        if (pos >= max_pos) break;
        logits = &eng.forward_token(tok, pos++);
    }
    if (logits == nullptr) return out;
    double sum_lp = 0.0;
    int scored = 0;
    for (size_t i = 0; i < cont.size() && pos < max_pos; ++i) {
        sum_lp += log_prob_of_target(*logits, cont[i] % eng.header().vocab_size);
        ++scored;
        if (i + 1 < cont.size() && pos < max_pos) {
            logits = &eng.forward_token(cont[i], pos++);
        }
    }
    out.sum_lp = scored > 0 ? sum_lp : -100.0;
    out.scored = scored;
    return out;
}

double score_continuation(axino::IntelCpuInferEngine& eng,
                          const std::vector<uint32_t>& prompt,
                          const std::vector<uint32_t>& cont) {
    return score_continuation_stats(eng, prompt, cont).mean();
}

double score_sentence_sum(axino::IntelCpuInferEngine& eng,
                          const std::vector<uint32_t>& tokens,
                          uint32_t prefix_id) {
    if (tokens.empty()) return -100.0;
    const std::vector<uint32_t> prompt{prefix_id};
    return score_continuation_stats(eng, prompt, tokens).sum_lp;
}

double bits_per_byte(double nll_nats, size_t bytes) {
    if (bytes == 0) return 0.0;
    return (nll_nats / std::log(2.0)) / static_cast<double>(bytes);
}

struct ProbeSuiteScore {
    int correct = 0;
    int total = 0;
    double margin = 0.0;
    double science_acc = 0.0;
    double reasoning_acc = 0.0;
    double grammar_acc = 0.0;
    double math_acc = 0.0;
};

ProbeSuiteScore score_quality_probes(axino::IntelCpuInferEngine& eng, const axino::VocabTokenizer& tok) {
    ProbeSuiteScore out{};
    out.total = static_cast<int>(axino::kQualityProbes.size());
    int cat_correct[4] = {0, 0, 0, 0};
    int cat_total[4] = {0, 0, 0, 0};
    auto cat_index = [](std::string_view cat) -> int {
        if (cat == "science") return 0;
        if (cat == "reasoning") return 1;
        if (cat == "grammar") return 2;
        return 3;
    };
    double margin_sum = 0.0;
    for (const auto& item : axino::kQualityProbes) {
        const auto p_toks = tok.encode(item.prompt, /*prepend_space_marker=*/true);
        const auto g_toks = tok.encode(item.good, /*prepend_space_marker=*/false);
        const auto b_toks = tok.encode(item.bad, /*prepend_space_marker=*/false);
        const double lp_good = score_continuation(eng, p_toks, g_toks);
        const double lp_bad = score_continuation(eng, p_toks, b_toks);
        const int ci = cat_index(item.category);
        ++cat_total[ci];
        if (lp_good > lp_bad) {
            ++out.correct;
            ++cat_correct[ci];
        }
        margin_sum += (lp_good - lp_bad);
    }
    out.margin = out.total > 0 ? margin_sum / static_cast<double>(out.total) : 0.0;
    auto acc = [](int c, int t) { return t > 0 ? static_cast<double>(c) / static_cast<double>(t) : 0.0; };
    out.science_acc = acc(cat_correct[0], cat_total[0]);
    out.reasoning_acc = acc(cat_correct[1], cat_total[1]);
    out.grammar_acc = acc(cat_correct[2], cat_total[2]);
    out.math_acc = acc(cat_correct[3], cat_total[3]);
    return out;
}

struct GenerationScore {
    double distinct1 = 0.0;
    double distinct2 = 0.0;
    double repeat_pct = 0.0;
    double mean_logprob = 0.0;
};

GenerationScore score_generation(axino::IntelCpuInferEngine& eng,
                                 const axino::VocabTokenizer& tok,
                                 int gen_tokens) {
    GenerationScore out{};
    std::unordered_set<uint32_t> unigrams;
    std::unordered_set<uint64_t> bigrams;
    size_t gen_count = 0;
    size_t repeat_count = 0;
    double logprob_sum = 0.0;
    size_t logprob_n = 0;
    const uint32_t max_pos = eng.header().seq_len;
    const uint32_t vocab = eng.header().vocab_size;

    for (std::string_view prompt : axino::kGenerationPrompts) {
        auto ids = tok.encode(prompt, /*prepend_space_marker=*/true);
        if (ids.empty()) ids.push_back(1u);
        uint32_t pos = 0;
        const std::vector<float>* logits = nullptr;
        for (uint32_t tok_id : ids) {
            if (pos >= max_pos) break;
            logits = &eng.forward_token(tok_id % vocab, pos++);
        }
        uint32_t prev = ids.back();
        for (int i = 0; i < gen_tokens && logits != nullptr && pos < max_pos; ++i) {
            const uint32_t next = static_cast<uint32_t>(
                std::distance(logits->begin(), std::max_element(logits->begin(), logits->end())));
            logprob_sum += log_prob_of_target(*logits, next % vocab);
            ++logprob_n;
            unigrams.insert(next);
            bigrams.insert((static_cast<uint64_t>(prev) << 32) | static_cast<uint64_t>(next));
            if (next == prev) ++repeat_count;
            ++gen_count;
            prev = next;
            if (i + 1 < gen_tokens && pos < max_pos) {
                logits = &eng.forward_token(next, pos++);
            }
        }
    }
    out.distinct1 = gen_count > 0 ? static_cast<double>(unigrams.size()) / static_cast<double>(gen_count) : 0.0;
    out.distinct2 = gen_count > 0 ? static_cast<double>(bigrams.size()) / static_cast<double>(gen_count) : 0.0;
    out.repeat_pct = gen_count > 0 ? 100.0 * static_cast<double>(repeat_count) / static_cast<double>(gen_count) : 0.0;
    out.mean_logprob = logprob_n > 0 ? logprob_sum / static_cast<double>(logprob_n) : 0.0;
    return out;
}

struct PairExamScore {
    int correct = 0;
    int total = 0;
    double margin = 0.0;
};

PairExamScore score_blimp(const std::string& relic_path,
                          const axino::VocabTokenizer& tok,
                          const std::vector<axino::BlimpItem>& items,
                          int limit) {
    PairExamScore out{};
    const int n = limit > 0 ? std::min(limit, static_cast<int>(items.size())) : static_cast<int>(items.size());
    double margin_sum = 0.0;
    int correct = 0;
    constexpr uint32_t kEos = 0u;
    std::atomic<int> done{0};
#ifdef _OPENMP
#pragma omp parallel reduction(+ : correct, margin_sum)
#endif
    {
        axino::IntelCpuInferEngine eng(relic_path);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 32)
#endif
        for (int i = 0; i < n; ++i) {
            const auto& item = items[static_cast<size_t>(i)];
            const auto good = tok.encode(item.good, /*prepend_space_marker=*/true);
            const auto bad = tok.encode(item.bad, /*prepend_space_marker=*/true);
            const double lp_good = score_sentence_sum(eng, good, kEos);
            const double lp_bad = score_sentence_sum(eng, bad, kEos);
            if (lp_good > lp_bad) ++correct;
            margin_sum += (lp_good - lp_bad);
            const int seen = done.fetch_add(1) + 1;
            if (seen % 5000 == 0 || seen == n) {
                std::fprintf(stderr, "  BLiMP progress: %d/%d\n", seen, n);
            }
        }
    }
    out.correct = correct;
    out.total = n;
    out.margin = out.total > 0 ? margin_sum / static_cast<double>(out.total) : 0.0;
    return out;
}

struct ArcExamScore {
    int correct = 0;
    int norm_correct = 0;
    int total = 0;
};

ArcExamScore score_arc_easy(const std::string& relic_path,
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
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
        for (int i = 0; i < n; ++i) {
            const auto& item = items[static_cast<size_t>(i)];
            int gold = -1;
            for (size_t c = 0; c < item.labels.size(); ++c) {
                if (item.labels[c] == item.answer) gold = static_cast<int>(c);
            }
            const int seen = done.fetch_add(1) + 1;
            if (gold < 0) {
                if (seen % 200 == 0 || seen == n) {
                    std::fprintf(stderr, "  ARC-Easy progress: %d/%d\n", seen, n);
                }
                continue;
            }
            const std::string prompt = "Question: " + item.question + "\nAnswer:";
            const auto p_toks = tok.encode(prompt, /*prepend_space_marker=*/true);
            int best = 0;
            int best_norm = 0;
            double best_lp = -std::numeric_limits<double>::infinity();
            double best_norm_lp = -std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < item.choices.size(); ++c) {
                std::string choice = item.choices[c];
                if (choice.empty() || choice.front() != ' ') choice.insert(choice.begin(), ' ');
                const auto c_toks = tok.encode(choice, /*prepend_space_marker=*/false);
                const ContinuationScore sc = score_continuation_stats(eng, p_toks, c_toks);
                const double norm = sc.sum_lp / static_cast<double>(std::max<size_t>(1, item.choices[c].size()));
                if (sc.sum_lp > best_lp) {
                    best_lp = sc.sum_lp;
                    best = static_cast<int>(c);
                }
                if (norm > best_norm_lp) {
                    best_norm_lp = norm;
                    best_norm = static_cast<int>(c);
                }
            }
            if (best == gold) ++correct;
            if (best_norm == gold) ++norm_correct;
            ++total;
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
        "| Label | Params | Shape (d/L/H) | Train Tok | Val CE | Val BPB | Probes | Gen D2 | BLiMP | ARC-Easy | CPU tok/s | Quality |\n"
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] != '{') continue;
        std::printf("| %s | %s | %s/%s/%s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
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
                    extract_num(line, "cpu_decode_tok_s").c_str(),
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
                "  --arc-limit N         Score only the first N ARC-Easy items (default: all)\n"
                "  --skip-third-party    Skip BLiMP and ARC-Easy even if the JSONL files exist\n"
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
        } else if (a == "--blimp") {
            cfg.blimp_path = need(i, a);
        } else if (a == "--arc-easy") {
            cfg.arc_easy_path = need(i, a);
        } else if (a == "--blimp-limit") {
            cfg.blimp_limit = std::stoi(need(i, a));
        } else if (a == "--arc-limit") {
            cfg.arc_limit = std::stoi(need(i, a));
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

        // Exam 1. Held-out FineWeb-Edu validation CE / PPL / bits-per-byte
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
            size_t total_bytes = 0;
            for (int s = 0; s < cfg.val_seqs; ++s) {
                corpus.batch_for_step(s, 0, 1, 1, seq_len, cfg.seed, use_val, x, y);
                for (int pos = 0; pos < seq_len; ++pos) {
                    const auto& logits = engine.forward_token(x[static_cast<size_t>(pos)], static_cast<uint32_t>(pos));
                    nll_sum += -log_prob_of_target(logits, y[static_cast<size_t>(pos)] % h.vocab_size);
                    ++total_scored;
                }
                if (have_tokenizer) {
                    total_bytes += tok.decode(y).size();
                }
            }
            res.has_val = true;
            res.val_tokens_scored = total_scored;
            res.val_bytes_scored = total_bytes;
            res.val_ce = nll_sum / static_cast<double>(std::max<size_t>(1, total_scored));
            res.val_ppl = std::exp(std::min(20.0, res.val_ce));
            res.val_bpb = have_tokenizer ? bits_per_byte(nll_sum, total_bytes)
                                         : (res.val_ce / std::log(2.0));
        }

        if (have_tokenizer) {
            // Legacy 32-item Standard Candles, kept for continuity with earlier reports.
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

            // Exam 2. Harder 64-item quality probes.
            const ProbeSuiteScore probes = score_quality_probes(engine, tok);
            res.has_probes = true;
            res.probe_correct = probes.correct;
            res.probe_total = probes.total;
            res.probe_acc = static_cast<double>(probes.correct) / static_cast<double>(std::max(1, probes.total));
            res.probe_margin = probes.margin;
            res.probe_science_acc = probes.science_acc;
            res.probe_reasoning_acc = probes.reasoning_acc;
            res.probe_grammar_acc = probes.grammar_acc;
            res.probe_math_acc = probes.math_acc;

            // Exam 3. Deterministic greedy generation on fixed prompts.
            const GenerationScore gen = score_generation(engine, tok, cfg.gen_tokens);
            res.has_gen = true;
            res.gen_distinct1 = gen.distinct1;
            res.gen_distinct2 = gen.distinct2;
            res.gen_repeat_pct = gen.repeat_pct;
            res.gen_mean_logprob = gen.mean_logprob;

            if (!cfg.skip_third_party) {
#ifdef _OPENMP
                omp_set_max_active_levels(1);
#endif
                if (!cfg.blimp_path.empty() && std::filesystem::exists(cfg.blimp_path)) {
                    const auto items = axino::load_blimp_jsonl(cfg.blimp_path);
                    const PairExamScore blimp = score_blimp(cfg.relic_path, tok, items, cfg.blimp_limit);
                    res.has_blimp = blimp.total > 0;
                    res.blimp_correct = blimp.correct;
                    res.blimp_total = blimp.total;
                    res.blimp_acc = static_cast<double>(blimp.correct) / static_cast<double>(std::max(1, blimp.total));
                    res.blimp_margin = blimp.margin;
                }
                if (!cfg.arc_easy_path.empty() && std::filesystem::exists(cfg.arc_easy_path)) {
                    const auto items = axino::load_arc_easy_jsonl(cfg.arc_easy_path);
                    const ArcExamScore arc = score_arc_easy(cfg.relic_path, tok, items, cfg.arc_limit);
                    res.has_arc = arc.total > 0;
                    res.arc_correct = arc.correct;
                    res.arc_norm_correct = arc.norm_correct;
                    res.arc_total = arc.total;
                    res.arc_acc = static_cast<double>(arc.correct) / static_cast<double>(std::max(1, arc.total));
                    res.arc_acc_norm = static_cast<double>(arc.norm_correct) / static_cast<double>(std::max(1, arc.total));
                }
            }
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
        res.quality_score = exam_quality_score(res);

        // Print summary
        std::printf(
            "=== Axino Quality Benchmark [%s] ===\n"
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
            std::printf("  Exam 4 : BLiMP %d/%d (%.1f%%) | mean_margin=%+.4f nats | chance=50.0%%\n",
                        res.blimp_correct,
                        res.blimp_total,
                        res.blimp_acc * 100.0,
                        res.blimp_margin);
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
            "  Speed  : CPU decode=%.1f tok/s (%.3f ms/tok) | prefill=%.1f tok/s | TTFT(%u)=%.2f ms\n"
            "  Score  : quality_score=%.2f | cpu_pareto_score=%.2f\n",
            res.decode_tok_s,
            res.decode_ms_per_tok,
            res.prefill_tok_s,
            prefill_n,
            res.ttft_ms,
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
                << "\"arc_easy_acc_pct\": " << std::setprecision(1) << (res.has_arc ? res.arc_acc * 100.0 : 0.0) << ", "
                << "\"arc_easy_acc_norm_pct\": " << (res.has_arc ? res.arc_acc_norm * 100.0 : 0.0) << ", "
                << "\"arc_easy_total\": " << res.arc_total << ", "
                << "\"quality_score\": " << std::setprecision(2) << res.quality_score << ", "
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
