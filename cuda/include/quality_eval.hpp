#pragma once

#include "eval_sets.hpp"
#include "quality_probes.hpp"
#include "standard_candles.hpp"
#include "tokenizer_vocab.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

static_assert(__cplusplus >= 202002L, "Axino requires C++20");

inline double log_prob_of_target(const std::vector<float>& logits, uint32_t target) {
    const int n = static_cast<int>(logits.size());
    const float* x = logits.data();
    float max_l = x[0];
    int i = 1;
#if defined(__AVX2__) && !defined(__CUDA_ARCH__)
    if (n >= 8) {
        __m256 vmax = _mm256_loadu_ps(x);
        i = 8;
        for (; i + 8 <= n; i += 8) {
            vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(x + i));
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax);
        max_l = tmp[0];
        for (int k = 1; k < 8; ++k) max_l = std::max(max_l, tmp[k]);
    }
#endif
    for (; i < n; ++i) {
        if (x[i] > max_l) max_l = x[i];
    }
    double sum_e = 0.0;
    for (int j = 0; j < n; ++j) {
        sum_e += std::exp(static_cast<double>(x[j] - max_l));
    }
    return static_cast<double>(x[target] - max_l) - std::log(sum_e);
}

struct ContinuationScore {
    double sum_lp = -100.0;
    int scored = 0;
    [[nodiscard]] double mean() const {
        return scored > 0 ? (sum_lp / static_cast<double>(scored)) : -100.0;
    }
};

template <typename Engine>
ContinuationScore score_continuation_from_logits(Engine& eng,
                                                 const std::vector<float>& prompt_logits,
                                                 const std::vector<uint32_t>& cont,
                                                 uint32_t start_pos) {
    ContinuationScore out{};
    if (cont.empty()) return out;
    const uint32_t max_pos = eng.header().seq_len;
    const std::vector<float>* logits = &prompt_logits;
    uint32_t pos = start_pos;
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

template <typename Engine>
ContinuationScore score_continuation_stats(Engine& eng,
                                           const std::vector<uint32_t>& prompt,
                                           const std::vector<uint32_t>& cont) {
    ContinuationScore out{};
    if (prompt.empty() || cont.empty()) return out;
    const uint32_t max_pos = eng.header().seq_len;
    uint32_t pos = 0;
    const std::vector<float>* logits = nullptr;
    for (uint32_t tok : prompt) {
        if (pos >= max_pos) break;
        logits = &eng.forward_token(tok, pos++);
    }
    if (logits == nullptr) return out;
    return score_continuation_from_logits(eng, *logits, cont, pos);
}

template <typename Engine>
double score_continuation(Engine& eng,
                          const std::vector<uint32_t>& prompt,
                          const std::vector<uint32_t>& cont) {
    return score_continuation_stats(eng, prompt, cont).mean();
}

template <typename Engine>
double score_sentence_sum(Engine& eng, const std::vector<uint32_t>& tokens, uint32_t prefix_id) {
    if (tokens.empty()) return -100.0;
    const std::vector<uint32_t> prompt{prefix_id};
    return score_continuation_stats(eng, prompt, tokens).sum_lp;
}

template <typename Engine>
uint32_t prefill_prompt(Engine& eng, const std::vector<uint32_t>& prompt, const std::vector<float>** logits_out) {
    const uint32_t max_pos = eng.header().seq_len;
    uint32_t pos = 0;
    const std::vector<float>* logits = nullptr;
    for (uint32_t tok : prompt) {
        if (pos >= max_pos) break;
        logits = &eng.forward_token(tok, pos++);
    }
    if (logits_out != nullptr) *logits_out = logits;
    return pos;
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

template <typename Engine>
ProbeSuiteScore score_quality_probes(Engine& eng, const axino::VocabTokenizer& tok) {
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
        const auto p_toks = tok.encode(item.prompt, true);
        const auto g_toks = tok.encode(item.good, false);
        const auto b_toks = tok.encode(item.bad, false);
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

template <typename Engine>
GenerationScore score_generation(Engine& eng, const axino::VocabTokenizer& tok, int gen_tokens) {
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
        auto ids = tok.encode(prompt, true);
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

template <typename Engine>
void score_blimp_range(Engine& eng,
                       const axino::VocabTokenizer& tok,
                       const std::vector<axino::BlimpItem>& items,
                       int begin,
                       int end,
                       int& correct,
                       double& margin_sum,
                       std::atomic<int>& done,
                       int n) {
    constexpr uint32_t kEos = 0u;
    for (int i = begin; i < end; ++i) {
        const auto& item = items[static_cast<size_t>(i)];
        const auto good = tok.encode(item.good, true);
        const auto bad = tok.encode(item.bad, true);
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

struct ArcExamScore {
    int correct = 0;
    int norm_correct = 0;
    int total = 0;
};

template <typename Engine, typename Snap>
void score_one_arc_item(Engine& eng,
                        const axino::VocabTokenizer& tok,
                        const axino::ArcEasyItem& item,
                        Snap& snap,
                        int& correct,
                        int& norm_correct,
                        int& total) {
    int gold = -1;
    for (size_t c = 0; c < item.labels.size(); ++c) {
        if (item.labels[c] == item.answer) gold = static_cast<int>(c);
    }
    if (gold < 0) return;
    const std::string prompt = "Question: " + item.question + "\nAnswer:";
    const auto p_toks = tok.encode(prompt, true);
    const std::vector<float>* prompt_logits_ptr = nullptr;
    const uint32_t pos = prefill_prompt(eng, p_toks, &prompt_logits_ptr);
    if (prompt_logits_ptr == nullptr) return;
    eng.save_prompt_snapshot(snap);
    const std::vector<float> prompt_logits = *prompt_logits_ptr;
    int best = 0;
    int best_norm = 0;
    double best_lp = -std::numeric_limits<double>::infinity();
    double best_norm_lp = -std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < item.choices.size(); ++c) {
        eng.restore_prompt_snapshot(snap);
        std::string choice = item.choices[c];
        if (choice.empty() || choice.front() != ' ') choice.insert(choice.begin(), ' ');
        const auto c_toks = tok.encode(choice, false);
        const ContinuationScore sc = score_continuation_from_logits(eng, prompt_logits, c_toks, pos);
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
}
