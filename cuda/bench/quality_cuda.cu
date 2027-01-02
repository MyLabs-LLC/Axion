#include "quality_cuda.hpp"

#include "infer_cuda.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

uint32_t g_cuda_batch = 128;

uint32_t cuda_batch() {
    return g_cuda_batch == 0u ? 128u : g_cuda_batch;
}

std::vector<double> batched_continuation_sums(axino::CudaInferEngine& eng,
                                              const std::vector<std::vector<uint32_t>>& prefixes,
                                              const std::vector<std::vector<uint32_t>>& conts) {
    const size_t n = prefixes.size();
    std::vector<double> sums(n, -100.0);
    const uint32_t V = eng.header().vocab_size;
    const uint32_t max_pos = eng.header().seq_len;

    const uint32_t batch = cuda_batch();
    for (size_t base = 0; base < n; base += batch) {
        const uint32_t B = static_cast<uint32_t>(std::min(static_cast<size_t>(batch), n - base));
        std::vector<std::vector<uint32_t>> seqs(B);
        std::vector<uint32_t> score_from(B, 0);
        uint32_t max_len = 0;
        for (uint32_t b = 0; b < B; ++b) {
            const auto& prefix = prefixes[base + b];
            const auto& cont = conts[base + b];
            seqs[b] = prefix;
            seqs[b].insert(seqs[b].end(), cont.begin(), cont.end());
            if (seqs[b].size() > max_pos) seqs[b].resize(max_pos);
            score_from[b] = static_cast<uint32_t>(std::min(prefix.size(), seqs[b].size()));
            max_len = std::max(max_len, static_cast<uint32_t>(seqs[b].size()));
            sums[base + b] = 0.0;
        }

        std::vector<int> scored(B, 0);
        for (uint32_t s = 0; s < max_len; ++s) {
            std::vector<uint32_t> tokens(B, 0u);
            std::vector<uint32_t> pos(B, 0u);
            for (uint32_t b = 0; b < B; ++b) {
                if (s < seqs[b].size()) {
                    tokens[b] = seqs[b][s] % V;
                    pos[b] = s;
                } else if (!seqs[b].empty()) {
                    tokens[b] = seqs[b].back() % V;
                    pos[b] = static_cast<uint32_t>(seqs[b].size() - 1u);
                }
            }
            const auto& logits = eng.forward_batch(tokens.data(), pos.data(), B);
            const uint32_t next = s + 1u;
            for (uint32_t b = 0; b < B; ++b) {
                if (next >= score_from[b] && next < seqs[b].size()) {
                    const float* row = logits.data() + static_cast<size_t>(b) * V;
                    std::vector<float> row_vec(row, row + V);
                    sums[base + b] += log_prob_of_target(row_vec, seqs[b][next] % V);
                    ++scored[b];
                }
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            if (scored[b] == 0) sums[base + b] = -100.0;
        }
    }
    return sums;
}

}  // namespace

bool cuda_quality_device_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void cuda_quality_set_batch(uint32_t batch) {
    g_cuda_batch = batch == 0u ? 128u : batch;
}

uint32_t cuda_quality_batch() {
    return cuda_batch();
}

CudaValScore cuda_score_val(const std::string& relic_path,
                            const axino::TokenSource& corpus,
                            const axino::VocabTokenizer* tok,
                            int val_seqs,
                            int seq_len,
                            uint32_t seed,
                            bool use_val) {
    CudaValScore out{};
    axino::CudaInferEngine eng(relic_path);
    const uint32_t V = eng.header().vocab_size;
    std::vector<std::vector<uint32_t>> xs(static_cast<size_t>(val_seqs), std::vector<uint32_t>(static_cast<size_t>(seq_len)));
    std::vector<std::vector<uint32_t>> ys(static_cast<size_t>(val_seqs), std::vector<uint32_t>(static_cast<size_t>(seq_len)));
    for (int s = 0; s < val_seqs; ++s) {
        corpus.batch_for_step(s, 0, 1, 1, seq_len, seed, use_val, xs[static_cast<size_t>(s)], ys[static_cast<size_t>(s)]);
        if (tok != nullptr) out.bytes += tok->decode(ys[static_cast<size_t>(s)]).size();
    }

    const int batch = static_cast<int>(cuda_batch());
    for (int base = 0; base < val_seqs; base += batch) {
        const uint32_t B = static_cast<uint32_t>(std::min(batch, val_seqs - base));
        for (int pos = 0; pos < seq_len; ++pos) {
            std::vector<uint32_t> tokens(B);
            std::vector<uint32_t> positions(B, static_cast<uint32_t>(pos));
            for (uint32_t b = 0; b < B; ++b) {
                tokens[b] = xs[static_cast<size_t>(base) + b][static_cast<size_t>(pos)] % V;
            }
            const auto& logits = eng.forward_batch(tokens.data(), positions.data(), B);
            for (uint32_t b = 0; b < B; ++b) {
                const float* row = logits.data() + static_cast<size_t>(b) * V;
                std::vector<float> row_vec(row, row + V);
                out.nll_sum += -log_prob_of_target(row_vec, ys[static_cast<size_t>(base) + b][static_cast<size_t>(pos)] % V);
                ++out.tokens;
            }
        }
    }
    out.has_val = true;
    return out;
}

CudaTextScore cuda_score_text_exams(const std::string& relic_path,
                                    const axino::VocabTokenizer& tok,
                                    int gen_tokens) {
    CudaTextScore out{};
    axino::CudaInferEngine eng(relic_path);

    std::vector<std::vector<uint32_t>> prefixes;
    std::vector<std::vector<uint32_t>> conts;
    auto add_pair = [&](std::string_view prompt, std::string_view good, std::string_view bad) {
        const auto p = tok.encode(prompt, true);
        prefixes.push_back(p);
        conts.push_back(tok.encode(good, false));
        prefixes.push_back(p);
        conts.push_back(tok.encode(bad, false));
    };
    for (const auto& item : axino::kStandardCandles) add_pair(item.prompt, item.good, item.bad);
    for (const auto& item : axino::kQualityProbes) add_pair(item.prompt, item.good, item.bad);
    const auto pair_sums = batched_continuation_sums(eng, prefixes, conts);

    int candle_correct = 0;
    double candle_margin = 0.0;
    const int candle_n = static_cast<int>(axino::kStandardCandles.size());
    for (int i = 0; i < candle_n; ++i) {
        const double lp_good = pair_sums[static_cast<size_t>(2 * i)] /
                               static_cast<double>(std::max<size_t>(1, conts[static_cast<size_t>(2 * i)].size()));
        const double lp_bad = pair_sums[static_cast<size_t>(2 * i + 1)] /
                              static_cast<double>(std::max<size_t>(1, conts[static_cast<size_t>(2 * i + 1)].size()));
        if (lp_good > lp_bad) ++candle_correct;
        candle_margin += (lp_good - lp_bad);
    }
    out.has_candles = true;
    out.candle_correct = candle_correct;
    out.candle_total = candle_n;
    out.candle_margin = candle_margin / static_cast<double>(candle_n);

    ProbeSuiteScore probes{};
    probes.total = static_cast<int>(axino::kQualityProbes.size());
    int cat_correct[4] = {0, 0, 0, 0};
    int cat_total[4] = {0, 0, 0, 0};
    double margin_sum = 0.0;
    const int probe_off = candle_n;
    for (int i = 0; i < probes.total; ++i) {
        const auto& item = axino::kQualityProbes[static_cast<size_t>(i)];
        const size_t gi = static_cast<size_t>(2 * (probe_off + i));
        const double lp_good = pair_sums[gi] / static_cast<double>(std::max<size_t>(1, conts[gi].size()));
        const double lp_bad = pair_sums[gi + 1] / static_cast<double>(std::max<size_t>(1, conts[gi + 1].size()));
        int ci = 3;
        if (item.category == "science") ci = 0;
        else if (item.category == "reasoning") ci = 1;
        else if (item.category == "grammar") ci = 2;
        ++cat_total[ci];
        if (lp_good > lp_bad) {
            ++probes.correct;
            ++cat_correct[ci];
        }
        margin_sum += (lp_good - lp_bad);
    }
    probes.margin = margin_sum / static_cast<double>(std::max(1, probes.total));
    auto acc = [](int c, int t) { return t > 0 ? static_cast<double>(c) / static_cast<double>(t) : 0.0; };
    probes.science_acc = acc(cat_correct[0], cat_total[0]);
    probes.reasoning_acc = acc(cat_correct[1], cat_total[1]);
    probes.grammar_acc = acc(cat_correct[2], cat_total[2]);
    probes.math_acc = acc(cat_correct[3], cat_total[3]);
    out.probes = probes;

    // Generation stays serial: it is short and depends on greedy token-by-token decode.
    out.gen = score_generation(eng, tok, gen_tokens);
    return out;
}

PairExamScore cuda_score_blimp(const std::string& relic_path,
                               const axino::VocabTokenizer& tok,
                               const std::vector<axino::BlimpItem>& items,
                               int limit) {
    PairExamScore out{};
    const int n = limit > 0 ? std::min(limit, static_cast<int>(items.size())) : static_cast<int>(items.size());
    axino::CudaInferEngine eng(relic_path);
    std::vector<std::vector<uint32_t>> prefixes;
    std::vector<std::vector<uint32_t>> conts;
    prefixes.reserve(static_cast<size_t>(n) * 2u);
    conts.reserve(static_cast<size_t>(n) * 2u);
    const std::vector<uint32_t> eos{0u};
    for (int i = 0; i < n; ++i) {
        prefixes.push_back(eos);
        conts.push_back(tok.encode(items[static_cast<size_t>(i)].good, true));
        prefixes.push_back(eos);
        conts.push_back(tok.encode(items[static_cast<size_t>(i)].bad, true));
    }
    const auto sums = batched_continuation_sums(eng, prefixes, conts);
    double margin_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double lp_good = sums[static_cast<size_t>(2 * i)];
        const double lp_bad = sums[static_cast<size_t>(2 * i + 1)];
        if (lp_good > lp_bad) ++out.correct;
        margin_sum += (lp_good - lp_bad);
        if ((i + 1) % 5000 == 0 || i + 1 == n) {
            std::fprintf(stderr, "  BLiMP progress: %d/%d\n", i + 1, n);
        }
    }
    out.total = n;
    out.margin = n > 0 ? margin_sum / static_cast<double>(n) : 0.0;
    return out;
}

ArcExamScore cuda_score_arc_easy(const std::string& relic_path,
                                 const axino::VocabTokenizer& tok,
                                 const std::vector<axino::ArcEasyItem>& items,
                                 int limit) {
    ArcExamScore out{};
    const int n = limit > 0 ? std::min(limit, static_cast<int>(items.size())) : static_cast<int>(items.size());
    axino::CudaInferEngine eng(relic_path);
    std::vector<std::vector<uint32_t>> prefixes;
    std::vector<std::vector<uint32_t>> conts;
    std::vector<int> owner;
    std::vector<int> choice_lens;
    std::vector<int> gold(static_cast<size_t>(n), -1);
    std::vector<int> n_choices(static_cast<size_t>(n), 0);
    for (int i = 0; i < n; ++i) {
        const auto& item = items[static_cast<size_t>(i)];
        for (size_t c = 0; c < item.labels.size(); ++c) {
            if (item.labels[c] == item.answer) gold[static_cast<size_t>(i)] = static_cast<int>(c);
        }
        if (gold[static_cast<size_t>(i)] < 0) continue;
        const std::string prompt = "Question: " + item.question + "\nAnswer:";
        const auto p = tok.encode(prompt, true);
        n_choices[static_cast<size_t>(i)] = static_cast<int>(item.choices.size());
        for (size_t c = 0; c < item.choices.size(); ++c) {
            std::string choice = item.choices[c];
            if (choice.empty() || choice.front() != ' ') choice.insert(choice.begin(), ' ');
            prefixes.push_back(p);
            conts.push_back(tok.encode(choice, false));
            owner.push_back(i);
            choice_lens.push_back(static_cast<int>(std::max<size_t>(1, item.choices[c].size())));
        }
    }
    const auto sums = batched_continuation_sums(eng, prefixes, conts);
    std::vector<double> best_lp(static_cast<size_t>(n), -1e300);
    std::vector<double> best_norm(static_cast<size_t>(n), -1e300);
    std::vector<int> best(static_cast<size_t>(n), 0);
    std::vector<int> best_n(static_cast<size_t>(n), 0);
    std::vector<int> seen(static_cast<size_t>(n), 0);
    for (size_t k = 0; k < sums.size(); ++k) {
        const int i = owner[k];
        const int c = seen[static_cast<size_t>(i)]++;
        const double lp = sums[k];
        const double norm = lp / static_cast<double>(choice_lens[k]);
        if (lp > best_lp[static_cast<size_t>(i)]) {
            best_lp[static_cast<size_t>(i)] = lp;
            best[static_cast<size_t>(i)] = c;
        }
        if (norm > best_norm[static_cast<size_t>(i)]) {
            best_norm[static_cast<size_t>(i)] = norm;
            best_n[static_cast<size_t>(i)] = c;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (gold[static_cast<size_t>(i)] < 0) continue;
        if (best[static_cast<size_t>(i)] == gold[static_cast<size_t>(i)]) ++out.correct;
        if (best_n[static_cast<size_t>(i)] == gold[static_cast<size_t>(i)]) ++out.norm_correct;
        ++out.total;
        if ((i + 1) % 200 == 0 || i + 1 == n) {
            std::fprintf(stderr, "  ARC-Easy progress: %d/%d\n", i + 1, n);
        }
    }
    return out;
}
