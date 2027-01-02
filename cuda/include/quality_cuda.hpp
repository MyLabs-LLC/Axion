#pragma once

#include "data.hpp"
#include "eval_sets.hpp"
#include "quality_eval.hpp"
#include "tokenizer_vocab.hpp"

#include <string>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino requires C++20");

struct CudaValScore {
    bool has_val = false;
    double nll_sum = 0.0;
    size_t tokens = 0;
    size_t bytes = 0;
};

struct CudaTextScore {
    bool has_candles = false;
    int candle_correct = 0;
    int candle_total = 0;
    double candle_margin = 0.0;
    ProbeSuiteScore probes{};
    GenerationScore gen{};
};

bool cuda_quality_device_available();
void cuda_quality_set_batch(uint32_t batch);
uint32_t cuda_quality_batch();

CudaValScore cuda_score_val(const std::string& relic_path,
                            const axino::TokenSource& corpus,
                            const axino::VocabTokenizer* tok,
                            int val_seqs,
                            int seq_len,
                            uint32_t seed,
                            bool use_val);

CudaTextScore cuda_score_text_exams(const std::string& relic_path,
                                    const axino::VocabTokenizer& tok,
                                    int gen_tokens);

PairExamScore cuda_score_blimp(const std::string& relic_path,
                               const axino::VocabTokenizer& tok,
                               const std::vector<axino::BlimpItem>& items,
                               int limit);

ArcExamScore cuda_score_arc_easy(const std::string& relic_path,
                                 const axino::VocabTokenizer& tok,
                                 const std::vector<axino::ArcEasyItem>& items,
                                 int limit);
