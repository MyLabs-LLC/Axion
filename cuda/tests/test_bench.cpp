#include "standard_candles.hpp"
#include "tokenizer_vocab.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
    }
}

void test_standard_candles_contract() {
    expect(axino::kStandardCandles.size() == 32, "Standard Candles must have exactly 32 fixed probes");
    for (const auto& item : axino::kStandardCandles) {
        expect(!item.prompt.empty() && !item.good.empty() && !item.bad.empty(),
               "Standard Candle fields must be non-empty");
        expect(item.good != item.bad, "Standard Candle good/bad continuations must differ");
    }
}

void test_vocab_tokenizer_byte_and_spm() {
    // 1. Byte mode
    axino::VocabTokenizer byte_tok(256);
    const auto b_ids = byte_tok.encode("Paris", false);
    expect(b_ids.size() == 5 && b_ids[0] == 'P' && b_ids[4] == 's', "byte tokenizer mismatch");

    // 2. SentencePiece .vocab greedy longest-match + <0xNN> byte fallback
    const auto tmp = std::filesystem::temp_directory_path() / "axino_vocab_test.vocab";
    {
        std::ofstream out(tmp);
        out << "</s>\t0\n"
            << "<unk>\t0\n"
            << "\xE2\x96\x81The\t-1.0\n"
            << "\xE2\x96\x81Paris\t-1.5\n"
            << "<0x21>\t-10.0\n";
    }
    axino::VocabTokenizer spm(tmp);
    expect(!spm.is_byte_mode() && spm.vocab_size() == 5, "spm vocab size mismatch");
    const auto ids = spm.encode("The Paris!", true);
    expect(ids.size() == 3 && ids[0] == 2 && ids[1] == 3 && ids[2] == 4,
           "SentencePiece .vocab longest-match + byte fallback mismatch");
    std::filesystem::remove(tmp);
}

}  // namespace

int main() {
    try {
        test_standard_candles_contract();
        test_vocab_tokenizer_byte_and_spm();
        std::printf("ALL AXINO BENCHMARK CONTRACT TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
