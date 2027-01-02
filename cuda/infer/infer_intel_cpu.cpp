#include "infer_intel_cpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    try {
        std::string relic_path;
        std::string prompt_text;
        std::vector<uint32_t> prompt_tokens;
        int max_new_tokens = 128;
        float temperature = 0.9f;
        int top_k = 40;
        int threads = 0;
        uint32_t seed = 1337u;

        auto need = [&](int& i, std::string_view flag) -> const char* {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(flag));
            return argv[++i];
        };
        for (int i = 1; i < argc; ++i) {
            const std::string_view a{argv[i]};
            if (a == "--help" || a == "-h") {
                std::printf(
                    "Usage: %s --relic PATH [options]\n"
                    "  --relic PATH          AXINO6M MXFP6 relic (*-intel-cpu.axino or final-mxfp6.bin)\n"
                    "  --threads N           OpenMP threads (default: all available cores)\n"
                    "  --prompt TEXT         Byte-level prompt string (for vocab_size == 256)\n"
                    "  --prompt-tokens CSV   Comma-separated token IDs\n"
                    "  --max-new-tokens N    Tokens to generate (default: 128)\n"
                    "  --temperature F       Temperature (default: 0.9)\n"
                    "  --top-k N             Top-k cutoff (default: 40)\n"
                    "  --seed N              RNG seed (default: 1337)\n",
                    argv[0]);
                return 0;
            } else if (a == "--relic") {
                relic_path = need(i, a);
            } else if (a == "--threads") {
                threads = std::stoi(need(i, a));
            } else if (a == "--prompt") {
                prompt_text = need(i, a);
            } else if (a == "--prompt-tokens") {
                std::stringstream ss(need(i, a));
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) prompt_tokens.push_back(static_cast<uint32_t>(std::stoul(tok)));
                }
            } else if (a == "--max-new-tokens") {
                max_new_tokens = std::stoi(need(i, a));
            } else if (a == "--temperature") {
                temperature = std::stof(need(i, a));
            } else if (a == "--top-k") {
                top_k = std::stoi(need(i, a));
            } else if (a == "--seed") {
                seed = static_cast<uint32_t>(std::stoul(need(i, a)));
            } else {
                throw std::invalid_argument("unknown flag: " + std::string(a));
            }
        }
        if (relic_path.empty()) {
            throw std::invalid_argument("--relic PATH is required");
        }

        axino::intel_cpu_kernels::configure_intel_openmp_runtime();
        int n_threads = 1;
#ifdef _OPENMP
        if (threads > 0) omp_set_num_threads(threads);
        n_threads = omp_get_max_threads();
#endif
        axino::intel_cpu_kernels::select_quiet_decode_cores(n_threads);
        axino::intel_cpu_kernels::pin_thread_to_physical_core(0);

        axino::IntelCpuInferEngine engine(relic_path);
        const auto& h = engine.header();
        std::printf(
            "axino-infer-intel-cpu (%s, %d threads): target=%s step=%ju "
            "shape=(V=%u d=%u L=%u H=%u ff=%u S=%u) ram=(weights=%.2fMiB total=%.2fMiB)\n",
            axino::IntelCpuInferEngine::simd_backend(),
            n_threads,
            axino::infer_target_name(static_cast<axino::InferTarget>(h.target_id)),
            static_cast<uintmax_t>(h.step),
            h.vocab_size,
            h.d_model,
            h.n_layers,
            h.n_heads,
            h.d_ff,
            h.seq_len,
            static_cast<double>(engine.weight_ram_bytes()) / (1024.0 * 1024.0),
            static_cast<double>(engine.total_ram_bytes()) / (1024.0 * 1024.0));

        if (prompt_tokens.empty() && !prompt_text.empty()) {
            for (char c : prompt_text) prompt_tokens.push_back(static_cast<uint8_t>(c));
        }

        double decode_ms = 0.0;
        const auto out = engine.generate(prompt_tokens, max_new_tokens, temperature, top_k, seed, &decode_ms);
        const int emitted = static_cast<int>(out.size()) - static_cast<int>(prompt_tokens.empty() ? 1 : prompt_tokens.size());
        const double tok_s = decode_ms > 0.0 ? (static_cast<double>(emitted) / (decode_ms / 1000.0)) : 0.0;
        std::printf("--- intel-cpu AVX2+FMA KV-cached MXFP6 decode (%d tokens, %.1f tok/s, %.2f ms) ---\n",
                    emitted, tok_s, decode_ms);
        if (h.vocab_size == 256u) {
            for (uint32_t tok : out) {
                const char c = (tok >= 32u && tok < 127u) || tok == '\n' ? static_cast<char>(tok) : '.';
                std::putchar(c);
            }
            std::putchar('\n');
        } else {
            for (size_t i = 0; i < std::min<size_t>(out.size(), 32); ++i) std::printf("%u ", out[i]);
            std::printf("...\n");
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
