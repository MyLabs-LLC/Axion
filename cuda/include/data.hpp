#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino CUDA track requires C++20");

namespace axino {

enum class TokenDtype {
    Uint16,  // Axion FineWeb-Edu BPE memmap (vocab_size <= 65536)
    Uint8,   // Raw UTF-8 byte stream (vocab_size == 256)
};

[[nodiscard]] inline TokenDtype parse_token_dtype(std::string_view s) {
    if (s == "uint16" || s == "u16") {
        return TokenDtype::Uint16;
    }
    if (s == "uint8" || s == "u8" || s == "bytes") {
        return TokenDtype::Uint8;
    }
    throw std::invalid_argument("unsupported token dtype (expected uint16 or uint8): " +
                                std::string(s));
}

// Pure C++20 POSIX mmap corpus reader matching Axion's flat binary memmap contract:
//   train split: [0, train_tokens)
//   val split:   [train_tokens, train_tokens + val_tokens)
// Uses deterministic closed-form (step, microbatch, seed) -> offset addressing matching
// src/axion/data.py::batch_for_step().
class TokenSource {
  public:
    TokenSource(const std::filesystem::path& path,
                int vocab_size,
                TokenDtype dtype = TokenDtype::Uint16,
                size_t val_tokens = 0,
                bool allow_synthetic = false,
                size_t synthetic_tokens = 2'000'000)
        : path_(path),
          vocab_size_(vocab_size),
          dtype_(dtype),
          val_tokens_(val_tokens) {
        if (vocab_size_ <= 0) {
            throw std::invalid_argument("vocab_size must be > 0");
        }
        if (dtype_ == TokenDtype::Uint16 && vocab_size_ > 65536) {
            throw std::invalid_argument("uint16 memmap requires vocab_size <= 65536");
        }
        if (dtype_ == TokenDtype::Uint8 && vocab_size_ > 256) {
            throw std::invalid_argument("uint8 memmap requires vocab_size <= 256");
        }

        if (!path_.empty() && std::filesystem::exists(path_)) {
            open_mmap(path_);
        } else if (allow_synthetic) {
            synthetic_ = true;
            total_tokens_ = synthetic_tokens;
            val_tokens_ = std::min(val_tokens_, total_tokens_ / 10);
            train_tokens_ = total_tokens_ - val_tokens_;
        } else {
            throw std::runtime_error(
                "FineWeb-Edu token file not found: " + path_.string() +
                " (prepare data with scripts/prepare_data.py or pass --allow-synthetic)");
        }
    }

    ~TokenSource() { close_mmap(); }

    TokenSource(const TokenSource&) = delete;
    TokenSource& operator=(const TokenSource&) = delete;

    [[nodiscard]] bool is_synthetic() const { return synthetic_; }
    [[nodiscard]] size_t total_tokens() const { return total_tokens_; }
    [[nodiscard]] size_t train_tokens() const { return train_tokens_; }
    [[nodiscard]] size_t val_tokens() const { return val_tokens_; }
    [[nodiscard]] int vocab_size() const { return vocab_size_; }
    [[nodiscard]] TokenDtype dtype() const { return dtype_; }

    // Read `length` contiguous tokens from the chosen split, wrapping within that split.
    void read_split(size_t offset,
                    size_t length,
                    bool val_split,
                    std::span<uint32_t> out) const {
        if (out.size() < length) {
            throw std::invalid_argument("output span smaller than requested length");
        }
        const size_t split_base = val_split ? train_tokens_ : 0;
        const size_t split_len = val_split ? val_tokens_ : train_tokens_;
        if (split_len == 0) {
            throw std::runtime_error(val_split ? "validation split is empty"
                                               : "training split is empty");
        }

        if (synthetic_) {
            const size_t start = offset % split_len;
            for (size_t i = 0; i < length; ++i) {
                const uint64_t pos = static_cast<uint64_t>(split_base + ((start + i) % split_len));
                out[i] = static_cast<uint32_t>(
                    (pos * 1103515245ull + 12345ull) % static_cast<uint64_t>(vocab_size_));
            }
            return;
        }

        const auto vocab = static_cast<uint32_t>(vocab_size_);
        size_t pos = offset % split_len;
        size_t written = 0;
        while (written < length) {
            const size_t take = std::min(length - written, split_len - pos);
            const size_t abs_pos = split_base + pos;
            uint32_t bad = 0;
            if (dtype_ == TokenDtype::Uint16) {
                const auto* ptr = static_cast<const uint16_t*>(mapped_) + abs_pos;
                for (size_t i = 0; i < take; ++i) {
                    const uint32_t tok = static_cast<uint32_t>(ptr[i]);
                    out[written + i] = tok;
                    bad |= static_cast<uint32_t>(tok >= vocab);
                }
            } else {
                const auto* ptr = static_cast<const uint8_t*>(mapped_) + abs_pos;
                for (size_t i = 0; i < take; ++i) {
                    const uint32_t tok = static_cast<uint32_t>(ptr[i]);
                    out[written + i] = tok;
                    bad |= static_cast<uint32_t>(tok >= vocab);
                }
            }
            if (bad != 0u) {
                throw_out_of_vocab(out.subspan(written, take), abs_pos);
            }
            written += take;
            pos = (pos + take) % split_len;
        }
    }

    // Stateless deterministic batch addressing matching src/axion/data.py::batch_for_step().
    // Fills x[B * S] and y[B * S] where y[b, t] == token at (offset + t + 1).
    void batch_for_step(int step,
                        int microbatch,
                        int micro_batch,
                        int n_microbatches,
                        int seq_len,
                        uint32_t seed,
                        bool val_split,
                        std::span<uint32_t> x_out,
                        std::span<uint32_t> y_out) const {
        const size_t total = static_cast<size_t>(micro_batch) * static_cast<size_t>(seq_len);
        if (x_out.size() < total || y_out.size() < total) {
            throw std::invalid_argument("batch_for_step output spans too small");
        }
        const size_t split_len = val_split ? val_tokens_ : train_tokens_;
        const size_t span = static_cast<size_t>(seq_len) + 1;
        if (split_len <= span) {
            throw std::runtime_error("corpus split too small for seq_len + 1");
        }

        const size_t max_start = split_len - span;
        const size_t stride = static_cast<size_t>(micro_batch) * span;
        const uint64_t linear_idx =
            static_cast<uint64_t>(step) * static_cast<uint64_t>(n_microbatches) +
            static_cast<uint64_t>(microbatch);
        const size_t base =
            static_cast<size_t>((linear_idx * stride + static_cast<uint64_t>(seed)) % max_start);

        std::vector<uint32_t> chunk(span);
        for (int b = 0; b < micro_batch; ++b) {
            const size_t off = (base + static_cast<size_t>(b) * span) % max_start;
            read_split(off, span, val_split, chunk);
            const size_t row = static_cast<size_t>(b) * static_cast<size_t>(seq_len);
            for (int t = 0; t < seq_len; ++t) {
                x_out[row + static_cast<size_t>(t)] = chunk[static_cast<size_t>(t)];
                y_out[row + static_cast<size_t>(t)] = chunk[static_cast<size_t>(t + 1)];
            }
        }
    }

  private:
    // Token IDs >= vocab_size would index past the embedding and LM-head rows. Models keep all
    // parameters in one flat buffer, so such reads land in other tensors instead of faulting.
    [[noreturn]] void throw_out_of_vocab(std::span<const uint32_t> chunk, size_t abs_pos) const {
        for (size_t i = 0; i < chunk.size(); ++i) {
            if (chunk[i] >= static_cast<uint32_t>(vocab_size_)) {
                throw std::runtime_error("token id " + std::to_string(chunk[i]) + " at token offset " +
                                         std::to_string(abs_pos + i) + " of " + path_.string() +
                                         " is >= vocab_size " + std::to_string(vocab_size_) +
                                         " (check --vocab-size and --dtype)");
            }
        }
        throw std::runtime_error("token id out of range in " + path_.string());
    }

    void open_mmap(const std::filesystem::path& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("failed to open token file: " + path.string());
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0) {
            close_mmap();
            throw std::runtime_error("failed to stat token file: " + path.string());
        }
        mapped_bytes_ = static_cast<size_t>(st.st_size);
        const size_t elem_size = (dtype_ == TokenDtype::Uint16) ? sizeof(uint16_t) : sizeof(uint8_t);
        if (mapped_bytes_ == 0 || (mapped_bytes_ % elem_size) != 0) {
            close_mmap();
            throw std::runtime_error("invalid token file byte size: " + path.string());
        }
        mapped_ = ::mmap(nullptr, mapped_bytes_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ == MAP_FAILED) {
            mapped_ = nullptr;
            close_mmap();
            throw std::runtime_error("mmap failed for token file: " + path.string());
        }
        total_tokens_ = mapped_bytes_ / elem_size;
        if (val_tokens_ >= total_tokens_) {
            close_mmap();
            throw std::invalid_argument("val_tokens must be < total_tokens");
        }
        train_tokens_ = total_tokens_ - val_tokens_;
    }

    void close_mmap() {
        if (mapped_ != nullptr) {
            ::munmap(mapped_, mapped_bytes_);
            mapped_ = nullptr;
            mapped_bytes_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    std::filesystem::path path_;
    int vocab_size_ = 0;
    TokenDtype dtype_ = TokenDtype::Uint16;
    bool synthetic_ = false;
    int fd_ = -1;
    void* mapped_ = nullptr;
    size_t mapped_bytes_ = 0;
    size_t total_tokens_ = 0;
    size_t train_tokens_ = 0;
    size_t val_tokens_ = 0;
};

}  // namespace axino
