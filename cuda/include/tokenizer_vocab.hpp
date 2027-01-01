#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino requires C++20");

namespace axino {

// Zero-dependency pure-C++20 tokenizer supporting:
//   1. SentencePiece .vocab files (tab-separated "<piece>\t<score>" produced by scripts/train_tokenizer.py)
//      with byte-fallback (<0xNN>) and U+2581 ('▁') space prefixing, encoded via greedy longest-match.
//   2. Raw UTF-8 byte mode when vocab_size == 256 and no .vocab path is provided.
class VocabTokenizer {
  public:
    explicit VocabTokenizer(int vocab_size = 256) : vocab_size_(vocab_size), byte_mode_(true) {}

    explicit VocabTokenizer(const std::filesystem::path& vocab_path) { load_vocab(vocab_path); }

    void load_vocab(const std::filesystem::path& vocab_path) {
        std::ifstream in(vocab_path);
        if (!in) {
            throw std::runtime_error("failed to open SentencePiece .vocab file: " +
                                     vocab_path.string());
        }
        piece_to_id_.clear();
        id_to_piece_.clear();
        byte_to_id_.fill(0u);
        has_byte_.fill(false);
        max_piece_len_ = 1;

        std::string line;
        uint32_t id = 0;
        while (std::getline(in, line)) {
            const size_t tab = line.find('\t');
            const std::string piece = (tab == std::string::npos) ? line : line.substr(0, tab);
            id_to_piece_.push_back(piece);
            if (!piece.empty()) {
                piece_to_id_[piece] = id;
                // Detect SentencePiece byte fallback tokens "<0xNN>"
                if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
                    piece[5] == '>') {
                    unsigned int byte_val = 0;
                    if (std::sscanf(piece.c_str(), "<0x%2X>", &byte_val) == 1 && byte_val < 256u) {
                        byte_to_id_[byte_val] = id;
                        has_byte_[byte_val] = true;
                    }
                } else if (piece[0] != '<' || piece.back() != '>') {
                    max_piece_len_ = std::max(max_piece_len_, piece.size());
                }
            }
            ++id;
        }
        if (id_to_piece_.empty()) {
            throw std::runtime_error("empty .vocab file: " + vocab_path.string());
        }
        vocab_size_ = static_cast<int>(id_to_piece_.size());
        byte_mode_ = false;
    }

    [[nodiscard]] bool is_byte_mode() const { return byte_mode_; }
    [[nodiscard]] int vocab_size() const { return vocab_size_; }

    [[nodiscard]] std::string decode(const std::vector<uint32_t>& ids) const {
        std::string out;
        if (byte_mode_) {
            out.reserve(ids.size());
            for (uint32_t id : ids) {
                out.push_back(static_cast<char>(id & 0xFFu));
            }
            return out;
        }
        static constexpr std::string_view kSpSpace = "\xE2\x96\x81";
        for (uint32_t id : ids) {
            if (id >= id_to_piece_.size()) {
                continue;
            }
            const std::string& piece = id_to_piece_[id];
            if (piece == "</s>" || piece == "<unk>" || piece == "<pad>") {
                continue;
            }
            if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
                piece[5] == '>') {
                unsigned int byte_val = 0;
                if (std::sscanf(piece.c_str(), "<0x%2X>", &byte_val) == 1 && byte_val < 256u) {
                    out.push_back(static_cast<char>(byte_val));
                }
                continue;
            }
            size_t pos = 0;
            while (pos < piece.size()) {
                if (piece.compare(pos, kSpSpace.size(), kSpSpace) == 0) {
                    out.push_back(' ');
                    pos += kSpSpace.size();
                } else {
                    out.push_back(piece[pos]);
                    ++pos;
                }
            }
        }
        return out;
    }

    [[nodiscard]] std::vector<uint32_t> encode(std::string_view text,
                                               bool prepend_space_marker = true) const {
        std::vector<uint32_t> out;
        if (byte_mode_) {
            out.reserve(text.size());
            for (unsigned char c : text) {
                out.push_back(static_cast<uint32_t>(c) % static_cast<uint32_t>(vocab_size_));
            }
            return out;
        }

        // SentencePiece replaces ASCII spaces with UTF-8 U+2581 ("\xE2\x96\x81").
        static constexpr std::string_view kSpSpace = "\xE2\x96\x81";
        std::string norm;
        norm.reserve(text.size() * 2 + 3);
        if (prepend_space_marker) {
            norm.append(kSpSpace);
        }
        for (char c : text) {
            if (c == ' ') {
                norm.append(kSpSpace);
            } else {
                norm.push_back(c);
            }
        }

        size_t pos = 0;
        while (pos < norm.size()) {
            const size_t max_len = std::min(max_piece_len_, norm.size() - pos);
            bool matched = false;
            for (size_t len = max_len; len >= 1; --len) {
                const auto it = piece_to_id_.find(norm.substr(pos, len));
                if (it != piece_to_id_.end()) {
                    out.push_back(it->second);
                    pos += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const unsigned char b = static_cast<unsigned char>(norm[pos]);
                out.push_back(has_byte_[b] ? byte_to_id_[b] : 1u /* unk */);
                pos += 1;
            }
        }
        return out;
    }

  private:
    int vocab_size_ = 256;
    bool byte_mode_ = true;
    size_t max_piece_len_ = 1;
    std::unordered_map<std::string, uint32_t> piece_to_id_;
    std::vector<std::string> id_to_piece_;
    std::array<uint32_t, 256> byte_to_id_{};
    std::array<bool, 256> has_byte_{};
};

}  // namespace axino
