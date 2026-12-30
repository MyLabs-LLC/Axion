#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace axion_cuda {

struct Relic1P {
    char magic[8] = {'A', 'X', 'N', 'C', 'U', '1', 'P', '\0'};
    uint32_t version = 1;
    uint32_t param_count = 1;
    uint64_t step = 0;
    float weight = 0.0f;
};

// Atomic binary relic save (.tmp -> rename), matching Axion's checkpoint safety rule.
inline void save_relic_1p(const std::filesystem::path& path, uint64_t step, float weight) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    Relic1P relic;
    relic.step = step;
    relic.weight = weight;

    const std::filesystem::path tmp_path = path.string() + ".tmp";
    {
        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("failed to open relic temp file: " + tmp_path.string());
        }
        out.write(reinterpret_cast<const char*>(&relic), sizeof(relic));
        if (!out) {
            throw std::runtime_error("failed to write relic temp file: " + tmp_path.string());
        }
    }
    std::filesystem::rename(tmp_path, path);
}

inline Relic1P load_relic_1p(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open relic file: " + path.string());
    }
    Relic1P relic{};
    in.read(reinterpret_cast<char*>(&relic), sizeof(relic));
    if (!in || in.gcount() != static_cast<std::streamsize>(sizeof(relic))) {
        throw std::runtime_error("truncated relic file: " + path.string());
    }
    const Relic1P expected{};
    if (std::memcmp(relic.magic, expected.magic, sizeof(expected.magic)) != 0) {
        throw std::runtime_error("invalid relic magic header: " + path.string());
    }
    if (relic.version != expected.version || relic.param_count != 1) {
        throw std::runtime_error("unsupported relic schema in: " + path.string());
    }
    return relic;
}

}  // namespace axion_cuda
