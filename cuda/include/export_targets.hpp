#pragma once

#include "fp6.cuh"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static_assert(__cplusplus >= 202002L, "Axino requires C++20");

namespace axino {

// Target platform tag stored inside AXINO6M header's `target_id` byte.
enum class InferTarget : uint8_t {
    Generic = 0,
    Cuda = 1,          // NVIDIA CUDA GPU (warp-shuffle MXFP6 GEMV + on-GPU KV cache)
    AppleSilicon = 2,  // Apple M-series GPU (Metal simd_sum MXFP6 GEMV + unified-memory KV cache)
    IntelLinuxCpu = 3, // Intel x86-64 Linux CPU (AVX2+FMA3 MXFP6 GEMV + L3-resident KV cache)
};

[[nodiscard]] inline const char* infer_target_name(InferTarget t) {
    switch (t) {
        case InferTarget::Generic:
            return "generic";
        case InferTarget::Cuda:
            return "cuda";
        case InferTarget::AppleSilicon:
            return "apple-silicon";
        case InferTarget::IntelLinuxCpu:
            return "intel-linux-cpu";
    }
    return "unknown";
}

// Binary-compatible with Model1MMxFp6RelicHeader (exact same 56-byte layout!).
struct Axino6MHeader {
    char magic[8] = {'A', 'X', 'I', 'N', 'O', '6', 'M', '\0'};
    uint32_t version = 1;
    uint32_t vocab_size = 0;
    uint32_t d_model = 0;
    uint32_t n_layers = 0;
    uint32_t n_heads = 0;
    uint32_t d_ff = 0;
    uint32_t seq_len = 0;
    float rope_theta = 10000.0f;
    uint8_t weight_format = static_cast<uint8_t>(Fp6Format::E2M3);
    uint8_t mx_block_size = static_cast<uint8_t>(kMxBlockSize);
    uint8_t target_id = static_cast<uint8_t>(InferTarget::Generic);
    uint8_t flags = 0;
    uint64_t step = 0;
};

static_assert(sizeof(Axino6MHeader) == 56, "Axino6MHeader must remain 56 bytes for ABI compatibility");

struct ExportedTargets {
    std::filesystem::path cuda_path;
    std::filesystem::path apple_path;
    std::filesystem::path intel_cpu_path;
    size_t bytes_per_file = 0;
};

// Materializes all three target-tagged inference artifacts from an AXINO6M relic:
//   <out_dir>/cuda/<stem>-cuda.axino
//   <out_dir>/apple/<stem>-apple.axino
//   <out_dir>/intel-cpu/<stem>-intel-cpu.axino
inline ExportedTargets export_three_target_relics(const std::filesystem::path& src_mxfp6_relic,
                                                  const std::filesystem::path& out_dir,
                                                  const std::string& model_stem = "axino-1m") {
    std::ifstream in(src_mxfp6_relic, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open source AXINO6M relic: " + src_mxfp6_relic.string());
    }
    const auto sz = static_cast<size_t>(in.tellg());
    if (sz < sizeof(Axino6MHeader)) {
        throw std::runtime_error("source relic smaller than AXINO6M header: " + src_mxfp6_relic.string());
    }
    in.seekg(0);
    std::vector<uint8_t> blob(sz);
    in.read(reinterpret_cast<char*>(blob.data()), static_cast<std::streamsize>(sz));
    if (!in) {
        throw std::runtime_error("failed to read source AXINO6M relic: " + src_mxfp6_relic.string());
    }

    Axino6MHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "AXINO6M", 8) != 0 || hdr.version != 1) {
        throw std::runtime_error("expected AXINO6M v1 relic: " + src_mxfp6_relic.string());
    }

    auto write_target = [&](const std::filesystem::path& dst, InferTarget target) {
        std::filesystem::create_directories(dst.parent_path());
        Axino6MHeader thdr = hdr;
        thdr.target_id = static_cast<uint8_t>(target);
        std::memcpy(blob.data(), &thdr, sizeof(thdr));

        const std::filesystem::path tmp = dst.string() + ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) {
                throw std::runtime_error("failed to open target relic temp file: " + tmp.string());
            }
            out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
            if (!out) {
                throw std::runtime_error("failed to write target relic: " + tmp.string());
            }
        }
        std::filesystem::rename(tmp, dst);
    };

    ExportedTargets res{
        .cuda_path = out_dir / "cuda" / (model_stem + "-cuda.axino"),
        .apple_path = out_dir / "apple" / (model_stem + "-apple.axino"),
        .intel_cpu_path = out_dir / "intel-cpu" / (model_stem + "-intel-cpu.axino"),
        .bytes_per_file = sz,
    };
    write_target(res.cuda_path, InferTarget::Cuda);
    write_target(res.apple_path, InferTarget::AppleSilicon);
    write_target(res.intel_cpu_path, InferTarget::IntelLinuxCpu);
    return res;
}

}  // namespace axino
