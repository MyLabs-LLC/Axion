// Axino Apple GPU (Metal) Inference Engine — Pure C++20 + Objective-C++ + Metal
// Loads CUDA-trained AXINO6M (OCP MXFP6 E2M3 bit-packed) or AXINO1M (FP32) relics
// directly into Apple Silicon unified memory with on-GPU KV caching.
//
// Build on macOS (Apple Silicon / Intel):
//   make -C cuda metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "export_targets.hpp"
#include "fp6.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t kTgSize = 128u;

struct Model1MRelicHeader {
    char magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t seq_len;
    float rope_theta;
    uint64_t step;
};

struct Model1MMxFp6RelicHeader {
    char magic[8];
    uint32_t version;
    uint32_t vocab_size;
    uint32_t d_model;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t d_ff;
    uint32_t seq_len;
    float rope_theta;
    uint8_t weight_format;
    uint8_t mx_block_size;
    uint16_t reserved;
    uint64_t step;
};

struct EmbedParams {
    uint32_t token_id;
    uint32_t d_model;
};

struct RmsNormParams {
    uint32_t d_model;
    float eps;
};

struct MatvecParams {
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t accumulate;
};

struct RopeKvParams {
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    uint32_t layer;
    uint32_t pos;
    float rope_theta;
};

struct AttnDecodeParams {
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t seq_len;
    uint32_t layer;
    uint32_t pos;
    float scale;
};

struct MetalWeight {
    id<MTLBuffer> fp32 = nil;    // used for AXINO1M
    id<MTLBuffer> data = nil;    // packed 6-bit E2M3 payload (AXINO6M)
    id<MTLBuffer> scales = nil;  // E8M0 block-32 scales (AXINO6M)
};

struct MetalLayer {
    id<MTLBuffer> attn_norm = nil;
    MetalWeight qkv{};
    MetalWeight attn_proj{};
    id<MTLBuffer> mlp_norm = nil;
    MetalWeight mlp_fc{};
    MetalWeight mlp_proj{};
};

struct MetalCliConfig {
    std::string relic_path;
    std::string shader_path;
    std::string prompt_text;
    std::vector<uint32_t> prompt_tokens;
    int max_new_tokens = 64;
    float temperature = 0.9f;
    int top_k = 40;
    uint32_t seed = 1337u;
};

std::string find_shader_source(const std::string& explicit_path, const char* argv0) {
    std::vector<std::filesystem::path> candidates;
    if (!explicit_path.empty()) {
        candidates.emplace_back(explicit_path);
    }
    const std::filesystem::path exe_dir = std::filesystem::path(argv0).parent_path();
    candidates.push_back(exe_dir / "../metal/axino.metal");
    candidates.push_back("cuda/metal/axino.metal");
    candidates.push_back("metal/axino.metal");
    candidates.push_back("axino.metal");

    for (const auto& p : candidates) {
        if (std::filesystem::exists(p)) {
            std::ifstream in(p);
            std::ostringstream ss;
            ss << in.rdbuf();
            return ss.str();
        }
    }
    throw std::runtime_error("could not find axino.metal shader (pass --shader PATH)");
}

id<MTLBuffer> make_shared_buffer(id<MTLDevice> dev, const void* bytes, size_t len) {
    id<MTLBuffer> buf = [dev newBufferWithLength:std::max<size_t>(len, 4)
                                         options:MTLResourceStorageModeShared];
    if (buf == nil) {
        throw std::runtime_error("Metal buffer allocation failed");
    }
    if (bytes != nullptr && len > 0) {
        std::memcpy([buf contents], bytes, len);
    } else if (len > 0) {
        std::memset([buf contents], 0, len);
    }
    return buf;
}

id<MTLComputePipelineState> make_pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    NSError* err = nil;
    NSString* ns_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
    if (fn == nil) {
        throw std::runtime_error(std::string("missing Metal kernel function: ") + name);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        const char* msg = err ? [[err localizedDescription] UTF8String] : "unknown error";
        throw std::runtime_error(std::string("Metal pipeline failed for ") + name + ": " + msg);
    }
    return pso;
}

MetalCliConfig parse_args(int argc, char** argv) {
    MetalCliConfig cfg{};
    auto need = [&](int& i, std::string_view flag) -> const char* {
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string_view a{argv[i]};
        if (a == "--help" || a == "-h") {
            std::printf(
                "Usage: %s --relic PATH [options]\n"
                "  --relic PATH          CUDA/CPU trained AXINO6M (MXFP6) or AXINO1M (FP32) relic\n"
                "  --shader PATH         Path to axino.metal (auto-detected by default)\n"
                "  --prompt TEXT         Byte-level prompt string (for vocab_size == 256)\n"
                "  --prompt-tokens CSV   Comma-separated token IDs (e.g. 1,42,7)\n"
                "  --max-new-tokens N    Tokens to generate (default: 64)\n"
                "  --temperature F       Sampling temperature (default: 0.9)\n"
                "  --top-k N             Top-k sampling cutoff (default: 40)\n"
                "  --seed N              RNG seed (default: 1337)\n",
                argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (a == "--relic") {
            cfg.relic_path = need(i, a);
        } else if (a == "--shader") {
            cfg.shader_path = need(i, a);
        } else if (a == "--prompt") {
            cfg.prompt_text = need(i, a);
        } else if (a == "--prompt-tokens") {
            std::stringstream ss(need(i, a));
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                if (!tok.empty()) {
                    cfg.prompt_tokens.push_back(static_cast<uint32_t>(std::stoul(tok)));
                }
            }
        } else if (a == "--max-new-tokens") {
            cfg.max_new_tokens = std::stoi(need(i, a));
        } else if (a == "--temperature") {
            cfg.temperature = std::stof(need(i, a));
        } else if (a == "--top-k") {
            cfg.top_k = std::stoi(need(i, a));
        } else if (a == "--seed") {
            cfg.seed = static_cast<uint32_t>(std::stoul(need(i, a)));
        } else {
            throw std::invalid_argument("unknown flag: " + std::string(a));
        }
    }
    if (cfg.relic_path.empty()) {
        throw std::invalid_argument("--relic PATH is required");
    }
    return cfg;
}

class AxinoMetalEngine {
  public:
    AxinoMetalEngine(const std::string& relic_path, const std::string& shader_src) {
        device_ = MTLCreateSystemDefaultDevice();
        if (device_ == nil) {
            throw std::runtime_error("no Apple Metal GPU device found");
        }
        queue_ = [device_ newCommandQueue];
        if (queue_ == nil) {
            throw std::runtime_error("failed to create Metal command queue");
        }

        NSError* err = nil;
        NSString* src = [NSString stringWithUTF8String:shader_src.c_str()];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:opts error:&err];
        if (lib == nil) {
            const char* msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
            throw std::runtime_error(std::string("Metal shader compile failed: ") + msg);
        }

        pso_embed_mx_ = make_pipeline(device_, lib, "embed_mxfp6_kernel");
        pso_embed_f32_ = make_pipeline(device_, lib, "embed_fp32_kernel");
        pso_rmsnorm_ = make_pipeline(device_, lib, "rmsnorm_kernel");
        pso_matvec_mx_ = make_pipeline(device_, lib, "mxfp6_e2m3_matvec_kernel");
        pso_matvec_f32_ = make_pipeline(device_, lib, "fp32_matvec_kernel");
        pso_rope_kv_ = make_pipeline(device_, lib, "rope_kv_cache_kernel");
        pso_mha_ = make_pipeline(device_, lib, "causal_mha_decode_kernel");
        pso_gelu_ = make_pipeline(device_, lib, "gelu_kernel");

        load_relic(relic_path);
        allocate_runtime_buffers();
    }

    [[nodiscard]] uint32_t vocab_size() const { return vocab_size_; }
    [[nodiscard]] uint32_t seq_len() const { return seq_len_; }

    void print_banner() const {
        const char* gpu_name = [[device_ name] UTF8String];
        std::printf(
            "Axino Apple Metal GPU: %s\n"
            "  relic=%s format=%s step=%ju shape=(V=%u d=%u L=%u H=%u ff=%u S=%u) "
            "weights=%.2f MiB\n",
            gpu_name,
            relic_path_.c_str(),
            is_mxfp6_ ? "AXINO6M (native OCP MXFP6 E2M3)" : "AXINO1M (FP32)",
            static_cast<uintmax_t>(step_),
            vocab_size_,
            d_model_,
            n_layers_,
            n_heads_,
            d_ff_,
            seq_len_,
            static_cast<double>(weight_bytes_) / (1024.0 * 1024.0));
    }

    // Runs one KV-cached autoregressive decode step on Apple GPU; returns pointer to logits[V].
    const float* forward_token(uint32_t token_id, uint32_t pos) {
        if (pos >= seq_len_) {
            throw std::runtime_error("sequence position exceeded model seq_len");
        }
        const uint32_t head_dim = d_model_ / n_heads_;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const MTLSize tg128 = MTLSizeMake(kTgSize, 1, 1);

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            auto dispatch_matvec = [&](const MetalWeight& w,
                                       id<MTLBuffer> in_buf,
                                       id<MTLBuffer> out_buf,
                                       uint32_t out_dim,
                                       uint32_t in_dim,
                                       bool accum) {
                MatvecParams mp{out_dim, in_dim, accum ? 1u : 0u};
                if (is_mxfp6_) {
                    [enc setComputePipelineState:pso_matvec_mx_];
                    [enc setBuffer:w.data offset:0 atIndex:0];
                    [enc setBuffer:w.scales offset:0 atIndex:1];
                    [enc setBuffer:in_buf offset:0 atIndex:2];
                    [enc setBuffer:out_buf offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                } else {
                    [enc setComputePipelineState:pso_matvec_f32_];
                    [enc setBuffer:w.fp32 offset:0 atIndex:0];
                    [enc setBuffer:in_buf offset:0 atIndex:1];
                    [enc setBuffer:out_buf offset:0 atIndex:2];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                }
                const uint32_t sg_per_tg = kTgSize / 32u;  // 4 rows per threadgroup on Apple Silicon
                const uint32_t n_tgs = (out_dim + sg_per_tg - 1u) / sg_per_tg;
                [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:tg128];
            };

            // 1. Embedding lookup -> buf_x_
            EmbedParams ep{token_id % vocab_size_, d_model_};
            if (is_mxfp6_) {
                [enc setComputePipelineState:pso_embed_mx_];
                [enc setBuffer:embed_.data offset:0 atIndex:0];
                [enc setBuffer:embed_.scales offset:0 atIndex:1];
                [enc setBuffer:buf_x_ offset:0 atIndex:2];
                [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            } else {
                [enc setComputePipelineState:pso_embed_f32_];
                [enc setBuffer:embed_.fp32 offset:0 atIndex:0];
                [enc setBuffer:buf_x_ offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
            }
            [enc dispatchThreads:MTLSizeMake(d_model_, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min(d_model_, kTgSize), 1, 1)];

            // 2. Transformer layers with on-GPU KV cache
            RmsNormParams np{d_model_, 1e-6f};
            for (uint32_t l = 0; l < n_layers_; ++l) {
                const auto& layer = layers_[l];

                // Attention pre-norm
                [enc setComputePipelineState:pso_rmsnorm_];
                [enc setBuffer:buf_x_ offset:0 atIndex:0];
                [enc setBuffer:layer.attn_norm offset:0 atIndex:1];
                [enc setBuffer:buf_norm_ offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg128];

                // Fused QKV projection
                dispatch_matvec(layer.qkv, buf_norm_, buf_qkv_, 3u * d_model_, d_model_, false);

                // Interleaved RoPE + KV cache append
                RopeKvParams rp{d_model_, n_heads_, head_dim, seq_len_, l, pos, rope_theta_};
                const uint32_t rope_threads = n_heads_ * (head_dim / 2u);
                [enc setComputePipelineState:pso_rope_kv_];
                [enc setBuffer:buf_qkv_ offset:0 atIndex:0];
                [enc setBuffer:buf_q_ offset:0 atIndex:1];
                [enc setBuffer:buf_k_cache_ offset:0 atIndex:2];
                [enc setBuffer:buf_v_cache_ offset:0 atIndex:3];
                [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                [enc dispatchThreads:MTLSizeMake(rope_threads, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min(rope_threads, kTgSize), 1, 1)];

                // Causal MHA decode over KV cache [0..pos]
                AttnDecodeParams ap{n_heads_, head_dim, seq_len_, l, pos, attn_scale};
                [enc setComputePipelineState:pso_mha_];
                [enc setBuffer:buf_q_ offset:0 atIndex:0];
                [enc setBuffer:buf_k_cache_ offset:0 atIndex:1];
                [enc setBuffer:buf_v_cache_ offset:0 atIndex:2];
                [enc setBuffer:buf_att_scores_ offset:0 atIndex:3];
                [enc setBuffer:buf_attn_out_ offset:0 atIndex:4];
                [enc setBytes:&ap length:sizeof(ap) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(n_heads_, 1, 1) threadsPerThreadgroup:tg128];

                // Output projection + residual add into buf_x_
                dispatch_matvec(layer.attn_proj, buf_attn_out_, buf_x_, d_model_, d_model_, true);

                // MLP pre-norm
                [enc setComputePipelineState:pso_rmsnorm_];
                [enc setBuffer:buf_x_ offset:0 atIndex:0];
                [enc setBuffer:layer.mlp_norm offset:0 atIndex:1];
                [enc setBuffer:buf_norm_ offset:0 atIndex:2];
                [enc setBytes:&np length:sizeof(np) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg128];

                // MLP up-projection + exact-erf GELU + down-projection residual
                dispatch_matvec(layer.mlp_fc, buf_norm_, buf_mlp_, d_ff_, d_model_, false);

                uint32_t ff_u = d_ff_;
                [enc setComputePipelineState:pso_gelu_];
                [enc setBuffer:buf_mlp_ offset:0 atIndex:0];
                [enc setBytes:&ff_u length:sizeof(ff_u) atIndex:1];
                [enc dispatchThreads:MTLSizeMake(d_ff_, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(std::min(d_ff_, kTgSize), 1, 1)];

                dispatch_matvec(layer.mlp_proj, buf_mlp_, buf_x_, d_model_, d_ff_, true);
            }

            // 3. Final RMSNorm + untied LM head -> buf_logits_
            [enc setComputePipelineState:pso_rmsnorm_];
            [enc setBuffer:buf_x_ offset:0 atIndex:0];
            [enc setBuffer:final_norm_ offset:0 atIndex:1];
            [enc setBuffer:buf_norm_ offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:tg128];

            dispatch_matvec(lm_head_, buf_norm_, buf_logits_, vocab_size_, d_model_, false);

            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        return static_cast<const float*>([buf_logits_ contents]);
    }

  private:
    void load_relic(const std::string& path) {
        relic_path_ = path;
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("failed to open relic: " + path);
        }
        char magic[8]{};
        in.read(magic, sizeof(magic));
        in.seekg(0);

        if (std::memcmp(magic, "AXINO6M", 8) == 0) {
            is_mxfp6_ = true;
            Model1MMxFp6RelicHeader hdr{};
            in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!in || hdr.version != 1 || hdr.mx_block_size != axino::kMxBlockSize) {
                throw std::runtime_error("unsupported AXINO6M relic header: " + path);
            }
            vocab_size_ = hdr.vocab_size;
            d_model_ = hdr.d_model;
            n_layers_ = hdr.n_layers;
            n_heads_ = hdr.n_heads;
            d_ff_ = hdr.d_ff;
            seq_len_ = hdr.seq_len;
            rope_theta_ = hdr.rope_theta;
            step_ = hdr.step;

            auto read_fp32_buf = [&](size_t count) -> id<MTLBuffer> {
                std::vector<float> tmp(count);
                in.read(reinterpret_cast<char*>(tmp.data()),
                        static_cast<std::streamsize>(count * sizeof(float)));
                weight_bytes_ += count * sizeof(float);
                return make_shared_buffer(device_, tmp.data(), count * sizeof(float));
            };
            auto read_mxfp6_buf = [&](size_t count) -> MetalWeight {
                const size_t d_bytes = axino::mxfp6_data_bytes(count);
                const size_t s_bytes = axino::mxfp6_num_blocks(count);
                std::vector<uint8_t> data(d_bytes);
                std::vector<uint8_t> scales(s_bytes);
                in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(d_bytes));
                in.read(reinterpret_cast<char*>(scales.data()), static_cast<std::streamsize>(s_bytes));
                weight_bytes_ += d_bytes + s_bytes;
                return MetalWeight{
                    .fp32 = nil,
                    .data = make_shared_buffer(device_, data.data(), d_bytes),
                    .scales = make_shared_buffer(device_, scales.data(), s_bytes),
                };
            };

            const size_t v = vocab_size_;
            const size_t d = d_model_;
            const size_t ff = d_ff_;
            embed_ = read_mxfp6_buf(v * d);
            layers_.resize(n_layers_);
            for (uint32_t l = 0; l < n_layers_; ++l) {
                layers_[l].attn_norm = read_fp32_buf(d);
                layers_[l].qkv = read_mxfp6_buf(3 * d * d);
                layers_[l].attn_proj = read_mxfp6_buf(d * d);
                layers_[l].mlp_norm = read_fp32_buf(d);
                layers_[l].mlp_fc = read_mxfp6_buf(ff * d);
                layers_[l].mlp_proj = read_mxfp6_buf(d * ff);
            }
            final_norm_ = read_fp32_buf(d);
            lm_head_ = read_mxfp6_buf(v * d);
        } else if (std::memcmp(magic, "AXINO1M", 8) == 0) {
            is_mxfp6_ = false;
            Model1MRelicHeader hdr{};
            in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
            if (!in || hdr.version != 1) {
                throw std::runtime_error("unsupported AXINO1M relic header: " + path);
            }
            vocab_size_ = hdr.vocab_size;
            d_model_ = hdr.d_model;
            n_layers_ = hdr.n_layers;
            n_heads_ = hdr.n_heads;
            d_ff_ = hdr.d_ff;
            seq_len_ = hdr.seq_len;
            rope_theta_ = hdr.rope_theta;
            step_ = hdr.step;

            auto read_fp32_buf = [&](size_t count) -> id<MTLBuffer> {
                std::vector<float> tmp(count);
                in.read(reinterpret_cast<char*>(tmp.data()),
                        static_cast<std::streamsize>(count * sizeof(float)));
                weight_bytes_ += count * sizeof(float);
                return make_shared_buffer(device_, tmp.data(), count * sizeof(float));
            };
            auto read_fp32_w = [&](size_t count) -> MetalWeight {
                return MetalWeight{.fp32 = read_fp32_buf(count), .data = nil, .scales = nil};
            };

            const size_t v = vocab_size_;
            const size_t d = d_model_;
            const size_t ff = d_ff_;
            embed_ = read_fp32_w(v * d);
            layers_.resize(n_layers_);
            for (uint32_t l = 0; l < n_layers_; ++l) {
                layers_[l].attn_norm = read_fp32_buf(d);
                layers_[l].qkv = read_fp32_w(3 * d * d);
                layers_[l].attn_proj = read_fp32_w(d * d);
                layers_[l].mlp_norm = read_fp32_buf(d);
                layers_[l].mlp_fc = read_fp32_w(ff * d);
                layers_[l].mlp_proj = read_fp32_w(d * ff);
            }
            final_norm_ = read_fp32_buf(d);
            lm_head_ = read_fp32_w(v * d);
        } else {
            throw std::runtime_error("unrecognized relic magic (expected AXINO6M or AXINO1M): " + path);
        }

        if (!in) {
            throw std::runtime_error("truncated relic file: " + path);
        }
    }

    void allocate_runtime_buffers() {
        const size_t kv_elems = static_cast<size_t>(n_layers_) * n_heads_ * seq_len_ * (d_model_ / n_heads_);
        buf_x_ = make_shared_buffer(device_, nullptr, d_model_ * sizeof(float));
        buf_norm_ = make_shared_buffer(device_, nullptr, d_model_ * sizeof(float));
        buf_qkv_ = make_shared_buffer(device_, nullptr, 3 * d_model_ * sizeof(float));
        buf_q_ = make_shared_buffer(device_, nullptr, d_model_ * sizeof(float));
        buf_k_cache_ = make_shared_buffer(device_, nullptr, kv_elems * sizeof(float));
        buf_v_cache_ = make_shared_buffer(device_, nullptr, kv_elems * sizeof(float));
        buf_att_scores_ = make_shared_buffer(device_, nullptr, static_cast<size_t>(n_heads_) * seq_len_ * sizeof(float));
        buf_attn_out_ = make_shared_buffer(device_, nullptr, d_model_ * sizeof(float));
        buf_mlp_ = make_shared_buffer(device_, nullptr, d_ff_ * sizeof(float));
        buf_logits_ = make_shared_buffer(device_, nullptr, vocab_size_ * sizeof(float));
    }

    std::string relic_path_;
    bool is_mxfp6_ = true;
    uint32_t vocab_size_ = 0;
    uint32_t d_model_ = 0;
    uint32_t n_layers_ = 0;
    uint32_t n_heads_ = 0;
    uint32_t d_ff_ = 0;
    uint32_t seq_len_ = 0;
    float rope_theta_ = 10000.0f;
    uint64_t step_ = 0;
    size_t weight_bytes_ = 0;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pso_embed_mx_ = nil;
    id<MTLComputePipelineState> pso_embed_f32_ = nil;
    id<MTLComputePipelineState> pso_rmsnorm_ = nil;
    id<MTLComputePipelineState> pso_matvec_mx_ = nil;
    id<MTLComputePipelineState> pso_matvec_f32_ = nil;
    id<MTLComputePipelineState> pso_rope_kv_ = nil;
    id<MTLComputePipelineState> pso_mha_ = nil;
    id<MTLComputePipelineState> pso_gelu_ = nil;

    MetalWeight embed_{};
    std::vector<MetalLayer> layers_;
    id<MTLBuffer> final_norm_ = nil;
    MetalWeight lm_head_{};

    id<MTLBuffer> buf_x_ = nil;
    id<MTLBuffer> buf_norm_ = nil;
    id<MTLBuffer> buf_qkv_ = nil;
    id<MTLBuffer> buf_q_ = nil;
    id<MTLBuffer> buf_k_cache_ = nil;
    id<MTLBuffer> buf_v_cache_ = nil;
    id<MTLBuffer> buf_att_scores_ = nil;
    id<MTLBuffer> buf_attn_out_ = nil;
    id<MTLBuffer> buf_mlp_ = nil;
    id<MTLBuffer> buf_logits_ = nil;
};

uint32_t sample_top_k(const float* logits,
                      uint32_t vocab_size,
                      float temperature,
                      int top_k,
                      std::mt19937& rng) {
    const float inv_temp = temperature > 1e-5f ? (1.0f / temperature) : 1.0f;
    const uint32_t k = (top_k > 0 && static_cast<uint32_t>(top_k) < vocab_size)
                           ? static_cast<uint32_t>(top_k)
                           : vocab_size;
    std::vector<uint32_t> idx(vocab_size);
    std::iota(idx.begin(), idx.end(), 0u);
    if (k < vocab_size) {
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [logits](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    }
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < k; ++i) {
        max_l = std::max(max_l, logits[idx[i]] * inv_temp);
    }
    std::vector<double> probs(k);
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[idx[i]] * inv_temp - max_l));
    }
    std::discrete_distribution<uint32_t> cat(probs.begin(), probs.end());
    return idx[cat(rng)];
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const MetalCliConfig cfg = parse_args(argc, argv);
        const std::string shader_src = find_shader_source(cfg.shader_path, argv[0]);
        AxinoMetalEngine engine(cfg.relic_path, shader_src);
        engine.print_banner();

        std::vector<uint32_t> prompt = cfg.prompt_tokens;
        if (prompt.empty() && !cfg.prompt_text.empty()) {
            for (char c : cfg.prompt_text) {
                prompt.push_back(static_cast<uint8_t>(c));
            }
        }
        if (prompt.empty()) {
            prompt.push_back(1u);
        }

        const uint32_t max_pos = engine.seq_len();
        std::mt19937 rng(cfg.seed);
        const float* logits = nullptr;
        uint32_t pos = 0;

        // Prefill prompt tokens into KV cache
        for (uint32_t tok : prompt) {
            if (pos >= max_pos) {
                break;
            }
            logits = engine.forward_token(tok, pos++);
        }

        // Autoregressive decode on Apple GPU
        std::vector<uint32_t> generated = prompt;
        const auto t0 = std::chrono::steady_clock::now();
        int emitted = 0;
        for (int i = 0; i < cfg.max_new_tokens && pos < max_pos; ++i) {
            const uint32_t next_tok =
                sample_top_k(logits, engine.vocab_size(), cfg.temperature, cfg.top_k, rng);
            generated.push_back(next_tok);
            ++emitted;
            if (i + 1 < cfg.max_new_tokens && pos < max_pos) {
                logits = engine.forward_token(next_tok, pos++);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double tok_s = ms > 0.0 ? (static_cast<double>(emitted) / (ms / 1000.0)) : 0.0;

        std::printf("--- apple metal haloscope (%d new tokens, %.1f tok/s, %.1f ms) ---\n",
                    emitted, tok_s, ms);
        if (engine.vocab_size() == 256u) {
            for (uint32_t tok : generated) {
                const char c = (tok >= 32u && tok < 127u) || tok == '\n' ? static_cast<char>(tok) : '.';
                std::putchar(c);
            }
            std::putchar('\n');
        } else {
            for (size_t i = 0; i < std::min<size_t>(generated.size(), 32); ++i) {
                std::printf("%u ", generated[i]);
            }
            std::printf("...\n");
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "fatal: %s\n", ex.what());
        return 1;
    }
}
