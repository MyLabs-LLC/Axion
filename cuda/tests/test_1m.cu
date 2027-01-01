#include "cuda_check.cuh"
#include "model_1m.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
    }
}

// Double-precision CPU reference forward for AxionModel (RMSNorm, interleaved RoPE,
// fused-QKV causal MHA, exact-erf GELU MLP, untied embed & lm_head).
double cpu_reference_loss(const axino::Model1MConfig& cfg,
                          const axino::ParamLayout& layout,
                          const std::vector<float>& params,
                          const std::vector<uint32_t>& x,
                          const std::vector<uint32_t>& y,
                          int B,
                          int S,
                          std::vector<double>* out_logits = nullptr) {
    const int N = B * S;
    const int d = cfg.d_model;
    const int ff = cfg.d_ff;
    const int H = cfg.n_heads;
    const int Dh = d / H;
    const int V = cfg.vocab_size;
    const double scale = 1.0 / std::sqrt(static_cast<double>(Dh));

    auto rmsnorm = [&](const std::vector<double>& in, size_t g_off) {
        std::vector<double> out(in.size());
        for (int n = 0; n < N; ++n) {
            double ss = 0.0;
            for (int c = 0; c < d; ++c) {
                const double v = in[static_cast<size_t>(n) * d + c];
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / static_cast<double>(d) + static_cast<double>(cfg.rms_eps));
            for (int c = 0; c < d; ++c) {
                out[static_cast<size_t>(n) * d + c] =
                    in[static_cast<size_t>(n) * d + c] * inv * static_cast<double>(params[g_off + c]);
            }
        }
        return out;
    };

    auto linear = [&](const std::vector<double>& in, size_t w_off, int rows, int out_c, int in_c) {
        std::vector<double> out(static_cast<size_t>(rows) * out_c, 0.0);
        for (int r = 0; r < rows; ++r) {
            for (int o = 0; o < out_c; ++o) {
                double acc = 0.0;
                for (int k = 0; k < in_c; ++k) {
                    acc += in[static_cast<size_t>(r) * in_c + k] *
                           static_cast<double>(params[w_off + static_cast<size_t>(o) * in_c + k]);
                }
                out[static_cast<size_t>(r) * out_c + o] = acc;
            }
        }
        return out;
    };

    std::vector<double> h(static_cast<size_t>(N) * d);
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < d; ++c) {
            h[static_cast<size_t>(n) * d + c] =
                static_cast<double>(params[layout.embed + static_cast<size_t>(x[n]) * d + c]);
        }
    }

    for (int l = 0; l < cfg.n_layers; ++l) {
        const auto& lo = layout.layers[static_cast<size_t>(l)];
        const auto n1 = rmsnorm(h, lo.attn_norm);
        const auto qkv = linear(n1, lo.qkv, N, 3 * d, d);

        // Interleaved RoPE on Q and K
        std::vector<double> Q(static_cast<size_t>(N) * d);
        std::vector<double> K(static_cast<size_t>(N) * d);
        std::vector<double> Vmat(static_cast<size_t>(N) * d);
        for (int b = 0; b < B; ++b) {
            for (int s = 0; s < S; ++s) {
                const size_t base = (static_cast<size_t>(b) * S + s) * (3 * d);
                const size_t dst = (static_cast<size_t>(b) * S + s) * d;
                for (int hd = 0; hd < H; ++hd) {
                    for (int p = 0; p < Dh / 2; ++p) {
                        const double inv_freq =
                            1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                                           static_cast<double>(2 * p) / static_cast<double>(Dh));
                        const double ang = static_cast<double>(s) * inv_freq;
                        const double cs = std::cos(ang);
                        const double sn = std::sin(ang);
                        const size_t off_h = static_cast<size_t>(hd) * Dh + 2 * p;
                        const double q0 = qkv[base + off_h];
                        const double q1 = qkv[base + off_h + 1];
                        Q[dst + off_h] = q0 * cs - q1 * sn;
                        Q[dst + off_h + 1] = q0 * sn + q1 * cs;

                        const double k0 = qkv[base + d + off_h];
                        const double k1 = qkv[base + d + off_h + 1];
                        K[dst + off_h] = k0 * cs - k1 * sn;
                        K[dst + off_h + 1] = k0 * sn + k1 * cs;

                        Vmat[dst + off_h] = qkv[base + 2 * d + off_h];
                        Vmat[dst + off_h + 1] = qkv[base + 2 * d + off_h + 1];
                    }
                }
            }
        }

        std::vector<double> attn_out(static_cast<size_t>(N) * d, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int hd = 0; hd < H; ++hd) {
                for (int t = 0; t < S; ++t) {
                    std::vector<double> scores(static_cast<size_t>(t + 1));
                    double max_s = -1e300;
                    for (int j = 0; j <= t; ++j) {
                        double dot = 0.0;
                        for (int c = 0; c < Dh; ++c) {
                            dot += Q[(static_cast<size_t>(b) * S + t) * d + hd * Dh + c] *
                                   K[(static_cast<size_t>(b) * S + j) * d + hd * Dh + c];
                        }
                        scores[static_cast<size_t>(j)] = dot * scale;
                        max_s = std::max(max_s, scores[static_cast<size_t>(j)]);
                    }
                    double sum_e = 0.0;
                    for (int j = 0; j <= t; ++j) {
                        scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - max_s);
                        sum_e += scores[static_cast<size_t>(j)];
                    }
                    for (int j = 0; j <= t; ++j) {
                        const double p = scores[static_cast<size_t>(j)] / sum_e;
                        for (int c = 0; c < Dh; ++c) {
                            attn_out[(static_cast<size_t>(b) * S + t) * d + hd * Dh + c] +=
                                p * Vmat[(static_cast<size_t>(b) * S + j) * d + hd * Dh + c];
                        }
                    }
                }
            }
        }

        const auto proj = linear(attn_out, lo.attn_proj, N, d, d);
        for (size_t i = 0; i < h.size(); ++i) {
            h[i] += proj[i];
        }

        const auto n2 = rmsnorm(h, lo.mlp_norm);
        auto mlp = linear(n2, lo.mlp_fc, N, ff, d);
        for (double& val : mlp) {
            val = 0.5 * val * (1.0 + std::erf(val / std::sqrt(2.0)));
        }
        const auto mproj = linear(mlp, lo.mlp_proj, N, d, ff);
        for (size_t i = 0; i < h.size(); ++i) {
            h[i] += mproj[i];
        }
    }

    const auto fn = rmsnorm(h, layout.final_norm);
    const auto logits = linear(fn, layout.lm_head, N, V, d);
    if (out_logits != nullptr) {
        *out_logits = logits;
    }

    double loss = 0.0;
    for (int n = 0; n < N; ++n) {
        double max_l = -1e300;
        for (int j = 0; j < V; ++j) {
            max_l = std::max(max_l, logits[static_cast<size_t>(n) * V + j]);
        }
        double sum_e = 0.0;
        for (int j = 0; j < V; ++j) {
            sum_e += std::exp(logits[static_cast<size_t>(n) * V + j] - max_l);
        }
        loss += -(logits[static_cast<size_t>(n) * V + y[n]] - max_l - std::log(sum_e));
    }
    return loss / static_cast<double>(N);
}

void test_axion_1m_exact_param_count_and_init_loss() {
    axino::Model1MConfig cfg{};  // defaults match configs/axion_1m.yaml
    expect(cfg.total_params() == 2'229'888ull, "axino-1m parameter count must match axion_1m.yaml (2,229,888)");

    axino::Model1M model(cfg, /*max_batch_size=*/2, 1337u);
    expect(model.parameter_count() == 2'229'888ull, "instantiated parameter_count mismatch");

    std::vector<uint32_t> x(32);
    std::vector<uint32_t> y(32);
    for (int i = 0; i < 32; ++i) {
        x[i] = static_cast<uint32_t>((i * 37) % cfg.vocab_size);
        y[i] = static_cast<uint32_t>(((i + 1) * 37) % cfg.vocab_size);
    }
    const float init_loss = model.eval_loss(x, y, /*batch_size=*/2, /*seq_len=*/16);
    const double expected = std::log(static_cast<double>(cfg.vocab_size));
    expect(std::fabs(static_cast<double>(init_loss) - expected) < 0.15,
           "axino-1m step-0 loss must be near ln(4096)");
}

void test_tiny_transformer_forward_and_all_gradients_parity() {
    axino::Model1MConfig cfg{
        .vocab_size = 24,
        .d_model = 16,
        .n_layers = 2,
        .n_heads = 2,
        .d_ff = 32,
        .seq_len = 8,
        .rope_theta = 10000.0f,
        .rms_eps = 1e-6f,
    };
    const int B = 2;
    const int S = 6;
    std::vector<uint32_t> x = {1, 5, 12, 3, 7, 20,  2, 19, 4, 11, 0, 8};
    std::vector<uint32_t> y = {5, 12, 3, 7, 20, 4,  19, 4, 11, 0, 8, 15};

    axino::Model1M model(cfg, B, 77u);
    const auto h_params = model.copy_params_to_host();

    // 1. Exact forward logits + loss parity vs double-precision CPU reference.
    std::vector<double> cpu_logits;
    const double cpu_loss = cpu_reference_loss(cfg, model.layout(), h_params, x, y, B, S, &cpu_logits);
    const auto gpu_logits = model.forward_logits(x, B, S);

    double max_logit_err = 0.0;
    for (size_t i = 0; i < cpu_logits.size(); ++i) {
        max_logit_err = std::max(max_logit_err, std::fabs(static_cast<double>(gpu_logits[i]) - cpu_logits[i]));
    }
    expect(max_logit_err < 1e-4, "GPU transformer logits must match double-precision CPU reference");

    model.zero_grad();
    const float gpu_loss = model.forward_backward(x, y, B, S, 1.0f);
    expect(std::fabs(static_cast<double>(gpu_loss) - cpu_loss) < 1e-5,
           "GPU transformer CE loss must match CPU reference");

    // 2. Finite-difference gradient verification across EVERY tensor family
    //    (embed, attn_norm, qkv, attn_proj, mlp_norm, mlp_fc, mlp_proj, final_norm, lm_head).
    const auto gpu_grads = model.copy_grads_to_host();
    const auto& lo0 = model.layout().layers[0];
    const auto& lo1 = model.layout().layers[1];
    const std::vector<size_t> probe_indices = {
        model.layout().embed + 1 * cfg.d_model + 3,
        model.layout().embed + 5 * cfg.d_model + 7,
        lo0.attn_norm + 4,
        lo0.qkv + 2 * cfg.d_model + 5,
        lo0.qkv + (cfg.d_model + 3) * cfg.d_model + 2,
        lo0.qkv + (2 * cfg.d_model + 1) * cfg.d_model + 9,
        lo0.attn_proj + 3 * cfg.d_model + 6,
        lo0.mlp_norm + 7,
        lo0.mlp_fc + 5 * cfg.d_model + 4,
        lo0.mlp_proj + 2 * cfg.d_ff + 11,
        lo1.attn_norm + 1,
        lo1.qkv + 4 * cfg.d_model + 8,
        lo1.attn_proj + 6 * cfg.d_model + 1,
        lo1.mlp_norm + 2,
        lo1.mlp_fc + 9 * cfg.d_model + 3,
        lo1.mlp_proj + 5 * cfg.d_ff + 7,
        model.layout().final_norm + 5,
        model.layout().lm_head + 5 * cfg.d_model + 2,
        model.layout().lm_head + 12 * cfg.d_model + 9,
    };

    const double eps = 1e-4;
    double max_grad_err = 0.0;
    for (size_t idx : probe_indices) {
        auto p_plus = h_params;
        auto p_minus = h_params;
        p_plus[idx] = static_cast<float>(static_cast<double>(h_params[idx]) + eps);
        p_minus[idx] = static_cast<float>(static_cast<double>(h_params[idx]) - eps);
        const double l_plus = cpu_reference_loss(cfg, model.layout(), p_plus, x, y, B, S);
        const double l_minus = cpu_reference_loss(cfg, model.layout(), p_minus, x, y, B, S);
        const double num_g = (l_plus - l_minus) / (static_cast<double>(p_plus[idx]) - static_cast<double>(p_minus[idx]));
        const double err = std::fabs(static_cast<double>(gpu_grads[idx]) - num_g);
        max_grad_err = std::max(max_grad_err, err);
    }
    expect(max_grad_err < 5e-4, "GPU analytical gradients must match finite-difference gradients across all layers");
}

void test_tiny_transformer_overfits_and_saves_relic() {
    axino::Model1MConfig cfg{
        .vocab_size = 256,
        .d_model = 32,
        .n_layers = 2,
        .n_heads = 4,
        .d_ff = 64,
        .seq_len = 64,
    };
    const std::string text = "Axino is a fast C++20 CUDA transformer trained on FineWeb-Edu!  ";
    const int S = static_cast<int>(text.size() - 1);
    std::vector<uint32_t> x(static_cast<size_t>(S));
    std::vector<uint32_t> y(static_cast<size_t>(S));
    for (int i = 0; i < S; ++i) {
        x[static_cast<size_t>(i)] = static_cast<uint8_t>(text[static_cast<size_t>(i)]);
        y[static_cast<size_t>(i)] = static_cast<uint8_t>(text[static_cast<size_t>(i + 1)]);
    }

    axino::Model1M model(cfg, 1, 1337u);
    const float init_loss = model.eval_loss(x, y, 1, S);
    float last_loss = init_loss;
    for (int step = 0; step < 80; ++step) {
        model.zero_grad();
        last_loss = model.forward_backward(x, y, 1, S, 1.0f);
        (void)model.adamw_step(1e-2f, 0.0f, 1.0f, step + 1);
    }
    expect(last_loss < 0.25f && last_loss < init_loss * 0.05f,
           "axino transformer must overfit a short sequence to < 0.25 CE");

    // Atomic relic roundtrip
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "axino_1m_test";
    std::filesystem::remove_all(tmp_dir);
    const auto relic = tmp_dir / "final.bin";
    model.save_relic(relic, 80);

    axino::Model1M reloaded(cfg, 1, 999u);
    expect(reloaded.load_relic(relic) == 80, "reloaded axino-1m step mismatch");
    expect(std::fabs(reloaded.eval_loss(x, y, 1, S) - model.eval_loss(x, y, 1, S)) < 1e-6f,
           "reloaded axino-1m relic must match loss exactly");

    const std::vector<uint32_t> prompt = {static_cast<uint8_t>('A'), static_cast<uint8_t>('x')};
    const auto gen = reloaded.sample(prompt, 16, 0.8f, 10, 7u);
    expect(gen.size() == 18, "axino-1m haloscope sample length mismatch");
    std::filesystem::remove_all(tmp_dir);
}

std::vector<uint32_t> random_tokens(size_t n, int vocab, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<uint32_t> out(n);
    for (auto& t : out) {
        t = static_cast<uint32_t>(rng() % static_cast<uint32_t>(vocab));
    }
    return out;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    return dot / std::sqrt(na * nb);
}

// Sequences longer than 256 span many 32-row attention tiles (and previously untested block
// strides). Head dims 32 / 64 / 128 cover 1, 2 and 4 channels per lane; 128 needs > 48 KiB of
// opt-in shared memory. Q/K weights are scaled up so the softmax is far from uniform.
void test_long_sequence_fused_attention_parity() {
    struct Case {
        int d_model;
        int n_heads;
    };
    for (const Case c : {Case{64, 2}, Case{128, 2}, Case{128, 1}}) {
        axino::Model1MConfig cfg{
            .vocab_size = 32,
            .d_model = c.d_model,
            .n_layers = 1,
            .n_heads = c.n_heads,
            .d_ff = 64,
            .seq_len = 300,
        };
        const int B = 1;
        const int S = 300;
        const auto x = random_tokens(S, cfg.vocab_size, 11u);
        const auto y = random_tokens(S, cfg.vocab_size, 12u);

        axino::Model1M model(cfg, B, 5u);
        auto params = model.copy_params_to_host();
        const auto& lo = model.layout().layers[0];
        const float qk_gain = 25.0f / std::sqrt(static_cast<float>(cfg.d_model));
        for (size_t i = 0; i < 2 * static_cast<size_t>(cfg.d_model) * cfg.d_model; ++i) {
            params[lo.qkv + i] *= qk_gain;  // Q and K rows only
        }
        model.set_params_from_host(params);

        std::vector<double> cpu_logits;
        const double cpu_loss = cpu_reference_loss(cfg, model.layout(), params, x, y, B, S, &cpu_logits);
        const auto gpu_logits = model.forward_logits(x, B, S);
        double max_logit_err = 0.0;
        for (size_t i = 0; i < cpu_logits.size(); ++i) {
            max_logit_err = std::max(max_logit_err, std::fabs(static_cast<double>(gpu_logits[i]) - cpu_logits[i]));
        }

        model.zero_grad();
        const float gpu_loss = model.forward_backward(x, y, B, S, 1.0f);
        const auto grads = model.copy_grads_to_host();
        const size_t d = static_cast<size_t>(cfg.d_model);
        const std::vector<size_t> probes = {
            lo.qkv + 3 * d + 1,              // Q row 3
            lo.qkv + (d + 5) * d + 2,        // K row 5
            lo.qkv + (2 * d + 7) * d + 4,    // V row 7
            lo.qkv + (d + d - 1) * d + d - 1,  // last K row, last column (channel > 32 when d > 32)
            lo.attn_proj + 9 * d + 3,
            lo.attn_norm + 6,
            model.layout().embed + static_cast<size_t>(x[5]) * d + 1,
            model.layout().lm_head + 4 * d + 2,
        };
        double max_rel_err = 0.0;
        for (size_t idx : probes) {
            const double eps = 1e-3 * std::max(1.0, std::fabs(static_cast<double>(params[idx])));
            auto p_plus = params;
            auto p_minus = params;
            p_plus[idx] = static_cast<float>(static_cast<double>(params[idx]) + eps);
            p_minus[idx] = static_cast<float>(static_cast<double>(params[idx]) - eps);
            const double num = (cpu_reference_loss(cfg, model.layout(), p_plus, x, y, B, S) -
                                cpu_reference_loss(cfg, model.layout(), p_minus, x, y, B, S)) /
                               (static_cast<double>(p_plus[idx]) - static_cast<double>(p_minus[idx]));
            const double err = std::fabs(static_cast<double>(grads[idx]) - num) / (std::fabs(num) + 1e-4);
            max_rel_err = std::max(max_rel_err, err);
        }
        std::printf("  [attn S=%d Dh=%d] max logit err=%.2e loss err=%.2e max grad rel err=%.2e\n",
                    S,
                    cfg.d_model / cfg.n_heads,
                    max_logit_err,
                    std::fabs(static_cast<double>(gpu_loss) - cpu_loss),
                    max_rel_err);
        expect(max_logit_err < 1e-4, "long-sequence fused attention logits must match the CPU reference");
        expect(std::fabs(static_cast<double>(gpu_loss) - cpu_loss) < 1e-5, "long-sequence loss must match");
        expect(max_rel_err < 1e-3, "long-sequence attention gradients must match finite differences");
    }
}

// BF16 and MXFP6 training quantize GEMM operands; their gradients must still point the same way
// as the FP32 reference on identical weights (S > 256 exercises the fused attention tiles).
void test_compact_precision_gradients_track_fp32() {
    axino::Model1MConfig cfg{.vocab_size = 64, .d_model = 64, .n_layers = 2, .n_heads = 2, .d_ff = 128, .seq_len = 288};
    const int B = 2;
    const int S = 288;
    const auto x = random_tokens(static_cast<size_t>(B) * S, cfg.vocab_size, 21u);
    const auto y = random_tokens(static_cast<size_t>(B) * S, cfg.vocab_size, 22u);

    auto grads_for = [&](axino::Precision p, float* loss) {
        axino::Model1MConfig c = cfg;
        c.precision = p;
        axino::Model1M model(c, B, 77u);  // same seed -> identical FP32 master weights
        model.zero_grad();
        *loss = model.forward_backward(x, y, B, S, 1.0f);
        return model.copy_grads_to_host();
    };
    float l32 = 0.0f, l16 = 0.0f, l6 = 0.0f;
    const auto g32 = grads_for(axino::Precision::FP32, &l32);
    const auto g16 = grads_for(axino::Precision::BF16, &l16);
    const auto g6 = grads_for(axino::Precision::MXFP6, &l6);
    const double cos16 = cosine(g32, g16);
    const double cos6 = cosine(g32, g6);
    std::printf("  [precision] loss fp32=%.5f bf16=%.5f mxfp6=%.5f | grad cosine vs fp32: bf16=%.5f mxfp6=%.5f\n",
                l32, l16, l6, cos16, cos6);
    expect(std::fabs(l16 - l32) < 5e-3f && std::fabs(l6 - l32) < 5e-2f, "compact-precision loss must track FP32");
    expect(cos16 > 0.999, "BF16 gradients must align with FP32 gradients");
    expect(cos6 > 0.95, "MXFP6 gradients must align with FP32 gradients");
}

void test_checkpoint_resume_matches_uninterrupted_training() {
    axino::Model1MConfig cfg{.vocab_size = 64, .d_model = 32, .n_layers = 2, .n_heads = 2, .d_ff = 64, .seq_len = 40};
    const int B = 2;
    const int S = 40;
    auto train = [&](axino::Model1M& m, int from, int to) {
        for (int step = from; step < to; ++step) {
            const auto x = random_tokens(static_cast<size_t>(B) * S, cfg.vocab_size, 100u + step);
            const auto y = random_tokens(static_cast<size_t>(B) * S, cfg.vocab_size, 200u + step);
            m.zero_grad();
            (void)m.forward_backward(x, y, B, S, 1.0f);
            (void)m.adamw_step(1e-2f, 0.1f, 1.0f, step + 1);
        }
    };

    axino::Model1M straight(cfg, B, 1234u);
    train(straight, 0, 6);

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "axino_1m_ckpt_test";
    std::filesystem::remove_all(tmp_dir);
    const auto ckpt = tmp_dir / "ckpt-step00000003.axinock";
    axino::Model1M first_half(cfg, B, 1234u);
    train(first_half, 0, 3);
    first_half.save_checkpoint(ckpt,
                               axino::CheckpointMeta{
                                   .step = 3,
                                   .skipped_steps = 1,
                                   .total_steps = 6,
                                   .micro_batch = 2,
                                   .n_microbatches = 1,
                                   .data_seed = 9,
                               });
    expect(!std::filesystem::exists(ckpt.string() + ".tmp"), "checkpoint temp file must be renamed away");

    axino::Model1M resumed(cfg, B, 999u);  // different init: everything must come from the checkpoint
    const auto meta = resumed.load_checkpoint(ckpt);
    expect(meta.step == 3 && meta.skipped_steps == 1 && meta.total_steps == 6 && meta.micro_batch == 2 &&
               meta.n_microbatches == 1 && meta.data_seed == 9,
           "checkpoint meta must round-trip");
    expect(resumed.copy_params_to_host() == first_half.copy_params_to_host() &&
               resumed.copy_adam_m_to_host() == first_half.copy_adam_m_to_host() &&
               resumed.copy_adam_v_to_host() == first_half.copy_adam_v_to_host(),
           "checkpoint must restore params and AdamW moments bit-exactly");
    train(resumed, 3, 6);

    const auto a = straight.copy_params_to_host();
    const auto b = resumed.copy_params_to_host();
    double max_diff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    std::printf("  [ckpt] resumed-vs-straight max param diff=%.2e\n", max_diff);
    expect(max_diff < 1e-5, "resumed training must match uninterrupted training");

    auto expect_load_throws = [&](axino::Model1MConfig c, const std::filesystem::path& path, const char* msg) {
        axino::Model1M other(c, B, 1u);
        bool caught = false;
        try {
            (void)other.load_checkpoint(path);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        expect(caught, msg);
    };
    axino::Model1MConfig wider = cfg;
    wider.d_ff = 128;
    expect_load_throws(wider, ckpt, "checkpoint with a different architecture must be rejected");
    axino::Model1MConfig mx = cfg;
    mx.precision = axino::Precision::MXFP6;
    expect_load_throws(mx, ckpt, "checkpoint with a different precision must be rejected");
    std::filesystem::resize_file(ckpt, std::filesystem::file_size(ckpt) - 4);
    expect_load_throws(cfg, ckpt, "truncated checkpoint must be rejected");
    std::filesystem::remove_all(tmp_dir);
}

// A NaN weight used to vanish inside MXFP6 quantization (its block became zeros) and a NaN grad
// norm used to bypass clipping and poison every parameter. Now the loss reports NaN and the
// update is skipped.
void test_non_finite_step_is_detected_and_skipped() {
    axino::Model1MConfig cfg{
        .vocab_size = 64,
        .d_model = 32,
        .n_layers = 1,
        .n_heads = 2,
        .d_ff = 64,
        .seq_len = 16,
        .precision = axino::Precision::MXFP6,
    };
    const auto x = random_tokens(16, cfg.vocab_size, 1u);
    const auto y = random_tokens(16, cfg.vocab_size, 2u);
    axino::Model1M model(cfg, 1, 3u);
    model.zero_grad();
    (void)model.forward_backward(x, y, 1, 16, 1.0f);
    (void)model.adamw_step(1e-3f, 0.0f, 1.0f, 1);

    auto params = model.copy_params_to_host();
    params[model.layout().lm_head + 5] = std::numeric_limits<float>::quiet_NaN();
    model.set_params_from_host(params);
    const auto m_before = model.copy_adam_m_to_host();
    const auto v_before = model.copy_adam_v_to_host();

    model.zero_grad();
    const float loss = model.forward_backward(x, y, 1, 16, 1.0f);
    expect(std::isnan(loss), "MXFP6 forward must surface a NaN weight as a NaN loss");
    const float norm = model.compute_grad_norm();
    expect(!std::isfinite(norm), "gradient norm must be non-finite");
    expect(!model.apply_adamw(norm, 1e-3f, 0.0f, 1.0f, 2), "non-finite update must be skipped");

    const auto after = model.copy_params_to_host();
    expect(std::memcmp(after.data(), params.data(), params.size() * sizeof(float)) == 0,
           "skipped update must leave params untouched");
    expect(model.copy_adam_m_to_host() == m_before && model.copy_adam_v_to_host() == v_before,
           "skipped update must leave AdamW moments untouched");
}

void test_rejects_out_of_vocab_tokens() {
    axino::Model1MConfig cfg{.vocab_size = 16, .d_model = 16, .n_layers = 1, .n_heads = 2, .d_ff = 32, .seq_len = 8};
    axino::Model1M model(cfg, 1, 1u);
    const std::vector<uint32_t> good = {0, 1, 2, 3};
    const std::vector<uint32_t> bad = {0, 1, 16, 3};
    auto throws = [](auto&& fn) {
        try {
            fn();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    expect(throws([&] { (void)model.forward_logits(bad, 1, 4); }), "input token >= vocab_size must be rejected");
    expect(throws([&] { (void)model.eval_loss(good, bad, 1, 4); }), "target token >= vocab_size must be rejected");
    expect(!throws([&] { (void)model.eval_loss(good, good, 1, 4); }), "in-range tokens must be accepted");
}

}  // namespace

int main() {
    try {
        axino::print_device_banner(0);
        test_axion_1m_exact_param_count_and_init_loss();
        test_tiny_transformer_forward_and_all_gradients_parity();
        test_long_sequence_fused_attention_parity();
        test_compact_precision_gradients_track_fp32();
        test_checkpoint_resume_matches_uninterrupted_training();
        test_non_finite_step_is_detected_and_skipped();
        test_rejects_out_of_vocab_tokens();
        test_tiny_transformer_overfits_and_saves_relic();
        std::printf("ALL AXINO-1M CUDA TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
