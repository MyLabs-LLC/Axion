#include "cuda_check.cuh"
#include "model_1m.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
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

}  // namespace

int main() {
    try {
        axino::print_device_banner(0);
        test_axion_1m_exact_param_count_and_init_loss();
        test_tiny_transformer_forward_and_all_gradients_parity();
        test_tiny_transformer_overfits_and_saves_relic();
        std::printf("ALL AXINO-1M CUDA TESTS PASSED\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "TEST FAILURE: %s\n", ex.what());
        return 1;
    }
}
