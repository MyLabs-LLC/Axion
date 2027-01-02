#pragma once

#include "export_targets.hpp"
#include "fp6.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <functional>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__AVX2__) && defined(__FMA__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#define AXINO_INTEL_AVX2_FMA 1
#else
#define AXINO_INTEL_AVX2_FMA 0
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

static_assert(__cplusplus >= 202002L, "Axino Intel CPU inference requires C++20");

namespace axino {

namespace intel_cpu_kernels {

constexpr float kInvSqrt2 = 0.70710678118654752440f;

inline void cpu_relax() {
#if AXINO_INTEL_AVX2_FMA
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

inline const std::vector<int>& physical_core_ids() {
    static const std::vector<int> cores = [] {
        std::vector<int> ids;
#if defined(__linux__)
        std::vector<uint64_t> seen;
        for (int cpu = 0; cpu < 4096; ++cpu) {
            std::ifstream core_in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
            if (!core_in) break;
            int core_id = -1;
            int pkg_id = 0;
            core_in >> core_id;
            std::ifstream pkg_in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
            if (pkg_in) pkg_in >> pkg_id;
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(pkg_id)) << 32) |
                                 static_cast<uint32_t>(core_id);
            if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                seen.push_back(key);
                ids.push_back(cpu);
            }
        }
#endif
        if (ids.empty()) ids.push_back(0);
        return ids;
    }();
    return cores;
}

inline std::vector<int>& decode_affinity_cores() {
    static std::vector<int> cores;
    return cores;
}

inline std::vector<double> sample_linux_cpu_busy() {
    std::vector<double> busy;
#if defined(__linux__)
    auto read_times = [] {
        std::vector<std::pair<uint64_t, uint64_t>> times(256, {0, 0});
        std::ifstream in("/proc/stat");
        std::string line;
        while (std::getline(in, line)) {
            if (line.size() < 4 || line[0] != 'c' || line[1] != 'p' || line[2] != 'u' ||
                line[3] < '0' || line[3] > '9') {
                continue;
            }
            int cpu = 0;
            uint64_t user = 0, nice = 0, system = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
            const char* p = line.c_str() + 3;
            cpu = std::atoi(p);
            while (*p && *p != ' ') ++p;
            auto next_u64 = [&]() -> uint64_t {
                while (*p == ' ') ++p;
                uint64_t v = 0;
                while (*p >= '0' && *p <= '9') {
                    v = v * 10u + static_cast<uint64_t>(*p - '0');
                    ++p;
                }
                return v;
            };
            user = next_u64();
            nice = next_u64();
            system = next_u64();
            idle = next_u64();
            iowait = next_u64();
            irq = next_u64();
            softirq = next_u64();
            steal = next_u64();
            if (cpu >= 0 && cpu < 256) {
                times[static_cast<size_t>(cpu)] = {idle + iowait,
                                                   user + nice + system + idle + iowait + irq + softirq + steal};
            }
        }
        return times;
    };
    const auto a = read_times();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const auto b = read_times();
    busy.assign(256, 1.0);
    for (size_t cpu = 0; cpu < 256; ++cpu) {
        const uint64_t didle = b[cpu].first - a[cpu].first;
        const uint64_t dtotal = b[cpu].second - a[cpu].second;
        busy[cpu] = dtotal > 0 ? (1.0 - static_cast<double>(didle) / static_cast<double>(dtotal)) : 1.0;
    }
#endif
    return busy;
}

// Pick the least-busy physical cores so 1-vs-4 thread timings stay honest under background load.
inline void select_quiet_decode_cores(int nthreads) {
    const auto& physical = physical_core_ids();
    std::vector<int> ranked = physical;
#if defined(__linux__)
    const auto busy = sample_linux_cpu_busy();
    auto core_busy = [&](int cpu) {
        double b = (cpu >= 0 && cpu < static_cast<int>(busy.size())) ? busy[static_cast<size_t>(cpu)] : 1.0;
        std::ifstream sib("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
        std::string text;
        if (sib && std::getline(sib, text)) {
            int other = -1;
            for (size_t i = 0; i < text.size();) {
                if (text[i] >= '0' && text[i] <= '9') {
                    int v = 0;
                    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
                        v = v * 10 + (text[i] - '0');
                        ++i;
                    }
                    if (v != cpu) other = v;
                } else {
                    ++i;
                }
            }
            if (other >= 0 && other < static_cast<int>(busy.size())) {
                b = std::max(b, busy[static_cast<size_t>(other)]);
            }
        }
        return b;
    };
    std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return core_busy(a) < core_busy(b); });
#endif
    if (nthreads < 1) nthreads = 1;
    if (static_cast<int>(ranked.size()) > nthreads) ranked.resize(static_cast<size_t>(nthreads));
    decode_affinity_cores() = ranked;
}

inline void pin_thread_to_physical_core(int tid) {
#if defined(__linux__)
    const auto& selected = decode_affinity_cores();
    const auto& cores = selected.empty() ? physical_core_ids() : selected;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cores[static_cast<size_t>(tid) % cores.size()], &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)tid;
#endif
}

// Bind decode workers to physical cores. OpenMP env is snapshotted at process load,
// so affinity is applied directly instead of relying on OMP_PLACES.
inline void configure_intel_openmp_runtime() {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_max_active_levels(1);
#endif
}

inline thread_local int g_pool_tid = 0;
inline thread_local int g_pool_nt = 1;

struct SpinBarrier {
    alignas(64) std::atomic<int> count{0};
    alignas(64) std::atomic<int> generation{0};
    int n = 1;

    void wait() {
        const int gen = generation.load(std::memory_order_acquire);
        if (count.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
            count.store(0, std::memory_order_relaxed);
            generation.fetch_add(1, std::memory_order_release);
        } else {
            while (generation.load(std::memory_order_acquire) == gen) cpu_relax();
        }
    }
};

inline thread_local SpinBarrier* g_pool_barrier = nullptr;

inline bool in_decode_team() { return g_pool_nt > 1 && g_pool_barrier != nullptr; }

inline void decode_barrier() {
    if (in_decode_team()) g_pool_barrier->wait();
}

template <typename Fn>
inline void decode_serial(Fn&& fn) {
    if (!in_decode_team() || g_pool_tid == 0) fn();
    decode_barrier();
}

template <typename Fn>
inline void decode_for(uint32_t n, Fn&& fn) {
    if (!in_decode_team()) {
        for (uint32_t i = 0; i < n; ++i) fn(i);
        return;
    }
    const uint32_t begin = static_cast<uint32_t>((static_cast<uint64_t>(n) * static_cast<uint32_t>(g_pool_tid)) /
                                                 static_cast<uint32_t>(g_pool_nt));
    const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(n) * static_cast<uint32_t>(g_pool_tid + 1)) /
                                               static_cast<uint32_t>(g_pool_nt));
    for (uint32_t i = begin; i < end; ++i) fn(i);
    decode_barrier();
}

inline int requested_decode_threads() {
#ifdef _OPENMP
    if (omp_in_parallel()) return 1;
    return std::max(1, omp_get_max_threads());
#else
    return 1;
#endif
}

// Persistent spinning workers: one team stays hot across tokens so 4-core decode can scale.
class DecodePool {
  public:
    DecodePool() = default;
    DecodePool(const DecodePool&) = delete;
    DecodePool& operator=(const DecodePool&) = delete;
    ~DecodePool() { stop(); }

    SpinBarrier& barrier() { return barrier_; }

    void ensure(int n) {
        if (n <= 1) {
            stop();
            n_ = 1;
            return;
        }
        if (n_ == n && workers_.size() + 1 == static_cast<size_t>(n)) return;
        stop();
        n_ = n;
        barrier_.n = n;
        stop_.store(false, std::memory_order_relaxed);
        epoch_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        workers_.reserve(static_cast<size_t>(n - 1));
        for (int tid = 1; tid < n; ++tid) {
            workers_.emplace_back([this, tid] { worker_loop(tid); });
        }
        pin_thread_to_physical_core(0);
    }

    template <typename Fn>
    void run(Fn&& fn) {
        job_ = [&](int tid) { fn(tid, n_); };
        done_.store(0, std::memory_order_relaxed);
        epoch_.fetch_add(1, std::memory_order_release);
        job_(0);
        while (done_.load(std::memory_order_acquire) < n_ - 1) cpu_relax();
    }

  private:
    void worker_loop(int tid) {
        pin_thread_to_physical_core(tid);
        int seen = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            while (epoch_.load(std::memory_order_acquire) == seen) {
                if (stop_.load(std::memory_order_relaxed)) return;
                cpu_relax();
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = epoch_.load(std::memory_order_acquire);
            job_(tid);
            done_.fetch_add(1, std::memory_order_release);
        }
    }

    void stop() {
        if (workers_.empty()) {
            n_ = 1;
            return;
        }
        stop_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        for (auto& worker : workers_) {
            if (worker.joinable()) worker.join();
        }
        workers_.clear();
        n_ = 1;
        job_ = nullptr;
    }

    int n_ = 1;
    SpinBarrier barrier_{};
    std::atomic<int> epoch_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::function<void(int)> job_;
    std::vector<std::thread> workers_;
};

// 64-entry L1-resident LUT for all 6-bit OCP FP6 E2M3 codes (256 bytes = 4 cache lines).
alignas(64) inline constexpr float kE2M3Lut[64] = {
    // Positive (bit 5 == 0)
     0.0f,  0.125f,  0.25f,  0.375f,  0.5f,  0.625f,  0.75f,  0.875f,
     1.0f,  1.125f,  1.25f,  1.375f,  1.5f,  1.625f,  1.75f,  1.875f,
     2.0f,  2.25f,   2.5f,   2.75f,   3.0f,  3.25f,   3.5f,   3.75f,
     4.0f,  4.5f,    5.0f,   5.5f,    6.0f,  6.5f,    7.0f,   7.5f,
    // Negative (bit 5 == 1)
    -0.0f, -0.125f, -0.25f, -0.375f, -0.5f, -0.625f, -0.75f, -0.875f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f,  -2.5f,  -2.75f,  -3.0f, -3.25f,  -3.5f,  -3.75f,
    -4.0f, -4.5f,   -5.0f,  -5.5f,   -6.0f, -6.5f,   -7.0f,  -7.5f,
};

#if AXINO_INTEL_AVX2_FMA
inline float hsum256_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// Compute dot product of one 32-element OCP MXFP6 E2M3 block against x[0..31] using AVX2 + FMA3.
// Factors shared E8M0 scale outside all 32 elements -> 1 vector FMA per 32 weights!
inline __m256 mxfp6_block32_dot_avx2(const uint8_t* __restrict__ blk_data24,
                                     const float* __restrict__ x32) {
    alignas(32) float wbuf[32];
    for (int g = 0; g < 8; ++g) {
        const uint8_t* p = blk_data24 + 3 * g;
        const uint32_t word = static_cast<uint32_t>(p[0]) |
                              (static_cast<uint32_t>(p[1]) << 8) |
                              (static_cast<uint32_t>(p[2]) << 16);
        wbuf[4 * g + 0] = kE2M3Lut[word & 0x3Fu];
        wbuf[4 * g + 1] = kE2M3Lut[(word >> 6) & 0x3Fu];
        wbuf[4 * g + 2] = kE2M3Lut[(word >> 12) & 0x3Fu];
        wbuf[4 * g + 3] = kE2M3Lut[(word >> 18) & 0x3Fu];
    }
    __m256 s0 = _mm256_mul_ps(_mm256_load_ps(wbuf + 0), _mm256_loadu_ps(x32 + 0));
    __m256 s1 = _mm256_mul_ps(_mm256_load_ps(wbuf + 8), _mm256_loadu_ps(x32 + 8));
    s0 = _mm256_fmadd_ps(_mm256_load_ps(wbuf + 16), _mm256_loadu_ps(x32 + 16), s0);
    s1 = _mm256_fmadd_ps(_mm256_load_ps(wbuf + 24), _mm256_loadu_ps(x32 + 24), s1);
    return _mm256_add_ps(s0, s1);
}
#endif

// Fused Intel x86-64 AVX2+FMA OCP MXFP6 E2M3 register-dequantize GEMV:
//   y[out_dim] = (accumulate ? y : 0) + W_mxfp6[out_dim, in_dim] @ x[in_dim]
// Keeps weights physically bit-packed at 6.25 bits/weight in L2/L3 cache!
inline void mxfp6_e2m3_gemv_intel(const uint8_t* __restrict__ w_data,
                                  const uint8_t* __restrict__ w_scales,
                                  const float* __restrict__ x,
                                  float* __restrict__ y,
                                  uint32_t out_dim,
                                  uint32_t in_dim,
                                  bool accumulate,
                                  bool sync = true) {
    const bool block_aligned = (in_dim % 32u) == 0u;
    const size_t blocks_per_row = static_cast<size_t>(in_dim) >> 5;

    auto gemv_row = [&](uint32_t row) {
        float sum = 0.0f;
        if (block_aligned) {
            const size_t blk_base = static_cast<size_t>(row) * blocks_per_row;
#if AXINO_INTEL_AVX2_FMA
            __m256 acc = _mm256_setzero_ps();
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t blk = blk_base + b;
                const __m256 blk_dot = mxfp6_block32_dot_avx2(
                    w_data + blk * static_cast<size_t>(kMxPackedBytesPerBlock),
                    x + (b << 5));
                const __m256 vscale = _mm256_set1_ps(e8m0_to_scale(w_scales[blk]));
                acc = _mm256_fmadd_ps(blk_dot, vscale, acc);
            }
            sum = hsum256_ps(acc);
#else
            for (size_t b = 0; b < blocks_per_row; ++b) {
                const size_t blk = blk_base + b;
                const uint8_t* p = w_data + blk * static_cast<size_t>(kMxPackedBytesPerBlock);
                const float* xb = x + (b << 5);
                float blk_sum = 0.0f;
                for (int g = 0; g < 8; ++g) {
                    const uint32_t word = static_cast<uint32_t>(p[3 * g]) |
                                          (static_cast<uint32_t>(p[3 * g + 1]) << 8) |
                                          (static_cast<uint32_t>(p[3 * g + 2]) << 16);
                    blk_sum += kE2M3Lut[word & 0x3Fu] * xb[4 * g + 0];
                    blk_sum += kE2M3Lut[(word >> 6) & 0x3Fu] * xb[4 * g + 1];
                    blk_sum += kE2M3Lut[(word >> 12) & 0x3Fu] * xb[4 * g + 2];
                    blk_sum += kE2M3Lut[(word >> 18) & 0x3Fu] * xb[4 * g + 3];
                }
                sum += blk_sum * e8m0_to_scale(w_scales[blk]);
            }
#endif
        } else {
            const size_t row_base = static_cast<size_t>(row) * in_dim;
            for (uint32_t k = 0; k < in_dim; ++k) {
                const size_t elem = row_base + k;
                const size_t blk = elem >> 5;
                const uint32_t local = static_cast<uint32_t>(elem & 31ull);
                const uint32_t g = local >> 2;
                const uint32_t lane4 = local & 3u;
                const uint8_t* p = w_data + blk * static_cast<size_t>(kMxPackedBytesPerBlock) + 3u * g;
                const uint32_t word = static_cast<uint32_t>(p[0]) |
                                      (static_cast<uint32_t>(p[1]) << 8) |
                                      (static_cast<uint32_t>(p[2]) << 16);
                const uint8_t code = static_cast<uint8_t>((word >> (lane4 * 6u)) & 0x3Fu);
                sum += kE2M3Lut[code] * e8m0_to_scale(w_scales[blk]) * x[k];
            }
        }
        y[row] = accumulate ? (y[row] + sum) : sum;
    };

    if (in_decode_team()) {
        const uint32_t begin = static_cast<uint32_t>(
            (static_cast<uint64_t>(out_dim) * static_cast<uint32_t>(g_pool_tid)) / static_cast<uint32_t>(g_pool_nt));
        const uint32_t end = static_cast<uint32_t>(
            (static_cast<uint64_t>(out_dim) * static_cast<uint32_t>(g_pool_tid + 1)) / static_cast<uint32_t>(g_pool_nt));
        for (uint32_t row = begin; row < end; ++row) gemv_row(row);
        if (sync) decode_barrier();
        return;
    }
#ifdef _OPENMP
    // Standalone GEMV: parallelize even modest projections so 4-thread decode can scale.
    [[maybe_unused]] const bool use_omp =
        out_dim >= 32u && (static_cast<size_t>(out_dim) * static_cast<size_t>(in_dim)) >= 4096ull;
#pragma omp parallel for schedule(static) if (use_omp)
#endif
    for (uint32_t row = 0; row < out_dim; ++row) {
        gemv_row(row);
    }
}

inline float dot_f32_avx2(const float* __restrict__ a, const float* __restrict__ b, uint32_t n) {
    uint32_t i = 0;
    float sum = 0.0f;
#if AXINO_INTEL_AVX2_FMA
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7u < n; i += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    sum = hsum256_ps(acc);
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline void axpy_f32_avx2(float alpha, const float* __restrict__ x, float* __restrict__ y, uint32_t n) {
    uint32_t i = 0;
#if AXINO_INTEL_AVX2_FMA
    const __m256 va = _mm256_set1_ps(alpha);
    for (; i + 7u < n; i += 8u) {
        const __m256 vy = _mm256_loadu_ps(y + i);
        const __m256 vx = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, vx, vy));
    }
#endif
    for (; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}

}  // namespace intel_cpu_kernels

// Ultra-fast Intel x86-64 Linux CPU Inference Engine:
//   - Physically bit-packed OCP MXFP6 E2M3 weights resident in L2/L3 cache (6.25 bits/weight)
//   - Explicit AVX2 + FMA3 register-dequantize GEMV
//   - KV-cached O(pos) causal MHA decode + interleaved RoPE
class IntelCpuInferEngine {
  public:
    explicit IntelCpuInferEngine(const std::filesystem::path& relic_path) {
        load_mxfp6_relic(relic_path);
        allocate_runtime();
    }

    IntelCpuInferEngine(const IntelCpuInferEngine&) = delete;
    IntelCpuInferEngine& operator=(const IntelCpuInferEngine&) = delete;

    [[nodiscard]] const Axino6MHeader& header() const { return hdr_; }
    [[nodiscard]] size_t weight_ram_bytes() const { return weight_ram_bytes_; }
    [[nodiscard]] size_t total_ram_bytes() const { return total_ram_bytes_; }

    struct CacheSnapshot {
        std::vector<float> k_cache;
        std::vector<float> v_cache;
        std::vector<float> logits;
    };

    [[nodiscard]] CacheSnapshot snapshot() const {
        return CacheSnapshot{k_cache_, v_cache_, logits_};
    }

    void restore(const CacheSnapshot& snap) {
        k_cache_ = snap.k_cache;
        v_cache_ = snap.v_cache;
        logits_ = snap.logits;
    }

    void save_prompt_snapshot(CacheSnapshot& snap) const { snap = snapshot(); }
    void restore_prompt_snapshot(const CacheSnapshot& snap) { restore(snap); }
    [[nodiscard]] static const char* simd_backend() {
#if AXINO_INTEL_AVX2_FMA
        return "AVX2+FMA3";
#else
        return "scalar-portable";
#endif
    }

    const std::vector<float>& forward_token(uint32_t token_id, uint32_t pos) {
        if (pos >= hdr_.seq_len) {
            throw std::runtime_error("position exceeded model seq_len");
        }
        using namespace intel_cpu_kernels;
        const uint32_t d = hdr_.d_model;
        const uint32_t ff = hdr_.d_ff;
        const uint32_t H = hdr_.n_heads;
        const uint32_t Dh = d / H;
        const uint32_t half = Dh >> 1;
        const uint32_t V = hdr_.vocab_size;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));

        auto embed_token = [&]() {
            const size_t emb_row = static_cast<size_t>(token_id % V) * d;
            for (uint32_t c = 0; c < d; ++c) {
                const size_t elem = emb_row + c;
                const size_t blk = elem >> 5;
                const uint32_t local = static_cast<uint32_t>(elem & 31ull);
                const uint32_t g = local >> 2;
                const uint32_t lane4 = local & 3u;
                const uint8_t* p = embed_.data.data() + blk * static_cast<size_t>(kMxPackedBytesPerBlock) + 3u * g;
                const uint32_t word = static_cast<uint32_t>(p[0]) |
                                      (static_cast<uint32_t>(p[1]) << 8) |
                                      (static_cast<uint32_t>(p[2]) << 16);
                const uint8_t code = static_cast<uint8_t>((word >> (lane4 * 6u)) & 0x3Fu);
                x_[c] = kE2M3Lut[code] * e8m0_to_scale(embed_.scales[blk]);
            }
        };

        auto rmsnorm = [&](const float* in, const float* g, float* out) {
            const float ss = dot_f32_avx2(in, in, d);
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(d) + 1e-6f);
            for (uint32_t c = 0; c < d; ++c) {
                out[c] = in[c] * inv * g[c];
            }
        };

        auto rope_head = [&](uint32_t l, uint32_t h) {
            const size_t kv_dst = ((static_cast<size_t>(l) * H + h) * hdr_.seq_len + pos) * Dh;
            for (uint32_t p = 0; p < half; ++p) {
                const float cs = rope_cos_[pos * half + p];
                const float sn = rope_sin_[pos * half + p];
                const uint32_t off_h = h * Dh + 2u * p;

                const float q0 = qkv_[off_h], q1 = qkv_[off_h + 1u];
                q_[off_h] = q0 * cs - q1 * sn;
                q_[off_h + 1u] = q0 * sn + q1 * cs;

                const float k0 = qkv_[d + off_h], k1 = qkv_[d + off_h + 1u];
                k_cache_[kv_dst + 2u * p] = k0 * cs - k1 * sn;
                k_cache_[kv_dst + 2u * p + 1u] = k0 * sn + k1 * cs;

                v_cache_[kv_dst + 2u * p] = qkv_[2u * d + off_h];
                v_cache_[kv_dst + 2u * p + 1u] = qkv_[2u * d + off_h + 1u];
            }
        };

        auto attend_head = [&](uint32_t l, uint32_t h) {
            const uint32_t len = pos + 1u;
            const float* qh = q_.data() + h * Dh;
            const float* kh = k_cache_.data() + (static_cast<size_t>(l) * H + h) * hdr_.seq_len * Dh;
            const float* vh = v_cache_.data() + (static_cast<size_t>(l) * H + h) * hdr_.seq_len * Dh;
            float* scores = att_scores_.data() + static_cast<size_t>(h) * hdr_.seq_len;

            float max_s = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0; j < len; ++j) {
                const float sc = dot_f32_avx2(qh, kh + static_cast<size_t>(j) * Dh, Dh) * attn_scale;
                scores[j] = sc;
                if (sc > max_s) max_s = sc;
            }
            float sum_e = 0.0f;
            for (uint32_t j = 0; j < len; ++j) {
                const float e = std::exp(scores[j] - max_s);
                scores[j] = e;
                sum_e += e;
            }
            const float inv_sum = 1.0f / sum_e;
            float* out_h = attn_out_.data() + h * Dh;
            std::memset(out_h, 0, static_cast<size_t>(Dh) * sizeof(float));
            for (uint32_t j = 0; j < len; ++j) {
                axpy_f32_avx2(scores[j] * inv_sum, vh + static_cast<size_t>(j) * Dh, out_h, Dh);
            }
        };

        auto attend_heads = [&](uint32_t l) {
            if (!in_decode_team() || H >= static_cast<uint32_t>(g_pool_nt) ||
                (static_cast<uint32_t>(g_pool_nt) % H) != 0u) {
                decode_for(H, [&](uint32_t h) {
                    rope_head(l, h);
                    attend_head(l, h);
                });
                return;
            }

            const int nt = g_pool_nt;
            const int tid = g_pool_tid;
            const int tph = nt / static_cast<int>(H);
            const int head = tid / tph;
            const int local = tid % tph;
            const uint32_t h = static_cast<uint32_t>(head);
            if (local == 0) rope_head(l, h);
            decode_barrier();

            const uint32_t len = pos + 1u;
            const float* qh = q_.data() + h * Dh;
            const float* kh = k_cache_.data() + (static_cast<size_t>(l) * H + h) * hdr_.seq_len * Dh;
            const float* vh = v_cache_.data() + (static_cast<size_t>(l) * H + h) * hdr_.seq_len * Dh;
            float* scores = att_scores_.data() + static_cast<size_t>(h) * hdr_.seq_len;
            const uint32_t j0 = static_cast<uint32_t>((static_cast<uint64_t>(len) * static_cast<uint32_t>(local)) /
                                                     static_cast<uint32_t>(tph));
            const uint32_t j1 = static_cast<uint32_t>((static_cast<uint64_t>(len) * static_cast<uint32_t>(local + 1)) /
                                                     static_cast<uint32_t>(tph));
            for (uint32_t j = j0; j < j1; ++j) {
                scores[j] = dot_f32_avx2(qh, kh + static_cast<size_t>(j) * Dh, Dh) * attn_scale;
            }
            decode_barrier();

            if (local == 0) {
                float max_s = -std::numeric_limits<float>::infinity();
                for (uint32_t j = 0; j < len; ++j) max_s = std::max(max_s, scores[j]);
                float sum_e = 0.0f;
                for (uint32_t j = 0; j < len; ++j) {
                    const float e = std::exp(scores[j] - max_s);
                    scores[j] = e;
                    sum_e += e;
                }
                const float inv_sum = 1.0f / sum_e;
                for (uint32_t j = 0; j < len; ++j) scores[j] *= inv_sum;
            }
            decode_barrier();

            float* partial = attn_partial_.data() + static_cast<size_t>(tid) * Dh;
            std::memset(partial, 0, static_cast<size_t>(Dh) * sizeof(float));
            for (uint32_t j = j0; j < j1; ++j) {
                axpy_f32_avx2(scores[j], vh + static_cast<size_t>(j) * Dh, partial, Dh);
            }
            decode_barrier();

            if (local == 0) {
                float* out_h = attn_out_.data() + h * Dh;
                std::memset(out_h, 0, static_cast<size_t>(Dh) * sizeof(float));
                for (int p = 0; p < tph; ++p) {
                    const float* src = attn_partial_.data() + static_cast<size_t>(head * tph + p) * Dh;
                    axpy_f32_avx2(1.0f, src, out_h, Dh);
                }
            }
            decode_barrier();
        };

        auto run_token = [&]() {
            decode_serial(embed_token);

            for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
                const auto& layer = layers_[l];
                decode_serial([&] { rmsnorm(x_.data(), layer.attn_norm.data(), norm_.data()); });
                mxfp6_e2m3_gemv_intel(
                    layer.qkv.data.data(), layer.qkv.scales.data(), norm_.data(), qkv_.data(), 3u * d, d, false);

                attend_heads(l);

                mxfp6_e2m3_gemv_intel(layer.attn_proj.data.data(),
                                      layer.attn_proj.scales.data(),
                                      attn_out_.data(),
                                      x_.data(),
                                      d,
                                      d,
                                      true);

                decode_serial([&] { rmsnorm(x_.data(), layer.mlp_norm.data(), norm_.data()); });
                mxfp6_e2m3_gemv_intel(layer.mlp_fc.data.data(),
                                      layer.mlp_fc.scales.data(),
                                      norm_.data(),
                                      mlp_.data(),
                                      ff,
                                      d,
                                      false,
                                      false);
                decode_for(ff, [&](uint32_t i) {
                    const float v_in = mlp_[i];
                    mlp_[i] = 0.5f * v_in * (1.0f + std::erff(v_in * kInvSqrt2));
                });
                mxfp6_e2m3_gemv_intel(
                    layer.mlp_proj.data.data(), layer.mlp_proj.scales.data(), mlp_.data(), x_.data(), d, ff, true);
            }

            decode_serial([&] { rmsnorm(x_.data(), final_norm_.data(), norm_.data()); });
            mxfp6_e2m3_gemv_intel(
                lm_head_.data.data(), lm_head_.scales.data(), norm_.data(), logits_.data(), V, d, false);
        };

        const int nthreads = requested_decode_threads();
        if (nthreads <= 1) {
            g_pool_tid = 0;
            g_pool_nt = 1;
            g_pool_barrier = nullptr;
            run_token();
        } else {
            pool_.ensure(nthreads);
            pool_.run([&](int tid, int nt) {
                g_pool_tid = tid;
                g_pool_nt = nt;
                g_pool_barrier = &pool_.barrier();
                run_token();
                g_pool_tid = 0;
                g_pool_nt = 1;
                g_pool_barrier = nullptr;
            });
        }
        return logits_;
    }

    std::vector<uint32_t> generate(const std::vector<uint32_t>& prompt,
                                   int max_new_tokens,
                                   float temperature,
                                   int top_k,
                                   uint32_t seed,
                                   double* out_decode_ms = nullptr) {
        std::vector<uint32_t> tokens = prompt.empty() ? std::vector<uint32_t>{1u} : prompt;
        uint32_t pos = 0;
        for (uint32_t tok : tokens) {
            if (pos >= hdr_.seq_len) break;
            (void)forward_token(tok, pos++);
        }

        std::mt19937 rng(seed);
        const float inv_temp = temperature > 1e-5f ? (1.0f / temperature) : 1.0f;
        const uint32_t V = hdr_.vocab_size;
        const uint32_t k = (top_k > 0 && static_cast<uint32_t>(top_k) < V) ? static_cast<uint32_t>(top_k) : V;
        std::vector<uint32_t> idx(V);
        std::vector<double> probs(k);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < max_new_tokens && pos < hdr_.seq_len; ++i) {
            const float* row = logits_.data();
            std::iota(idx.begin(), idx.end(), 0u);
            if (k < V) {
                std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                                  [row](uint32_t a, uint32_t b) { return row[a] > row[b]; });
            }
            float max_l = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0; j < k; ++j) max_l = std::max(max_l, row[idx[j]] * inv_temp);
            for (uint32_t j = 0; j < k; ++j) probs[j] = std::exp(static_cast<double>(row[idx[j]] * inv_temp - max_l));
            std::discrete_distribution<uint32_t> cat(probs.begin(), probs.end());
            const uint32_t next_tok = idx[cat(rng)];
            tokens.push_back(next_tok);
            if (i + 1 < max_new_tokens && pos < hdr_.seq_len) {
                (void)forward_token(next_tok, pos++);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out_decode_ms != nullptr) {
            *out_decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        return tokens;
    }

  private:
    struct LayerWeights {
        std::vector<float> attn_norm;
        MxFp6HostBuffer qkv;
        MxFp6HostBuffer attn_proj;
        std::vector<float> mlp_norm;
        MxFp6HostBuffer mlp_fc;
        MxFp6HostBuffer mlp_proj;
    };

    void load_mxfp6_relic(const std::filesystem::path& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("failed to open AXINO6M relic: " + path.string());
        }
        in.read(reinterpret_cast<char*>(&hdr_), sizeof(hdr_));
        if (!in || std::memcmp(hdr_.magic, "AXINO6M", 8) != 0 || hdr_.version != 1 ||
            hdr_.mx_block_size != kMxBlockSize) {
            throw std::runtime_error("invalid AXINO6M relic header: " + path.string());
        }

        auto read_fp32 = [&](std::vector<float>& dst, size_t count) {
            dst.resize(count);
            in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * sizeof(float)));
            weight_ram_bytes_ += count * sizeof(float);
        };
        auto read_mxfp6 = [&](MxFp6HostBuffer& dst, size_t count) {
            dst.resize(count);
            in.read(reinterpret_cast<char*>(dst.data.data()), static_cast<std::streamsize>(dst.data.size()));
            in.read(reinterpret_cast<char*>(dst.scales.data()), static_cast<std::streamsize>(dst.scales.size()));
            weight_ram_bytes_ += dst.bytes();
        };

        const size_t v = hdr_.vocab_size;
        const size_t d = hdr_.d_model;
        const size_t ff = hdr_.d_ff;
        read_mxfp6(embed_, v * d);
        layers_.resize(hdr_.n_layers);
        for (uint32_t l = 0; l < hdr_.n_layers; ++l) {
            read_fp32(layers_[l].attn_norm, d);
            read_mxfp6(layers_[l].qkv, 3 * d * d);
            read_mxfp6(layers_[l].attn_proj, d * d);
            read_fp32(layers_[l].mlp_norm, d);
            read_mxfp6(layers_[l].mlp_fc, ff * d);
            read_mxfp6(layers_[l].mlp_proj, d * ff);
        }
        read_fp32(final_norm_, d);
        read_mxfp6(lm_head_, v * d);
        if (!in) {
            throw std::runtime_error("truncated AXINO6M relic: " + path.string());
        }
        total_ram_bytes_ = weight_ram_bytes_;
    }

    void allocate_runtime() {
        const size_t d = hdr_.d_model;
        const size_t ff = hdr_.d_ff;
        const size_t H = hdr_.n_heads;
        const size_t Dh = d / H;
        const size_t S = hdr_.seq_len;
        const size_t half = Dh / 2;

        rope_cos_.resize(S * half);
        rope_sin_.resize(S * half);
        for (size_t s = 0; s < S; ++s) {
            for (size_t p = 0; p < half; ++p) {
                const double inv_f = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta),
                                                    static_cast<double>(2 * p) / static_cast<double>(Dh));
                const double ang = static_cast<double>(s) * inv_f;
                rope_cos_[s * half + p] = static_cast<float>(std::cos(ang));
                rope_sin_[s * half + p] = static_cast<float>(std::sin(ang));
            }
        }
        x_.assign(d, 0.0f);
        norm_.assign(d, 0.0f);
        qkv_.assign(3 * d, 0.0f);
        q_.assign(d, 0.0f);
        k_cache_.assign(static_cast<size_t>(hdr_.n_layers) * H * S * Dh, 0.0f);
        v_cache_.assign(static_cast<size_t>(hdr_.n_layers) * H * S * Dh, 0.0f);
        att_scores_.assign(H * S, 0.0f);
        attn_out_.assign(d, 0.0f);
        mlp_.assign(ff, 0.0f);
        logits_.assign(hdr_.vocab_size, 0.0f);
        attn_partial_.assign(64u * Dh, 0.0f);

        total_ram_bytes_ +=
            (rope_cos_.size() + rope_sin_.size() + x_.size() + norm_.size() + qkv_.size() +
             q_.size() + k_cache_.size() + v_cache_.size() + att_scores_.size() +
             attn_out_.size() + mlp_.size() + logits_.size() + attn_partial_.size()) *
            sizeof(float);
    }

    Axino6MHeader hdr_{};
    size_t weight_ram_bytes_ = 0;
    size_t total_ram_bytes_ = 0;

    MxFp6HostBuffer embed_{};
    std::vector<LayerWeights> layers_;
    std::vector<float> final_norm_;
    MxFp6HostBuffer lm_head_{};

    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    std::vector<float> x_;
    std::vector<float> norm_;
    std::vector<float> qkv_;
    std::vector<float> q_;
    std::vector<float> k_cache_;
    std::vector<float> v_cache_;
    std::vector<float> att_scores_;
    std::vector<float> attn_out_;
    std::vector<float> mlp_;
    std::vector<float> logits_;
    std::vector<float> attn_partial_;
    intel_cpu_kernels::DecodePool pool_;
};

}  // namespace axino
