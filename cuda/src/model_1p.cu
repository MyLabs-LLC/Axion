#include "model_1p.cuh"
#include "cuda_check.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace axion_cuda {

namespace {

constexpr int kBlockSize = 256;

__device__ __forceinline__ uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

// Deterministic synthetic input x in [-1, 1] and noiseless target y = target_w * x.
__global__ void fill_linear_dataset_kernel(float* x,
                                           float* y,
                                           int n,
                                           float target_weight,
                                           uint32_t seed,
                                           int step) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const uint32_t h = splitmix32(seed ^ (static_cast<uint32_t>(step) * 2654435761u) ^
                                  static_cast<uint32_t>(idx));
    // Map upper 24 bits uniformly to [-1.0, 1.0].
    const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
    const float xi = 2.0f * u - 1.0f;
    x[idx] = xi;
    y[idx] = target_weight * xi;
}

// Fused forward + MSE loss + dL/dw gradient with block-level shared-memory reduction.
//   y_hat = w * x_i
//   err   = y_hat - y_i
//   L     = (1 / N) * sum(err^2)
//   dL/dw = (2 / N) * sum(err * x_i)
__global__ void forward_loss_grad_kernel(const float* __restrict__ w_ptr,
                                         const float* __restrict__ x,
                                         const float* __restrict__ y,
                                         float* __restrict__ loss_sum,
                                         float* __restrict__ grad_sum,
                                         int n) {
    __shared__ float s_loss[kBlockSize];
    __shared__ float s_grad[kBlockSize];

    const float w = *w_ptr;
    const int tid = threadIdx.x;
    const int stride = blockDim.x * gridDim.x;

    float local_loss = 0.0f;
    float local_grad = 0.0f;

    for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += stride) {
        const float xi = x[idx];
        const float err = w * xi - y[idx];
        local_loss += err * err;
        local_grad += 2.0f * err * xi;
    }

    s_loss[tid] = local_loss;
    s_grad[tid] = local_grad;
    __syncthreads();

    for (int offset = kBlockSize / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            s_loss[tid] += s_loss[tid + offset];
            s_grad[tid] += s_grad[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(loss_sum, s_loss[0]);
        atomicAdd(grad_sum, s_grad[0]);
    }
}

__global__ void finalize_mean_kernel(float* loss, float* grad, float inv_n) {
    *loss *= inv_n;
    *grad *= inv_n;
}

__global__ void sgd_step_kernel(float* w,
                                float* loss,
                                float* grad,
                                float inv_n,
                                float lr,
                                float grad_clip) {
    const float mean_loss = (*loss) * inv_n;
    float mean_grad = (*grad) * inv_n;
    *loss = mean_loss;

    if (grad_clip > 0.0f) {
        if (mean_grad > grad_clip) {
            mean_grad = grad_clip;
        } else if (mean_grad < -grad_clip) {
            mean_grad = -grad_clip;
        }
    }
    *grad = mean_grad;
    *w -= lr * mean_grad;
}

int grid_size_for(int n) {
    const int blocks = (n + kBlockSize - 1) / kBlockSize;
    return blocks < 1024 ? blocks : 1024;
}

}  // namespace

Model1P::Model1P(int n_samples, float init_weight) : n_samples_(n_samples) {
    if (n_samples_ <= 0) {
        throw std::invalid_argument("n_samples must be > 0");
    }
    CUDA_CHECK(cudaMalloc(&d_weight_, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grad_, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_loss_, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_, static_cast<size_t>(n_samples_) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y_, static_cast<size_t>(n_samples_) * sizeof(float)));
    set_weight(init_weight);
}

Model1P::~Model1P() {
    cudaFree(d_y_);
    cudaFree(d_x_);
    cudaFree(d_loss_);
    cudaFree(d_grad_);
    cudaFree(d_weight_);
}

void Model1P::generate_synthetic_batch(float target_weight, uint32_t seed, int step) {
    const int blocks = (n_samples_ + kBlockSize - 1) / kBlockSize;
    fill_linear_dataset_kernel<<<blocks, kBlockSize>>>(
        d_x_, d_y_, n_samples_, target_weight, seed, step);
    CUDA_CHECK(cudaGetLastError());
}

void Model1P::upload_batch(std::span<const float> h_x, std::span<const float> h_y) {
    if (h_x.size() != static_cast<size_t>(n_samples_) ||
        h_y.size() != static_cast<size_t>(n_samples_)) {
        throw std::invalid_argument("batch span size must match n_samples");
    }
    const size_t bytes = h_x.size_bytes();
    CUDA_CHECK(cudaMemcpy(d_x_, h_x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y_, h_y.data(), bytes, cudaMemcpyHostToDevice));
}

void Model1P::forward_backward(float* h_loss_out, float* h_grad_out) {
    CUDA_CHECK(cudaMemset(d_loss_, 0, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_grad_, 0, sizeof(float)));

    forward_loss_grad_kernel<<<grid_size_for(n_samples_), kBlockSize>>>(
        d_weight_, d_x_, d_y_, d_loss_, d_grad_, n_samples_);
    CUDA_CHECK(cudaGetLastError());

    const float inv_n = 1.0f / static_cast<float>(n_samples_);
    finalize_mean_kernel<<<1, 1>>>(d_loss_, d_grad_, inv_n);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(h_loss_out, d_loss_, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_grad_out, d_grad_, sizeof(float), cudaMemcpyDeviceToHost));
}

StepResult Model1P::train_step(float lr, float grad_clip) {
    cudaEvent_t start_ev{};
    cudaEvent_t stop_ev{};
    CUDA_CHECK(cudaEventCreate(&start_ev));
    CUDA_CHECK(cudaEventCreate(&stop_ev));

    CUDA_CHECK(cudaEventRecord(start_ev));
    CUDA_CHECK(cudaMemset(d_loss_, 0, sizeof(float)));
    CUDA_CHECK(cudaMemset(d_grad_, 0, sizeof(float)));

    forward_loss_grad_kernel<<<grid_size_for(n_samples_), kBlockSize>>>(
        d_weight_, d_x_, d_y_, d_loss_, d_grad_, n_samples_);
    CUDA_CHECK(cudaGetLastError());

    const float inv_n = 1.0f / static_cast<float>(n_samples_);
    sgd_step_kernel<<<1, 1>>>(d_weight_, d_loss_, d_grad_, inv_n, lr, grad_clip);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop_ev));
    CUDA_CHECK(cudaEventSynchronize(stop_ev));

    StepResult res{};
    CUDA_CHECK(cudaEventElapsedTime(&res.step_ms, start_ev, stop_ev));
    CUDA_CHECK(cudaMemcpy(&res.loss, d_loss_, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&res.grad, d_grad_, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&res.weight, d_weight_, sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(stop_ev));
    CUDA_CHECK(cudaEventDestroy(start_ev));
    return res;
}

float Model1P::weight() const {
    float w = 0.0f;
    CUDA_CHECK(cudaMemcpy(&w, d_weight_, sizeof(float), cudaMemcpyDeviceToHost));
    return w;
}

void Model1P::set_weight(float w) {
    CUDA_CHECK(cudaMemcpy(d_weight_, &w, sizeof(float), cudaMemcpyHostToDevice));
}

}  // namespace axion_cuda
