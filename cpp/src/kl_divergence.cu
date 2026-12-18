#include "quant_regress/kl_divergence.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace quant_regress {
namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        if (count > 0) {
            cuda_check(cudaMalloc(&ptr, count * sizeof(T)), "cudaMalloc");
        }
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

constexpr int kBlockSize = 256;

__inline__ __device__ double warp_reduce_sum(double val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__inline__ __device__ double warp_reduce_max(double val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val = fmax(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    return val;
}

__inline__ __device__ double block_reduce_sum(double val) {
    __shared__ double shared[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__inline__ __device__ double block_reduce_max(double val) {
    __shared__ double shared[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : -INFINITY;
    if (wid == 0) val = warp_reduce_max(val);
    return val;
}

struct ArgMaxPair {
    float val;
    int idx;
};

__inline__ __device__ ArgMaxPair block_reduce_argmax(float val, int idx) {
    __shared__ float s_val[32];
    __shared__ int s_idx[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        const float o_val = __shfl_down_sync(0xffffffff, val, offset);
        const int o_idx = __shfl_down_sync(0xffffffff, idx, offset);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }
    if (lane == 0) {
        s_val[wid] = val;
        s_idx[wid] = idx;
    }
    __syncthreads();
    if (wid == 0) {
        const int n_warps = blockDim.x >> 5;
        val = (lane < n_warps) ? s_val[lane] : -INFINITY;
        idx = (lane < n_warps) ? s_idx[lane] : INT32_MAX;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            const float o_val = __shfl_down_sync(0xffffffff, val, offset);
            const int o_idx = __shfl_down_sync(0xffffffff, idx, offset);
            if (o_val > val || (o_val == val && o_idx < idx)) {
                val = o_val;
                idx = o_idx;
            }
        }
    }
    return {val, idx};
}

__global__ void pass1_max_kernel(const float* __restrict__ ref,
                                 const float* __restrict__ quant,
                                 std::size_t n,
                                 double* __restrict__ b_max_ref,
                                 double* __restrict__ b_max_quant,
                                 double* __restrict__ b_max_diff,
                                 float* __restrict__ b_argval_ref,
                                 int* __restrict__ b_argidx_ref,
                                 float* __restrict__ b_argval_quant,
                                 int* __restrict__ b_argidx_quant) {
    double l_max_ref = -INFINITY;
    double l_max_quant = -INFINITY;
    double l_max_diff = 0.0;
    float l_aref_v = -INFINITY;
    int l_aref_i = INT32_MAX;
    float l_aq_v = -INFINITY;
    int l_aq_i = INT32_MAX;

    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float r = ref[i];
        const float q = quant[i];
        l_max_ref = fmax(l_max_ref, static_cast<double>(r));
        l_max_quant = fmax(l_max_quant, static_cast<double>(q));
        l_max_diff = fmax(l_max_diff, fabs(static_cast<double>(r) - static_cast<double>(q)));
        if (r > l_aref_v) {
            l_aref_v = r;
            l_aref_i = static_cast<int>(i);
        }
        if (q > l_aq_v) {
            l_aq_v = q;
            l_aq_i = static_cast<int>(i);
        }
    }

    const double max_r = block_reduce_max(l_max_ref);
    const double max_q = block_reduce_max(l_max_quant);
    const double max_d = block_reduce_max(l_max_diff);
    const ArgMaxPair ar = block_reduce_argmax(l_aref_v, l_aref_i);
    const ArgMaxPair aq = block_reduce_argmax(l_aq_v, l_aq_i);

    if (threadIdx.x == 0) {
        b_max_ref[blockIdx.x] = max_r;
        b_max_quant[blockIdx.x] = max_q;
        b_max_diff[blockIdx.x] = max_d;
        b_argval_ref[blockIdx.x] = ar.val;
        b_argidx_ref[blockIdx.x] = ar.idx;
        b_argval_quant[blockIdx.x] = aq.val;
        b_argidx_quant[blockIdx.x] = aq.idx;
    }
}

__global__ void pass2_sum_exp_kernel(const float* __restrict__ ref,
                                     const float* __restrict__ quant,
                                     std::size_t n,
                                     double max_ref,
                                     double max_quant,
                                     double* __restrict__ b_sum_ref,
                                     double* __restrict__ b_sum_quant) {
    double s_ref = 0.0;
    double s_quant = 0.0;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        s_ref += exp(static_cast<double>(ref[i]) - max_ref);
        s_quant += exp(static_cast<double>(quant[i]) - max_quant);
    }
    const double tot_r = block_reduce_sum(s_ref);
    const double tot_q = block_reduce_sum(s_quant);
    if (threadIdx.x == 0) {
        b_sum_ref[blockIdx.x] = tot_r;
        b_sum_quant[blockIdx.x] = tot_q;
    }
}

__global__ void pass3_kl_kernel(const float* __restrict__ ref,
                                const float* __restrict__ quant,
                                std::size_t n,
                                double log_z_ref,
                                double log_z_quant,
                                double* __restrict__ b_fkl,
                                double* __restrict__ b_rkl,
                                double* __restrict__ b_js) {
    double fkl = 0.0;
    double rkl = 0.0;
    double js = 0.0;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const double lp = static_cast<double>(ref[i]) - log_z_ref;
        const double lq = static_cast<double>(quant[i]) - log_z_quant;
        const double p = exp(lp);
        const double q = exp(lq);
        if (p > 0.0) {
            fkl += p * (lp - lq);
        }
        if (q > 0.0) {
            rkl += q * (lq - lp);
        }
        const double m = 0.5 * (p + q);
        if (m > 0.0) {
            const double lm = log(m);
            if (p > 0.0) js += 0.5 * p * (lp - lm);
            if (q > 0.0) js += 0.5 * q * (lq - lm);
        }
    }
    const double tot_fkl = block_reduce_sum(fkl);
    const double tot_rkl = block_reduce_sum(rkl);
    const double tot_js = block_reduce_sum(js);
    if (threadIdx.x == 0) {
        b_fkl[blockIdx.x] = tot_fkl;
        b_rkl[blockIdx.x] = tot_rkl;
        b_js[blockIdx.x] = tot_js;
    }
}

}  // namespace

KlMetrics compute_kl_cuda(const float* h_ref, const float* h_quant, std::size_t vocab_size) {
    if (vocab_size == 0) {
        throw std::invalid_argument("vocab_size must be > 0");
    }

    const int grid = static_cast<int>(
        std::min<std::size_t>((vocab_size + kBlockSize - 1) / kBlockSize, 1024));

    DeviceBuffer<float> d_ref(vocab_size);
    DeviceBuffer<float> d_quant(vocab_size);
    cuda_check(cudaMemcpy(d_ref.ptr, h_ref, vocab_size * sizeof(float), cudaMemcpyHostToDevice),
               "cudaMemcpy ref");
    cuda_check(cudaMemcpy(d_quant.ptr, h_quant, vocab_size * sizeof(float), cudaMemcpyHostToDevice),
               "cudaMemcpy quant");

    DeviceBuffer<double> d_b1(grid), d_b2(grid), d_b3(grid);
    DeviceBuffer<float> d_av_r(grid), d_av_q(grid);
    DeviceBuffer<int> d_ai_r(grid), d_ai_q(grid);

    pass1_max_kernel<<<grid, kBlockSize>>>(
        d_ref.ptr, d_quant.ptr, vocab_size,
        d_b1.ptr, d_b2.ptr, d_b3.ptr,
        d_av_r.ptr, d_ai_r.ptr, d_av_q.ptr, d_ai_q.ptr);
    cuda_check(cudaGetLastError(), "pass1_max_kernel");

    std::vector<double> h_max_r(grid), h_max_q(grid), h_max_d(grid);
    std::vector<float> h_av_r(grid), h_av_q(grid);
    std::vector<int> h_ai_r(grid), h_ai_q(grid);
    cuda_check(cudaMemcpy(h_max_r.data(), d_b1.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy max_r");
    cuda_check(cudaMemcpy(h_max_q.data(), d_b2.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy max_q");
    cuda_check(cudaMemcpy(h_max_d.data(), d_b3.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy max_d");
    cuda_check(cudaMemcpy(h_av_r.data(), d_av_r.ptr, grid * sizeof(float), cudaMemcpyDeviceToHost),
               "copy av_r");
    cuda_check(cudaMemcpy(h_ai_r.data(), d_ai_r.ptr, grid * sizeof(int), cudaMemcpyDeviceToHost),
               "copy ai_r");
    cuda_check(cudaMemcpy(h_av_q.data(), d_av_q.ptr, grid * sizeof(float), cudaMemcpyDeviceToHost),
               "copy av_q");
    cuda_check(cudaMemcpy(h_ai_q.data(), d_ai_q.ptr, grid * sizeof(int), cudaMemcpyDeviceToHost),
               "copy ai_q");

    double max_ref = -std::numeric_limits<double>::infinity();
    double max_quant = -std::numeric_limits<double>::infinity();
    double max_diff = 0.0;
    float best_rv = -std::numeric_limits<float>::infinity();
    int best_ri = -1;
    float best_qv = -std::numeric_limits<float>::infinity();
    int best_qi = -1;
    for (int i = 0; i < grid; ++i) {
        max_ref = std::max(max_ref, h_max_r[i]);
        max_quant = std::max(max_quant, h_max_q[i]);
        max_diff = std::max(max_diff, h_max_d[i]);
        if (h_av_r[i] > best_rv || (h_av_r[i] == best_rv && h_ai_r[i] < best_ri)) {
            best_rv = h_av_r[i];
            best_ri = h_ai_r[i];
        }
        if (h_av_q[i] > best_qv || (h_av_q[i] == best_qv && h_ai_q[i] < best_qi)) {
            best_qv = h_av_q[i];
            best_qi = h_ai_q[i];
        }
    }

    pass2_sum_exp_kernel<<<grid, kBlockSize>>>(
        d_ref.ptr, d_quant.ptr, vocab_size, max_ref, max_quant, d_b1.ptr, d_b2.ptr);
    cuda_check(cudaGetLastError(), "pass2_sum_exp_kernel");

    std::vector<double> h_sum_r(grid), h_sum_q(grid);
    cuda_check(cudaMemcpy(h_sum_r.data(), d_b1.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy sum_r");
    cuda_check(cudaMemcpy(h_sum_q.data(), d_b2.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy sum_q");

    double sum_r = 0.0;
    double sum_q = 0.0;
    for (int i = 0; i < grid; ++i) {
        sum_r += h_sum_r[i];
        sum_q += h_sum_q[i];
    }

    const double log_z_ref = max_ref + std::log(sum_r);
    const double log_z_quant = max_quant + std::log(sum_q);

    pass3_kl_kernel<<<grid, kBlockSize>>>(
        d_ref.ptr, d_quant.ptr, vocab_size, log_z_ref, log_z_quant, d_b1.ptr, d_b2.ptr, d_b3.ptr);
    cuda_check(cudaGetLastError(), "pass3_kl_kernel");

    std::vector<double> h_fkl(grid), h_rkl(grid), h_js(grid);
    cuda_check(cudaMemcpy(h_fkl.data(), d_b1.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy fkl");
    cuda_check(cudaMemcpy(h_rkl.data(), d_b2.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy rkl");
    cuda_check(cudaMemcpy(h_js.data(), d_b3.ptr, grid * sizeof(double), cudaMemcpyDeviceToHost),
               "copy js");

    KlMetrics out;
    out.max_abs_logit_diff = max_diff;
    out.top1_match = (best_ri == best_qi && best_ri >= 0) ? 1 : 0;
    for (int i = 0; i < grid; ++i) {
        out.forward_kl += h_fkl[i];
        out.reverse_kl += h_rkl[i];
        out.js_divergence += h_js[i];
    }
    return out;
}

KlMetrics compute_kl_cpu(const float* h_ref, const float* h_quant, std::size_t vocab_size) {
    if (vocab_size == 0) {
        throw std::invalid_argument("vocab_size must be > 0");
    }

    double max_ref = -std::numeric_limits<double>::infinity();
    double max_quant = -std::numeric_limits<double>::infinity();
    double max_diff = 0.0;
    std::size_t arg_r = 0;
    std::size_t arg_q = 0;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        const double r = h_ref[i];
        const double q = h_quant[i];
        if (r > max_ref) {
            max_ref = r;
            arg_r = i;
        }
        if (q > max_quant) {
            max_quant = q;
            arg_q = i;
        }
        max_diff = std::max(max_diff, std::abs(r - q));
    }

    double sum_r = 0.0;
    double sum_q = 0.0;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        sum_r += std::exp(static_cast<double>(h_ref[i]) - max_ref);
        sum_q += std::exp(static_cast<double>(h_quant[i]) - max_quant);
    }
    const double log_z_r = max_ref + std::log(sum_r);
    const double log_z_q = max_quant + std::log(sum_q);

    KlMetrics out;
    out.max_abs_logit_diff = max_diff;
    out.top1_match = (arg_r == arg_q) ? 1 : 0;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        const double lp = static_cast<double>(h_ref[i]) - log_z_r;
        const double lq = static_cast<double>(h_quant[i]) - log_z_q;
        const double p = std::exp(lp);
        const double q = std::exp(lq);
        if (p > 0.0) out.forward_kl += p * (lp - lq);
        if (q > 0.0) out.reverse_kl += q * (lq - lp);
        const double m = 0.5 * (p + q);
        if (m > 0.0) {
            const double lm = std::log(m);
            if (p > 0.0) out.js_divergence += 0.5 * p * (lp - lm);
            if (q > 0.0) out.js_divergence += 0.5 * q * (lq - lm);
        }
    }
    return out;
}

}  // namespace quant_regress
