#pragma once

#include <cstddef>

namespace quant_regress {

struct KlMetrics {
    /// Forward KL divergence: sum_i P_ref(i) * (log P_ref(i) - log P_quant(i))
    double forward_kl = 0.0;
    /// Reverse KL divergence: sum_i P_quant(i) * (log P_quant(i) - log P_ref(i))
    double reverse_kl = 0.0;
    /// Jensen-Shannon divergence: 0.5 * KL(P || M) + 0.5 * KL(Q || M)
    double js_divergence = 0.0;
    /// Max absolute difference in raw logits: max_i |ref[i] - quant[i]|
    double max_abs_logit_diff = 0.0;
    /// Top-1 token agreement (1 if argmax(ref) == argmax(quant), else 0)
    int top1_match = 0;
};

/// Compute full-vocab KL/JS metrics on CUDA GPU from host float32 logit arrays.
KlMetrics compute_kl_cuda(const float* h_ref, const float* h_quant, std::size_t vocab_size);

/// Reference CPU float64 implementation for differential verification.
KlMetrics compute_kl_cpu(const float* h_ref, const float* h_quant, std::size_t vocab_size);

}  // namespace quant_regress
