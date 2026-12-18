#pragma once

#include "quant_regress/gguf_inspect.hpp"
#include "quant_regress/kl_divergence.cuh"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace quant_regress {

struct GenerationOutput {
    std::string text;
    /// Full-vocab logits at the final prompt position (before first generated token).
    std::vector<float> prompt_last_logits;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double elapsed_ms = 0.0;
};

class LlamaRunner {
public:
    LlamaRunner(const std::string& model_path, int n_ctx = 2048, int n_gpu_layers = 999);
    ~LlamaRunner();

    LlamaRunner(const LlamaRunner&) = delete;
    LlamaRunner& operator=(const LlamaRunner&) = delete;

    /// Greedy-decode up to max_tokens, returning generated text and optionally the
    /// full-vocab logits at the last prompt token (for KL divergence comparison).
    GenerationOutput generate(const std::string& prompt, int max_tokens = 64, bool capture_logits = true);

    const GgufInfo& gguf_info() const { return gguf_info_; }
    int vocab_size() const { return vocab_size_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    GgufInfo gguf_info_;
    int vocab_size_ = 0;
};

}  // namespace quant_regress
