#include "quant_regress/llama_runner.hpp"

#include "ggml-backend.h"
#include "llama.h"

#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace quant_regress {
namespace {

std::once_flag g_backend_init_once;

void ensure_llama_backend_initialized() {
    std::call_once(g_backend_init_once, []() {
        llama_log_set([](ggml_log_level level, const char* text, void*) {
            if (level >= GGML_LOG_LEVEL_ERROR && text != nullptr) {
                std::fprintf(stderr, "[llama.cpp] %s", text);
            }
        }, nullptr);
        ggml_backend_load_all();
        llama_backend_init();
    });
}

}  // namespace

struct LlamaRunner::Impl {
    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;

    ~Impl() {
        if (ctx != nullptr) llama_free(ctx);
        if (model != nullptr) llama_model_free(model);
    }
};

LlamaRunner::LlamaRunner(const std::string& model_path, int n_ctx, int n_gpu_layers)
    : impl_(std::make_unique<Impl>()) {
    ensure_llama_backend_initialized();
    gguf_info_ = inspect_gguf(model_path);

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    impl_->model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (impl_->model == nullptr) {
        throw std::runtime_error("Failed to load GGUF model: " + model_path);
    }

    impl_->vocab = llama_model_get_vocab(impl_->model);
    vocab_size_ = llama_vocab_n_tokens(impl_->vocab);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx);
    cparams.n_batch = static_cast<uint32_t>(n_ctx);
    impl_->ctx = llama_init_from_model(impl_->model, cparams);
    if (impl_->ctx == nullptr) {
        throw std::runtime_error("Failed to create llama_context for: " + model_path);
    }
}

LlamaRunner::~LlamaRunner() = default;

GenerationOutput LlamaRunner::generate(const std::string& prompt, int max_tokens, bool capture_logits) {
    const auto t0 = std::chrono::steady_clock::now();

    llama_memory_clear(llama_get_memory(impl_->ctx), true);

    const int32_t n_prompt_est = -llama_tokenize(
        impl_->vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
        nullptr, 0, true, true);
    if (n_prompt_est <= 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    std::vector<llama_token> tokens(static_cast<std::size_t>(n_prompt_est));
    const int32_t n_prompt = llama_tokenize(
        impl_->vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (n_prompt < 0) {
        throw std::runtime_error("Tokenization buffer mismatch");
    }
    tokens.resize(static_cast<std::size_t>(n_prompt));

    llama_batch_ext* batch = llama_batch_ext_init(impl_->ctx);
    if (batch == nullptr) {
        throw std::runtime_error("llama_batch_ext_init returned null");
    }
    struct BatchGuard {
        llama_batch_ext* b;
        ~BatchGuard() { llama_batch_ext_free(b); }
    } batch_guard{batch};

    for (int32_t i = 0; i < n_prompt; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            throw std::runtime_error("llama_batch_ext_add_token failed on prompt");
        }
        llama_pos pos = i;
        llama_batch_ext_set_pos(batch, idx, &pos);
        if (i == n_prompt - 1) {
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
    }

    if (llama_process(impl_->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("llama_process failed on prompt");
    }

    GenerationOutput out;
    out.prompt_tokens = n_prompt;

    const float* prompt_logits = llama_get_logits_ith(impl_->ctx, n_prompt - 1);
    if (prompt_logits == nullptr) {
        throw std::runtime_error("llama_get_logits_ith returned null");
    }
    if (capture_logits) {
        out.prompt_last_logits.assign(prompt_logits, prompt_logits + vocab_size_);
    }

    llama_sampler* smpl = llama_sampler_init_greedy();
    struct SamplerGuard {
        llama_sampler* s;
        ~SamplerGuard() { llama_sampler_free(s); }
    } smpl_guard{smpl};

    llama_token next_tok = llama_sampler_sample(smpl, impl_->ctx, n_prompt - 1);
    llama_pos cur_pos = n_prompt;

    for (int step = 0; step < max_tokens; ++step) {
        if (llama_vocab_is_eog(impl_->vocab, next_tok)) {
            break;
        }
        char piece[256];
        const int32_t n_bytes = llama_token_to_piece(
            impl_->vocab, next_tok, piece, sizeof(piece), 0, true);
        if (n_bytes > 0) {
            out.text.append(piece, static_cast<std::size_t>(n_bytes));
        }
        out.generated_tokens++;

        if (step + 1 >= max_tokens) {
            break;
        }

        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, next_tok);
        if (idx < 0) {
            throw std::runtime_error("llama_batch_ext_add_token failed during decode");
        }
        llama_batch_ext_set_pos(batch, idx, &cur_pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
        cur_pos++;

        if (llama_process(impl_->ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            throw std::runtime_error("llama_process failed during generation");
        }
        next_tok = llama_sampler_sample(smpl, impl_->ctx, 0);
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

}  // namespace quant_regress
