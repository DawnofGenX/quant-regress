#include "quant_regress/gguf_inspect.hpp"
#include "quant_regress/kl_divergence.cuh"
#include "quant_regress/llama_runner.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

using namespace quant_regress;

namespace {

void print_usage() {
    std::cerr << "Usage:\n"
              << "  quant-regress-gguf inspect <model.gguf>\n"
              << "  quant-regress-gguf kl <ref.gguf> <quant.gguf> <prompt> [n_gpu_layers]\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        print_usage();
        return 2;
    }

    const std::string cmd = argv[1];
    try {
        if (cmd == "inspect") {
            const GgufInfo info = inspect_gguf(argv[2]);
            std::cout << "{\n"
                      << "  \"version\": " << info.version << ",\n"
                      << "  \"architecture\": \"" << info.architecture << "\",\n"
                      << "  \"model_name\": \"" << info.model_name << "\",\n"
                      << "  \"file_type\": " << info.file_type << ",\n"
                      << "  \"tensor_count\": " << info.tensor_count << ",\n"
                      << "  \"measured_dtype\": \"" << info.measured_dtype << "\",\n"
                      << "  \"file_size_bytes\": " << info.file_size_bytes << "\n"
                      << "}\n";
            return 0;
        }
        if (cmd == "kl") {
            if (argc < 5) {
                print_usage();
                return 2;
            }
            const std::string ref_path = argv[2];
            const std::string quant_path = argv[3];
            const std::string prompt = argv[4];
            const int ngl = (argc >= 6) ? std::atoi(argv[5]) : 999;

            LlamaRunner ref(ref_path, 2048, ngl);
            LlamaRunner quant(quant_path, 2048, ngl);
            if (ref.vocab_size() != quant.vocab_size()) {
                std::cerr << "Vocab mismatch: " << ref.vocab_size() << " vs " << quant.vocab_size() << "\n";
                return 2;
            }

            const auto r_out = ref.generate(prompt, 32, true);
            const auto q_out = quant.generate(prompt, 32, true);
            const KlMetrics kl = compute_kl_cuda(
                r_out.prompt_last_logits.data(),
                q_out.prompt_last_logits.data(),
                static_cast<std::size_t>(ref.vocab_size()));

            std::cout << "{\n"
                      << "  \"ref_dtype\": \"" << ref.gguf_info().measured_dtype << "\",\n"
                      << "  \"quant_dtype\": \"" << quant.gguf_info().measured_dtype << "\",\n"
                      << "  \"vocab_size\": " << ref.vocab_size() << ",\n"
                      << "  \"forward_kl\": " << kl.forward_kl << ",\n"
                      << "  \"reverse_kl\": " << kl.reverse_kl << ",\n"
                      << "  \"js_divergence\": " << kl.js_divergence << ",\n"
                      << "  \"max_abs_logit_diff\": " << kl.max_abs_logit_diff << ",\n"
                      << "  \"top1_match\": " << kl.top1_match << "\n"
                      << "}\n";
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    print_usage();
    return 2;
}
