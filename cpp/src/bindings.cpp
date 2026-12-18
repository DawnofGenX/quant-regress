#include "quant_regress/gguf_inspect.hpp"
#include "quant_regress/kl_divergence.cuh"
#include "quant_regress/llama_runner.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>

namespace py = pybind11;
using namespace quant_regress;

namespace {

KlMetrics kl_from_arrays(
    const py::array_t<float, py::array::c_style | py::array::forcecast>& ref,
    const py::array_t<float, py::array::c_style | py::array::forcecast>& quant,
    bool use_cuda) {
    if (ref.ndim() != 1 || quant.ndim() != 1) {
        throw std::invalid_argument("Logit arrays must be 1-D float32 arrays");
    }
    if (ref.shape(0) != quant.shape(0)) {
        throw std::invalid_argument("Vocab size mismatch between ref and quant logits");
    }
    const auto n = static_cast<std::size_t>(ref.shape(0));
    if (use_cuda) {
        return compute_kl_cuda(ref.data(), quant.data(), n);
    }
    return compute_kl_cpu(ref.data(), quant.data(), n);
}

}  // namespace

PYBIND11_MODULE(_quant_regress_cuda, m) {
    m.doc() = "C++20/CUDA GGUF evaluation and full-vocab KL-divergence extension for quant-regress";

    py::class_<GgufInfo>(m, "GgufInfo")
        .def_readonly("version", &GgufInfo::version)
        .def_readonly("tensor_count", &GgufInfo::tensor_count)
        .def_readonly("kv_count", &GgufInfo::kv_count)
        .def_readonly("architecture", &GgufInfo::architecture)
        .def_readonly("model_name", &GgufInfo::model_name)
        .def_readonly("file_type", &GgufInfo::file_type)
        .def_readonly("quant_version", &GgufInfo::quant_version)
        .def_readonly("tensor_types", &GgufInfo::tensor_types)
        .def_readonly("measured_dtype", &GgufInfo::measured_dtype)
        .def_readonly("file_size_bytes", &GgufInfo::file_size_bytes);

    py::class_<KlMetrics>(m, "KlMetrics")
        .def_readonly("forward_kl", &KlMetrics::forward_kl)
        .def_readonly("reverse_kl", &KlMetrics::reverse_kl)
        .def_readonly("js_divergence", &KlMetrics::js_divergence)
        .def_readonly("max_abs_logit_diff", &KlMetrics::max_abs_logit_diff)
        .def_readonly("top1_match", &KlMetrics::top1_match);

    py::class_<GenerationOutput>(m, "GenerationOutput")
        .def_readonly("text", &GenerationOutput::text)
        .def_property_readonly("prompt_last_logits", [](const GenerationOutput& o) {
            return py::array_t<float>(o.prompt_last_logits.size(), o.prompt_last_logits.data());
        })
        .def_readonly("prompt_tokens", &GenerationOutput::prompt_tokens)
        .def_readonly("generated_tokens", &GenerationOutput::generated_tokens)
        .def_readonly("elapsed_ms", &GenerationOutput::elapsed_ms);

    py::class_<LlamaRunner>(m, "LlamaRunner")
        .def(py::init<const std::string&, int, int>(),
             py::arg("model_path"), py::arg("n_ctx") = 2048, py::arg("n_gpu_layers") = 999)
        .def("generate", &LlamaRunner::generate,
             py::arg("prompt"), py::arg("max_tokens") = 64, py::arg("capture_logits") = true)
        .def_property_readonly("gguf_info", &LlamaRunner::gguf_info)
        .def_property_readonly("vocab_size", &LlamaRunner::vocab_size);

    m.def("inspect_gguf", &inspect_gguf, py::arg("path"),
          "Inspect GGUF v2/v3 header and return verified tensor quant distribution.");
    m.def("compute_kl_cuda",
          [](const py::array_t<float, py::array::c_style | py::array::forcecast>& ref,
             const py::array_t<float, py::array::c_style | py::array::forcecast>& quant) {
              return kl_from_arrays(ref, quant, true);
          },
          py::arg("ref_logits"), py::arg("quant_logits"),
          "Compute full-vocab KL/JS divergence on CUDA GPU.");
    m.def("compute_kl_cpu",
          [](const py::array_t<float, py::array::c_style | py::array::forcecast>& ref,
             const py::array_t<float, py::array::c_style | py::array::forcecast>& quant) {
              return kl_from_arrays(ref, quant, false);
          },
          py::arg("ref_logits"), py::arg("quant_logits"),
          "Compute full-vocab KL/JS divergence on CPU (float64 reference).");
}
