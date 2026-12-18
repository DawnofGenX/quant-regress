#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace quant_regress {

struct GgufInfo {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    std::string architecture;
    std::string model_name;
    int32_t file_type = -1;
    uint32_t quant_version = 0;
    /// Map from ggml_type name (e.g. "Q4_K", "Q6_K", "F32", "F16", "Q8_0") to tensor count.
    std::map<std::string, uint64_t> tensor_types;
    /// Human-readable summary of actual tensor types, e.g. "gguf:Q4_K(145)+Q6_K(28)+F32(57)".
    std::string measured_dtype;
    uint64_t file_size_bytes = 0;
};

/// Parse a GGUF v2/v3 file header and tensor-info table without loading weights.
/// Throws std::runtime_error on I/O or format errors.
GgufInfo inspect_gguf(const std::string& path);

/// Convert ggml_type enum integer to its canonical string name.
std::string ggml_type_name(uint32_t ggml_type);

}  // namespace quant_regress
