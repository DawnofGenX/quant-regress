#include "quant_regress/gguf_inspect.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace quant_regress {
namespace {

enum class GgufValType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

template <typename T>
T read_pod(std::ifstream& in) {
    T val{};
    if (!in.read(reinterpret_cast<char*>(&val), sizeof(T))) {
        throw std::runtime_error("Unexpected EOF while reading GGUF binary stream");
    }
    return val;
}

std::string read_gguf_string(std::ifstream& in) {
    const uint64_t len = read_pod<uint64_t>(in);
    if (len > (1ULL << 28)) {
        throw std::runtime_error("GGUF string length exceeds sanity limit (256 MiB)");
    }
    std::string s(static_cast<size_t>(len), '\0');
    if (len > 0 && !in.read(s.data(), static_cast<std::streamsize>(len))) {
        throw std::runtime_error("Unexpected EOF while reading GGUF string");
    }
    return s;
}

void skip_gguf_value(std::ifstream& in, GgufValType type) {
    switch (type) {
        case GgufValType::UINT8:
        case GgufValType::INT8:
        case GgufValType::BOOL:
            in.seekg(1, std::ios::cur);
            break;
        case GgufValType::UINT16:
        case GgufValType::INT16:
            in.seekg(2, std::ios::cur);
            break;
        case GgufValType::UINT32:
        case GgufValType::INT32:
        case GgufValType::FLOAT32:
            in.seekg(4, std::ios::cur);
            break;
        case GgufValType::UINT64:
        case GgufValType::INT64:
        case GgufValType::FLOAT64:
            in.seekg(8, std::ios::cur);
            break;
        case GgufValType::STRING: {
            const uint64_t len = read_pod<uint64_t>(in);
            in.seekg(static_cast<std::streamoff>(len), std::ios::cur);
            break;
        }
        case GgufValType::ARRAY: {
            const auto elem_type = static_cast<GgufValType>(read_pod<uint32_t>(in));
            const uint64_t count = read_pod<uint64_t>(in);
            for (uint64_t i = 0; i < count; ++i) {
                skip_gguf_value(in, elem_type);
            }
            break;
        }
        default:
            throw std::runtime_error("Unknown GGUF metadata value type: " +
                                     std::to_string(static_cast<uint32_t>(type)));
    }
    if (!in) {
        throw std::runtime_error("Stream error while skipping GGUF metadata value");
    }
}

}  // namespace

std::string ggml_type_name(uint32_t t) {
    switch (t) {
        case 0: return "F32";
        case 1: return "F16";
        case 2: return "Q4_0";
        case 3: return "Q4_1";
        case 6: return "Q5_0";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        case 9: return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 34: return "TQ1_0";
        case 35: return "TQ2_0";
        case 39: return "MXFP4";
        case 40: return "NVFP4";
        case 41: return "Q1_0";
        case 42: return "Q2_0";
        case 43: return "F8_E4M3";
        default: return "UNKNOWN_" + std::to_string(t);
    }
}

GgufInfo inspect_gguf(const std::string& path) {
    std::error_code ec;
    const auto fsize = std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error("Cannot stat GGUF file '" + path + "': " + ec.message());
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open GGUF file '" + path + "'");
    }

    char magic[4]{};
    if (!in.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic header in '" + path + "'");
    }

    GgufInfo info;
    info.file_size_bytes = fsize;
    info.version = read_pod<uint32_t>(in);
    if (info.version < 2 || info.version > 3) {
        throw std::runtime_error("Unsupported GGUF version " + std::to_string(info.version) +
                                 " in '" + path + "'");
    }

    info.tensor_count = read_pod<uint64_t>(in);
    info.kv_count = read_pod<uint64_t>(in);

    for (uint64_t i = 0; i < info.kv_count; ++i) {
        const std::string key = read_gguf_string(in);
        const auto vtype = static_cast<GgufValType>(read_pod<uint32_t>(in));
        if (key == "general.architecture" && vtype == GgufValType::STRING) {
            info.architecture = read_gguf_string(in);
        } else if (key == "general.name" && vtype == GgufValType::STRING) {
            info.model_name = read_gguf_string(in);
        } else if (key == "general.file_type" &&
                   (vtype == GgufValType::UINT32 || vtype == GgufValType::INT32)) {
            info.file_type = static_cast<int32_t>(read_pod<uint32_t>(in));
        } else if (key == "general.quantization_version" &&
                   (vtype == GgufValType::UINT32 || vtype == GgufValType::INT32)) {
            info.quant_version = read_pod<uint32_t>(in);
        } else {
            skip_gguf_value(in, vtype);
        }
    }

    for (uint64_t i = 0; i < info.tensor_count; ++i) {
        (void)read_gguf_string(in);  // tensor name
        const uint32_t n_dims = read_pod<uint32_t>(in);
        if (n_dims > 8) {
            throw std::runtime_error("Corrupt tensor n_dims in GGUF '" + path + "'");
        }
        in.seekg(static_cast<std::streamoff>(n_dims * sizeof(uint64_t)), std::ios::cur);
        const uint32_t ggml_type = read_pod<uint32_t>(in);
        (void)read_pod<uint64_t>(in);  // offset
        info.tensor_types[ggml_type_name(ggml_type)]++;
    }

    std::vector<std::pair<std::string, uint64_t>> sorted(
        info.tensor_types.begin(), info.tensor_types.end());
    std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });

    std::ostringstream oss;
    oss << "gguf:";
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (i > 0) oss << "+";
        oss << sorted[i].first << "(" << sorted[i].second << ")";
    }
    info.measured_dtype = oss.str();
    return info;
}

}  // namespace quant_regress
