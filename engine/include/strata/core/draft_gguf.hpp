#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/draft_ipc.hpp"
#include <fstream>
#include <vector>

namespace strata::draft_ipc {
// Only touch the target's embedding and selected head rows. The trunk and experts stay on the verifier.
struct DraftWeights {
    GgufFile model;
    const uint8_t* embedding;
    size_t embedding_stride = 0, head_stride = 0;
    std::vector<int32_t> tokens;
    std::vector<uint8_t> head;

    const uint8_t* matrix(const char* name, uint32_t type, size_t& stride) {
        const auto* t = model.find(name);
        int block = 0, bytes = 0;
        if (!t || t->type != type || t->shape != std::vector<uint64_t>{hidden, vocab} ||
            !block_geometry(type, block, bytes) || hidden % block)
            throw std::runtime_error(std::string("unsupported shape or quantization for ") + name);
        stride = hidden / block * bytes;
        uint64_t size = model.file_size() - model.data_start();
        if (t->offset > size || stride * vocab > size - t->offset)
            throw std::runtime_error(std::string("truncated ") + name);
        return model.tensor_data(*t);
    }

    DraftWeights(const std::string& path, const std::string& subset) : model(path) {
        const auto* arch = model.get("general.architecture");
        const auto* blocks = model.get("qwen4exp.block_count");
        if (model.version() != 3 || !arch || arch->s != "qwen4exp" || !blocks || blocks->u != 40)
            throw std::runtime_error("expected a Qwen4 40-layer GGUF v3 trunk");
        embedding = matrix("token_embd.weight", 13, embedding_stride); // Q5_K
        auto* output = matrix("output.weight", 14, head_stride);        // Q6_K
        size_t bytes = identify(subset).bytes;
        if (bytes % 4 || bytes < 16 * 4 || bytes > vocab * 4)
            throw std::runtime_error("invalid draft vocabulary size");
        tokens.resize(bytes / 4);
        if (!std::ifstream(subset, std::ios::binary).read(reinterpret_cast<char*>(tokens.data()), bytes))
            throw std::runtime_error("truncated draft vocabulary");
        std::vector<bool> seen(vocab);
        head.reserve(tokens.size() * head_stride);
        for (int id : tokens) {
            if (id < 0 || id >= vocab || seen[id]) throw std::runtime_error("invalid or duplicate draft token");
            seen[id] = true;
            auto* row = output + id * head_stride;
            head.insert(head.end(), row, row + head_stride);
        }
    }
};
}  // namespace strata::draft_ipc
