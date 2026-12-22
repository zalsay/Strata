#pragma once

#include "strata/core/conversation_file.hpp"
#include "strata/core/dflash2.hpp"
#include "strata/core/draft_ipc.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// Private host-to-host handoff, coupled to a single checked session by its
// configuration digest. Use the same activation codes as a native ring rebuild.
namespace strata::core {
struct PdRing {
    using Draft = Dflash2Drafter;
    static constexpr int hidden = 2048;
    static constexpr int blocks = hidden / 32;
    static constexpr int tail = 2046; // first draft also ingests the final prompt token
    struct Row {
        int8_t codes[hidden];
        float scales[blocks];
    };
    static_assert(sizeof(Row) == 2304);
    struct Header {
        uint64_t version = 0x5044444632000001ULL;
        uint64_t tokens = 0;
        uint64_t ids_hash = 0;
    };
    Header header;
    std::vector<Row> rows;
    Draft::Lineage pending;

    static bool enabled(const std::string& path) {
        const char* dir = std::getenv("STRATA_PD_DIR");
        if (!dir || !*dir) return false;
        const std::filesystem::path file(path);
        return file.is_absolute() && file.parent_path() == dir &&
               file.filename().string().starts_with("handover-") && file.extension() == ".session";
    }

    static uint64_t token_hash(const std::vector<int32_t>& ids) {
        return session_hash64(ids.data(), ids.size() * sizeof(int32_t), 0);
    }

    static void check(const Draft& d) {
        using namespace strata::draft_ipc;
        if (!d.log_on_ || d.window_ != 2048 || d.N_ != hidden ||
            d.taps_ != std::vector<int>(layers.begin(), layers.end()))
            throw std::runtime_error("PD needs the Q4 Lite DFlash2 ring log and matching taps");
    }

    size_t bytes() const { return sizeof(header) + rows.size() * sizeof(Row); }

    uint64_t fingerprint(uint64_t config, const std::string& pack, const std::string& vocab) const {
        SessionIdentityBuilder b(config);
        for (const auto& path : {pack, vocab}) {
            auto file = strata::draft_ipc::identify(path);
            b.bytes("df2.file", &file, sizeof(file));
        }
        b.bytes("df2.metadata", &header, sizeof(header));
        b.bytes("df2.tail", rows.data(), rows.size() * sizeof(Row));
        return b.digest();
    }

    void capture(const Draft& d, const std::vector<int32_t>& ids) {
        if (ids.empty() || d.cur_.hist != ids)
            throw std::runtime_error("PD token history disagrees with the live session");
        header.tokens = ids.size();
        header.ids_hash = token_hash(ids);
        rows.resize(std::min<size_t>(tail, ids.size()));
        for (size_t i = 0; i < rows.size(); ++i) {
            const size_t p = ids.size() - rows.size() + i;
            if (!d.cur_.logged(p))
                throw std::runtime_error("PD missing activation at " + std::to_string(p));
            const auto& chunk = *d.cur_.chunks[p / Draft::kLogChunk];
            const size_t r = p % Draft::kLogChunk;
            std::memcpy(rows[i].codes, chunk.q.data() + r * hidden, sizeof(Row::codes));
            std::memcpy(rows[i].scales, chunk.d.data() + r * blocks, sizeof(Row::scales));
        }
    }

    void write(const std::string& path) const {
        // Publish the main file only after the closed sidecar is complete.
        std::unique_ptr<FILE, decltype(&std::fclose)> f(std::fopen((path + ".df2").c_str(), "wbx"), std::fclose);
        if (!f || std::fwrite(&header, sizeof(header), 1, f.get()) != 1 ||
            std::fwrite(rows.data(), sizeof(Row), rows.size(), f.get()) != rows.size() ||
            std::fclose(f.release()) != 0)
            throw std::runtime_error("PD could not write the ring log");
    }

    void read(const std::string& path, size_t max_context) {
        const int fd = ::open((path + ".df2").c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) throw std::runtime_error("PD missing ring log");
        std::unique_ptr<FILE, decltype(&std::fclose)> f(::fdopen(fd, "rb"), std::fclose);
        if (!f) {
            ::close(fd);
            throw std::runtime_error("PD could not open the ring log");
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
            std::fread(&header, sizeof(header), 1, f.get()) != 1 || header.version != Header{}.version ||
            header.tokens == 0 || header.tokens >= max_context)
            throw std::runtime_error("PD invalid ring header");
        rows.resize(std::min<uint64_t>(header.tokens, tail));
        if (size_t(st.st_size) != bytes() || std::fread(rows.data(), sizeof(Row), rows.size(), f.get()) != rows.size())
            throw std::runtime_error("PD invalid ring length");
    }

    void prepare(const std::vector<int32_t>& ids) {
        if (ids.size() != header.tokens || header.ids_hash != token_hash(ids))
            throw std::runtime_error("PD ring belongs to a different prompt");
        pending.hist = ids;
        for (size_t i = 0; i < rows.size(); ++i) {
            const size_t p = ids.size() - rows.size() + i;
            auto& chunk = pending.writable(p / Draft::kLogChunk, hidden);
            const size_t r = p % Draft::kLogChunk;
            for (float d : rows[i].scales)
                if (!std::isfinite(d)) throw std::runtime_error("PD invalid activation scale");
            std::memcpy(chunk.q.data() + r * hidden, rows[i].codes, sizeof(Row::codes));
            std::memcpy(chunk.d.data() + r * blocks, rows[i].scales, sizeof(Row::scales));
            chunk.ok[r] = 1;
        }
    }

    void install(Draft& d) {
        d.invalidate_ring();
        d.have_ctx_ = 0;
        d.cur_ = std::move(pending);
        // begin_request will rebuild just the window of this exact prefix.
    }
};
}  // namespace strata::core
