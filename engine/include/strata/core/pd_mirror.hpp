#pragma once

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/pd_ring.hpp"
#include "strata/kernels/qsa.hpp"

namespace strata::core {

// A base names one successful export/import, not just a string of tokens.
// Only an append to that exact live session may reuse its device pages.
struct PdBase {
    uint64_t tag = 0;
    size_t tokens = 0;
};

struct PdHandover {
    PdRing ring;
    PdBase next;
    bool delta = false;
    size_t skip = 0;
    std::vector<QsaState> suffix;

    void begin(const std::string& path, bool save, bool hip, const PdBase& base, bool live_ok,
               const std::vector<int32_t>& live, const PdRing::Draft& draft, size_t context,
               const std::string& pack, const std::string& vocab, SessionFileIdentity& id) {
        const auto name = std::filesystem::path(path).filename().string();
        delta = name.starts_with("handover-delta-");
        const bool mirror = name.starts_with("handover-mirror-");
        const bool hip_source = save == hip;
        if (!delta && hip_source == mirror) throw std::runtime_error("PD direction mismatch");
        ring.check(draft);
        if (save) {
            if (!live_ok) throw std::runtime_error("PD needs a complete text session");
            ring.capture(draft, live);
        } else {
            ring.read(path, context);
        }
        id.config = ring.fingerprint(id.config, pack, vocab);
        if (mirror || delta) {
            SessionIdentityBuilder key(id.config);
            // Unique inside the server's private directory, even for repeated prompts.
            key.str("pd.transfer", path);
            key.i64("pd.hip_source", hip_source);
            if (delta) {
                if (!live_ok || !base.tokens || base.tokens >= ring.header.tokens ||
                    (!save && live.size() != base.tokens))
                    throw std::runtime_error("PD missing live base");
                key.u64("pd.parent", base.tag);
                key.u64("pd.tokens", base.tokens);
                const auto shape = kernels::qsa_real_shapes();
                if (shape.page_size != shape.idx_block || shape.page_size <= 0)
                    throw std::runtime_error("PD incompatible page layout");
                // Recopy the partly filled page and the indexer's moving spare row.
                skip = base.tokens / shape.page_size * shape.page_size;
            }
            id.config = key.digest();
            next = {id.config, size_t(ring.header.tokens)};
        }
        if (save) ring.write(path);
        std::fprintf(stderr, "PD %s tokens=%zu kv_from=%zu DFlash2 rows=%zu bytes=%zu\n",
                     save ? "save" : "restore", size_t(ring.header.tokens), skip, ring.rows.size(), ring.bytes());
    }

    // Offset only the dense INT8 pools. Never change the engine's own pointers,
    // the checkpoint's absolute token positions or the full-model running state.
    bool slice(const SessionState& ss, const ModelGeometry& g, std::string& error) {
        const auto shape = kernels::qsa_real_shapes();
        if (ss.qsa_ord0 || ss.qsa_alloc != g.n_qsa_layers() || !ss.qsa_states ||
            ss.layer_lo || ss.layer_hi != g.n_layers || ss.max_cells < 0 || ring.header.tokens > uint64_t(ss.max_cells)) {
            error = "PD needs a full session";
            return false;
        }
        const int64_t pages = int64_t(skip) / shape.page_size;
        const size_t elements = skip * g.n_head_kv * g.head_dim;
        suffix.assign(ss.qsa_states, ss.qsa_states + ss.qsa_alloc);
        for (auto& st : suffix) {
            if (st.kv_mode || st.shared_kv || st.kv_ring_cells || !st.kv_int8 || st.kv_q4 || st.kv_hybrid ||
                st.idx_pooled_shared || st.idx_pooled_q8 || st.idx_pooled_f16 || !st.idx_pooled ||
                !st.k_q || !st.v_q || !st.k_scale || !st.v_scale || st.n_pages <= pages ||
                st.n_slots < st.n_pages || st.idx_pooled_rows <= pages || st.max_cells <= int64_t(skip)) {
                error = "PD delta needs resident linear INT8 K/V";
                return false;
            }
            st.k_q += elements;
            st.v_q += elements;
            st.k_scale += elements / 64;
            st.v_scale += elements / 64;
            st.idx_pooled += pages * g.idx_key_dim;
            st.max_cells -= int64_t(skip);
            st.n_pages -= pages;
            st.n_slots -= pages;
            st.idx_pooled_rows -= pages;
        }
        return true;
    }

    bool trim(std::vector<SessionKvSource>& sources, const SessionState& ss,
              const ModelGeometry& g, std::string& error) {
        if (!skip) return true;
        if (!slice(ss, g, error)) return false;
        if (sources.size() != suffix.size()) {
            error = "PD incomplete K/V source list";
            return false;
        }
        for (size_t i = 0; i < suffix.size(); ++i)
            if (!conversation_kv_source(sources[i], suffix[i], g, ring.header.tokens - skip, true, error))
                return false;
        return true;
    }

    // session_file_read already checked the model, config, geometry, layer range
    // and payload checksum. Validate every part before the first device write.
    bool prepare(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                 const std::vector<int32_t>& live, bool cvec, std::string& error) {
        const auto& ids = image.live.ids;
        if (!image.stage_images.empty() || !image.live.stage_parts.empty() || !image.live.imgs.empty() ||
            (delta && (image.cvec != cvec || live.size() >= ids.size() ||
                      !std::equal(live.begin(), live.end(), ids.begin())))) {
            error = "PD unexpected session or changed prefix";
            return false;
        }
        try {
            ring.prepare(ids);
            if (!skip) return conversation_snapshot_validate(image, ss, g, nullptr, error);
            const ConversationView view{ids, image.live.imgs, image.checkpoints, image.cvec};
            size_t bytes = 0;
            if (!conversation_snapshot_bytes(view, ss, g, nullptr, bytes, error) ||
                !conversation_checkpoint_validate(image.live, ss, g, error) || !slice(ss, g, error))
                return false;
            if (image.kv.size() != suffix.size()) {
                error = "PD incomplete K/V layer list";
                return false;
            }
            for (size_t i = 0; i < suffix.size(); ++i)
                if (!conversation_kv_validate(image.kv[i], suffix[i], g, ids.size() - skip, true, error))
                    return false;
            return true;
        } catch (const std::exception& e) {
            error = e.what();
            return false;
        }
    }

    ConversationRestore restore(const SavedConversation& image, SessionState& ss,
                                const ModelGeometry& g, std::string& error) const {
        for (size_t i = 0; i < suffix.size(); ++i)
            if (!conversation_kv_restore(image.kv[i], suffix[i], g, image.live.ids.size() - skip, true, error))
                return ConversationRestore::transfer_failed;
        return conversation_checkpoint_restore(image.live, ss, g, error)
                   ? ConversationRestore::restored : ConversationRestore::transfer_failed;
    }
};
}  // namespace strata::core
