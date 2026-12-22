#pragma once

// Two single-device engines, one causal prompt. The HIP process owns the prefix
// layers during prefill only. SYCL keeps the suffix, its taps and the full decode.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/pd_ring.hpp"
#include "strata/core/session.hpp"
#include "strata/core/progress.hpp"
#include "strata/prefill/prefill.hpp"
#include <atomic>
#include <charconv>
#include <thread>

namespace strata::core::pd_pipeline {
using draft_ipc::Clock;
using draft_ipc::Fd;
using draft_ipc::elapsed;
constexpr size_t width = 4 * draft_ipc::hidden;

struct Plan {
    int layers = 0, chunk = 0;
    std::string dir;

    bool parse(const std::string& arg) {
        // The coordinator creates a fresh private subdirectory for each attempt.
        const char* root = std::getenv("STRATA_PD_DIR");
        const auto comma = arg.find(',');
        if (!root || !*root || comma == std::string::npos || comma < 6 ||
            !arg.starts_with("pipe-") || arg.find_first_not_of("0123456789", 5) != comma) return false;
        const char* end = arg.data() + arg.size();
        auto a = std::from_chars(arg.data() + comma + 1, end, layers);
        if (a.ec != std::errc{} || a.ptr == end || *a.ptr != ',') return false;
        auto b = std::from_chars(a.ptr + 1, end, chunk);
        if (b.ec != std::errc{} || b.ptr != end || layers < 4 || layers > 16 || layers % 4 ||
            chunk < 256 || chunk > 8192 || chunk % 256) return false;
        dir = std::string(root) + "/" + arg.substr(0, comma);
        return true;
    }
};

struct Channel {
    Fd peer;
    const std::atomic<bool>& stop;
    const std::string failed;

    bool ready(int fd) const {
        const auto start = Clock::now();
        while (!stop.load() && elapsed(start) < 60000 && access(failed.c_str(), F_OK) != 0) {
            pollfd p{fd, POLLIN, 0};
            const int rc = poll(&p, 1, 100);
            if (rc > 0) return (p.revents & POLLIN) != 0;
            if (rc < 0 && errno != EINTR) break;
        }
        return false;
    }

    bool open(const Plan& plan, bool producer) {
        const auto addr = draft_ipc::address(plan.dir + "/control");
        if (producer) {
            Fd listener(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
            if (listener.value < 0 || bind(listener.value, (const sockaddr*)&addr, sizeof(addr)) ||
                listen(listener.value, 1) || !ready(listener.value)) return false;
            peer.reset(accept4(listener.value, nullptr, nullptr, SOCK_CLOEXEC));
        } else {
            const auto start = Clock::now();
            for (;;) {
                peer.reset(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
                if (peer.value < 0) return false;
                if (!connect(peer.value, (const sockaddr*)&addr, sizeof(addr))) break;
                if ((errno != ENOENT && errno != ECONNREFUSED) || stop.load() ||
                    elapsed(start) > 60000 || !access(failed.c_str(), F_OK)) return false;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        return peer.value >= 0 && draft_ipc::local_peer(peer.value);
    }

    bool send_position(int64_t pos) const {
        return send(peer.value, &pos, sizeof(pos), MSG_NOSIGNAL | MSG_DONTWAIT) == sizeof(pos);
    }
    bool expect(int64_t pos) const {
        int64_t received;
        return ready(peer.value) && recv(peer.value, &received, sizeof(received), MSG_TRUNC) == sizeof(received)
               && received == pos;
    }
};

// The prefix starts at ordinal zero in both full sessions. Narrow only the
// snapshot's ownership bounds, leaving later KV and recurrent rows in place.
struct Prefix {
    SessionState& ss;
    int64_t hi, qsa, gdn;
    Prefix(SessionState& state, int layers, const ModelGeometry& g)
        : ss(state), hi(ss.layer_hi), qsa(ss.qsa_alloc), gdn(ss.gdn_alloc) {
        ss.layer_hi = layers;
        ss.qsa_alloc = layers / g.qsa_interval;
        ss.gdn_alloc = layers - ss.qsa_alloc;
    }
    ~Prefix() {
        ss.layer_hi = hi;
        ss.qsa_alloc = qsa;
        ss.gdn_alloc = gdn;
    }
};

inline bool transfer(bool producer, const Plan& plan, const SessionFileIdentity& id, SessionState& ss,
                     const ModelGeometry& g, const std::vector<int32_t>& tokens, bool cvec,
                     size_t& bytes, std::string& err) {
    const auto path = plan.dir + "/prefix.session";
    Prefix prefix(ss, plan.layers, g);
    SavedConversation image;
    if (producer) {
        std::vector<SessionKvSource> sources;
        const ConversationView view{tokens, {}, {}, cvec};
        return conversation_snapshot_sources(image, sources, view, ss, g, nullptr, err) &&
               session_file_write(path, image, sources, id, bytes, err);
    }
    SessionReadLimits limits;
    if (!conversation_session_read_limits(limits, ss, g, nullptr, tokens.size(), 0, err) ||
        !session_file_read(path, id, image, bytes, err, limits)) return false;
    if (image.live.ids != tokens || image.cvec != cvec || !image.stage_images.empty() ||
        !image.checkpoints.empty() || !image.live.imgs.empty()) {
        err = "unexpected pipeline prefix";
        return false;
    }
    return conversation_snapshot_validate(image, ss, g, nullptr, err) &&
           conversation_snapshot_restore(image, ss, g, nullptr, err) == ConversationRestore::restored;
}

// The two slots alternate. Reusing a slot requires its consumer's exact position
// acknowledgement, sent only after the suffix stream has finished with the rows.
template<bool producer, class Copy>
bool run(const Plan& plan, const SessionFileIdentity& id, SessionState& ss, const ModelGeometry& g,
         prefill::Prefill& sp, const std::vector<int64_t>& ids, bool cvec, const std::atomic<bool>& stop,
         Copy copy, std::string& err) {
    const auto start = Clock::now();
    const int64_t n = int64_t(ids.size()) - 1;
    const std::vector<int32_t> tokens(ids.begin(), ids.end() - 1);
    const size_t stride = size_t(plan.chunk) * width;
    draft_ipc::Mapping slots(2 * stride * sizeof(float));
    Channel control{Fd{}, stop, plan.dir + "/failed"};
    if (ss.layer_lo || ss.layer_hi != 40 || g.n_layers != 40 || g.qsa_interval != 4 ||
        g.n_embd != draft_ipc::hidden || g.hc != 4 || ss.qsa_alloc != 10 || ss.gdn_alloc != 30 ||
        sp.chunk() < std::min<int64_t>(n, plan.chunk)) {
        err = "pipeline needs Q4 Lite, full sessions and sufficient prefill chunk capacity";
        return false;
    }
    if (!control.open(plan, producer)) { err = "pipeline peer unavailable"; return false; }
    const std::array<uint64_t, 8> hello{1, id.model, id.config, PdRing::token_hash(tokens), tokens.size(),
                                         uint64_t(plan.layers), uint64_t(plan.chunk), uint64_t(cvec)};
    if constexpr (producer) {
        if (!draft_ipc::send_buffer(control.peer.value, hello, slots, "strata-prefill") || !control.expect(0)) {
            err = "pipeline handshake refused";
            return false;
        }
    } else {
        std::array<uint64_t, 8> received{};
        if (!control.ready(control.peer.value) || !draft_ipc::accept_buffer(control.peer.value, received, slots) ||
            received != hello || !control.send_position(0)) {
            err = "pipeline identity or layout mismatch";
            return false;
        }
    }

    struct Callback {
        prefill::Prefill& path;
        decltype(path.on_chunk) saved;
        ~Callback() { path.on_chunk = std::move(saved); }
    } callback{sp, sp.on_chunk};
    double compute_ms = 0, wait_ms = 0, copy_ms = 0;
    int64_t ack = 0;
    for (int64_t pos = 0, i = 0; pos < n; pos += plan.chunk, ++i) {
        if (stop.load()) { err = "cancelled"; return false; }
        const int64_t count = std::min<int64_t>(plan.chunk, n - pos);
        float* rows = slots.rows + (i % 2) * stride;
        const auto wait = Clock::now();
        if constexpr (producer) {
            if (i >= 2 && !control.expect(ack += plan.chunk)) { err = "pipeline slot wait failed"; return false; }
        } else {
            if (!control.expect(pos + count)) { err = "pipeline input wait failed"; return false; }
        }
        wait_ms += elapsed(wait);
        const auto begin = Clock::now();
        if constexpr (producer) {
            int64_t copied = 0;
            sp.on_chunk = [&](const float* device, int64_t len, int64_t at, std::string& why) {
                const auto t = Clock::now();
                if (at != pos + copied || len <= 0 || len > count - copied ||
                    !copy(rows + copied * width, device, len * width * sizeof(float))) {
                    why = "pipeline residual copy failed";
                    return false;
                }
                copied += len;
                copy_ms += elapsed(t);
                return true;
            };
            if (!sp.run_stage(ids.data() + pos, count, pos, 0, plan.layers, nullptr, err)) return false;
            if (copied != count) { err = "pipeline missing residual rows"; return false; }
        } else {
            if (!sp.run_stage(ids.data() + pos, count, pos, plan.layers, g.n_layers, rows, err)) return false;
        }
        compute_ms += elapsed(begin);
        if (!control.send_position(pos + count)) { err = "pipeline peer closed"; return false; }
        if constexpr (producer) {
            const double ms = elapsed(start);
            std::printf("PP %lld %lld %.0f %.1f\n", (long long)(pos + count), (long long)(n + 1), ms,
                        1000.0 * (pos + count) / ms);
            std::fflush(stdout);
            progress_beat();
        }
    }
    // Overlap export of the lower-layer state with the final SYCL chunk.
    if (!producer && !control.expect(-1)) { err = "pipeline prefix unavailable"; return false; }
    const auto state = Clock::now();
    size_t bytes = 0;
    if (stop.load() || !transfer(producer, plan, id, ss, g, tokens, cvec, bytes, err)) return false;
    const double state_ms = elapsed(state);
    if constexpr (producer) {
        while (ack < n) {
            ack = std::min<int64_t>(ack + plan.chunk, n);
            if (!control.expect(ack)) { err = "pipeline final chunk unconfirmed"; return false; }
        }
        if (!control.send_position(-1)) { err = "pipeline prefix notification failed"; return false; }
    }
    std::fprintf(stderr, "PD pipeline %s layers=%d chunk=%d tokens=%lld stage_ms=%.1f wait_ms=%.1f "
                         "download_ms=%.1f state_ms=%.1f state_bytes=%zu total_ms=%.1f\n",
                 producer ? "HIP" : "SYCL", plan.layers, plan.chunk, (long long)n, compute_ms, wait_ms,
                 copy_ms, state_ms, bytes, elapsed(start));
    return true;
}
}  // namespace strata::core::pd_pipeline
