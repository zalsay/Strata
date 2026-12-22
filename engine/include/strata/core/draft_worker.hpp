#pragma once

#include "strata/core/draft_ipc.hpp"
#if defined(STRATA_USE_HIP)
#include <cuda_runtime.h>
#else
#include <dpct/dpct.hpp>
#endif
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::draft_ipc {
// One per single-slot verifier. Keep only the live lineage's trailing FP32 taps.
class Client {
    Fd socket_;
    Mapping shared_;
    Identity identity_{};
    sockaddr_un address_{};
    Sequence seq_{}, previous_{};
    const std::atomic<bool>* stop_ = nullptr;
    bool configured_ = false, failed_ = false, local_next_ = false;
    bool adaptive_ = false;
    int lo_ = 0, end_ = 0, sent_ = 0, drafts_ = 0;
    std::vector<int32_t> tokens_;
    std::vector<float> history_;
    double copy_ms_ = 0;
    int proposals_ = 0;

    void disconnect(const char* reason) {
        if (reason) std::fprintf(stderr, "draft-worker: request=%llu %s\n",
                                  (unsigned long long)seq_.request, reason);
        socket_.reset();
        shared_.reset();
    }

    void fail(const char* reason) {
        failed_ = true;
        local_next_ = true;
        disconnect(reason);
    }

    bool receive(Reply& response, int next, int drafts, int timeout_ms, int resume = -1) {
        auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
        pollfd pfd{socket_.value, POLLIN, 0};
        while (!stop_->load() && Clock::now() < deadline) {
            int n = poll(&pfd, 1, 10);
            if (!n || (n < 0 && errno == EINTR)) continue;
            if (n < 0 || !(pfd.revents & POLLIN)) return false;
            if (recv(socket_.value, &response, sizeof(response), MSG_TRUNC) != sizeof(response) ||
                stop_->load()) return false;
            if (resume > next && response.next == resume) next = resume;
            return valid(response, seq_, next, drafts);
        }
        return false;
    }

    void finish(bool completed) {
        // The HTTP server can send STOP while draining an already completed generation.
        if (!completed && active() && stop_->load()) fail("cancelled");
        previous_ = active() && proposals_ ? seq_ : Sequence{};
        if (proposals_ || failed_)
            std::fprintf(stderr, "draft-worker: request=%llu proposals=%d fallback=%d\n",
                         (unsigned long long)seq_.request, proposals_, int(failed_));
        disconnect(nullptr);
        failed_ = false;
        proposals_ = 0;
        stop_ = nullptr;
    }

public:
    struct Request {
        Client& client;
        bool completed = false;
        ~Request() { client.finish(completed); }

        // Only the target's linear verification window changes. Keep requesting all
        // candidates so a confident block can use the full width again immediately.
        struct Result { int tested, accepted; };
        static constexpr int short_drafts = 3;
        std::array<Result, 3> recent{};
        size_t seen = 0;

        int limit(int rows) const {
            if (seen < recent.size() || rows <= short_drafts + 1) return rows;
            int tested = 0, accepted = 0;
            for (const auto& round : recent) {
                tested += round.tested;
                accepted += round.accepted;
            }
            return accepted < 0.45 * tested ? short_drafts + 1 : rows;
        }

        void observe(int tested, int accepted) {
            if (tested < short_drafts) return;
            if (accepted == tested) {
                seen = 0;
                return;
            }
            recent[seen % recent.size()] = {tested, accepted};
            ++seen;
        }
    };

    void configure(const std::string& path, const Identity& id) {
        address_ = address(path);
        identity_ = id;
        const char* adapt = std::getenv("STRATA_DRAFT_WORKER_ADAPT");
        adaptive_ = adapt && std::strcmp(adapt, "1") == 0;
        history_.resize(window * width);
        seq_.generation = Clock::now().time_since_epoch().count();
        configured_ = true;
    }

    bool active() const { return socket_.value >= 0; }
    bool adaptive() const { return active() && adaptive_; }
    bool failed() const { return failed_; }
    int sent() const { return sent_; }

    void begin(const std::vector<int32_t>& ids, int64_t resume, int limit, int drafts, const std::atomic<bool>& stop) {
        if (!configured_) return;
        ++seq_.request;
        seq_.round = 0;
        if (local_next_) {
            local_next_ = false;
            disconnect("recovering with local DFlash2");
            return;
        }
        const int first = std::max(0, int(ids.size()) - (window - 1));
        if (resume > first && (resume > end_ || first < lo_ || size_t(resume) > tokens_.size() ||
                               size_t(resume) > ids.size() || !std::equal(ids.begin(), ids.begin() + resume, tokens_.begin()))) {
            disconnect("missing cached taps, using local DFlash2");
            return;
        }
        drafts_ = drafts;
        stop_ = &stop;
        copy_ms_ = 0;
        socket_.reset(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
        Hello hello{identity_, seq_, first, limit};
        // A prefix match above covers every KV row up to sent_. Rewind or a new
        // worker requires a replay of the retained taps, never an unverified skip.
        if (previous_.round && first < sent_ && sent_ <= resume) {
            hello.previous = previous_;
            hello.resume = sent_;
        }
        Reply ack{};
        if (!active() || connect(socket_.value, reinterpret_cast<sockaddr*>(&address_), sizeof(address_)) ||
            !local_peer(socket_.value) || !send_hello(socket_.value, hello, shared_) ||
            !receive(ack, first, 0, 500, hello.resume)) {
            disconnect("unavailable or incompatible, using local DFlash2");
            return;
        }
        tokens_ = ids;
        sent_ = ack.next;
        lo_ = first;
        end_ = std::max(first, int(resume));
        std::fprintf(stderr, "draft-worker: request=%llu start=%d cached_rows=%d worker_rows=%d\n",
                     (unsigned long long)seq_.request, first, end_ - first, sent_ - first);
        if (adaptive_)
            std::fprintf(stderr, "draft-worker: request=%llu drafts=%d adaptive=1\n",
                         (unsigned long long)seq_.request, drafts_);
    }

    // Prompt callbacks and the verifier both supply contiguous committed rows. Drop older prefill chunks.
    void capture(const float* device, int64_t n, int64_t pos, const int32_t* committed = nullptr) {
        if (!active() || n <= 0 || pos + n <= end_) return;
        if (pos > end_ || !device || pos < 0 || pos + n > INT32_MAX - 8) {
            disconnect("gap in taps, using local DFlash2");
            return;
        }
        int skip = end_ - int(pos);
        device += size_t(skip) * width;
        n -= skip;
        if (committed) {
            if (tokens_.size() < size_t(end_)) {
                disconnect("gap in token history, using local DFlash2");
                return;
            }
            tokens_.resize(end_);
            tokens_.insert(tokens_.end(), committed + skip, committed + skip + n);
        }
        auto start = Clock::now();
        while (n > 0) {
            int slot = end_ % window;
            int chunk = std::min<int64_t>(n, window - slot);
            float* dest = history_.data() + size_t(slot) * width;
#if defined(STRATA_USE_HIP)
            const bool failed = cudaMemcpy(dest, device, chunk * row_bytes, cudaMemcpyDeviceToHost) != cudaSuccess;
#else
            const bool failed = DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(dest, device, chunk * row_bytes).wait_and_throw());
#endif
            if (failed) {
                fail("tap copy failed, switching to ordinary decode");
                return;
            }
            end_ += chunk;
            lo_ = std::max(lo_, end_ - window);
            n -= chunk;
            device += chunk * width;
        }
        copy_ms_ += elapsed(start);
    }

    // true means the remote path handled this round, including switching to one-token decode on failure.
    bool propose(int64_t pos, int anchor, int32_t* tokens, float* probs) {
        if (!active()) return false;
        if (pos != end_ || sent_ >= end_ || sent_ < lo_) {
            disconnect("incomplete draft window, using local DFlash2");
            return false;
        }
        double upload = 0, ingest = 0, draft = 0;
        auto start = Clock::now();
        int rows = end_ - sent_;
        while (sent_ < end_) {
            int slot = sent_ % window;
            int count = std::min({batch, end_ - sent_, window - slot});
            bool last = sent_ + count == end_;
            std::memcpy(shared_.rows, history_.data() + size_t(slot) * width, count * row_bytes);
            ++seq_.round;
            Command cmd{seq_, sent_, count, last ? anchor : -1, last ? drafts_ : 0};
            Reply reply{};
            if (stop_->load() || send(socket_.value, &cmd, sizeof(cmd), MSG_NOSIGNAL) != sizeof(cmd) ||
                !receive(reply, sent_ + count, cmd.drafts, proposals_ ? 500 : 2000)) {
                fail(stop_->load() ? "cancelled" : "timeout, disconnect or invalid reply, switching to ordinary decode");
                return true;
            }
            sent_ = reply.next;
            upload += reply.upload_ms;
            ingest += reply.ingest_ms;
            draft += reply.draft_ms;
            if (last) {
                std::copy_n(reply.tokens, max_drafts, tokens);
                std::copy_n(reply.probabilities, max_drafts, probs);
            }
        }
        ++proposals_;
        std::fprintf(stderr, "draft-worker: request=%llu block=%d pos=%d rows=%d copy_ms=%.3f upload_ms=%.3f ingest_ms=%.3f draft_ms=%.3f ipc_ms=%.3f\n",
                     (unsigned long long)seq_.request, proposals_, end_, rows, copy_ms_, upload, ingest, draft,
                     std::max(0.0, elapsed(start) - upload - ingest - draft));
        copy_ms_ = 0;
        return true;
    }

    void verified(int count, int committed, double ms, int trimmed) const {
        if (active() && proposals_)
            std::fprintf(stderr, "draft-worker: request=%llu block=%d verify_ms=%.3f tested=%d accepted=%d committed=%d trimmed=%d\n",
                         (unsigned long long)seq_.request, proposals_, ms, count - 1, committed - 1, committed, trimmed);
    }
};
}  // namespace strata::draft_ipc
