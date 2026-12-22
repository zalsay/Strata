#include "strata/core/dflash2.hpp"
#include "strata/core/draft_gguf.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include <cstdio>
#include <memory>
#include <sys/file.h>

namespace {
using namespace strata::draft_ipc;
struct DeviceDelete {
    void operator()(void* p) const { cudaFree(p); }
};
using DeviceBuffer = std::unique_ptr<void, DeviceDelete>;

DeviceBuffer allocate(size_t bytes, const void* data = nullptr) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess || !p) throw std::runtime_error("device allocation failed");
    DeviceBuffer result(p);
    if (data && cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("weight upload failed");
    return result;
}


class Worker {
    DeviceBuffer embedding, head, taps;
    strata::core::Dflash2Drafter draft;
    Sequence last{};
    int first_row = 0;
    int next_pos = 0;
public:
    Worker(const char* model, const char* pack, const char* subset) {
        DraftWeights weights(model, subset);
        const size_t stride = weights.embedding_stride;
        std::string error;
        if (!draft.load(pack, 0, error)) throw std::runtime_error(error);
        embedding = allocate(stride * vocab, weights.embedding);
        head = allocate(weights.head.size(), weights.head.data());
        taps = allocate(capacity);
        auto embed = [this, stride](const int32_t* tokens, int n, float* out, cudaStream_t stream) {
            strata::kernels::iq_embed_rows(13, embedding.get(), stride, tokens, n, hidden, out, stream);
        };
        if (!draft.bind_raw(embed, head.get(), 14, weights.tokens.size(), weights.tokens, error) ||
            !draft.prepare(static_cast<float*>(taps.get()), error))
            throw std::runtime_error(error);
    }

    Reply run(const Command& cmd, const float* data) {
        Reply reply{};
        std::string error;
        reply.seq = cmd.seq;
        auto start = Clock::now();
        auto* device = static_cast<float*>(taps.get());
        if (cudaMemcpy(device, data, cmd.count * row_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            throw std::runtime_error("tap upload");
        reply.upload_ms = elapsed(start);
        start = Clock::now();
        if (cmd.drafts > 0) {
            // The HIP graph includes both incoming context and block generation.
            if (!draft.draft(device, cmd.count, cmd.pos, cmd.anchor, reply.tokens, reply.probabilities, error))
                throw std::runtime_error(error);
            reply.draft_ms = elapsed(start);
            reply.count = cmd.drafts;
        } else {
            if (!draft.context(device, cmd.count, cmd.pos, error) || cudaDeviceSynchronize() != cudaSuccess)
                throw std::runtime_error("draft context " + error);
            reply.ingest_ms = elapsed(start);
        }
        next_pos = cmd.pos + cmd.count;
        reply.next = next_pos;
        if (!valid(reply, cmd.seq, next_pos, cmd.drafts))
            throw std::runtime_error("invalid HIP reply");
        return reply;
    }

    void warmup() {
        std::vector<float> input(batch * width);
        for (size_t i = 0; i < input.size(); ++i) input[i] = float(int((i * 37 + i / 13) % 257) - 128) / 128;
        Command cmd{{1, 1, 1}, 0, batch, 42, max_drafts};
        draft.reset();
        auto first = run(cmd, input.data());
        draft.reset();
        auto again = run(cmd, input.data());
        for (int i = 0; i < max_drafts; ++i) {
            if (first.tokens[i] != again.tokens[i] || std::abs(first.probabilities[i] - again.probabilities[i]) > 1e-5f)
                throw std::runtime_error("inconsistent drafts across ring reset");
            std::fprintf(stderr, " %d(%.5f)", again.tokens[i], again.probabilities[i]);
        }
        std::fprintf(stderr, " warm draft %.3f ms\n", again.draft_ms);
        for (int n = 1; n <= max_drafts + 1; ++n) {
            draft.reset();
            run({{1, 1, 1}, 0, n, 42, std::min(n, max_drafts)}, input.data());
        }
    }

    void serve(int fd, const Identity& expected) {
        Hello hello{};
        Mapping shared;
        timeval timeout{3, 0};
        if (!local_peer(fd) || setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
            !accept_hello(fd, hello, shared) || std::memcmp(&hello.identity, &expected, sizeof(expected)) ||
            hello.seq.round || hello.start < 0 || hello.start >= hello.limit || hello.limit > INT32_MAX - 8) return;
        const bool reuse = hello.previous.round && hello.seq.generation == last.generation &&
                           hello.seq.request > last.request && !std::memcmp(&hello.previous, &last, sizeof(last)) &&
                           hello.start >= first_row && hello.start < hello.resume &&
                           hello.resume == next_pos && hello.resume < hello.limit;
        if (!reuse) draft.reset();
        first_row = hello.start;
        last = {};
        Reply reply{};
        reply.seq = hello.seq;
        reply.next = reuse ? hello.resume : hello.start;
        timeout.tv_sec = 300;  // Long prompts may leave the worker idle before the tail arrives.
        if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout))) return;
        while (send(fd, &reply, sizeof(reply), MSG_NOSIGNAL) == sizeof(reply)) {
            Command cmd{};
            if (recv(fd, &cmd, sizeof(cmd), MSG_TRUNC) != sizeof(cmd)) return;
            ++hello.seq.round;
            if (std::memcmp(&cmd.seq, &hello.seq, sizeof(hello.seq)) || cmd.pos != reply.next ||
                cmd.count < 1 || cmd.count > batch || cmd.pos > hello.limit - cmd.count ||
                cmd.drafts < 0 || cmd.drafts > max_drafts ||
                (cmd.drafts ? cmd.anchor < 0 || cmd.anchor >= vocab : cmd.anchor != -1)) return;
            reply = run(cmd, shared.rows);
            last = reply.seq;
            first_row = std::max(first_row, reply.next - window);
        }
    }
};

void listen_at(const std::string& path, Worker& worker, const Identity& expected) {
    const auto addr = address(path);
    umask(0077);
    Fd lock(open((path + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600));
    if (lock.value < 0 || flock(lock.value, LOCK_EX | LOCK_NB)) throw std::runtime_error("cannot lock worker socket");
    Fd server(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
    struct stat st{};
    if (!lstat(path.c_str(), &st) && S_ISSOCK(st.st_mode) && st.st_uid == geteuid()) {
        Fd probe(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
        if (connect(probe.value, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) && errno == ECONNREFUSED)
            unlink(path.c_str());
    }
    if (bind(server.value, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) || listen(server.value, 1))
        throw std::runtime_error("cannot bind " + path + ": " + std::strerror(errno));
    std::fprintf(stderr, "draft-worker: ready %s\n", path.c_str());
    for (;;) {
        Fd peer(accept4(server.value, nullptr, nullptr, SOCK_CLOEXEC));
        if (peer.value < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("accept failed");
        }
        worker.serve(peer.value, expected);
    }
}
} // namespace


int main(int argc, char** argv) try {
    if (argc != 5) return 2;
    if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("HIP device 0");
    auto expected = strata::draft_ipc::identify(argv[1], argv[2], argv[3]);
    Worker worker(argv[1], argv[2], argv[3]);
    worker.warmup();
    listen_at(argv[4], worker, expected);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "HIP draft-worker: %s\n", e.what());
    return 1;
}
