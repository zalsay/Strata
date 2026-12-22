// A single native Qwen4 DFlash2 drafter on an Intel GPU. No target decoder is constructed.
#include "q4_dflash2_sy.hpp"
#include "strata/core/draft_gguf.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cstdio>
#include <memory>
#include <sys/file.h>

namespace {
using namespace strata::draft_ipc;
using strata::q4lite::Q4Dflash2;
namespace kernels = strata::kernels;

int select_device(const std::string& pci) {
    auto& devices = strata::sy::rt().devs;
    for (size_t i = 0; i < devices.size(); ++i) {
        auto& dev = devices[i]->dev;
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero ||
            !dev.has(sycl::aspect::ext_intel_pci_address) ||
            dev.get_info<sycl::ext::intel::info::device::pci_address>() != pci) continue;
        if (cudaSetDevice(i) != cudaSuccess) break;
        std::fprintf(stderr, "draft-worker: %s at %s\n", dev.get_info<sycl::info::device::name>().c_str(), pci.c_str());
        return int(i);
    }
    throw std::runtime_error("no Level Zero GPU at " + pci);
}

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
    DeviceBuffer embedding, head, ids, taps;
    Q4Dflash2 draft;
    Sequence last{};
    int first_row = 0;
    int rows = 0;
public:
    Worker(const char* model, const char* pack, const char* subset, int device) {
        std::string error;
        DraftWeights weights(model, subset);
        if (!draft.load(pack, device, error)) throw std::runtime_error(error);
        const size_t stride = weights.embedding_stride;
        rows = int(weights.tokens.size());
        embedding = allocate(stride * vocab, weights.embedding);
        head = allocate(weights.head.size(), weights.head.data());
        ids = allocate(rows * sizeof(int32_t), weights.tokens.data());
        taps = allocate(capacity);
        Q4Dflash2::Standalone bound;
        bound.rows = rows;
        bound.token_ids = static_cast<int32_t*>(ids.get());
        bound.scratch_bytes = kernels::native_q8_1_bytes(hidden, max_drafts);
        bound.embed = [this, stride](const int32_t* tokens, float* out, void* queue) {
            kernels::iq_embed_rows(13, embedding.get(), stride, tokens, Q4Dflash2::kRows, hidden, out, queue);
        };
        bound.project = [this](const float* x, void* scratch, float* y, int count, void* queue) {
            kernels::native_q6_k_f32(head.get(), x, scratch, y, hidden, rows, count, queue);
        };
        if (!draft.init_standalone(std::move(bound), nullptr, error)) throw std::runtime_error(error);
        std::fprintf(stderr, "draft-worker: Q5_K embedding, Q6_K head (%d tokens), %s\n", rows, draft.report().c_str());
    }

    Reply run(const Command& cmd, const float* data) {
        Reply reply;
        std::string error;
        reply.seq = cmd.seq;
        auto& queue = strata::sy::queue_of(nullptr);
        auto start = Clock::now();
        queue.memcpy(taps.get(), data, cmd.count * row_bytes).wait_and_throw();
        reply.upload_ms = elapsed(start);
        start = Clock::now();
        if (!draft.ingest_taps(static_cast<float*>(taps.get()), cmd.count, cmd.pos, nullptr, error))
            throw std::runtime_error(error);
        queue.wait_and_throw();
        reply.ingest_ms = elapsed(start);
        reply.next = draft.pos();
        if (cmd.drafts > 0) {
            start = Clock::now();
            if (!draft.draft_block(cmd.anchor, reply.next, cmd.drafts, 0, reply.tokens, reply.count,
                                   nullptr, error, reply.probabilities)) throw std::runtime_error(error);
            reply.draft_ms = elapsed(start);
        }
        if (!valid(reply, cmd.seq, cmd.pos + cmd.count, cmd.drafts))
            throw std::runtime_error("invalid candidates, confidence or ring position");
        return reply;
    }

    // Compile kernels before acknowledging requests. The optional fixture captures logits for offline parity only.
    void warmup(const char* fixture) {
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
        if (fixture) {
            std::vector<float> logits(size_t(rows) * max_drafts);
            strata::sy::queue_of(nullptr).memcpy(logits.data(), draft.logits_device(), logits.size() * sizeof(float)).wait_and_throw();
            std::ofstream f(fixture, std::ios::binary);
            f.write(reinterpret_cast<char*>(&again), sizeof(again));
            f.write(reinterpret_cast<char*>(logits.data()), logits.size() * sizeof(float));
            if (!f.flush()) throw std::runtime_error("cannot write parity fixture");
        } else {
            // The SYCL kernels specialize small row counts. Compile them before
            // the first live decode, where the client has a bounded deadline.
            for (int n = 1; n <= max_drafts + 1; ++n) {
                draft.reset();
                run({{1, 1, 1}, 0, n, 42, std::min(n, max_drafts)}, input.data());
            }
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
                           hello.resume == draft.pos() && hello.resume < hello.limit;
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
    if (argc != 6 && !(argc == 7 && std::string(argv[5]) == "--fixture")) {
        std::fprintf(stderr, "usage: strata-dflash2-worker PCI GGUF PACK VOCAB SOCKET | --fixture FILE\n");
        return 2;
    }
    auto expected = strata::draft_ipc::identify(argv[2], argv[3], argv[4]);
    Worker worker(argv[2], argv[3], argv[4], select_device(argv[1]));
    worker.warmup(argc == 7 ? argv[6] : nullptr);
    if (argc == 6) listen_at(argv[5], worker, expected);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "draft-worker: %s\n", e.what());
    return 1;
}
