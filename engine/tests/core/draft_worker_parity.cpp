// Compare the same fixed FP32 taps across HIP, the SYCL fixture and the live worker over IPC.
#include "strata/core/dflash2.hpp"
#include "strata/core/draft_gguf.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "../../src/program/draft_worker.hpp"

using namespace strata::draft_ipc;

namespace {
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
struct Device {
    void* data = nullptr;
    Device(const void* host, size_t bytes) {
        require(cudaMalloc(&data, bytes) == cudaSuccess, "allocation");
        require(cudaMemcpy(data, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess, "upload");
    }
    ~Device() { (void)cudaFree(data); }
};
}

int main(int argc, char** argv) try {
    require(argc == 6, "usage: draft_worker_parity GGUF PACK VOCAB FIXTURE SOCKET");
    DraftWeights weights(argv[1], argv[3]);
    const size_t count = weights.tokens.size() * max_drafts;
    std::vector<float> ref(count), actual(count);
    Reply fixture{};
    std::ifstream file(argv[4], std::ios::binary);
    file.read(reinterpret_cast<char*>(&fixture), sizeof(fixture));
    file.read(reinterpret_cast<char*>(ref.data()), count * sizeof(float));
    require(bool(file) && valid(fixture, {1, 1, 1}, batch, max_drafts), "incompatible SYCL fixture");

    std::vector<float> input(batch * width);
    for (size_t i = 0; i < input.size(); ++i) input[i] = float(int((i * 37 + i / 13) % 257) - 128) / 128;
    Device taps(input.data(), input.size() * sizeof(float));
    Device embedding(weights.embedding, weights.embedding_stride * vocab);
    Device head(weights.head.data(), weights.head.size());
    auto* gpu = static_cast<float*>(taps.data);
    std::string error;
    strata::core::Dflash2Drafter local;
    require(local.load(argv[2], 0, error), error);
    auto embed = [&](const int32_t* tokens, int n, float* out, cudaStream_t stream) {
        strata::kernels::iq_embed_rows(13, embedding.data, weights.embedding_stride, tokens, n, hidden, out, stream);
    };
    require(local.bind_raw(embed, head.data, 14, weights.tokens.size(), weights.tokens, error), error);
    require(local.context(gpu, batch - 1, 0, error), error);
    int32_t ids[max_drafts];
    float probabilities[max_drafts];
    require(local.draft(gpu + (batch-1)*width, 1, batch-1, 42, ids, probabilities, error), error);
    require(cudaMemcpy(actual.data(), local.debug_logits_device(), count * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
            "download logits");
    double dot = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < count; ++i) {
        dot += actual[i] * ref[i];
        aa += actual[i] * actual[i];
        bb += ref[i] * ref[i];
    }
    int same = 0;
    float delta = 0;
    for (int i = 0; i < max_drafts; ++i) {
        same += ids[i] == fixture.tokens[i];
        delta = std::max(delta, std::abs(probabilities[i] - fixture.probabilities[i]));
        std::printf("HIP %d (%.5f) SYCL %d (%.5f)\n", ids[i], probabilities[i], fixture.tokens[i], fixture.probabilities[i]);
    }
    double cosine = dot / std::sqrt(aa * bb);
    std::printf("logits cosine=%.8f matches=%d/7 max_confidence_delta=%.6f\n", cosine, same, delta);

    std::atomic<bool> stop{false};
    Client client;
    client.configure(argv[5], identify(argv[1], argv[2], argv[3]));
    std::vector<int32_t> prompt(batch, 42);
    for (int resume : {0, 61}) {
        Client::Request request{client};
        client.begin(prompt, resume, 4096, max_drafts, stop);
        require(client.active() && client.sent() == 0, "new or rewound request must rebuild the ring");
        client.capture(gpu + width * resume, batch - 1 - resume, resume);
        client.capture(gpu + width * (batch - 1), 1, batch - 1, &prompt.back());
        require(client.propose(batch, 42, ids, probabilities) && !client.failed(), "worker draft");
        for (int j = 0; j < max_drafts; ++j)
            require(ids[j] == fixture.tokens[j] && std::abs(probabilities[j] - fixture.probabilities[j]) < 1e-5f,
                    "different result over IPC");
        client.capture(gpu, 3, batch, prompt.data());
        require(client.propose(batch+3, 43, ids, probabilities) && !client.failed(), "partial acceptance");
        // A late STOP after EOS must leave the next request eligible for the cached worker state.
        if (resume) {
            request.completed = true;
            stop.store(true);
        }
    }
    stop.store(false);
    prompt.resize(batch + 4, 42);
    int32_t continued[max_drafts];
    float confidence[max_drafts];
    for (int resume : {batch + 3, 0}) {
        Client::Request request{client};
        client.begin(prompt, resume, 4096, max_drafts, stop);
        require(client.active() && client.sent() == resume, "unexpected continuation position");
        if (resume) {
            client.capture(gpu + 3 * width, 1, resume);
        } else {
            client.capture(gpu, batch, 0);
            client.capture(gpu, 4, batch);
        }
        require(client.propose(batch + 4, 42, ids, probabilities) && !client.failed(), "continued draft");
        if (resume) {
            std::copy_n(ids, max_drafts, continued);
            std::copy_n(probabilities, max_drafts, confidence);
        } else {
            for (int j = 0; j < max_drafts; ++j)
                require(ids[j] == continued[j] && std::abs(probabilities[j] - confidence[j]) < 1e-4f,
                        "cached ring diverged from replay");
        }
    }
    {
        Client::Request request{client};
        prompt.front() = 1;
        client.begin(prompt, 61, 4096, max_drafts, stop);
        require(!client.active(), "edited prefix reused old taps");
    }
    require(cosine > 0.98 && same >= 5, "HIP/SYCL parity failed");
    std::puts("draft_worker_parity: ok");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "draft_worker_parity: %s\n", e.what());
    return 1;
}
