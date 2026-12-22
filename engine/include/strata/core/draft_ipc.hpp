// Linux, same host and uid. One seqpacket connection and sealed-size tap buffer per request.
// Only the sender writes the buffer, and only after the previous packet has been acknowledged.
#pragma once

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace strata::draft_ipc {
constexpr int hidden = 2048, vocab = 248320, window = 2048, batch = 64, max_drafts = 7;
constexpr std::array<int, 5> layers{19, 23, 27, 31, 35};
constexpr size_t width = layers.size() * hidden;
constexpr size_t row_bytes = width * sizeof(float);
constexpr size_t capacity = batch * row_bytes;
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Require the same three local files including revision, not just matching dimensions.
struct FileId {
    uint64_t device, inode, bytes;
    int64_t seconds, nanos;
};
inline FileId identify(const std::string& path) {
    struct stat st{};
    if (stat(path.c_str(), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0)
        throw std::runtime_error("cannot identify " + path);
    return {st.st_dev, st.st_ino, uint64_t(st.st_size), st.st_ctim.tv_sec, st.st_ctim.tv_nsec};
}
struct Identity {
    uint32_t magic = 0x32464453, version = 2;
    FileId model{}, pack{}, tokens{};
};
inline Identity identify(const std::string& model, const std::string& pack, const std::string& tokens) {
    Identity id;
    id.model = identify(model);
    id.pack = identify(pack);
    id.tokens = identify(tokens);
    return id;
}
struct Sequence {
    uint64_t generation = 0, request = 0, round = 0;
};
struct Hello {
    Identity identity;
    Sequence seq;
    int32_t start = 0, limit = 0;
    // Only resume a confirmed prefix of the exact last KV ring. A restarted worker asks for the full tail.
    Sequence previous{};
    int32_t resume = 0;
};
struct Command {
    Sequence seq;
    int32_t pos = 0, count = 0, anchor = -1, drafts = 0;
};
struct Reply {
    Sequence seq;
    int32_t next = 0, count = 0;
    int32_t tokens[max_drafts]{};
    float probabilities[max_drafts]{};
    double upload_ms = 0, ingest_ms = 0, draft_ms = 0;
};
static_assert(sizeof(Hello) == 192 && sizeof(Command) == 40 && sizeof(Reply) == 112);
inline bool valid(const Reply& r, const Sequence& seq, int next, int drafts) {
    if (std::memcmp(&seq, &r.seq, sizeof(seq)) || r.next != next || r.count != drafts ||
        drafts < 0 || drafts > max_drafts) return false;
    for (int i = 0; i < drafts; ++i) {
        float p = r.probabilities[i];
        if (r.tokens[i] < 0 || r.tokens[i] >= vocab || !std::isfinite(p) || p < 0 || p > 1) return false;
    }
    return true;
}
inline sockaddr_un address(const std::string& path) {
    sockaddr_un a{};
    if (path.empty() || path.size() >= sizeof(a.sun_path)) throw std::runtime_error("bad worker socket path");
    a.sun_family = AF_UNIX;
    std::memcpy(a.sun_path, path.c_str(), path.size() + 1);
    return a;
}
inline bool local_peer(int fd) {
    ucred cred{};
    socklen_t size = sizeof(cred);
    return getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &size) == 0 && cred.uid == geteuid();
}
struct Fd {
    int value;
    explicit Fd(int fd = -1) : value(fd) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() { reset(); }
    void reset(int fd = -1) {
        if (value >= 0) close(value);
        value = fd;
    }
};
struct Mapping {
    float* rows = nullptr;
    const size_t bytes;
    explicit Mapping(size_t size = capacity) : bytes(size) {}
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() { reset(); }
    void reset() {
        if (rows) munmap(rows, bytes);
        rows = nullptr;
    }
    bool map(int fd, int prot) {
        reset();
        void* ptr = mmap(nullptr, bytes, prot, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) return false;
        rows = static_cast<float*>(ptr);
        return true;
    }
};
constexpr int required_seals = F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;
template<class Header>
inline bool send_buffer(int socket, Header hello, Mapping& mapping, const char* name) {
    Fd fd(memfd_create(name, MFD_CLOEXEC | MFD_ALLOW_SEALING));
    if (fd.value < 0 || ftruncate(fd.value, mapping.bytes) ||
        fcntl(fd.value, F_ADD_SEALS, required_seals) || !mapping.map(fd.value, PROT_READ | PROT_WRITE))
        return false;
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    iovec vec{&hello, sizeof(hello)};
    msghdr msg{};
    msg.msg_iov = &vec;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    auto* c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(c), &fd.value, sizeof(int));
    return sendmsg(socket, &msg, MSG_NOSIGNAL) == sizeof(hello);
}
template<class Header>
inline bool accept_buffer(int socket, Header& hello, Mapping& mapping) {
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    iovec vec{&hello, sizeof(hello)};
    msghdr msg{};
    msg.msg_iov = &vec;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    auto n = recvmsg(socket, &msg, MSG_CMSG_CLOEXEC);
    if (n < 0) return false;
    auto* c = CMSG_FIRSTHDR(&msg);
    if (!c || c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) return false;
    auto* fds = reinterpret_cast<int*>(CMSG_DATA(c));
    size_t count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
    if (!count) return false;
    Fd fd(fds[0]);
    for (size_t i = 1; i < count; ++i) close(fds[i]);
    struct stat st{};
    return count == 1 && n == sizeof(hello) && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) &&
           fcntl(fd.value, F_GET_SEALS) == required_seals && !fstat(fd.value, &st) &&
           size_t(st.st_size) == mapping.bytes && mapping.map(fd.value, PROT_READ);
}
inline bool send_hello(int socket, Hello hello, Mapping& mapping) {
    return send_buffer(socket, hello, mapping, "strata-dflash2");
}
inline bool accept_hello(int socket, Hello& hello, Mapping& mapping) {
    return accept_buffer(socket, hello, mapping);
}
}  // namespace strata::draft_ipc
