// CPU-only check for the expert mapping published after a SYCL prompt.
#include "strata/prefill/reclaim.hpp"

#include <cstdio>

int main() {
    using strata::prefill::promote_prompt_experts;
    using Slots = std::vector<std::pair<int32_t, int32_t>>;
    // Three layers of six experts. The first was read by HIP. The highest
    // count on the second layer belongs to an expert outside the loan.
    const std::vector<int32_t> resident = {
        -1, -1, 10, -1, -1, -1,
        -1, 11, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1,
    };
    const std::vector<int32_t> hits = {
        0,  0, 0, 0, 0, 0,
        8, 99, 1, 8, 7, 9,
        1,  0, 9, 2, 8, 3,
    };
    Slots lent{{0, 4}, {1, 5}, {6, 6}, {8, 7}, {12, 8}, {13, 9}};
    const int changes = promote_prompt_experts(lent, resident, hits, 6);
    std::sort(lent.begin(), lent.end());
    // Preserve layer 0 and the old expert on a tie in layer 1. Both slots
    // in layer 2 should change even though layer 1 had more candidates.
    const Slots expected{{0, 4}, {1, 5}, {6, 6}, {11, 7}, {14, 9}, {16, 8}};
    if (changes != 3 || lent != expected) {
        std::fprintf(stderr, "wrong layer, duplicate expert or incorrect refill order\n");
        return 1;
    }
    if (promote_prompt_experts(lent, resident, hits, 6) != 0) return 1;
    lent.clear();
    return promote_prompt_experts(lent, resident, hits, 6) == 0 ? 0 : 1;
}
