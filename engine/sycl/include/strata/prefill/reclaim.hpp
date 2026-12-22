#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::prefill {

// lend() records displaced (flat expert id, slot) pairs in layer order. A
// native GGUF slot can take any expert from its own layer. Keep the old
// occupant on a tie, including layers whose routing ran on another device.
inline int promote_prompt_experts(std::vector<std::pair<int32_t, int32_t>>& lent,
                                  const std::vector<int32_t>& resident,
                                  const std::vector<int32_t>& hits, int32_t experts) {
    int promoted = 0;
    std::vector<int32_t> candidates;
    std::vector<bool> displaced(experts);
    for (auto begin = lent.begin(); begin != lent.end();) {
        const int32_t base = begin->first / experts * experts;
        auto end = begin;
        std::fill(displaced.begin(), displaced.end(), false);
        while (end != lent.end() && end->first < base + experts) {
            displaced[end->first - base] = true;
            ++end;
        }
        candidates.clear();
        for (int32_t i = base; i < base + experts; ++i) {
            if (resident[i] < 0 && !displaced[i - base] && hits[i] > 0) candidates.push_back(i);
        }
        if (!candidates.empty()) {
            std::stable_sort(candidates.begin(), candidates.end(),
                             [&](int32_t a, int32_t b) { return hits[a] > hits[b]; });
            std::stable_sort(begin, end, [&](const auto& a, const auto& b) { return hits[a.first] < hits[b.first]; });
            auto victim = begin;
            for (int32_t i : candidates) {
                if (victim == end || hits[i] <= hits[victim->first]) break;
                victim->first = i;
                ++victim;
                ++promoted;
            }
        }
        begin = end;
    }
    return promoted;
}

}  // namespace strata::prefill
