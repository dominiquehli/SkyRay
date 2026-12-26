#pragma once
// Independent, exact 3D minimization skyline oracle; C++17.
// Input index is tuple ID. Finite coordinates only. All duplicate IDs retained.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace reference3d {

struct ReferenceTiming {
    double time_preprocessing = 0;
    double time_sweep = 0;
};

template<class T = double>
inline std::vector<std::size_t> skyline_timed(const std::vector<std::array<T, 3>>& points, ReferenceTiming* timing) {
    using Clock = std::chrono::steady_clock;
    const auto start = timing ? Clock::now() : Clock::time_point{};
    const std::size_t n = points.size();
    std::vector<T> ys;
    ys.reserve(n);
    for (const auto& p : points) {
        for (T v : p) if (!std::isfinite(v))
            throw std::invalid_argument("Skyline requires finite coordinates");
        ys.push_back(p[1]);
    }
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    std::vector<std::size_t> ids(n);
    std::iota(ids.begin(), ids.end(), std::size_t{0});
    std::sort(ids.begin(), ids.end(), [&](std::size_t a, std::size_t b) {
        return points[a] < points[b];
    });
    // Fenwick prefix minima over y rank, populated in lexicographic (x,y,z) order.
    std::vector<T> tree(ys.size() + 1, std::numeric_limits<T>::infinity());
    auto lowbit = [](std::size_t i) { return i & (~i + 1); };
    auto query = [&](std::size_t i) {
        T best = std::numeric_limits<T>::infinity();
        for (; i > 0; i -= lowbit(i)) best = std::min(best, tree[i]);
        return best;
    };
    auto update = [&](std::size_t i, T z) {
        for (; i < tree.size(); i += lowbit(i)) tree[i] = std::min(tree[i], z);
    };
    std::vector<std::size_t> result;
    const auto prepared = timing ? Clock::now() : Clock::time_point{};
    for (std::size_t i = 0; i < n;) {
        std::size_t j = i + 1;
        const auto& p = points[ids[i]];
        while (j < n && points[ids[j]] == p) ++j;
        const auto rank = std::size_t(std::lower_bound(ys.begin(), ys.end(), p[1]) - ys.begin()) + 1;
        // Prior distinct lexicographic keys have x <= p.x. A prefix-minimum z
        // at y <= p.y establishes strict dominance (same-key duplicates excluded).
        if (query(rank) > p[2]) result.insert(result.end(), ids.begin() + i, ids.begin() + j);
        update(rank, p[2]);
        i = j;
    }
    std::sort(result.begin(), result.end());
    if (timing) {
        timing->time_preprocessing = std::chrono::duration<double, std::milli>(prepared - start).count();
        timing->time_sweep = std::chrono::duration<double, std::milli>(Clock::now() - prepared).count();
    }
    return result;
}

template<class T = double>
inline std::vector<std::size_t> skyline(const std::vector<std::array<T, 3>>& points) {
    return skyline_timed(points, nullptr);
}
} // namespace reference3d
