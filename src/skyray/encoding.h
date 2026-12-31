#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "geometry.h"
#include "skyline.h"

namespace skyray {

using Point = std::array<double, 3>;
// At 2^23 binary32 spacing reaches 1. Every rank must still admit an exact +0.5 ray offset.
constexpr unsigned int max_distinct = (1u << 23) - 1;

struct Rank {
  unsigned int x, y, r;
};

struct Ranks {
  unsigned int kx = 0, ky = 0;
  std::vector<Rank> distinct;
  std::vector<unsigned int> group;
};

struct Geometry {
  std::vector<Vertex> vertices;
  std::vector<Ray> rays;
};

template<class T = double>
Ranks rank_points(const std::vector<std::array<T, 3>> &points);
Geometry encode(const Ranks &ranks);
Indices<> gather(const Ranks &ranks, const std::vector<unsigned char> &flags);

} // namespace skyray
