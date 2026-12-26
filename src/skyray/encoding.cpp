#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include "encoding.h"

namespace skyray {

template<class T>
Ranks rank_points(const std::vector<std::array<T, 3>> &points) {
  for (const auto &p : points) {
    for (T value : p) {
      if (!std::isfinite(value)) throw std::invalid_argument("Non-finite coordinate");
    }
  }
  std::vector<size_t> ids(points.size());
  std::iota(ids.begin(), ids.end(), size_t{0});
  auto key = [&](size_t i) { return std::tie(points[i][2], points[i][0], points[i][1]); };
  std::sort(ids.begin(), ids.end(), [&](size_t i, size_t j) { return key(i) < key(j); });
  Ranks ranks;
  ranks.group.resize(ids.size());
  std::vector<size_t> representatives;
  for (auto id : ids) {
    if (representatives.empty() || points[id] != points[representatives.back()]) {
      if (representatives.size() == max_distinct) throw std::length_error("Distinct rank limit exceeded");
      representatives.push_back(id);
    }
    ranks.group[id] = static_cast<unsigned int>(representatives.size() - 1);
  }
  ranks.distinct.resize(representatives.size());
  for (unsigned int i = 0; i < ranks.distinct.size(); ++i) {
    ranks.distinct[i].r = i + 1;
  }
  for (int d = 0; d < 2; ++d) {
    std::sort(representatives.begin(), representatives.end(),
              [&](size_t i, size_t j) { return points[i][d] < points[j][d]; });
    unsigned int rank = 0;
    T previous = 0;
    for (auto id : representatives) {
      const T value = points[id][d];
      if (!rank || previous != value) ++rank;
      previous = value;
      auto &p = ranks.distinct[ranks.group[id]];
      (d == 0 ? p.x : p.y) = rank;
    }
    (d == 0 ? ranks.kx : ranks.ky) = rank;
  }
  return ranks;
}

template Ranks rank_points(const std::vector<std::array<float, 3>> &);
template Ranks rank_points(const std::vector<std::array<double, 3>> &);

Geometry encode(const Ranks &ranks) {
  Geometry geometry;
  geometry.vertices.reserve(6 * ranks.distinct.size());
  geometry.rays.reserve(ranks.distinct.size());
  const float right = static_cast<float>(ranks.kx + 1);
  const float top = static_cast<float>(ranks.ky + 1);
  for (const auto &rank : ranks.distinct) {
    const float x = static_cast<float>(rank.x);
    const float y = static_cast<float>(rank.y);
    const float z = static_cast<float>(rank.r);
    const Vertex a{x, y, z}, b{right, y, z}, c{right, top, z}, d{x, top, z};
    geometry.vertices.insert(geometry.vertices.end(), {a, b, c, a, c, d});
    geometry.rays.push_back({x + 0.5f, y + 0.5f, z - 0.5f});
  }
  return geometry;
}

Indices<> gather(const Ranks &ranks, const std::vector<unsigned char> &flags) {
  if (flags.size() != ranks.distinct.size()) throw std::invalid_argument("Ray count mismatch");
  Indices<> ids;
  for (size_t id = 0; id < ranks.group.size(); ++id) {
    if (flags[ranks.group[id]]) ids.push_back(id);
  }
  return ids;
}

} // namespace skyray
