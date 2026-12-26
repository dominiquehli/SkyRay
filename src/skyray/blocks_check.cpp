#ifndef SKYRAY_TIMING
#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>
#include "blocks.h"
#include "direct_geometry.h"

namespace fusion {
namespace {
template<class T>
std::vector<T> download(const T *p, size_t count) {
  std::vector<T> result(count);
  check(cudaMemcpy(result.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
  return result;
}

void require(bool ok) {
  if (!ok) throw std::runtime_error("Tile audit mismatch");
}
} // namespace

// Diagnostic calls only. Independently reconstruct the expected hit set for
// every envelope, and verify all prefix words, including the final partial word.
void Blocks::check_tiles_(const float *rows, std::map<std::string, double> &m) {
  const size_t values = size_t(n_) * width_;
  const auto data = download(rows, values);
  const auto bins = download(bins_.as<unsigned char>(), values);
  const auto queries = download(queries_.as<Id>(), n_);
  const auto keys = download(keys_.as<Id>(), n_);
  const auto mask = download(hits_.as<Id>(), hits_.size() / sizeof(Id));
  const auto rays = download(rays_.as<skyray::Ray>(), slots_);
  const Id words = (n_ + 31) / 32, stride = (tiles_ + 31) / 32;
  std::vector<Id> thresholds(32 * size_t(width_));
  for (Id d = 0; d < width_; ++d) {
    std::array<Id, 1024> samples;
    for (size_t t = 0; t < samples.size(); ++t) {
      samples[t] = comparison_key(data[(t * n_ / 1024) * width_ + d]);
    }
    std::sort(samples.begin(), samples.end());
    for (Id b = 0; b < 32; ++b) thresholds[32 * d + b] = samples[32 * b + 31];
  }
  for (size_t i = 0; i < values; ++i) {
    const Id b = bins[i], d = i % width_;
    const Id v = comparison_key(data[i]);
    require(b < 32 && (!b || v > thresholds[d * 32 + b - 1]) && (b == 31 || v <= thresholds[d * 32 + b]));
  }
  using Triple = std::array<Id, 3>;
  std::vector<Triple> low(size_t(tiles_) * projections_, Triple{32,32,32}), high(slots_);
  std::vector<Id> band(slots_, projections_), used(n_);
  auto value = [&](Id id, Id d) { return bins[size_t(id) * width_ + d % width_]; };
  for (Id i = 0; i < n_; ++i) {
    const Id j = keys[i] >> 15, id = queries[i], slot = i / bundle_ + j;
    require(id < n_ && j < projections_ && !used[id]++);
    require(band[slot] == projections_ || band[slot] == j);
    band[slot] = j;
    for (Id k = 0; k < 3; ++k) high[slot][k] = std::max<Id>(high[slot][k], value(id, 3 * j + k));
  }
  for (Id j = 0; j < projections_; ++j) {
    const auto order = download(order_.as<Id>() + size_t(j) * n_, n_);
    std::fill(used.begin(), used.end(), 0);
    for (Id i = 0; i < n_; ++i) {
      const Id id = order[i];
      require(id < n_ && !used[id]++);
      auto &p = low[j * tiles_ + i / 1024];
      for (Id k = 0; k < 3; ++k) p[k] = std::min<Id>(p[k], value(id, 3 * j + k));
    }
    for (Id d = 0; d < width_; ++d) {
      const auto prefixes = download(masks_.as<Id>() + (size_t(j) * width_ + d) * 32 * words, 32 * words);
      for (Id w = 0; w < words; ++w) {
        Id exact[32]{}, accumulated = 0;
        for (Id i = w * 32; i < std::min(n_, (w + 1) * 32); ++i) {
          exact[value(order[i], d)] |= 1u << (i % 32);
        }
        for (Id b = 0; b < 32; ++b) {
          accumulated |= exact[b];
          require(prefixes[b * words + w] == accumulated);
        }
      }
    }
  }
  size_t hits = 0, active = 0;
  for (Id i = 0; i < slots_; ++i) {
    const auto &q = high[i];
    if (band[i] != projections_) {
      ++active;
      require(rays[i].x == 128 * band[i] + q[0] && rays[i].y == q[1] && rays[i].tmax == q[2] + 1.25f);
    } else {
      require(rays[i].tmax == 0);
    }
    for (Id t = 0; t < stride * 32; ++t) {
      bool eligible = false;
      if (band[i] < projections_ && t < tiles_) {
        const auto &p = low[band[i] * tiles_ + t];
        eligible = p[0] <= q[0] && p[1] <= q[1] && p[2] <= q[2];
      }
      require(bool(mask[size_t(i) * stride + t / 32] & (1u << (t % 32))) == eligible);
      hits += eligible;
    }
  }
  require(active == active_);
  m["tiles_checked"] = 1;
  m["tile_hits"] = hits;
  m["tile_pairs"] = active * tiles_;
}
} // namespace fusion
#endif
