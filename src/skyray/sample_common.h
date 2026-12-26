#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <tuple>
#include <vector>
#include <cuda_runtime.h>
#include "device.h"
#include "observation.h"
#include "encoding.h"
#include "rt.h"

namespace sample_detail {
using Clock = std::chrono::steady_clock;
using sample::Triple;
using skyray::Point;

constexpr size_t bytes_launch = sizeof(uint64_t) + 2 * sizeof(void *);

inline double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline void check(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

struct Usage {
  const skyray::TriangleIndex &engine;
  size_t live = 0, peak = 0, combined = 0;
};

class Buffer {
public:
  explicit Buffer(Usage &usage) : usage_(usage) {}
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { clear(); }

  void resize(size_t bytes) {
    if (bytes == size_) return;
    clear();
    if (!bytes) return;
    check(cudaMalloc(&ptr_, bytes));
    size_ = bytes;
#ifndef SKYRAY_TIMING
    usage_.live += size_;
    usage_.peak = std::max(usage_.peak, usage_.live);
    usage_.combined = std::max(usage_.combined, usage_.live + usage_.engine.bytes_live());
#endif
  }

  void clear() {
    if (ptr_) cudaFree(ptr_);
#ifndef SKYRAY_TIMING
    usage_.live -= size_;
#endif
    size_ = 0;
    ptr_ = nullptr;
  }

  template<class T> T *as() const { return static_cast<T *>(ptr_); }
  size_t size() const { return size_; }

private:
  Usage &usage_;
  void *ptr_ = nullptr;
  size_t size_ = 0;
};

#ifdef SKYRAY_TIMING
class Timer {
public:
  explicit Timer(cudaStream_t stream) : stream_(stream) {}
  template<class F> void measure(F fn) { fn(); }
  template<class F> void readback(F fn) {
    fn();
    check(cudaStreamSynchronize(stream_));
  }

private:
  cudaStream_t stream_;
};
#else
class Timer {
public:
  explicit Timer(cudaStream_t stream) : stream_(stream) {
    check(cudaEventCreate(&start_));
    try {
      check(cudaEventCreate(&end_));
    } catch (...) {
      cudaEventDestroy(start_);
      throw;
    }
  }

  template<class F> double readback(F fn) { return measure(fn); }

  ~Timer() {
    cudaEventDestroy(end_);
    cudaEventDestroy(start_);
  }

  template<class F> double measure(F fn) {
    check(cudaEventRecord(start_, stream_));
    fn();
    check(cudaEventRecord(end_, stream_));
    check(cudaEventSynchronize(end_));
    float time_elapsed = 0;
    check(cudaEventElapsedTime(&time_elapsed, start_, end_));
    return time_elapsed;
  }

private:
  cudaStream_t stream_;
  cudaEvent_t start_, end_;
};

#endif

inline std::vector<unsigned int> sample_ids(unsigned int n, unsigned int m, uint64_t seed) {
  // Floyd's algorithm samples a uniform subset with O(m) auxiliary storage.
  // Sample size is bounded by 16,384. A flat table avoids one allocation
  // per draw. n is outside [0,n) and serves as the empty slot marker.
  if (m > n || m > 16384) throw std::invalid_argument("Invalid sample shape");
  std::vector<unsigned int> ids;
  ids.reserve(m);
  size_t capacity = 1;
  while (capacity < 2 * size_t(m)) {
    capacity *= 2;
  }
  std::vector<unsigned int> used(capacity, n);
  auto insert = [&](unsigned int id) {
    size_t i = id & (capacity - 1);
    while (used[i] != n) {
      if (used[i] == id) return false;
      i = (i + 1) & (capacity - 1);
    }
    used[i] = id;
    return true;
  };
  std::mt19937_64 rng(seed);
  for (unsigned int j = n - m; j < n; ++j) {
    auto pick = std::uniform_int_distribution<unsigned int>(0, j)(rng);
    if (!insert(pick)) {
      pick = j;
      insert(j);
    }
    ids.push_back(pick);
  }
  return ids;
}

// Sweep the sample in lexicographic order. The Fenwick tree stores the least
// z seen at or below each y rank, excluding the current group of equal rows.
template<class T>
std::vector<size_t> sample_skyline(const std::vector<std::array<T, 3>> &points) {
  std::vector<T> ys;
  ys.reserve(points.size());
  for (const auto &p : points) {
    for (T value : p) {
      if (!std::isfinite(value)) throw std::invalid_argument("Skyline requires finite coordinates");
    }
    ys.push_back(p[1]);
  }
  std::sort(ys.begin(), ys.end());
  ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
  std::vector<size_t> ids(points.size());
  std::iota(ids.begin(), ids.end(), size_t{0});
  std::sort(ids.begin(), ids.end(), [&](size_t i, size_t j) { return points[i] < points[j]; });

  std::vector<T> tree(ys.size() + 1, std::numeric_limits<T>::infinity());
  std::vector<size_t> result;
  for (size_t i = 0; i < ids.size();) {
    const auto &p = points[ids[i]];
    size_t j = i + 1;
    while (j < ids.size() && points[ids[j]] == p) ++j;
    const size_t rank = std::lower_bound(ys.begin(), ys.end(), p[1]) - ys.begin() + 1;
    T best = std::numeric_limits<T>::infinity();
    for (size_t k = rank; k; k -= k & -k) {
      best = std::min(best, tree[k]);
    }
    if (best > p[2]) result.insert(result.end(), ids.begin() + i, ids.begin() + j);
    for (size_t k = rank; k < tree.size(); k += k & -k) {
      tree[k] = std::min(tree[k], p[2]);
    }
    i = j;
  }
  // Consumers map these positions through the original draw order.
  std::sort(result.begin(), result.end());
  return result;
}

template<class T>
struct Tables {
  using Point = std::array<T, 3>;
  std::vector<T> xs, ys;
  std::vector<Point> keys;
  skyray::Geometry geometry;
  double time_rank = 0, time_geometry = 0;

  Tables(const std::vector<Point> &skyline, bool triangles) {
#ifndef SKYRAY_TIMING
    auto start = Clock::now();
#endif
    if (!triangles) {
      keys = skyline;
      std::sort(keys.begin(), keys.end(),
                [](const Point &a, const Point &b) { return std::tie(a[2], a[0], a[1]) < std::tie(b[2], b[0], b[1]); });
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
#ifndef SKYRAY_TIMING
      time_rank = elapsed(start);
#endif
      return;
    }
    auto ranks = skyray::rank_points(skyline);
    xs.resize(ranks.kx);
    ys.resize(ranks.ky);
    keys.resize(ranks.distinct.size());
    for (size_t i = 0; i < skyline.size(); ++i) {
      const auto &p = skyline[i];
      auto group = ranks.group[i];
      const auto &r = ranks.distinct[group];
      xs[r.x - 1] = p[0];
      ys[r.y - 1] = p[1];
      keys[group] = p; // Group order is lexicographic (z,x,y).
    }
#ifndef SKYRAY_TIMING
    time_rank = elapsed(start);
    start = Clock::now();
#endif
    geometry = skyray::encode(ranks);
#ifndef SKYRAY_TIMING
    time_geometry = elapsed(start);
#endif
  }
};

} // namespace sample_detail
