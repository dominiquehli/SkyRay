#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>
#include "skyline.h"
#include "sdix/compare.h"

template<int D, class T> class Index;

namespace sdi {

// This is the ordinary linear SDI window. Keep four adjacent score triples
// together so the original max/min/sum tests can reject four rows at a time.
template<int D, class T>
class Window {
public:
  void clear() {
    size_ = 0;
    rows_.clear();
  }

  [[nodiscard]] size_t size() const { return size_; }

  void add(const T *p, const Score<> &s) {
    if constexpr (D <= 3) {
      rows_.push_back(p);
    } else {
      const auto i = size_ % 4;
      if (!i) rows_.emplace_back();
      auto &b = rows_.back();
      b.min[i] = s.min;
      b.max[i] = s.max;
      b.sum[i] = s.sum;
      b.values[i] = p;
    }
    ++size_;
  }

  bool dominates(const T *q, const Score<> &s, [[maybe_unused]] size_t &tests) const {
    if constexpr (D <= 3) {
      for (const auto *p : rows_) {
#ifndef SKYRAY_TIMING
        ++tests;
#endif
        if (no_worse<D>(p, q)) return true;
      }
    } else {
      size_t remaining = size_;
      for (const auto &b : rows_) {
#if defined(__AVX__)
        const auto min = _mm256_cmp_pd(_mm256_load_pd(b.min), _mm256_set1_pd(s.min), _CMP_GT_OQ);
        const auto max = _mm256_cmp_pd(_mm256_load_pd(b.max), _mm256_set1_pd(s.max), _CMP_GT_OQ);
        const auto sum = _mm256_cmp_pd(_mm256_load_pd(b.sum), _mm256_set1_pd(s.sum), _CMP_GT_OQ);
        const int skip = _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(min, max), sum));
        if (skip != 15) {
          for (size_t i = 0; i < 4 && i < remaining; ++i) {
            if (skip & (1 << i)) continue;
#ifndef SKYRAY_TIMING
            ++tests;
#endif
            if (no_worse<D>(b.values[i], q)) return true;
          }
        }
#else
        for (size_t i = 0; i < 4 && i < remaining; ++i) {
          if (b.min[i] > s.min || b.max[i] > s.max || b.sum[i] > s.sum) continue;
#ifndef SKYRAY_TIMING
          ++tests;
#endif
          if (no_worse<D>(b.values[i], q)) return true;
        }
#endif
        remaining -= std::min<size_t>(4, remaining);
      }
    }
    return false;
  }

private:
  struct alignas(32) Block {
    double min[4]{}, max[4]{}, sum[4]{};
    const T *values[4]{};
  };
  size_t size_ = 0;
  std::vector<std::conditional_t<(D <= 3), const T *, Block>> rows_;
};

template<int D, class T, class Flag>
class Scan {
public:
  explicit Scan(const Index<D, T> &index): index_(index) {}

  bool prepare() {
    N_ = index_.size();
    if (!N_) return false;
    // In one generation a row holds a visit count in [1,D], then a
    // decision. Stale counts and decisions both read as unseen.
    constexpr uint32_t step = uint32_t(D) + 2;
    if (states_.size() != N_ || epoch_ > std::numeric_limits<uint32_t>::max() - 2ULL * step) {
      if (states_.size() != N_) Flags<Flag>(N_).swap(states_);
      for (auto &flag : states_) store(flag, 0);
      epoch_ = 0;
    }
    epoch_ += step;
    for (auto &column : columns_) {
      column.offset = 0;
      column.window.clear();
    }
    locate_stopline_();
    return true;
  }

  [[nodiscard]] size_t size(int d) const { return columns_[d].window.size(); }

  // Serial SDI switches dimensions after a productive run. In OpenMP
  // a worker owns the entire column, including its window and output.
  bool advance(int d, Skyline<D, T> &output) {
    const auto *entries = index_[d];
    auto &column = columns_[d];
    auto &i = column.offset;
    const auto limit = index_.tuples[stopline_].value[d];
    while (i < N_) {
      const auto value = entries[i].value;
      const auto before = column.window.size();
      do {
        const auto start = i++;
        const auto *p = entries[start].tuple->value;
        // The build already sorts ties lexicographically. Strict dominators
        // precede their victims, and exact duplicates form one contiguous run.
        while (i < N_ && entries[i].value == value &&
               std::equal(p, p + D, entries[i].tuple->value)) ++i;
        const auto id = entries[start].tuple->id;
        const auto status = load(states_[id]);
        if (status == rejected_()) continue;
        Score<> s;
        if constexpr (D > 3) s = score<D>(p);
        if (status != accepted_()) {
          if (column.window.dominates(p, s, output.DT)) {
            for (size_t j = start; j < i; ++j) store(states_[entries[j].tuple->id], rejected_());
            continue;
          }
          for (size_t j = start; j < i; ++j) {
            const auto row = entries[j].tuple->id;
            if (publish_(row)) output.push_back(row);
          }
        }
        column.window.add(p, s);
      } while (i < N_ && entries[i].value == value);
      if (value == limit) return false;
      if (column.window.size() != before) return true;
    }
    return false;
  }

private:
  struct alignas(64) Column {
    Window<D, T> window;
    size_t offset = 0;
  };

  const Index<D, T> &index_;
  size_t N_ = 0, stopline_ = 0;
  uint32_t epoch_ = 0;
  Flags<Flag> states_;
  std::array<Column, D> columns_;

  uint32_t accepted_() const { return epoch_ + D + 1; }
  uint32_t rejected_() const { return epoch_ + D + 2; }

  bool publish_(size_t id) {
    if constexpr (std::is_same_v<Flag, uint32_t>) {
      states_[id] = accepted_();
      return true;
    } else {
      // A winner is inserted into every applicable window, but exactly
      // one worker emits each original ID. No payload depends on this flag.
      return states_[id].exchange(accepted_(), std::memory_order_relaxed) != accepted_();
    }
  }

  void locate_stopline_() {
    // At depth r the counters describe the first r+1 positions of each
    // column. The first complete row minimizes the maximum physical rank.
    for (size_t rank = 0; rank < N_; ++rank) {
      for (int d = 0; d < D; ++d) {
        const auto id = index_[d][rank].tuple - index_.tuples.data();
        auto &flag = states_[id];
        const auto count = std::max(load(flag), epoch_) + 1;
        store(flag, count);
        if (count == epoch_ + D) {
          stopline_ = id;
          return;
        }
      }
    }
  }
};

} // namespace sdi
