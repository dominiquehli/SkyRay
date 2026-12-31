/*-
 * Copyright (c) Dominique H. Li
 * All rights reserved.
 *
 * Redistribution and use in source and program forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in program form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "skyline.h"
#include "sdix/compare.h"
#include "sdix/subtree.h"
#include "sdix/tuple.h"

template<int D, class T> class Index;

namespace subset {

// Each query owns all mutable state. A dimension has one writer, even in
// the parallel search. Only the per-row status is shared across dimensions.
template<int D, class T, class Flag>
class Search {
public:
  explicit Search(const Index<D, T> &index)
      : index_(index), N_(index.size()), scores_(N_), flags_(N_), subspaces_(N_) {}

  template<class Each>
  bool prepare(Each each) {
    if (!N_) return false;
    if (N_ > std::numeric_limits<uint32_t>::max()) throw std::length_error("Too many SDI-Subset rows");
    for (auto &flag : flags_) sdi::store(flag, 0);
    mark_duplicates_();
    if (!superpose_(each)) return false;
    locate_stopline_();
    return true;
  }

  [[nodiscard]] size_t size(int d) const {
    return columns_[d].trie.size();
  }

  // Consume one equal-coordinate run at a time. Entry's lexicographic
  // tie break puts every possible strict dominator before its target.
  bool advance(int d) {
    auto &column = columns_[d];
    const auto *entries = index_[d];
    const T limit = index_.tuples[stopline_].value[d];
    while (column.offset < N_) {
      const auto value = entries[column.offset].value;
      const auto before = column.trie.size();
      do {
        const auto *tuple = entries[column.offset++].tuple;
        const auto id = tuple->id;
        const int status = sdi::load(flags_[id]);
        if (status & (SKYLINE_FLAG_PRUNED | SKYLINE_FLAG_TESTED)) continue;
        if (!(status & SKYLINE_FLAG_SKYLINE)) {
          if (dominated_(column, *tuple)) {
            sdi::store(flags_[id], SKYLINE_FLAG_PRUNED);
            continue;
          }
          sdi::store(flags_[id], SKYLINE_FLAG_SKYLINE);
        }
        column.trie.add(subspaces_[id], static_cast<uint32_t>(id));
      } while (column.offset < N_ && entries[column.offset].value == value);
      if (value == limit) return false;
      if (column.trie.size() != before) return true;
    }
    return false;
  }

  Skyline<D, T> result() {
    Skyline<D, T> skyline;
#ifndef SKYRAY_TIMING
    skyline.DT = tests_;
    for (const auto &column : columns_) skyline.DT += column.tests;
#endif
    for (const auto &[id, representative] : duplicates_) {
      if (sdi::load(flags_[representative]) & SKYLINE_FLAG_SKYLINE) sdi::store(flags_[id], SKYLINE_FLAG_SKYLINE);
    }
    for (size_t i = 0; i < N_; ++i) {
      if (sdi::load(flags_[i]) & SKYLINE_FLAG_SKYLINE) skyline.push_back(i);
    }
    return skyline;
  }

private:
  struct alignas(64) Column {
    Trie<D> trie;
    size_t offset = 0;
#ifndef SKYRAY_TIMING
    size_t tests = 0;
#endif
  };

  using Subspace = typename Trie<D>::Subspace;
  const Index<D, T> &index_;
  size_t N_, stopline_ = 0;
#ifndef SKYRAY_TIMING
  size_t tests_ = 0;
#endif
  // Low dimensions need the pivot sum but never use extrema for filtering.
  std::vector<std::conditional_t<(D > 3), Score<>, double>> scores_;
  Flags<Flag> flags_;
  std::vector<Subspace> subspaces_;
  std::vector<std::pair<uint32_t, uint32_t>> duplicates_;
  std::array<Column, D> columns_;

  // Every column already has lexicographic ties. Identical rows form runs,
  // so finding representatives needs no separate ordering by score.
  void mark_duplicates_() {
    const auto *entries = index_[0];
    for (size_t i = 1; i < N_; ++i) {
      if (entries[i].value != entries[i - 1].value) continue;
      const auto *first = entries[i - 1].tuple;
      while (i < N_ && entries[i].value == entries[i - 1].value &&
             std::equal(first->value, first->value + D, entries[i].tuple->value)) {
        const auto id = entries[i].tuple->id;
        duplicates_.emplace_back(id, first->id);
        sdi::store(flags_[id], SKYLINE_FLAG_TESTED);
        ++i;
      }
    }
  }

  static constexpr size_t block_size_ = 4096;
  using Histogram = std::array<size_t, D + 1>;

  struct alignas(64) Block {
    Histogram counts{};
    size_t size = 0;
    uint32_t best = 0;
  };

  double sum_(uint32_t id) const {
    if constexpr (D > 3) return scores_[id].sum;
    else return scores_[id];
  }

  bool less_(uint32_t a, uint32_t b) const {
    if (sum_(a) != sum_(b)) return sum_(a) < sum_(b);
    const auto *p = index_.tuples[a].value;
    const auto *q = index_.tuples[b].value;
    return std::lexicographical_compare(p, p + D, q, q + D);
  }

  template<class Each>
  bool superpose_(Each each) {
    std::vector<uint32_t> order(N_);
    std::vector<Block> blocks((N_ + block_size_ - 1) / block_size_);
    Histogram previous{};
    size_t live = N_;
    uint32_t pivot = 0;
    bool initial = true;
    while (live) {
      const auto count = (live + block_size_ - 1) / block_size_;
      const auto *base = initial ? nullptr : index_.tuples[pivot].value;
      const auto pivot_bits = initial ? 0 : subspaces_[pivot].count();
      if (!initial) {
        sdi::store(flags_[pivot], SKYLINE_FLAG_TESTED | SKYLINE_FLAG_SKYLINE);
#ifndef SKYRAY_TIMING
        tests_ += live - 1;
#endif
      }
      // Only the minimum live (sum, lexicographic row) is consumed at
      // each step. Find it during compaction, preserving the pivot sequence.
      each(count, [&](size_t b) {
        auto &block = blocks[b];
        block = {};
        const size_t start = b * block_size_;
        const size_t end = std::min(start + block_size_, live);
        for (size_t i = start; i < end; ++i) {
          const auto id = initial ? static_cast<uint32_t>(i) : order[i];
          if (initial) {
            if (sdi::load(flags_[id])) continue;
            const auto s = sdi::score<D>(index_.tuples[id].value);
            if constexpr (D > 3) scores_[id] = s;
            else scores_[id] = s.sum;
          } else {
            if (id == pivot) continue;
            const auto *p = index_.tuples[id].value;
            Subspace bits;
            for (int d = 0; d < D; ++d) {
              if (p[d] < base[d]) bits.set(d);
            }
            if (bits.none()) {
              sdi::store(flags_[id], SKYLINE_FLAG_PRUNED);
              continue;
            }
            subspaces_[id] |= bits;
            ++block.counts[subspaces_[id].count()];
          }
          if (!block.size || less_(id, block.best)) block.best = id;
          order[start + block.size++] = id;
        }
      });

      // Each worker wrote only its own slice. Merge after the barrier,
      // moving survivors towards earlier positions in ascending block order.
      Histogram counts{};
      live = 0;
      for (size_t b = 0; b < count; ++b) {
        const auto &block = blocks[b];
        if (!block.size) continue;
        if (!live || less_(block.best, pivot)) pivot = block.best;
        const size_t start = b * block_size_;
        if (live != start) {
          std::move(order.begin() + start, order.begin() + start + block.size, order.begin() + live);
        }
        live += block.size;
        for (int k = 1; k <= D; ++k) counts[k] += block.counts[k];
      }
      if (initial) {
        initial = false;
        continue;
      }
      // Compare occupied bins by popcount, independent of hash iteration order.
      int stable = 0;
      for (int k = 1; k <= D; ++k) {
        if (counts[k] && counts[k] == previous[k]) ++stable;
      }
      if (stable >= D / 3 || counts[D] == live) break;
      // A shrinking single bin may never meet the stability threshold.
      // If removing the pivot was the only change, continue in the tries.
      if (pivot_bits) {
        --previous[pivot_bits];
        if (previous == counts) break;
      }
      previous = counts;
    }
    return live != 0;
  }

  void locate_stopline_() {
    // At the first completed row, the maximum rank is minimal. Include rank
    // zero and ignore both pruned rows and pivots already tested against all rows.
    std::vector<std::conditional_t<(D <= 255), uint8_t, int>> seen(N_, 0);
    for (size_t rank = 0; rank < N_; ++rank) {
      for (int d = 0; d < D; ++d) {
        const auto id = index_[d][rank].tuple - index_.tuples.data();
        if (!sdi::load(flags_[id]) && ++seen[id] == D) {
          stopline_ = id;
          return;
        }
      }
    }
  }

  bool dominated_(Column &column, const Tuple<D, T> &t) {
    return column.trie.any(subspaces_[t.id], [&](uint32_t id) {
      if constexpr (D > 3) {
        const auto &s = scores_[id];
        const auto &q = scores_[t.id];
        if (s.max > q.max || s.min > q.min || s.sum > q.sum) return false;
      }
#ifndef SKYRAY_TIMING
      ++column.tests;
#endif
      return sdi::no_worse<D>(index_.tuples[id].value, t.value);
    });
  }
};

} // namespace subset
