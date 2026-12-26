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
#include <numeric>
#include <utility>
#include <vector>
#include "skyline.h"
#include "sdix/score.h"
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
    each(N_, [&](size_t i) {
      flags_[i] = 0;
      const auto *v = index_.tuples[i].value;
      auto &score = scores_[i];
      score.max = score.min = score.sum = v[0];
      for (int d = 1; d < D; ++d) {
        if (v[d] < score.min) score.min = v[d];
        if (v[d] > score.max) score.max = v[d];
        score.sum += v[d];
      }
    });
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
        const int status = flags_[id];
        if (status & (SKYLINE_FLAG_PRUNED | SKYLINE_FLAG_TESTED)) continue;
        if (!(status & SKYLINE_FLAG_SKYLINE)) {
          if (dominated_(column, *tuple)) {
            flags_[id] = SKYLINE_FLAG_PRUNED;
            continue;
          }
          flags_[id] = SKYLINE_FLAG_SKYLINE;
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
      if (flags_[representative] & SKYLINE_FLAG_SKYLINE) flags_[id] = SKYLINE_FLAG_SKYLINE;
    }
    for (size_t i = 0; i < N_; ++i) {
      if (flags_[i] & SKYLINE_FLAG_SKYLINE) skyline.push_back(i);
    }
    return skyline;
  }

private:
  struct Column {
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
  std::vector<Score<>> scores_;
  Flags<Flag> flags_;
  std::vector<Subspace> subspaces_;
  std::vector<std::pair<uint32_t, uint32_t>> duplicates_;
  std::array<Column, D> columns_;

  template<class Each>
  bool superpose_(Each each) {
    std::vector<uint32_t> order(N_);
    std::iota(order.begin(), order.end(), uint32_t{0});
    const auto &tuples = index_.tuples;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      if (scores_[a].sum != scores_[b].sum) return scores_[a].sum < scores_[b].sum;
      const auto *p = tuples[a].value;
      const auto *q = tuples[b].value;
      return std::lexicographical_compare(p, p + D, q, q + D);
    });

    // Equal rows have identical dominators. Retain every original ID for output.
    size_t live = 0;
    for (auto id : order) {
      const auto *p = tuples[id].value;
      if (live && std::equal(p, p + D, tuples[order[live - 1]].value)) {
        duplicates_.emplace_back(id, order[live - 1]);
        flags_[id] = SKYLINE_FLAG_TESTED;
      } else {
        order[live++] = id;
      }
    }

    std::array<size_t, D + 1> previous{};
    while (live) {
      // The first survivor in sum/lexicographic order is a skyline point.
      const auto pivot = order[0];
      const auto pivot_bits = subspaces_[pivot].count();
      flags_[pivot] = SKYLINE_FLAG_TESTED | SKYLINE_FLAG_SKYLINE;
      const auto *base = tuples[pivot].value;
#ifndef SKYRAY_TIMING
      tests_ += live - 1;
#endif
      each(live - 1, [&](size_t i) {
        const auto id = order[i + 1];
        const auto *p = tuples[id].value;
        Subspace bits;
        for (int d = 0; d < D; ++d) {
          if (p[d] < base[d]) bits.set(d);
        }
        if (bits.none()) flags_[id] = SKYLINE_FLAG_PRUNED;
        else subspaces_[id] |= bits;
      });

      std::array<size_t, D + 1> counts{};
      size_t next = 0;
      for (size_t i = 1; i < live; ++i) {
        const auto id = order[i];
        if (flags_[id] & SKYLINE_FLAG_PRUNED) continue;
        ++counts[subspaces_[id].count()];
        order[next++] = id;
      }
      live = next;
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
    std::vector<int> seen(N_, 0);
    for (size_t rank = 0; rank < N_; ++rank) {
      for (int d = 0; d < D; ++d) {
        const auto id = index_[d][rank].tuple->id;
        if (!flags_[id] && ++seen[id] == D) {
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
      return index_.tuples[id].dominate(t);
    });
  }
};

} // namespace subset
