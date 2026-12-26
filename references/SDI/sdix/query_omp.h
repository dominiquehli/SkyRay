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
#include <atomic>
#include <omp.h>
#include <vector>
#include "sdix/score.h"
#include "skyline.h"
#include "sdix/index_omp.h"
#include "sdix/tuple.h"

template<class T = double>
using Scores = std::vector<Score<T>>;

template<int D, class T = double>
class Query {
public:
  explicit Query(const Index<D, T> &index, const int max_threads = 0): index_(index), max_threads_(max_threads) {
    if (!max_threads_) {
      max_threads_ = omp_get_max_threads();
    }
  };

  Skyline<D, T> query() {
    N_ = index_.size();
    if (!N_) return {};
    prepare_();
    locate_stopline_();
    return query_();
  }

  Skyline<D, T> operator()() {
    return query();
  }

private:
  size_t N_ = 0;
  // Dimension workers can publish bits for the same tuple concurrently.
  std::vector<std::atomic<int>> flags_;
  const Index<D, T> &index_;
  std::vector<Skyline<D, T>> local_skylines_;
  int max_threads_ = 0;
  Scores<> scores_;
  Skyline<D, T> skyline_;
  std::vector<std::vector<const Tuple<D, T> *>> skylines_;
  size_t stopline_ = 0;

  bool dimension_dominate_(const size_t d, const Tuple<D, T> *t
#ifndef SKYRAY_TIMING
                           , size_t &DT
#endif
                           ) {
    return std::any_of(skylines_[d].begin(), skylines_[d].end(), [&](const Tuple<D, T> *s) -> bool {
      const auto &ss = scores_[s->id];
      const auto &ts = scores_[t->id];
      if (D > 3 && (ss.max > ts.max || ss.min > ts.min || ss.sum > ts.sum)) {
        return false;
      }
#ifndef SKYRAY_TIMING
      ++DT;
#endif
      return s->dominate(*t);
    });
  }

  void locate_stopline_() {
    std::vector<std::atomic<int>> max_pos(N_);
    for (auto &pos : max_pos) {
      pos.store(0, std::memory_order_relaxed);
    }
#pragma omp parallel for num_threads(max_threads_)
    for (int i = 0; i < N_; ++i) {
      for (int d = 0; d < D; ++d) {
        auto *cl = index_[d];
        const auto &e = cl[i];
        if (!flags_[e.tuple->id]) {
          int cur = i;
          int old = max_pos[e.tuple->id].load(std::memory_order_relaxed);
          while (cur > old && !max_pos[e.tuple->id].compare_exchange_weak(old, cur, std::memory_order_relaxed, std::memory_order_relaxed)) {}
        }
      }
    }
    size_t min_pos = N_;
    size_t stopline = 0;
#pragma omp parallel num_threads(max_threads_)
    {
      size_t local_min = N_;
      size_t local_idx = 0;
#pragma omp for nowait
      for (int i = 0; i < N_; ++i) {
        if (max_pos[i] < local_min) {
          local_min = max_pos[i];
          local_idx = i;
        }
      }
#pragma omp critical
      {
        if (local_min < min_pos) {
          min_pos = local_min;
          stopline = local_idx;
        }
      }
    }
    stopline_ = stopline;
    flags_[stopline_] |= SKYLINE_FLAG_SKYLINE;
    skyline_.push_back(stopline_);
  }

  void prepare_() {
    flags_ = std::vector<std::atomic<int>>(N_);
    local_skylines_.assign(D, {});
    scores_.resize(N_);
#pragma omp parallel for num_threads(max_threads_)
    for (auto i = 0; i < N_; ++i) {
      flags_[i].store(0, std::memory_order_relaxed);
      const auto &v = index_.tuples[i].value;
      scores_[i].max = scores_[i].min = scores_[i].sum = v[0];
      for (auto d = 1; d < D; ++d) {
        if (scores_[i].max < v[d]) scores_[i].max = v[d];
        if (scores_[i].min > v[d]) scores_[i].min = v[d];
        scores_[i].sum += v[d];
      }
    }
    skyline_.clear();
#ifndef SKYRAY_TIMING
    skyline_.DT = 0;
#endif
    skylines_.clear();
    skylines_.resize(D);
  }

  Skyline<D, T> query_() {
#pragma omp parallel for schedule(dynamic) num_threads(std::min(D, max_threads_))
    for (int b = 0; b < D; ++b) {
      const auto *column = index_[b];
      auto &local_skyline = local_skylines_[b];
      // Any tuple beyond all these inclusive prefixes is strictly worse than the stopline.
      const auto limit = index_.tuples[stopline_].value[b];
      std::vector<const Tuple<D, T> *> segment;
      for (size_t i = 0; i < N_ && column[i].value <= limit; ++i) {
        const auto &entry = column[i];
        // Close the run even if a different worker pruned its last entry.
        const bool last = i + 1 == N_ || column[i + 1].value != entry.value;
        if (!(flags_[entry.tuple->id] & SKYLINE_FLAG_PRUNED)) {
          if (last && segment.empty()) {
            test_tuple_(b, entry.tuple, local_skyline);
          } else {
            segment.push_back(entry.tuple);
          }
        }
        if (last && !segment.empty()) {
          test_segment_(b, segment, local_skyline);
          segment.clear();
        }
      }
    }
    for (const auto &local_skyline: local_skylines_) {
#ifndef SKYRAY_TIMING
      skyline_.DT += local_skyline.DT;
#endif
      for (const auto &id: local_skyline) {
        skyline_.push_back(id);
      }
    }
    std::sort(skyline_.begin(), skyline_.end());
    const auto it = std::unique(skyline_.begin(), skyline_.end());
    skyline_.erase(it, skyline_.end());
    return skyline_;
  }

  void skyline_add_(const size_t d, const Tuple<D, T> *t) {
    skylines_[d].push_back(t);
  }

  void test_segment_(const size_t d, std::vector<const Tuple<D, T> *> &segment, Skyline<D, T> &local_skyline) {
    for (auto i = 0; i < segment.size() - 1; ++i) {
      if (!segment[i]) {
        continue;
      }
      auto &t_i = *segment[i];
      for (auto j = i + 1; j < segment.size(); ++j) {
        if (!segment[j]) {
          continue;
        }
        if (auto &t_j = *segment[j]; scores_[t_i.id].sum < scores_[t_j.id].sum && t_i.dominate(t_j)) {
          flags_[t_j.id] |= SKYLINE_FLAG_PRUNED;
          segment[j] = nullptr;
        } else {
          if (scores_[t_j.id].sum < scores_[t_i.id].sum && t_j.dominate(t_i)) {
            flags_[t_i.id] |= SKYLINE_FLAG_PRUNED;
            segment[i] = nullptr;
            break;
          }
        }
      }
    }
    for (const auto &x: segment) {
      if (!x) {
        continue;
      }
      if (flags_[x->id] & SKYLINE_FLAG_SKYLINE) {
        skyline_add_(d, x);
      } else if (dimension_dominate_(d, x
#ifndef SKYRAY_TIMING
                                     , local_skyline.DT
#endif
                                     )) {
        flags_[x->id] |= SKYLINE_FLAG_PRUNED;
      } else {
        flags_[x->id] |= SKYLINE_FLAG_SKYLINE;
        local_skyline.push_back(x->id);
        skyline_add_(d, x);
      }
    }
  }

  void test_tuple_(const size_t d, const Tuple<D, T> *t, Skyline<D, T> &local_skyline) {
    if (flags_[t->id] & SKYLINE_FLAG_SKYLINE) {
      skyline_add_(d, t);
      return;
    }
    if (dimension_dominate_(d, t
#ifndef SKYRAY_TIMING
                                     , local_skyline.DT
#endif
                                     )) {
      flags_[t->id] |= SKYLINE_FLAG_PRUNED;
      return;
    }
    flags_[t->id] |= SKYLINE_FLAG_SKYLINE;
    local_skyline.push_back(t->id);
    skyline_add_(d, t);
  }
};
