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
#include <vector>
#include "sdix/score.h"
#include "skyline.h"
#include "sdix/index.h"
#include "sdix/tuple.h"

template<class T = double>
using Scores = std::vector<Score<T>>;

template<int D, class T = double>
class Query {
public:
  explicit Query(const Index<D, T> &index): index_(index) {}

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
  Flags<> flags_;
  const Index<D, T> &index_;
  std::vector<size_t> offset_;
  Scores<> scores_;
  Skyline<D, T> skyline_;
  std::vector<std::vector<const Tuple<D, T> *>> skylines_;
  size_t stopline_ = 0;
  std::vector<bool> stopped_;

  size_t best_dimension_() {
    size_t b = 0;
    for (auto d = 0; d < D; ++d) {
      if (!stopped_[d]) {
        b = d;
        break;
      }
    }
    for (auto d = b; d < D; ++d) {
      if (stopped_[d]) {
        continue;
      }
      if (skylines_[d].size() < skylines_[b].size()) {
        b = d;
      }
    }
    return b;
  }

  bool dimension_dominate_(const size_t d, const Tuple<D, T> *t) {
    return std::any_of(skylines_[d].begin(), skylines_[d].end(), [&](const Tuple<D, T> *s) -> bool {
      const auto &ss = scores_[s->id];
      const auto &ts = scores_[t->id];
      if (D > 3 && (ss.max > ts.max || ss.min > ts.min || ss.sum > ts.sum)) {
        return false;
      }
#ifndef SKYRAY_TIMING
      ++skyline_.DT;
#endif
      return s->dominate(*t);
    });
  }

  void locate_stopline_() {
    std::vector<size_t> max_pos(N_, 0);
    for (auto d = 0; d < D; ++d) {
      auto *cl = index_[d];
      for (auto i = 0; i < N_; ++i) {
        const auto &e = cl[i];
        if (!flags_[e.tuple->id] && max_pos[e.tuple->id] < i) {
          max_pos[e.tuple->id] = i;
        }
      }
    }
    size_t min_pos = N_;
    for (auto i = 0; i < N_; ++i) {
      if (max_pos[i] < min_pos) {
        stopline_ = i;
        min_pos = max_pos[i];
      }
    }
    flags_[stopline_] |= SKYLINE_FLAG_SKYLINE;
    skyline_.push_back(stopline_);
  }

  void prepare_() {
    flags_.assign(N_, 0);
    offset_.assign(D, 0);
    scores_.resize(N_);
    for (auto i = 0; i < N_; ++i) {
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
    stopped_.assign(D, false);
  }

  Skyline<D, T> query_() {
    for (;;) {
      const size_t b = best_dimension_();
      const auto &column = index_[b];
      std::vector<const Tuple<D, T> *> segment;
      size_t sky = 0;
      bool stop = false;
      while (offset_[b] < N_) {
        auto &entry = column[offset_[b]++];
        auto &flag = flags_[entry.tuple->id];
        if (flag & SKYLINE_FLAG_PRUNED) {
          continue;
        }
        if (entry.tuple->id == stopline_) {
          stopped_[b] = true;
          stop = true;
          for (auto d = 0; d < D; ++d) {
            stop &= stopped_[d];
          }
        }
        auto next_offset = offset_[b];
        while (next_offset < N_ && flags_[column[next_offset].tuple->id] & SKYLINE_FLAG_PRUNED) {
          ++next_offset;
        }
        if (next_offset == N_) {
          stop = true;
          if (segment.empty()) {
            test_tuple_(b, entry.tuple);
          } else {
            segment.push_back(entry.tuple);
            test_segment_(b, segment);
          }
          break;
        }
        if (column[next_offset] == entry) {
          segment.push_back(entry.tuple);
          continue;
        }
        if (segment.empty()) {
          sky = test_tuple_(b, entry.tuple);
        } else {
          segment.push_back(entry.tuple);
          sky = test_segment_(b, segment);
          segment.clear();
        }
        if (sky || stop) {
          break;
        }
      }
      if (stop) {
        break;
      }
    }
    return skyline_;
  }

  void skyline_add_(const size_t d, const Tuple<D, T> *t) {
    skylines_[d].push_back(t);
  }

  size_t test_segment_(const size_t d, std::vector<const Tuple<D, T> *> &segment) {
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
    size_t sky = 0;
    for (const auto &x: segment) {
      if (!x) {
        continue;
      }
      if (auto &flag = flags_[x->id]; flag & SKYLINE_FLAG_SKYLINE) {
        skyline_add_(d, x);
        ++sky;
      } else if (dimension_dominate_(d, x)) {
        flag |= SKYLINE_FLAG_PRUNED;
      } else {
        flag |= SKYLINE_FLAG_SKYLINE;
        skyline_.push_back(x->id);
        skyline_add_(d, x);
        ++sky;
      }
    }
    return sky;
  }

  size_t test_tuple_(const size_t d, const Tuple<D, T> *t) {
    auto &flag = flags_[t->id];
    if (flag & SKYLINE_FLAG_SKYLINE) {
      skyline_add_(d, t);
      return 1;
    }
    if (dimension_dominate_(d, t)) {
      flag |= SKYLINE_FLAG_PRUNED;
      return 0;
    }
    flag |= SKYLINE_FLAG_SKYLINE;
    skyline_.push_back(t->id);
    skyline_add_(d, t);
    return 1;
  }
};
