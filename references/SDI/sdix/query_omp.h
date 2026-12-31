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
#include <cstdint>
#include <atomic>
#include <exception>
#include <omp.h>
#include <vector>
#include "skyline.h"
#include "sdix/index_omp.h"
#include "sdix/scan.h"

template<class T = double>
using Scores = std::vector<Score<T>>;

template<int D, class T = double>
class Query {
public:
  explicit Query(const Index<D, T> &index, const int max_threads = 0)
      : scan_(index), max_threads_(max_threads ? max_threads : omp_get_max_threads()) {}

  Skyline<D, T> query() {
    if (!scan_.prepare()) return {};
    std::exception_ptr failure;
#pragma omp parallel for schedule(dynamic) num_threads(std::min(D, max_threads_))
    for (int d = 0; d < D; ++d) {
      try {
        auto &ids = local_[d].ids;
        ids.clear();
#ifndef SKYRAY_TIMING
        ids.DT = 0;
#endif
        while (scan_.advance(d, ids)) {}
      } catch (...) {
#pragma omp critical(sdi_scan_failure)
        {
          if (!failure) failure = std::current_exception();
        }
      }
    }
    if (failure) std::rethrow_exception(failure);
    Skyline<D, T> skyline;
    size_t count = 0;
    for (const auto &column : local_) count += column.ids.size();
    skyline.reserve(count);
    for (const auto &column : local_) {
#ifndef SKYRAY_TIMING
      skyline.DT += column.ids.DT;
#endif
      skyline.insert(skyline.end(), column.ids.begin(), column.ids.end());
    }
    return skyline;
  }

  Skyline<D, T> operator()() {
    return query();
  }

private:
  struct alignas(64) Output {
    Skyline<D, T> ids;
  };

  sdi::Scan<D, T, std::atomic<uint32_t>> scan_;
  std::array<Output, D> local_;
  int max_threads_;
};
