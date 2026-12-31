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
#include <exception>
#include <omp.h>
#include "sdix/index_omp.h"
#include "sdix/subset.h"

template<int D, class T = double>
class SubsetQuery {
public:
  explicit SubsetQuery(const Index<D, T> &index, int max_threads = 0)
      : index_(index), max_threads_(max_threads ? max_threads : omp_get_max_threads()) {}

  Skyline<D, T> query() const {
    subset::Search<D, T, std::atomic<uint8_t>> search(index_);
    if (search.prepare([&](size_t n, auto body) {
#pragma omp parallel for num_threads(std::min<size_t>(n, max_threads_)) schedule(static) if(n > 1)
      for (size_t i = 0; i < n; ++i) {
        body(i);
      }
    })) {
      std::exception_ptr failure;
      // Each dimension scans its own prefix through the last stopline tie.
#pragma omp parallel for num_threads(std::min(D, max_threads_)) schedule(dynamic)
      for (int d = 0; d < D; ++d) {
        try {
          while (search.advance(d)) {}
        } catch (...) {
#pragma omp critical(sdi_subset_failure)
          {
            if (!failure) failure = std::current_exception();
          }
        }
      }
      if (failure) std::rethrow_exception(failure);
    }
    return search.result();
  }

  Skyline<D, T> operator()() const {
    return query();
  }

private:
  const Index<D, T> &index_;
  int max_threads_;
};
