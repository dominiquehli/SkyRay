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
#include <exception>
#include <omp.h>
#include <stdexcept>
#include <vector>
#include "sdix/column.h"
#include "sdix/entry.h"
#include "sdix/tuple.h"

template<int D, class T = double>
class Index {
public:
  std::vector<Tuple<D, T>> tuples;
  explicit Index(const int max_threads = 0) : max_threads_(max_threads) {
    if (!max_threads_) {
      max_threads_ = omp_get_max_threads();
    }
  };

  [[nodiscard]] size_t size() const {
    return N_;
  }

  const Index &operator()(const T *data, const size_t size) {
    build_(data, size);
    return *this;
  }

  const Entry<D, T> *operator[](const size_t d) const {
    return columns_.data() + N_ * d;
  }

private:
  size_t N_ = 0;
  std::vector<Entry<D, T>> columns_;
  int max_threads_ = 0;

  void build_(const T *data, const size_t size) {
    if (size && !data) throw std::invalid_argument("Invalid SDI input");
    if (size > columns_.max_size() / D) throw std::length_error("SDI index too large");
    N_ = size;
    columns_.resize(N_ * D);
    tuples.resize(N_);
    if (!N_) return;
    std::exception_ptr failure;
#pragma omp parallel num_threads(std::min(D, max_threads_)) if(N_ >= 4096)
    {
      sdi::ColumnSort<T> sorter;
#pragma omp for schedule(static)
      for (size_t i = 0; i < N_; ++i) {
        tuples[i].id = i;
        tuples[i].value = data + D * i;
      }
      // The first loop's barrier publishes all non-owning row pointers.
#pragma omp for schedule(static)
      for (int d = 0; d < D; ++d) {
        try {
          sorter.sort(columns_.data() + d * N_, tuples.data(), N_, d);
        } catch (...) {
#pragma omp critical(sdi_index_failure)
          {
            if (!failure) failure = std::current_exception();
          }
        }
      }
    }
    if (failure) std::rethrow_exception(failure);
  }
};

template<int D, class T = double>
class StableIndex {
public:
  std::vector<Tuple<D, T>> tuples;
  explicit StableIndex(const int max_threads = 0) : max_threads_(max_threads) {
    if (!max_threads_) {
      max_threads_ = omp_get_max_threads();
    }
  };

  [[nodiscard]] size_t size() const {
    return N_;
  }

  const StableIndex &operator()(const T *data, const size_t size) {
    build_(data, size);
    return *this;
  }

  const StableEntry<D, T> *operator[](const size_t d) const {
    return columns_.data() + N_ * d;
  }

private:
  size_t N_ = 0;
  std::vector<StableEntry<D, T>> columns_;
  int max_threads_ = 0;

  void build_(const T *data, const size_t size) {
    N_ = size;
    columns_.resize(N_ * D);
    tuples.resize(N_);
#pragma omp parallel for num_threads(max_threads_)
    for (auto i = 0; i < N_; ++i) {
      auto &t = tuples[i];
      t.id = i;
      t.value = data + D * i;
    }
#pragma omp parallel for num_threads(max_threads_)
    for (auto i = 0; i < N_; ++i) {
      for (auto d = 0; d < D; ++d) {
        auto &e = columns_[d * N_ + i];
        e.tuple = &tuples[i];
        e.value = data[i * D + d];
        e.weight = Tuple<D, T>::sum(tuples[i]);
      }
    }
#pragma omp parallel for num_threads(std::min(D, max_threads_))
    for (auto d = 0; d < D; ++d) {
      std::sort(columns_.begin() + d * N_, columns_.begin() + (d + 1) * N_);
    }
  }
};
