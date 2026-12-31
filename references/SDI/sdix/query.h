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
#include <vector>
#include "skyline.h"
#include "sdix/index.h"
#include "sdix/scan.h"

template<class T = double>
using Scores = std::vector<Score<T>>;

template<int D, class T = double>
class Query {
public:
  explicit Query(const Index<D, T> &index): scan_(index) {}

  Skyline<D, T> query() {
    Skyline<D, T> skyline;
    if (!scan_.prepare()) return skyline;
    std::array<bool, D> stopped{};
    int remaining = D;
    while (remaining) {
      int b = 0;
      while (stopped[b]) ++b;
      for (int d = b + 1; d < D; ++d) {
        if (!stopped[d] && scan_.size(d) < scan_.size(b)) b = d;
      }
      if (!scan_.advance(b, skyline)) {
        stopped[b] = true;
        --remaining;
      }
    }
    return skyline;
  }

  Skyline<D, T> operator()() {
    return query();
  }

private:
  sdi::Scan<D, T, uint32_t> scan_;
};
