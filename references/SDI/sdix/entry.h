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
#include "sdix/tuple.h"

template<int D, class T = double>
struct Entry {
  Tuple<D, T> *tuple = nullptr;
  T value = 0;
  Entry() = default;

  bool operator<(const Entry &e) const {
    if (value != e.value) return value < e.value;
    // Within a coordinate tie, every strict dominator must precede its victim.
    // The minimum worst position then identifies a genuine skyline tuple.
    return std::lexicographical_compare(tuple->value, tuple->value + D, e.tuple->value, e.tuple->value + D);
  }

  bool operator==(const Entry &e) const {
    return value == e.value;
  }
};

template<int D, class T = double>
struct StableEntry {
  Tuple<D, T> *tuple = nullptr;
  double value = 0;
  double weight = 0;
  StableEntry() = default;

  bool operator<(const StableEntry &e) const {
    if (value != e.value) return value < e.value;
    if (weight != e.weight) return weight < e.weight;
    // Rounded sums can tie even under strict dominance.
    return std::lexicographical_compare(tuple->value, tuple->value + D, e.tuple->value, e.tuple->value + D);
  }

  bool operator==(const StableEntry &e) const {
    return value == e.value;
  }
};
