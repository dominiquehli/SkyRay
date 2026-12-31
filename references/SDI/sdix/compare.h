#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <type_traits>
#include "sdix/score.h"

namespace sdi {

// Only a final row decision is shared. No non-atomic payload is published.
template<class T>
inline T load(const T &flag) {
  return flag;
}

template<class T>
inline T load(const std::atomic<T> &flag) {
  return flag.load(std::memory_order_relaxed);
}

template<class T>
inline void store(T &flag, unsigned value) {
  flag = static_cast<T>(value);
}

template<class T>
inline void store(std::atomic<T> &flag, unsigned value) {
  flag.store(static_cast<T>(value), std::memory_order_relaxed);
}

// Both callers group equal rows before comparison. On distinct rows,
// rejecting a single worse coordinate suffices, with no second mask or popcount.
template<int D, class T>
inline bool no_worse(const T *p, const T *q) {
  int d = 0;
#if defined(__AVX__)
  if constexpr (std::is_same_v<T, float>) {
    for (; d + 8 <= D; d += 8) {
      const auto gt = _mm256_cmp_ps(_mm256_loadu_ps(p + d), _mm256_loadu_ps(q + d), _CMP_GT_OQ);
      if (_mm256_movemask_ps(gt)) return false;
    }
    if (d + 4 <= D) {
      if (_mm_movemask_ps(_mm_cmpgt_ps(_mm_loadu_ps(p + d), _mm_loadu_ps(q + d)))) return false;
      d += 4;
    }
  } else if constexpr (std::is_same_v<T, double>) {
    for (; d + 4 <= D; d += 4) {
      const auto gt = _mm256_cmp_pd(_mm256_loadu_pd(p + d), _mm256_loadu_pd(q + d), _CMP_GT_OQ);
      if (_mm256_movemask_pd(gt)) return false;
    }
    if (d + 2 <= D) {
      if (_mm_movemask_pd(_mm_cmpgt_pd(_mm_loadu_pd(p + d), _mm_loadu_pd(q + d)))) return false;
      d += 2;
    }
  }
#endif
  for (; d < D; ++d) {
    if (p[d] > q[d]) return false;
  }
  return true;
}

template<int D, class T>
inline Score<> score(const T *p) {
  Score<> s;
  s.sum = p[0];
  if constexpr (D > 3) s.min = s.max = p[0];
  for (int d = 1; d < D; ++d) {
    s.sum += p[d];
    if constexpr (D > 3) {
      if (p[d] < s.min) s.min = p[d];
      if (p[d] > s.max) s.max = p[d];
    }
  }
  return s;
}

} // namespace sdi
