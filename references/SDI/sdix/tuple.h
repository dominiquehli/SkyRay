//
// Created by Dominique H. Li on 24/02/2025.
//
#pragma once

#include <immintrin.h>
#include <xmmintrin.h>

template<int D, class T = double>
struct Tuple {
  size_t id = 0;
  const T *value = nullptr;
  Tuple() = default;

  auto operator==(const void *ptr) const -> bool {
    return value == ptr;
  }

  bool dominate(const Tuple &t) const {
    size_t d = 0;
    int dominating = 0;
    if constexpr (std::is_same_v<T, double>) {
      for (; d + 4 <= D; d += 4) {
        const __m256d v1 = _mm256_loadu_pd(&value[d]);
        const __m256d v2 = _mm256_loadu_pd(&t.value[d]);
        const __m256d cmp_gt = _mm256_cmp_pd(v1, v2, _CMP_GT_OQ);
        if (_mm256_movemask_pd(cmp_gt)) return false;
        const __m256d cmp_lt = _mm256_cmp_pd(v1, v2, _CMP_LT_OQ);
        dominating += _mm_popcnt_u32(_mm256_movemask_pd(cmp_lt));
        _mm_prefetch(reinterpret_cast<const char *>(&value[d + 4]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char *>(&t.value[d + 4]), _MM_HINT_T0);
      }
    } else if constexpr (std::is_same_v<T, float>) {
      for (; d + 8 <= D; d += 8) {
        const __m256 v1 = _mm256_loadu_ps(&value[d]);
        const __m256 v2 = _mm256_loadu_ps(&t.value[d]);
        const __m256 cmp_gt = _mm256_cmp_ps(v1, v2, _CMP_GT_OQ);
        if (_mm256_movemask_ps(cmp_gt)) return false;
        const __m256 cmp_lt = _mm256_cmp_ps(v1, v2, _CMP_LT_OQ);
        dominating += _mm_popcnt_u32(_mm256_movemask_ps(cmp_lt));
        _mm_prefetch(reinterpret_cast<const char *>(&value[d + 8]), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char *>(&t.value[d + 8]), _MM_HINT_T0);
      }
    }
    for (; d < D; ++d) {
      if (value[d] > t.value[d]) return false;
      if (value[d] < t.value[d]) ++dominating;
    }
    return dominating > 0;
  }

  static T sum(const Tuple &t) {
    T sum = 0;
    for (auto i = 0; i < D; ++i) {
      sum += t.value[i];
    }
    return sum;
  }
};
