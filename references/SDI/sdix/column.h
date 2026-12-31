#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include "sdix/entry.h"

namespace sdi {

// Temporary keys keep tuple pointers out of the radix passes. The retained
// columns still expose Entry and keep the original (including signed zero) value.
template<class T>
class ColumnSort {
public:
  template<int D>
  void sort(Entry<D, T> *column, Tuple<D, T> *tuples, size_t n, int d) {
    if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, double>) &&
                  std::numeric_limits<T>::is_iec559 && sizeof(T) == sizeof(Bits)) {
      if (n >= 4096 && n <= std::numeric_limits<uint32_t>::max()) {
        radix_(column, tuples, n, d);
        return;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      column[i].tuple = tuples + i;
      column[i].value = tuples[i].value[d];
    }
    std::sort(column, column + n);
  }

private:
  using Bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  struct Key {
    Bits bits;
    uint32_t id;
  };
  size_t capacity_ = 0;
  std::unique_ptr<Key[]> keys_;

  static Bits key_(T value) {
    // Finite IEEE coordinates sort in unsigned order after reflecting
    // negative encodings and flipping the positive sign bit.
    constexpr Bits sign = Bits{1} << (8 * sizeof(Bits) - 1);
    Bits bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if (value == 0) return sign;
    return bits & sign ? ~bits : bits ^ sign;
  }

  template<int D>
  void radix_(Entry<D, T> *column, Tuple<D, T> *tuples, size_t n, int d) {
    if (capacity_ < n) {
      keys_.reset(new Key[2 * n]);
      capacity_ = n;
    }
    auto *in = keys_.get();
    auto *out = in + n;
    std::array<std::array<uint32_t, 256>, sizeof(Bits)> offsets{};
    for (size_t i = 0; i < n; ++i) {
      const auto bits = key_(tuples[i].value[d]);
      in[i] = {bits, static_cast<uint32_t>(i)};
      for (size_t pass = 0; pass < sizeof(Bits); ++pass) {
        ++offsets[pass][(bits >> (pass * 8)) & 255];
      }
    }
    for (size_t pass = 0; pass < sizeof(Bits); ++pass) {
      auto &positions = offsets[pass];
      uint32_t start = 0;
      for (auto &position : positions) {
        const auto count = position;
        position = start;
        start += count;
      }
      for (size_t i = 0; i < n; ++i) {
        const auto digit = (in[i].bits >> (pass * 8)) & 255;
        out[positions[digit]++] = in[i];
      }
      std::swap(in, out);
    }
    for (size_t i = 0; i < n;) {
      const auto begin = i;
      do {
        auto &entry = column[i];
        entry.tuple = tuples + in[i].id;
        // Avoid gathering the unsorted source again. Only the merged
        // zero key needs its original coordinate to restore the sign.
        constexpr Bits sign = Bits{1} << (8 * sizeof(Bits) - 1);
        const auto key = in[i].bits;
        if (key == sign) {
          entry.value = entry.tuple->value[d];
        } else {
          const Bits bits = key & sign ? key ^ sign : ~key;
          std::memcpy(&entry.value, &bits, sizeof(bits));
        }
        ++i;
      } while (i < n && in[i].bits == in[begin].bits);
      // A strict dominator tied on this axis must precede its victim.
      if (i - begin > 1 && D > 1) std::sort(column + begin, column + i);
    }
  }
};

} // namespace sdi
