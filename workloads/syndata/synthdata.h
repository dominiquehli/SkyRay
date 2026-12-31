#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <vector>

enum class Distribution { AC, CO, UI };

class SynthData {
public:
  SynthData(Distribution distribution, int dimensions, uint64_t seed)
      : distribution_(distribution), seed_(seed), random_(seed) {
    if (dimensions < 1 || (dimensions == 1 && distribution != Distribution::UI))
      throw std::invalid_argument("UI requires at least one dimension. AC and CO require at least two.");
    row_.resize(dimensions);
  }

  template<class T, class Write>
  void generate(uint64_t size, Write write) {
    if (!size) return;
    random_.seed(seed_);
    double low = std::numeric_limits<double>::max();
    double high = std::numeric_limits<double>::lowest();
    if constexpr (std::is_integral_v<T>) {
      // The integer track uses one range across all rows and dimensions.
      for (uint64_t i = 0; i < size; ++i) {
        next_();
        for (double value : row_) {
          low = std::min(low, value);
          high = std::max(high, value);
        }
      }
      random_.seed(seed_);
    }
    std::vector<T> output(row_.size());
    for (uint64_t i = 0; i < size; ++i) {
      next_();
      for (size_t d = 0; d < row_.size(); ++d) {
        if constexpr (std::is_integral_v<T>) {
          output[d] = high == low ? 0 : quantize_<T>((row_[d] - low) / (high - low));
        } else {
          output[d] = static_cast<T>(row_[d]);
        }
      }
      write(output);
    }
  }

private:
  Distribution distribution_;
  uint64_t seed_;
  std::mt19937_64 random_;
  std::vector<double> row_;

  double unit_() {
    return static_cast<double>(random_() >> 11) * 0x1p-53;
  }

  void next_() {
    if (distribution_ == Distribution::UI) {
      for (auto &value : row_) value = unit_();
    } else if (distribution_ == Distribution::CO) {
      const double base = unit_();
      for (auto &value : row_) value = base + 0.05 * unit_();
    } else {
      // Ordered subtraction reproduces the original high-dimensional AC stream.
      double remaining = static_cast<double>(row_.size() - 1);
      for (size_t d = 0; d + 1 < row_.size(); ++d) {
        row_[d] = unit_();
        remaining -= row_[d];
      }
      row_.back() = remaining + 0.05 * unit_();
    }
  }

  template<class T>
  static T quantize_(double unit) {
    if constexpr (std::is_same_v<T, int64_t>) {
      // INT64_MAX rounds to 2^63 in binary64. Split u * (2^63 - 1)
      // into an integral part and a small correction before rounding.
      if (unit == 1) return std::numeric_limits<T>::max();
      const double scaled = std::ldexp(unit, 63);
      const T whole = static_cast<T>(scaled);
      const double fraction = scaled - static_cast<double>(whole);
      return whole + static_cast<T>(std::nearbyint(fraction - unit));
    } else {
      return static_cast<T>(std::nearbyint(unit * std::numeric_limits<T>::max()));
    }
  }
};
