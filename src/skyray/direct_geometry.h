#pragma once

#include <cstring>
#include "fusion_launch.h"

#ifdef __CUDACC__
#define SKYRAY_HOST_DEVICE __host__ __device__
#else
#define SKYRAY_HOST_DEVICE
#endif

namespace fusion {
SKYRAY_HOST_DEVICE inline unsigned int float_bits(float value) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(value);
#else
  unsigned int bits;
  static_assert(sizeof(bits) == sizeof(value));
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
#endif
}

// Widen subnormals explicitly, including on traversal hardware that flushes float arithmetic.
SKYRAY_HOST_DEVICE inline double coordinate_value(float value) {
  const auto bits = float_bits(value);
  if (bits & 0x7f800000u) return static_cast<double>(value);
  const double magnitude = double(bits & 0x7fffffu) * 0x1p-149;
  return bits >> 31 ? -magnitude : magnitude;
}

// Compare original binary32 bit patterns in numeric order, with a single zero key.
SKYRAY_HOST_DEVICE inline unsigned int comparison_key(float value) {
  const auto bits = float_bits(value);
  if (!(bits & 0x7fffffffu)) return 0x80000000u;
  return bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
}

SKYRAY_HOST_DEVICE inline double comparison_key(double value) { return value; }

template<bool Count = false>
SKYRAY_HOST_DEVICE inline bool dominates(const float *candidate, const float *target, int width, Counts *counts = nullptr) {
  bool strict = false;
  for (int d = 0; d < width; ++d) {
    if constexpr (Count) ++counts->coordinates;
    const auto p = comparison_key(candidate[d]), q = comparison_key(target[d]);
    if (p > q) return false;
    strict |= p < q;
  }
  return strict;
}

// Saturation preserves weak order. Only geometry uses the narrowed interval.
template<bool Clamp>
SKYRAY_HOST_DEVICE inline float project_axis(const DirectAxes &a, float value, int j) {
  const double position = (coordinate_value(value) - a.lower[j]) * a.inverse_span[j];
  if constexpr (Clamp) {
    if (position <= 0.0) return 1.0f;
    if (position >= 1.0) return 2.0f;
  }
  return float(1.0 + position);
}

template<bool Clamp>
SKYRAY_HOST_DEVICE inline skyray::Vertex project_direct(const DirectAxes &a, const float *row) {
  return {project_axis<Clamp>(a, row[a.axes.x], 0), project_axis<Clamp>(a, row[a.axes.y], 1),
          project_axis<Clamp>(a, row[a.axes.z], 2)};
}

constexpr float direct_margin = 0x1p-16f;

template<bool Clamp>
SKYRAY_HOST_DEVICE inline void direct_triangle(skyray::Vertex *vertices, const DirectAxes &axes, const float *row) {
  auto p = project_direct<Clamp>(axes, row);
  p.x -= direct_margin;
  p.y -= direct_margin;
  // Within the query square one oversized triangle covers the entire positive orthant.
  // Its diagonal is strictly outside that square, even at the largest query coordinates.
  vertices[0] = p;
  vertices[1] = {p.x + 4.0f, p.y, p.z};
  vertices[2] = {p.x, p.y + 4.0f, p.z};
}
} // namespace fusion

#undef SKYRAY_HOST_DEVICE
