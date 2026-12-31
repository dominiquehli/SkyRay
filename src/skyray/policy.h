#pragma once

#include <cstddef>

namespace fusion {
constexpr bool stage_upload(size_t bytes) {
  return bytes >= 48000000;
}

constexpr bool fast_residual(bool adaptive, bool first_pass, size_t count) {
  return adaptive && !first_pass && count <= 16384;
}

constexpr bool probe_input(int width, size_t bytes, size_t witnesses, size_t drawn) {
  return width >= 6 && bytes >= (64u << 20) && witnesses && witnesses * 8 <= drawn;
}

constexpr bool probe_survivors(int width, size_t count, size_t n) {
  return width >= 8 && count >= 1024 && count * 8 >= n && count * 8 <= n * 7;
}

constexpr bool sufficient_coverage(size_t covered, size_t drawn) {
  return covered * 4 >= drawn;
}

constexpr bool check_uniform(int width, size_t count) {
  return width >= 8 && count <= 262144;
}
} // namespace fusion
