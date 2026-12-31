#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace bench {

using Clock = std::chrono::steady_clock;
using Ids = std::vector<size_t>;
static_assert(sizeof(size_t) == 8 && sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Options {
  std::string file, output, algorithm;
  size_t n;
  int d, threads, timeout;
};

template<class T>
std::vector<T> load(const Options &o) {
  if (o.d != 3 || o.n > size_t(std::numeric_limits<int>::max()) ||
      (o.file.size() >= 4 && o.file.compare(o.file.size() - 4, 4, ".f64") == 0))
    throw std::invalid_argument("Expected packed binary32 triples");
  const size_t bytes = o.n * o.d * sizeof(float);
  std::ifstream in(o.file, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != static_cast<std::streamoff>(bytes) || bytes % sizeof(T)) {
    throw std::runtime_error("Invalid canonical file length");
  }
  std::vector<T> data(bytes / sizeof(T));
  in.seekg(0);
  in.read(reinterpret_cast<char *>(data.data()), bytes);
  if (!in) throw std::runtime_error("Short canonical read");
  for (const auto &item : data) {
    if constexpr (std::is_floating_point_v<T>) {
      if (!std::isfinite(item)) throw std::invalid_argument("Non-finite input");
    } else {
      for (auto v : item) {
        if (!std::isfinite(v)) throw std::invalid_argument("Non-finite input");
      }
    }
  }
  return data;
}

inline void save_ids(const std::string &path, Ids &ids) {
  std::sort(ids.begin(), ids.end());
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write(reinterpret_cast<const char *>(ids.data()), ids.size() * sizeof(size_t));
  out.close();
}

}
