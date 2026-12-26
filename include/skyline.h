//
// Created by Dominique H. Li on 24/02/2024.
//
#pragma once

#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

////////////////////////////////////////////////
#define DE(X) {std::cout << X << std::endl;}
////////////////////////////////////////////////

#ifndef SKYLINE_FLAGS
#define SKYLINE_FLAG_PRUNED 0x01
#define SKYLINE_FLAG_SKYLINE 0x02
#define SKYLINE_FLAG_TESTED 0x04
#define SKYLINE_FLAGS
#endif

template<class T = int>
using Flags = std::vector<T>;

template<class T = size_t>
using Indices = std::vector<T>;

namespace skyline_io {
template<class T>
inline void write_ids(std::ostream &out, const Indices<> &ids, const T *rows, int width, bool coordinates) {
  for (size_t id : ids) {
    out << id;
    if (coordinates) {
      for (int d = 0; d < width; ++d) out << ',' << rows[id * width + d];
    }
    out << '\n';
  }
}

template<class T>
inline void write_ids(const std::string &filename, const Indices<> &ids,
                      const T *rows, int width, bool coordinates) {
  std::ofstream out(filename);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << std::setprecision(std::numeric_limits<T>::max_digits10);
  write_ids(out, ids, rows, width, coordinates);
  out.close();
}

inline void write_ids(const std::string &filename, const Indices<> &ids,
                      const double *rows, int width, bool coordinates) {
  write_ids<double>(filename, ids, rows, width, coordinates);
}
} // namespace skyline_io

template<int D, class T = double>
struct Skyline : std::vector<size_t> {
  size_t DT = 0;

  void write(const char *filename) const {
    std::ofstream out(filename);
    skyline_io::write_ids<T>(out, *this, nullptr, 0, false);
  }
};
