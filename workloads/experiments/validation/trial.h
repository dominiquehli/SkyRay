#pragma once

// Supply only the file interface needed by the independent range-tree oracle.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "dataset.h"

namespace bench {
using Ids = std::vector<size_t>;

struct Options {
  std::string file, type, output;
  int d = 0;
};

template<class T>
std::vector<T> load(const Options &options) {
  auto read = [&](auto value) {
    Dataset<decltype(value)> rows(options.file.c_str());
    if (rows.width() != options.d) throw std::invalid_argument("Wrong reference width");
    std::cout << "n=" << rows.size() << '\n';
    return std::vector<T>(rows.values().begin(), rows.values().end());
  };
  if (options.type == "binary32") return read(float{});
  if (options.type == "binary64") return read(double{});
  if (options.type == "int16") return read(int16_t{});
  throw std::invalid_argument("Unknown input type");
}

inline void save_ids(const std::string &path, const Ids &ids) {
  std::ofstream out(path);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  for (auto id : ids) out << id << '\n';
  out.close();
}

template<class Run>
int cli(int argc, char **argv, Run run) {
  try {
    if (argc != 5) throw std::invalid_argument("Expected FILE TYPE D OUTPUT");
    Options options{argv[1], argv[2], argv[4], std::stoi(argv[3])};
    if (options.d < 1) throw std::invalid_argument("Invalid width");
    run(options);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
} // namespace bench
