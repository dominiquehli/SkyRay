// Created by Dominique H. Li on 24/02/2025.
#pragma once

#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

template<class T = double>
class Dataset {
public:
  explicit Dataset(const char *filename) {
    std::ifstream in(filename);
    if (!in) throw std::runtime_error(std::string("Cannot open input: ") + filename);
    std::string line;
    size_t number = 0;
    while (std::getline(in, line)) {
      ++number;
      if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
      const size_t start = data_.size();
      if (line.find(',') != std::string::npos) {
        size_t first = 0;
        for (;;) {
          const auto end = line.find(',', first);
          append_(std::string_view(line).substr(first, end - first), number);
          if (end == std::string::npos) break;
          first = end + 1;
        }
      } else {
        std::istringstream input(line);
        std::string field;
        while (input >> field) append_(field, number);
      }
      const size_t columns = data_.size() - start;
      if (!columns || columns > std::numeric_limits<int>::max() || (size_ && columns != size_t(width_))) {
        throw std::invalid_argument("Inconsistent width on line " + std::to_string(number));
      }
      if (size_ == std::numeric_limits<int>::max()) throw std::length_error("Too many rows");
      width_ = static_cast<int>(columns);
      ++size_;
    }
    if (in.bad()) throw std::runtime_error("Input read failed");
  }

  // Convert the common resident representation inside the timed build.
  template<class U>
  explicit Dataset(const Dataset<U> &other)
      : data_(other.values().begin(), other.values().end()), size_(other.size()), width_(other.width()) {}

  T *data() { return data_.data(); }
  const T *data() const { return data_.data(); }
  const std::vector<T> &values() const { return data_; }
  [[nodiscard]] int size() const { return size_; }
  [[nodiscard]] int width() const { return width_; }

private:
  std::vector<T> data_;
  int size_ = 0;
  int width_ = 0;

  void append_(std::string_view field, size_t line) {
    const auto first = field.find_first_not_of(" \t\r");
    if (first != field.npos) field = field.substr(first, field.find_last_not_of(" \t\r") - first + 1);
    if (field.size() > 1 && field.front() == '+' && field[1] != '-') field.remove_prefix(1);
    T value{};
    const auto result = std::from_chars(field.data(), field.data() + field.size(), value);
    if (result.ec != std::errc{} || result.ptr != field.data() + field.size() || !std::isfinite(value)) {
      throw std::invalid_argument("Expected a finite number on line " + std::to_string(line));
    }
    data_.push_back(value);
  }
};
