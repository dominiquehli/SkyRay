// Created by Dominique H. Li on 24/02/2024.
#pragma once

#include <stdexcept>
#include "sdix/subset_query.h"

template<int D, class T = double>
class SDISubset {
public:
  void build(const T *data, int size) {
    if (size < 0 || (size && !data)) throw std::invalid_argument("Invalid SDI-Subset input");
    size_ = size;
    build(data);
  }

  void build(const T *data) {
    if (size_ && !data) throw std::invalid_argument("Invalid SDI-Subset input");
    index_(data, size_);
  }

  Skyline<D, T> query() const {
    return SubsetQuery<D, T>(index_)();
  }

private:
  Index<D, T> index_;
  int size_ = 0;
};
