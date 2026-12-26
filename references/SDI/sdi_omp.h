//
// Created by Dominique H. Li on 24/02/2025.
//
#pragma once

#include <stdexcept>
#include "skyline.h"
#include "sdix/index_omp.h"
#include "sdix/query_omp.h"

template<int D, class T = double>
class SDI {
public:
  SDI(): query_(index_) {}

  void build(const T *data, int size) {
    if (size < 0 || (size && !data)) throw std::invalid_argument("Invalid SDI input");
    size_ = size;
    build(data);
  }

  void build(const T *data) {
    index_(data, size_);
  }

  Skyline<D, T> query() {
    return query_();
  }

private:
  Index<D, T> index_;
  Query<D, T> query_;
  int size_ = 0;
};
