#pragma once

#include <array>
#include <vector>
#include "metrics.h"

class DataSet3;
namespace skycell_bench {
using Point = std::array<double, 3>;
static_assert(sizeof(Point) == 3 * sizeof(double), "Binary rows must contain three packed doubles");

struct Runtime {
  Runtime() {
    check(cudaFree(nullptr));
#ifndef SKYRAY_TIMING
    check(cudaEventCreate(&begin_event));
    try { check(cudaEventCreate(&end_event)); }
    catch (...) { cudaEventDestroy(begin_event); throw; }
#endif
  }
  ~Runtime() {
#ifndef SKYRAY_TIMING
    cudaEventDestroy(end_event);
    cudaEventDestroy(begin_event);
#endif
  }
};

std::vector<size_t> query(DataSet3 &index, double &time_extract);
} // namespace skycell_bench
