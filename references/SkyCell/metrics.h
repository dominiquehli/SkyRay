#pragma once

#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <cuda_runtime_api.h>

namespace skycell_bench {

using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Stages {
  double time_adapt = 0, time_sort = 0, time_grid = 0, time_expand = 0, time_region_gpu = 0, time_host_device = 0, time_device_host = 0;
  double time_shrink = 0, time_gather_candidate = 0, time_refine = 0;
  size_t bytes_host_device = 0, bytes_device_host = 0, level_cells = 0, candidate_cells = 0, candidates = 0, occupied = 0;
  size_t bytes_vector_peak = 0, bytes_device_used = 0;
  size_t expanded[7]{}, kept[7]{};
  int levels = 0;
};

inline Stages stages;

inline void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
#ifndef SKYRAY_TIMING
inline cudaEvent_t begin_event{}, end_event{};
inline void start_event() { check(cudaEventRecord(begin_event)); }
inline double time_event() {
  check(cudaEventRecord(end_event));
  check(cudaEventSynchronize(end_event));
  float value = 0;
  check(cudaEventElapsedTime(&value, begin_event, end_event));
  return value;
}
#endif
void checkpoint(const char *phase);
}
