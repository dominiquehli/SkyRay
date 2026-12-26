#pragma once

#include <cstddef>
#include <deque>
#include <stdexcept>
#include <cuda_runtime.h>

// Time the existing stream operations. Only explicit copies are counted.
class SkyAlignStages {
public:
#ifdef SKYRAY_TIMING
  void copy(void *dst, const void *src, size_t bytes, cudaMemcpyKind direction) {
    check(cudaMemcpy(dst, src, bytes, direction));
  }

private:
#else
  void reset() {
    used_ = 0;
    time_kernel = time_sort = time_host_device = time_device_host = 0;
    bytes_host_device = bytes_device_host = 0;
  }

  void begin() {
    if (used_ == events_.size()) events_.emplace_back();
    check(cudaEventRecord(events_[used_].start.handle));
  }

  void end(double &elapsed) {
    auto &interval = events_[used_++];
    check(cudaEventRecord(interval.stop.handle));
    interval.total = &elapsed;
  }

  // Read completed events after the native query synchronization and wall clock.
  void collect() {
    for (size_t i = 0; i < used_; ++i) {
      const auto &interval = events_[i];
      float value = 0;
      check(cudaEventElapsedTime(&value, interval.start.handle, interval.stop.handle));
      *interval.total += value;
    }
  }

  void copy(void *dst, const void *src, size_t bytes, cudaMemcpyKind direction) {
    begin();
    check(cudaMemcpy(dst, src, bytes, direction));
    if (direction == cudaMemcpyHostToDevice) {
      end(time_host_device);
      bytes_host_device += bytes;
    } else {
      end(time_device_host);
      bytes_device_host += bytes;
    }
  }

  double time_kernel = 0, time_sort = 0, time_host_device = 0, time_device_host = 0;
  size_t bytes_host_device = 0, bytes_device_host = 0;

private:
  struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
    ~Event() { cudaEventDestroy(handle); }
  };
  struct Interval {
    Event start, stop;
    double *total = nullptr;
  };
  std::deque<Interval> events_{64};
  size_t used_ = 0;

#endif
public:
  static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};
