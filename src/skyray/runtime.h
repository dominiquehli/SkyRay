#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <cuda_runtime_api.h>
#include "fusion_launch.h"
#include "observation.h"

namespace fusion {

void check(cudaError_t result);

struct Ledger {
  size_t live = 0, peak = 0;
};

class Buffer {
public:
  explicit Buffer(Ledger &ledger) : ledger_(ledger) {}
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { clear(); }
  void resize(size_t bytes);
  void reserve(size_t bytes) {
    if (bytes > bytes_) resize(bytes);
  }
  void swap_storage(Buffer &other) {
    if (&ledger_ != &other.ledger_) throw std::logic_error("Different device memory ledgers");
    std::swap(data_, other.data_);
    std::swap(bytes_, other.bytes_);
  }
  void clear();
  template<class T> T *as() const { return static_cast<T *>(data_); }
  CUdeviceptr address() const { return reinterpret_cast<CUdeviceptr>(data_); }
  size_t size() const { return bytes_; }

private:
  Ledger &ledger_;
  void *data_ = nullptr;
  size_t bytes_ = 0;
};

enum class Program { Fusion, FusionIQR, Aggregate };

class Runtime {
public:
  Ledger memory;
  cudaStream_t stream{};
  Runtime() = default;
  ~Runtime();
  void init(Program program);
#ifdef SKYRAY_TIMING
  using StageResult = void;
#else
  using StageResult = double;
#endif
  template<class F> StageResult measure(F operation) {
#ifdef SKYRAY_TIMING
    operation();
#else
    return timed_(operation);
#endif
  }

  // A transfer whose result is consumed on the host needs a completion
  // boundary even when there are no observation events.
  template<class F> StageResult readback(F operation) {
#ifdef SKYRAY_TIMING
    operation();
    finish();
#else
    return timed_(operation);
#endif
  }

  void finish() { check(cudaStreamSynchronize(stream)); }
  StageResult build(const Buffer &vertices, Buffer &gas, OptixTraversableHandle &handle);
#ifdef SKYRAY_TIMING
  void trace(const Launch &params, Id count, double *feedback = nullptr);
#else
  double trace(const Launch &params, Id count, double &time_param);
#endif

private:
  template<class F> double timed_(F operation) {
    check(cudaEventRecord(start_, stream));
    operation();
    check(cudaEventRecord(stop_, stream));
    check(cudaEventSynchronize(stop_));
    float time_elapsed = 0;
    check(cudaEventElapsedTime(&time_elapsed, start_, stop_));
    return time_elapsed;
  }
  cudaEvent_t start_{}, stop_{};
  std::shared_ptr<OptixDeviceContext_t> context_;
  OptixModule module_{};
  OptixProgramGroup groups_[5]{};
  OptixPipeline pipeline_{};
  OptixShaderBindingTable table_{};
  Buffer sbt_{memory}, params_{memory};
};
} // namespace fusion
