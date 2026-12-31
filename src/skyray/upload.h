#pragma once

#include <cstring>
#include "runtime.h"
#include "policy.h"

namespace fusion {
class Staging {
public:
  Staging() = default;
  Staging(const Staging &) = delete;
  Staging &operator=(const Staging &) = delete;
  ~Staging() {
    if (pages_) cudaFreeHost(pages_);
    for (auto event : done_) {
      if (event) cudaEventDestroy(event);
    }
  }

  void send(void *dst, const void *src, size_t bytes, cudaStream_t stream, size_t step) {
    check(cudaHostAlloc(&pages_, 2 * step, cudaHostAllocDefault));
    for (auto &event : done_) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    for (size_t i = 0; i < bytes; i += step) {
      const auto len = std::min(step, bytes - i);
      const auto k = i / step % 2;
      if (i >= 2 * step) check(cudaEventSynchronize(done_[k]));
      auto *ptr = static_cast<char *>(pages_) + k * step;
      std::memcpy(ptr, static_cast<const char *>(src) + i, len);
      check(cudaMemcpyAsync(static_cast<char *>(dst) + i, ptr, len, cudaMemcpyHostToDevice, stream));
      check(cudaEventRecord(done_[k], stream));
    }
    check(cudaStreamSynchronize(stream));
  }

private:
  cudaEvent_t done_[2]{};
  void *pages_ = nullptr;
};

inline void upload_rows(void *dst, const void *src, size_t bytes, cudaStream_t stream) {
  if (stage_upload(bytes)) {
    Staging staging;
    staging.send(dst, src, bytes, stream, 512 * 1024);
  } else {
    check(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream));
  }
}
} // namespace fusion
