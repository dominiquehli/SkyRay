#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <memory>
#include <vector>
#include "geometry.h"

namespace skyray {

struct DeviceMetrics {
  double time_host_device = 0, time_bvh = 0, time_compact = 0, time_device_host = 0;
  size_t bytes_build = 0, bytes_gas = 0, bytes_peak_explicit = 0, bytes_used_sampled = 0;
};

class TriangleIndex {
public:
  TriangleIndex();
  ~TriangleIndex();
  void build(const std::vector<Vertex> &vertices, bool compact);
  void prepare(const std::vector<Ray> &rays);
  void build_device(const Vertex *vertices, size_t count);
  void prepare_resident(const Ray *rays, unsigned int count);
  void prepare_sample(unsigned int count);
  Ray *device_rays() const;
  const unsigned char *device_flags() const;
  cudaStream_t stream() const;
  size_t bytes_live() const;
#ifdef SKYRAY_TIMING
  void query();
#else
  double query();
#endif
  std::vector<unsigned char> download();
  const DeviceMetrics &metrics() const;
  static int sdk_version();

private:
  void build_(const Vertex *host, const Vertex *device, size_t count, bool compact);
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace skyray
