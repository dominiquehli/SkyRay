#pragma once

#include "rank.h"
#include "fusion_launch.h"

namespace fusion {
cudaError_t sample_keys(const float *rows, const Id *members, Id n, sample::Triple<Id> *keys, cudaStream_t stream);
cudaError_t mark_sample_skyline(const sample::Triple<Id> *keys, Id n, unsigned char *keep, cudaStream_t stream);

// For each axis store ~minimum_key and maximum_key. Members, if supplied,
// are original 3D point IDs. All counts passed to this function are positive.
cudaError_t direct_bounds(const float *rows, int width, const Id *members, Id n, Id *out, cudaStream_t stream);
inline cudaError_t direct_bounds(const float *rows, int width, Id n, Id *out, cudaStream_t stream) {
  return direct_bounds(rows, width, nullptr, n, out, stream);
}
cudaError_t direct_vertices(const float *rows, int width, DirectAxes axes, const Id *members, Id n,
                            skyray::Vertex *vertices, cudaStream_t stream);
cudaError_t sample_shadow(const float *rows, Id n, const sample::Triple<Id> *keys, Id count,
                          unsigned char *flags, cudaStream_t stream);
cudaError_t selector_keys(const float *rows, int width, int axis, Id n, float *keys, Id *order, cudaStream_t stream);
template<class T>
cudaError_t project(const T *rows, int width, Id n, Axes axes, sample::Triple<T> *out, cudaStream_t stream);
cudaError_t group_offsets(const Id *scan, Id *offsets, Id n, cudaStream_t stream);
template<class T>
cudaError_t prefix_product(const T *keys, const Id *order, Id n, int axis, double *product, cudaStream_t stream);
cudaError_t choose(const double *product, Id n, Id projection, double *best, Id *choice, cudaStream_t stream);
cudaError_t batch(void *scratch, size_t &bytes, const Id *input, Id n, const Id *choice, Id projection, Id *result,
                  Id *count, cudaStream_t stream);
} // namespace fusion
