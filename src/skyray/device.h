#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include "geometry.h"

namespace sample {

template<class T>
struct Triple {
  T x, y, z;
};
static_assert(sizeof(Triple<float>) == 3 * sizeof(float));
static_assert(sizeof(Triple<double>) == 3 * sizeof(double));

template<class T>
cudaError_t encode_thresholds(const Triple<T> *rows, unsigned int n, const T *xs, unsigned int nx, const T *ys,
                              unsigned int ny, const Triple<T> *keys, unsigned int nk, skyray::Ray *rays,
                              unsigned int *invalid, cudaStream_t stream);
template<class T>
cudaError_t direct_shadow(const Triple<T> *rows, unsigned int n, const Triple<T> *keys, unsigned int nk, unsigned char *flags,
                          unsigned int *invalid, cudaStream_t stream);
cudaError_t select_ids(void *scratch, size_t &bytes, const unsigned char *flags, const unsigned int *groups,
                       const unsigned int *original, unsigned int *out, unsigned int *count, unsigned int n,
                       cudaStream_t stream);

} // namespace sample
