#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include "device.h"

namespace sample {
namespace {

template<class T>
__device__ unsigned int upper(const T *values, unsigned int hi, T q) {
  unsigned int lo = 0;
  while (lo < hi) {
    const unsigned int mid = lo + (hi - lo) / 2;
    if (values[mid] <= q)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

template<class T>
__device__ bool earlier(Triple<T> p, Triple<T> q) {
  if (p.z != q.z) return p.z < q.z;
  if (p.x != q.x) return p.x < q.x;
  return p.y < q.y;
}

template<class T>
__global__ void threshold_kernel(const Triple<T> *rows, unsigned int n, const T *xs, unsigned int nx,
                                 const T *ys, unsigned int ny, const Triple<T> *keys, unsigned int nk,
                                 skyray::Ray *rays, unsigned int *invalid) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Triple<T> q = rows[i];
  if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z)) {
    atomicExch(invalid, 1u);
    rays[i] = {0.5f, 0.5f, 0.5f};
    return;
  }
  unsigned int lo = 0, hi = nk;
  while (lo < hi) {
    const unsigned int mid = lo + (hi - lo) / 2;
    if (earlier(keys[mid], q))
      lo = mid + 1;
    else
      hi = mid;
  }
  rays[i] = {upper(xs, nx, q.x) + 0.5f, upper(ys, ny, q.y) + 0.5f, lo + 0.5f};
}

// Only the named direct CUDA ablation calls this kernel.
template<class T>
__global__ void direct_kernel(const Triple<T> *rows, unsigned int n, const Triple<T> *keys, unsigned int nk,
                              unsigned char *flags, unsigned int *invalid) {
  const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Triple<T> q = rows[i];
  if (!isfinite(q.x) || !isfinite(q.y) || !isfinite(q.z)) {
    atomicExch(invalid, 1u);
    flags[i] = 1;
    return;
  }
  for (unsigned int j = 0; j < nk; ++j) {
    const Triple<T> p = keys[j];
    if (p.x <= q.x && p.y <= q.y && p.z <= q.z && (p.x < q.x || p.y < q.y || p.z < q.z)) {
      flags[i] = 0;
      return;
    }
  }
  flags[i] = 1;
}

struct FlagAt {
  const unsigned char *flags;
  const unsigned int *groups;
  __device__ unsigned char operator()(unsigned int i) const { return flags[groups ? groups[i] : i]; }
};

struct OriginalAt {
  const unsigned int *original;
  __device__ unsigned int operator()(unsigned int i) const { return original ? original[i] : i; }
};

} // namespace

template<class T>
cudaError_t encode_thresholds(const Triple<T> *rows, unsigned int n, const T *xs, unsigned int nx, const T *ys,
                              unsigned int ny, const Triple<T> *keys, unsigned int nk, skyray::Ray *rays,
                              unsigned int *invalid, cudaStream_t stream) {
  threshold_kernel<<<(n + 255) / 256, 256, 0, stream>>>(rows, n, xs, nx, ys, ny, keys, nk, rays, invalid);
  return cudaGetLastError();
}
template cudaError_t encode_thresholds(const Triple<float> *rows, unsigned int n, const float *xs, unsigned int nx, const float *ys,
                              unsigned int ny, const Triple<float> *keys, unsigned int nk, skyray::Ray *rays,
                              unsigned int *invalid, cudaStream_t stream);
template cudaError_t encode_thresholds(const Triple<double> *rows, unsigned int n, const double *xs, unsigned int nx, const double *ys,
                              unsigned int ny, const Triple<double> *keys, unsigned int nk, skyray::Ray *rays,
                              unsigned int *invalid, cudaStream_t stream);

template<class T>
cudaError_t direct_shadow(const Triple<T> *rows, unsigned int n, const Triple<T> *keys, unsigned int nk, unsigned char *flags,
                          unsigned int *invalid, cudaStream_t stream) {
  direct_kernel<<<(n + 255) / 256, 256, 0, stream>>>(rows, n, keys, nk, flags, invalid);
  return cudaGetLastError();
}
template cudaError_t direct_shadow(const Triple<float> *rows, unsigned int n, const Triple<float> *keys, unsigned int nk, unsigned char *flags,
                          unsigned int *invalid, cudaStream_t stream);
template cudaError_t direct_shadow(const Triple<double> *rows, unsigned int n, const Triple<double> *keys, unsigned int nk, unsigned char *flags,
                          unsigned int *invalid, cudaStream_t stream);

cudaError_t select_ids(void *scratch, size_t &bytes, const unsigned char *flags, const unsigned int *groups,
                       const unsigned int *original, unsigned int *out, unsigned int *count, unsigned int n,
                       cudaStream_t stream) {
  const auto i = thrust::make_counting_iterator(0u);
  const auto ids = thrust::make_transform_iterator(i, OriginalAt{original});
  const auto mask = thrust::make_transform_iterator(i, FlagAt{flags, groups});
  return cub::DeviceSelect::Flagged(scratch, bytes, ids, mask, out, count, n, stream);
}

} // namespace sample
