#include <algorithm>
#include <cub/device/device_select.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include "fusion_device.h"
#include "direct_geometry.h"

namespace fusion {
namespace {
constexpr Id threads = 256;
Id blocks(Id n) {
  return (n + threads - 1) / threads;
}

template<class T>
__global__ void finite_kernel(const T *rows, size_t values, resident::Totals *totals) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < values; i += size_t(blockDim.x) * gridDim.x) {
    if (!isfinite(rows[i])) atomicExch(&totals->invalid, 1u);
  }
}

template<class T>
__global__ void project_kernel(const T *rows, int d, Id n, Axes a, sample::Triple<T> *out) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    auto *p = rows + size_t(i) * d;
    out[i] = {p[a.x], p[a.y], p[a.z]};
  }
}

__global__ void offset_kernel(const Id *scan, Id *offsets, Id n) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!i || scan[i] != scan[i - 1]) offsets[scan[i] - 1] = i;
  if (i + 1 == n) offsets[scan[i]] = n;
}

template<class T>
__global__ void product_kernel(const T *keys, const Id *order, Id n, int axis, double *out) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Id lo = i + 1;
  if (lo < n && keys[lo] == keys[i]) {
    Id hi = n;
    while (lo < hi) {
      const Id mid = lo + (hi - lo) / 2;
      if (keys[mid] <= keys[i])
        lo = mid + 1;
      else
        hi = mid;
    }
  }
  // Sorting starts with y. The common N^3 denominator cancels.
  const Id row = order[i];
  out[row] = axis == 1 ? double(lo) : out[row] * double(lo);
}

__global__ void choice_kernel(const double *product, Id n, Id projection, double *best, Id *choice) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && (projection == 0 || product[i] < best[i])) {
    choice[i] = projection;
    best[i] = product[i];
  }
}

// A grid stride is a whole number of rows. Adjacent lanes read adjacent
// coordinates. Each thread accumulates in registers before updating its axis.
// NaNs and infinities sort outside the finite interval on either side.
template<bool Subset>
__global__ void bounds_kernel(const float *rows, unsigned width, const Id *members, size_t values,
                              unsigned stride, Id *out) {
  const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= stride) return;
  Id lo = ~Id{0}, hi = 0;
  for (size_t i = lane; i < values; i += stride) {
    size_t index = i;
    if constexpr (Subset) index = size_t(members[i / 3]) * 3 + i % 3;
    const Id key = comparison_key(rows[index]);
    lo = key < lo ? key : lo;
    hi = key > hi ? key : hi;
  }
  const unsigned d = lane % width;
  atomicMax(out + d, ~lo);
  atomicMax(out + width + d, hi);
}

template<bool Clamp>
__global__ void direct_vertices_kernel(const float *rows, int width, DirectAxes axes, const Id *members,
                                       Id n, skyray::Vertex *vertices) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) direct_triangle<Clamp>(vertices + size_t(i) * 3, axes, rows + size_t(members ? members[i] : i) * width);
}

__global__ void sample_shadow_kernel(const float *rows, Id n, const sample::Triple<Id> *keys, Id count,
                                     unsigned char *flags) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float *row = rows + size_t(i) * 3;
  // Keep invalid input visible to the residual bounds check even if a sample
  // would otherwise prune it. The public library accepts only finite values.
  if (!isfinite(row[0]) || !isfinite(row[1]) || !isfinite(row[2])) {
    flags[i] = 1;
    return;
  }
  const Id x = comparison_key(row[0]), y = comparison_key(row[1]), z = comparison_key(row[2]);
  for (Id j = 0; j < count; ++j) {
    const auto p = keys[j];
    if (p.x <= x && p.y <= y && p.z <= z && (p.x != x || p.y != y || p.z != z)) {
      flags[i] = 0;
      return;
    }
  }
  flags[i] = 1;
}

__global__ void selector_keys_kernel(const float *rows, int width, int axis, Id n, float *keys, Id *order) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float value = rows[size_t(i) * width + axis];
    keys[i] = (float_bits(value) & 0x7fffffffu) ? value : 0.0f;
    order[i] = i;
  }
}

struct RowAt {
  const Id *ids;
  __device__ Id operator()(Id i) const { return ids ? ids[i] : i; }
};
struct Assigned {
  const Id *choice;
  Id projection;
  __device__ bool operator()(Id id) const { return choice[id] == projection; }
};
} // namespace

cudaError_t direct_bounds(const float *rows, int width, const Id *members, Id n, Id *out, cudaStream_t stream) {
  if (!n || width < 3 || (members && width != 3)) return cudaErrorInvalidValue;
  const unsigned step = std::min(n, std::max(1u, 65536u / unsigned(width))) * unsigned(width);
  const size_t values = size_t(n) * width;
  const auto error = cudaMemsetAsync(out, 0, 2 * size_t(width) * sizeof(Id), stream);
  if (error != cudaSuccess) return error;
  if (members) {
    bounds_kernel<true><<<blocks(step), threads, 0, stream>>>(rows, width, members, values, step, out);
  } else {
    bounds_kernel<false><<<blocks(step), threads, 0, stream>>>(rows, width, nullptr, values, step, out);
  }
  return cudaGetLastError();
}

cudaError_t direct_vertices(const float *rows, int width, DirectAxes axes, const Id *members, Id n,
                            skyray::Vertex *vertices, cudaStream_t stream) {
  if (axes.clamp) {
    direct_vertices_kernel<true><<<blocks(n), threads, 0, stream>>>(rows, width, axes, members, n, vertices);
  } else {
    direct_vertices_kernel<false><<<blocks(n), threads, 0, stream>>>(rows, width, axes, members, n, vertices);
  }
  return cudaGetLastError();
}
cudaError_t sample_shadow(const float *rows, Id n, const sample::Triple<Id> *keys, Id count,
                          unsigned char *flags, cudaStream_t stream) {
  sample_shadow_kernel<<<blocks(n), threads, 0, stream>>>(rows, n, keys, count, flags);
  return cudaGetLastError();
}
cudaError_t selector_keys(const float *rows, int width, int axis, Id n, float *keys, Id *order, cudaStream_t stream) {
  selector_keys_kernel<<<blocks(n), threads, 0, stream>>>(rows, width, axis, n, keys, order);
  return cudaGetLastError();
}
template<class T>
cudaError_t validate(const T *rows, size_t values, resident::Totals *totals, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(std::min(size_t(65535), (values + threads - 1) / threads));
  finite_kernel<<<grid, threads, 0, stream>>>(rows, values, totals);
  return cudaGetLastError();
}
template cudaError_t validate(const float *rows, size_t values, resident::Totals *totals, cudaStream_t stream);
template cudaError_t validate(const double *rows, size_t values, resident::Totals *totals, cudaStream_t stream);
template<class T>
cudaError_t project(const T *rows, int d, Id n, Axes a, sample::Triple<T> *out, cudaStream_t stream) {
  project_kernel<<<blocks(n), threads, 0, stream>>>(rows, d, n, a, out);
  return cudaGetLastError();
}
template cudaError_t project(const float *rows, int d, Id n, Axes a, sample::Triple<float> *out, cudaStream_t stream);
template cudaError_t project(const double *rows, int d, Id n, Axes a, sample::Triple<double> *out, cudaStream_t stream);
cudaError_t group_offsets(const Id *scan, Id *offsets, Id n, cudaStream_t stream) {
  offset_kernel<<<blocks(n), threads, 0, stream>>>(scan, offsets, n);
  return cudaGetLastError();
}
template<class T>
cudaError_t prefix_product(const T *keys, const Id *order, Id n, int axis, double *product, cudaStream_t stream) {
  product_kernel<<<blocks(n), threads, 0, stream>>>(keys, order, n, axis, product);
  return cudaGetLastError();
}
template cudaError_t prefix_product(const float *, const Id *, Id, int, double *, cudaStream_t);
template cudaError_t prefix_product(const double *, const Id *, Id, int, double *, cudaStream_t);

cudaError_t choose(const double *product, Id n, Id projection, double *best, Id *choice, cudaStream_t stream) {
  choice_kernel<<<blocks(n), threads, 0, stream>>>(product, n, projection, best, choice);
  return cudaGetLastError();
}
cudaError_t batch(void *scratch, size_t &bytes, const Id *input, Id n, const Id *choice, Id projection, Id *result,
                  Id *count, cudaStream_t stream) {
  auto ids = thrust::make_transform_iterator(thrust::make_counting_iterator(0u), RowAt{input});
  return cub::DeviceSelect::If(scratch, bytes, ids, result, count, n, Assigned{choice, projection}, stream);
}
} // namespace fusion
