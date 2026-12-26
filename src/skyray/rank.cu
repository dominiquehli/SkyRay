#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include "rank.h"

namespace resident {
namespace {

constexpr Id threads = 256;
Id blocks(Id n) {
  return (n + threads - 1) / threads;
}

template<class T>
__global__ void gather_kernel(const Triple<T> *raw, const Id *original, Triple<T> *rows, Id n) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) rows[i] = raw[original[i]];
}

template<class T>
__global__ void key_kernel(const Triple<T> *rows, Id *order, T *keys, Id n, int axis, Totals *totals) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (axis == 1) order[i] = i;
  const Triple<T> p = rows[order[i]];
  if (axis == 1 && (!isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z))) atomicExch(&totals->invalid, 1u);
  const T v = axis == 1 ? p.y : axis == 0 ? p.x : p.z;
  // Give both signed zeros the same radix key, including at the most significant pass.
  keys[i] = v == T(0) ? T(0) : v;
}

template<class T>
__global__ void head_kernel(const Triple<T> *rows, const Id *order, const T *sorted, Id *heads, Id n, int axis) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!i || sorted[i] != sorted[i - 1]) {
    heads[i] = 1;
  } else if (axis == 2) {
    const Triple<T> p = rows[order[i]], q = rows[order[i - 1]];
    heads[i] = p.x != q.x || p.y != q.y;
  } else {
    heads[i] = 0;
  }
}

__global__ void scatter_kernel(const Id *order, const Id *ranks, Id *by_row, Id *reps, Totals *totals, Id n, int axis) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Id rank = ranks[i];
  if (axis == 2) {
    by_row[order[i]] = rank - 1;
    if (!i || rank != ranks[i - 1]) reps[rank - 1] = order[i];
  } else {
    by_row[order[i]] = rank;
  }
  if (i == n - 1) totals->axis[axis] = rank;
}

__global__ void geometry_kernel(const Id *xs, const Id *ys, const Id *reps, Totals totals, skyray::Vertex *vertices,
                                skyray::Ray *rays) {
  const Id g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= totals.axis[2]) return;
  const float x = xs[reps[g]], y = ys[reps[g]], z = g + 1;
  const float right = totals.axis[0] + 1, top = totals.axis[1] + 1;
  const skyray::Vertex a{x, y, z}, b{right, y, z}, c{right, top, z}, d{x, top, z};
  auto *v = vertices + 6 * g;
  v[0] = a;
  v[1] = b;
  v[2] = c;
  v[3] = a;
  v[4] = c;
  v[5] = d;
  rays[g] = {x + 0.5f, y + 0.5f, z - 0.5f};
}

} // namespace

template<class T>
cudaError_t gather_rows(const Triple<T> *raw, const Id *original, Triple<T> *rows, Id n, cudaStream_t stream) {
  gather_kernel<<<blocks(n), threads, 0, stream>>>(raw, original, rows, n);
  return cudaGetLastError();
}
template cudaError_t gather_rows(const Triple<float> *raw, const Id *original, Triple<float> *rows, Id n, cudaStream_t stream);
template cudaError_t gather_rows(const Triple<double> *raw, const Id *original, Triple<double> *rows, Id n, cudaStream_t stream);

template<class T>
cudaError_t make_keys(const Triple<T> *rows, Id *order, T *keys, Id n, int axis, Totals *totals,
                      cudaStream_t stream) {
  key_kernel<<<blocks(n), threads, 0, stream>>>(rows, order, keys, n, axis, totals);
  return cudaGetLastError();
}
template cudaError_t make_keys(const Triple<float> *rows, Id *order, float *keys, Id n, int axis, Totals *totals,
                      cudaStream_t stream);
template cudaError_t make_keys(const Triple<double> *rows, Id *order, double *keys, Id n, int axis, Totals *totals,
                      cudaStream_t stream);

template<class T>
cudaError_t sort_pairs(void *temp, size_t &bytes, T *keys, T *sorted, Id *order, Id *next, Id n,
                       cudaStream_t stream) {
  return cub::DeviceRadixSort::SortPairs(temp, bytes, keys, sorted, order, next, n, 0, sizeof(T) * 8, stream);
}

template cudaError_t sort_pairs(void *, size_t &, float *, float *, Id *, Id *, Id, cudaStream_t);
template cudaError_t sort_pairs(void *, size_t &, double *, double *, Id *, Id *, Id, cudaStream_t);

template<class T>
cudaError_t boundaries(const Triple<T> *rows, const Id *sorted_ids, const T *sorted, Id *heads, Id n, int axis,
                       cudaStream_t stream) {
  head_kernel<<<blocks(n), threads, 0, stream>>>(rows, sorted_ids, sorted, heads, n, axis);
  return cudaGetLastError();
}
template cudaError_t boundaries(const Triple<float> *rows, const Id *sorted_ids, const float *sorted, Id *heads, Id n, int axis,
                       cudaStream_t stream);
template cudaError_t boundaries(const Triple<double> *rows, const Id *sorted_ids, const double *sorted, Id *heads, Id n, int axis,
                       cudaStream_t stream);

cudaError_t dense_scan(void *temp, size_t &bytes, Id *heads, Id n, cudaStream_t stream) {
  return cub::DeviceScan::InclusiveSum(temp, bytes, heads, heads, n, stream);
}

cudaError_t scatter_ranks(const Id *order, const Id *ranks, Id *by_row, Id *representatives, Totals *totals, Id n,
                          int axis, cudaStream_t stream) {
  scatter_kernel<<<blocks(n), threads, 0, stream>>>(order, ranks, by_row, representatives, totals, n, axis);
  return cudaGetLastError();
}

cudaError_t encode_groups(const Id *xs, const Id *ys, const Id *representatives, Totals totals,
                          skyray::Vertex *vertices, skyray::Ray *rays, cudaStream_t stream) {
  geometry_kernel<<<blocks(totals.axis[2]), threads, 0, stream>>>(xs, ys, representatives, totals, vertices, rays);
  return cudaGetLastError();
}

} // namespace resident
