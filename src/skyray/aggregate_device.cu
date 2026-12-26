#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/transform_iterator.h>
#include "aggregate_device.h"

namespace aggregate {
namespace {
constexpr Id threads = 256;
Id blocks(Id n) {
  return (n + threads - 1) / threads;
}

struct Magnitude {
  __device__ double operator()(double x) const { return isfinite(x) ? fabs(x) : CUDART_INF; }
};

struct Total {
  __device__ Key operator()(const Triple &p) const { return p.axis[0] + p.axis[1] + p.axis[2]; }
};

__global__ void scale_kernel(Scale *scale, resident::Totals *status) {
  if (!isfinite(scale->maximum)) {
    status->invalid = 1;
    scale->shift = 0;
    return;
  }
  int exponent = 0;
  frexp(scale->maximum, &exponent);
  scale->shift = scale->maximum == 0 ? 0 : 40 - exponent;
}

template<class T>
__global__ void transform_kernel(const T *rows, Id n, int width, const Scale *scale, Triple *out,
                                 resident::Totals *status) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  Triple p{};
  for (int j = 0; j < 3; ++j) {
    for (int d = j * width / 3; d < (j + 1) * width / 3; ++d) {
      const double v = floor(scalbn(static_cast<double>(rows[size_t(i) * width + d]), scale->shift));
      if (!isfinite(v) || fabs(v) > 0x1p40) {
        atomicExch(&status->invalid, 1u);
        continue;
      }
      p.axis[j] += static_cast<Key>(v);
    }
  }
  out[i] = p;
}

__global__ void key_kernel(const Triple *rows, Id *order, Key *out, Id n, int axis) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (axis == 1) order[i] = i;
  out[i] = rows[order[i]].axis[axis];
}

__global__ void boundary_kernel(const Triple *rows, const Id *order, const Key *sorted, Id *heads, Id n, int axis) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  bool head = !i || sorted[i] != sorted[i - 1];
  if (!head && axis == 2) {
    const Triple p = rows[order[i]], q = rows[order[i - 1]];
    head = p.axis[0] != q.axis[0] || p.axis[1] != q.axis[1];
  }
  heads[i] = head;
}

__global__ void unique_kernel(const Key *sorted, const Id *ranks, Key *unique, Id n) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && (!i || ranks[i] != ranks[i - 1])) unique[ranks[i] - 1] = sorted[i];
}

__device__ Id upper_rank(const Key *unique, Id size, Key threshold) {
  Id lo = 0, hi = size;
  while (lo < hi) {
    const Id mid = lo + (hi - lo) / 2;
    if (unique[mid] <= threshold)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

__global__ void geometry_kernel(const Triple *rows, const Scale *scale, const Id *xs, const Id *ys, const Id *reps,
                                const Key *ux, const Key *uy, resident::Totals dims, bool bounded,
                                skyray::Vertex *vertices, skyray::Ray *rays) {
  const Id g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= dims.axis[2]) return;
  const Id row = reps[g];
  Id last_x = dims.axis[0], last_y = dims.axis[1];
  if (bounded) {
    const Triple p = rows[row];
    const Key delta = scale->total_max - Total{}(p);
    last_x = upper_rank(ux, last_x, p.axis[0] + delta);
    last_y = upper_rank(uy, last_y, p.axis[1] + delta);
  }
  const float x = xs[row], y = ys[row], z = g + 1;
  const float right = last_x + 1, top = last_y + 1;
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
cudaError_t maximum(void *scratch, size_t &bytes, const T *rows, size_t size, Scale *scale, cudaStream_t stream) {
  auto values = thrust::make_transform_iterator(rows, Magnitude{});
  return cub::DeviceReduce::Max(scratch, bytes, values, &scale->maximum, size, stream);
}

template<class T>
cudaError_t transform(const T *rows, Id n, int width, Scale *scale, Triple *out, resident::Totals *status,
                      cudaStream_t stream) {
  scale_kernel<<<1, 1, 0, stream>>>(scale, status);
  auto error = cudaGetLastError();
  if (error != cudaSuccess) return error;
  transform_kernel<<<blocks(n), threads, 0, stream>>>(rows, n, width, scale, out, status);
  return cudaGetLastError();
}

cudaError_t total_max(void *scratch, size_t &bytes, const Triple *rows, Id n, Scale *scale, cudaStream_t stream) {
  auto values = thrust::make_transform_iterator(rows, Total{});
  return cub::DeviceReduce::Max(scratch, bytes, values, &scale->total_max, n, stream);
}

cudaError_t keys(const Triple *rows, Id *order, Key *out, Id n, int axis, cudaStream_t stream) {
  key_kernel<<<blocks(n), threads, 0, stream>>>(rows, order, out, n, axis);
  return cudaGetLastError();
}

cudaError_t sort(void *scratch, size_t &bytes, Key *keys, Key *sorted, Id *order, Id *next, Id n, cudaStream_t stream) {
  return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys, sorted, order, next, n, 0, 64, stream);
}

cudaError_t boundaries(const Triple *rows, const Id *order, const Key *sorted, Id *heads, Id n, int axis,
                       cudaStream_t stream) {
  boundary_kernel<<<blocks(n), threads, 0, stream>>>(rows, order, sorted, heads, n, axis);
  return cudaGetLastError();
}

cudaError_t unique_keys(const Key *sorted, const Id *ranks, Key *unique, Id n, cudaStream_t stream) {
  unique_kernel<<<blocks(n), threads, 0, stream>>>(sorted, ranks, unique, n);
  return cudaGetLastError();
}

cudaError_t geometry(const Triple *rows, const Scale *scale, const Id *xs, const Id *ys, const Id *reps, const Key *ux,
                     const Key *uy, resident::Totals dims, bool bounded, skyray::Vertex *vertices, skyray::Ray *rays,
                     cudaStream_t stream) {
  geometry_kernel<<<blocks(dims.axis[2]), threads, 0, stream>>>(rows, scale, xs, ys, reps, ux, uy, dims, bounded,
                                                                vertices, rays);
  return cudaGetLastError();
}
template cudaError_t maximum(void *, size_t &, const float *, size_t, Scale *, cudaStream_t);
template cudaError_t transform(const float *, Id, int, Scale *, Triple *, resident::Totals *, cudaStream_t);
template cudaError_t maximum(void *, size_t &, const double *, size_t, Scale *, cudaStream_t);
template cudaError_t transform(const double *, Id, int, Scale *, Triple *, resident::Totals *, cudaStream_t);
} // namespace aggregate
