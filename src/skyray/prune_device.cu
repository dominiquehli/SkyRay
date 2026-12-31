#include <algorithm>
#include <cuda_runtime.h>
#include "prune.h"
#include "direct_geometry.h"

namespace fusion {
namespace {

// Common widths fit in registers. Larger inputs use the same comparisons directly from rows.
template<int D, bool Count>
__global__ void filter_kernel(const float *rows, int width, const Id *input, Id n, const Id *keys,
                              Id first, Id second, bool next, unsigned char *keep, PruneWork *work) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Id id = input ? input[i] : i;
  const float *row = rows + size_t(id) * width;
  Id target[D ? D : 1];
  const int d = D ? D : width;
  if constexpr (D) {
    for (int j = 0; j < D; ++j) target[j] = comparison_key(row[j]);
  }
  Id removed = 0;
  PruneWork stats{};
  if constexpr (Count) {
    if (next) stats = work[id];
  }
  for (Id k = 0; k < first + second; ++k) {
    if constexpr (Count) {
      if (k < first) ++stats.first;
      else ++stats.second;
    }
    const Id *p = keys + size_t(k) * d;
    bool possible = true, strict = false;
    for (int j = 0; j < d; ++j) {
      const Id q = D ? target[j] : comparison_key(row[j]);
      if constexpr (Count) ++stats.coordinates;
      if (p[j] > q) {
        possible = false;
        break;
      }
      strict |= p[j] < q;
    }
    if (possible && strict) {
      removed = k < first ? 1 : 2;
      break;
    }
  }
  keep[i] = !removed;
  if constexpr (Count) {
    stats.removed = removed;
    work[id] = stats;
  }
}

__global__ void sample_kernel(const Id *members, const Id *positions, Id *selected, Id n) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) selected[i] = members[positions[i]];
}

__global__ void gather_kernel(const float *rows, int width, const Id *ids, size_t values, float *out) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < values; i += size_t(blockDim.x) * gridDim.x) {
    out[i] = rows[size_t(ids[i / width]) * width + i % width];
  }
}

template<int D>
cudaError_t dispatch(const float *rows, int width, const Id *input, Id n, const Id *keys,
                     Id first, Id second, bool next, unsigned char *keep, PruneWork *work, cudaStream_t stream) {
  const Id blocks = (n + 255) / 256;
#ifndef SKYRAY_TIMING
  if (work) {
    filter_kernel<D, true><<<blocks, 256, 0, stream>>>(rows, width, input, n, keys, first, second, next, keep, work);
  } else {
#endif
    filter_kernel<D, false><<<blocks, 256, 0, stream>>>(rows, width, input, n, keys, first, second, next, keep, nullptr);
#ifndef SKYRAY_TIMING
  }
#endif
  return cudaGetLastError();
}
} // namespace

cudaError_t filter_rows(const float *rows, int width, const Id *input, Id n, const Id *keys,
                        Id first, Id second, bool next, unsigned char *keep, PruneWork *work, cudaStream_t stream) {
  auto launch = width == 4 ? dispatch<4> : width == 6 ? dispatch<6> : width == 8 ? dispatch<8> : width == 12 ? dispatch<12> : width == 24 ? dispatch<24> : dispatch<0>;
  return launch(rows, width, input, n, keys, first, second, next, keep, work, stream);
}

cudaError_t sample_members(const Id *members, const Id *positions, Id *selected, Id n, cudaStream_t stream) {
  sample_kernel<<<(n + 255) / 256, 256, 0, stream>>>(members, positions, selected, n);
  return cudaGetLastError();
}

cudaError_t gather_rows(const float *rows, int width, const Id *ids, Id n, float *out, cudaStream_t stream) {
  const size_t values = size_t(n) * width;
  const int blocks = std::min<size_t>(65535, (values + 255) / 256);
  gather_kernel<<<blocks, 256, 0, stream>>>(rows, width, ids, values, out);
  return cudaGetLastError();
}
} // namespace fusion
