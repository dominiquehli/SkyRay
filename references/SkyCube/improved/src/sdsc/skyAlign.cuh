/*
 * skyAlign.h
 *
 *  Created on: May 24, 2016
 *      Author: kenneth
 */

#ifndef SKYALIGN_H_
#define SKYALIGN_H_
#include <cuda.h>
#include "../../../stages.h"
#include <cuda_runtime_api.h>
#include <vector>
#include "../utilities/gpu_struct.h"
#include "../utilities/kernels.cuh"
#include "../utilities/gpu_utilities.h"
#include "../utilities/instrumentation.h"

#include <algorithm>
#include <limits>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <thrust/transform.h>
#include <thrust/reduce.h>
#include <cub/device/device_radix_sort.cuh>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <cstdint>

namespace skyalign_improved {
using Word = std::uint64_t;
using Stages = SkyAlignStages;

// Only the order between different partitions of the same level is unspecified.
// The low word breaks this tie. Stable sorting preserves all within-partition IDs.
__global__ void pack(const Mask *median, const Mask *quartile, const int *ids,
                     Word *keys, Word *values, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  keys[i] = (Word(__popc(median[i])) << 32) | median[i];
  values[i] = (Word(quartile[i]) << 32) | Mask(ids[i]);
}

__global__ void boundaries(const Word *keys, const Word *values, int *groups,
                           int *ids, Mask *quartile, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  groups[i] = i && keys[i] != keys[i - 1];
  ids[i] = int(Mask(values[i]));
  quartile[i] = Mask(values[i] >> 32);
}

__global__ void partitions(const Word *keys, const int *groups, Mask *median,
                           int *starts, int *ends, int *level, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int g = groups[i];
  if (!i || groups[i - 1] != g) {
    starts[g] = i;
    median[g] = Mask(keys[i]);
  }
  if (i + 1 == n || groups[i + 1] != g) {
    ends[g] = i + 1;
    if ((keys[i] >> 32) == (keys[0] >> 32) &&
        (i + 1 == n || (keys[i + 1] >> 32) != (keys[0] >> 32))) *level = g + 1;
  }
}

// Carry a partial dominance across levels. All-strict deletion supersedes it.
// Each original ID belongs to exactly one thread in the current round.
__global__ void classify(const Word *keys, const int *ids, int *status,
                         unsigned char *result, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  bool current = (keys[i] >> 32) == (keys[0] >> 32);
  int id = ids[i];
  if (status[i] == -2) result[id] = 0;
  else if (status[i] == -1) result[id] = 2;
  else if (current && !result[id]) result[id] = 1;
  status[i] = !current && status[i] != -2;
}

struct Keep {
  __device__ bool operator()(int flag) const { return flag != 0; }
};

struct Encode {
  const unsigned char *result;
  __device__ int operator()(int id) const { return result[id] == 2 ? ~id : id; }
};

struct Storage {
  void *data;
  explicit Storage(size_t bytes) { Stages::check(cudaMalloc(&data, bytes)); }
  ~Storage() { cudaFree(data); }
  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;
};

template<int D>
void run(int n, const int *axes, std::vector<unsigned> &skyline, std::vector<unsigned> &extended,
         SDSCGpu &conf, Stages &stages) {
  constexpr int threads = 128;
  auto blocks = [](int count) { return (count + threads - 1) / threads; };
  int *ids = conf.d_index_org;
  int *status = conf.d_new_order;
  float *column = conf.column_stored;
  const auto pitch = conf.data_pitch;
  auto *data = conf.d_data;
#ifndef SKYRAY_TIMING
  stages.begin();
#endif
  Stages::check(cudaMemcpyToSymbol(const_dimensions, axes, D * sizeof(int)));
#ifndef SKYRAY_TIMING
  stages.end(stages.time_host_device);
  stages.bytes_host_device += D * sizeof(int);
  stages.begin();
#endif
  set_original_index<<<blocks(n), threads>>>(ids, n);
  generate_max_pitch<<<blocks(n), threads>>>(data, ids, column, D, n, pitch);
  float limit = thrust::reduce(thrust::device, column, column + n,
                               std::numeric_limits<float>::infinity(), thrust::minimum<float>());
  max_prune<<<blocks(n), threads>>>(data, ids, D, n, pitch, limit);
  const int m = thrust::remove(thrust::device, ids, ids + n, -1) - ids;
#ifndef SKYRAY_TIMING
  stages.end(stages.time_kernel);
#endif
  if (m == 0) return;

  // Reuse a single radix workspace. The three order statistics are read
  // with the upstream integer offsets, including floor(m/4) + floor(m/2).
  size_t bytes = 0;
  float *sorted = reinterpret_cast<float *>(conf.d_index_org_db);
  Stages::check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, column, sorted, m));
  Storage scratch(bytes);
  for (int d = 0; d < D; ++d) {
#ifndef SKYRAY_TIMING
    stages.begin();
#endif
    copy_dimension_pitch<<<blocks(m), threads>>>(column, ids, data, m, pitch, d);
#ifndef SKYRAY_TIMING
    stages.end(stages.time_kernel);
    stages.begin();
#endif
    Stages::check(cub::DeviceRadixSort::SortKeys(scratch.data, bytes, column, sorted, m));
#ifndef SKYRAY_TIMING
    stages.end(stages.time_sort);
    stages.begin();
#endif
    record_median_3<<<1, 1>>>(sorted, conf.pivot, m, d, D);
#ifndef SKYRAY_TIMING
    stages.end(stages.time_kernel);
#endif
  }
  if constexpr (D == 1) {
    compute_single_d<<<blocks(m), threads>>>(sorted, ids, data, m, pitch, 0);
    int count = thrust::remove(thrust::device, ids, ids + m, -1) - ids;
    skyline.resize(count);
    stages.copy(skyline.data(), ids, count * sizeof(int), cudaMemcpyDeviceToHost);
    return;
  }
#ifndef SKYRAY_TIMING
  stages.begin();
#endif
  Mask *first = reinterpret_cast<Mask *>(status);
  Mask *second = conf.second_level;
  distribute_pitch_two_level_median<<<blocks(m), threads>>>(ids, first, second, D, data, m, pitch, conf.pivot);
  // Double-buffered keys and values, partition boundaries, level length and ID history.
  Storage space(size_t(m) * (4 * sizeof(Word) + 2 * sizeof(int)) + sizeof(int) + n);
  auto *keys = static_cast<Word *>(space.data);
  auto *values = keys + m;
  auto *next_keys = values + m;
  auto *next_values = next_keys + m;
  auto *starts = reinterpret_cast<int *>(next_values + m);
  auto *ends = starts + m;
  auto *level = ends + m;
  auto *result = reinterpret_cast<unsigned char *>(level + 1);
  Stages::check(cudaMemsetAsync(result, 0, n));
  pack<<<blocks(m), threads>>>(first, second, ids, keys, values, m);
#ifndef SKYRAY_TIMING
  stages.end(stages.time_kernel);
  stages.begin();
#endif
  thrust::stable_sort_by_key(thrust::device, keys, keys + m, values);
#ifndef SKYRAY_TIMING
  stages.end(stages.time_sort);
  stages.begin();
#endif
  int live = m;
  while (live) {
    int grid = blocks(live);
    boundaries<<<grid, threads>>>(keys, values, status, ids, second, live);
    thrust::inclusive_scan(thrust::device, status, status + live, status);
    partitions<<<grid, threads>>>(keys, status, conf.second_level_sorted, starts, ends, level, live);
    Mask *planes = reinterpret_cast<Mask *>(conf.d_index_org_db);
    if constexpr (D >= 7) {
      // The buffer has n words. Use the scalar loop if padding would exceed it.
      if (size_t((live + 31) / 32) * D <= size_t(n)) {
        transpose_partitions<D><<<grid, threads>>>(conf.second_level_sorted, level, planes);
      } else {
        planes = nullptr;
      }
    } else {
      planes = nullptr;
    }
    total_pruning_moved_data_templated_pitch_two_level_full_warps<D><<<grid, threads>>>(
        conf.second_level_sorted, status, ids, second, ends, starts, data, live, pitch, 0, level, planes);
    classify<<<grid, threads>>>(keys, ids, status, result, live);
    auto from = thrust::make_zip_iterator(thrust::make_tuple(keys, values));
    auto to = thrust::make_zip_iterator(thrust::make_tuple(next_keys, next_values));
    live = thrust::copy_if(thrust::device, from, from + live, status, to, Keep{}) - to;
    std::swap(keys, next_keys);
    std::swap(values, next_values);
  }
  // The host receives only skyline and extended IDs. Zero is a valid ID.
  auto begin = thrust::make_counting_iterator(0);
  int count = thrust::copy_if(thrust::device, begin, begin + n, result, ids, Keep{}) - ids;
  thrust::transform(thrust::device, ids, ids + count, ids, Encode{result});
#ifndef SKYRAY_TIMING
  stages.end(stages.time_kernel);
#endif
  std::vector<int> rows(count);
  stages.copy(rows.data(), ids, count * sizeof(int), cudaMemcpyDeviceToHost);
  skyline.reserve(count);
  for (int id : rows) {
    if (id < 0) extended.push_back(~id);
    else skyline.push_back(id);
  }
}
} // namespace skyalign_improved

#endif
