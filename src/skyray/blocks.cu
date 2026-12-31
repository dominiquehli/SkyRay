#include <algorithm>
#include <chrono>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include "blocks.h"
#include "policy.h"
#include "direct_geometry.h"

namespace fusion {
namespace {
constexpr Id tile = 1024;
constexpr Id bins = 32;
constexpr Id full = 0xffffffffu;
constexpr Id threads = 128;
using Bin = unsigned char;
using skyray::Ray;
using skyray::Vertex;

// The probes affect the partition only. Every finite binary32 value maps
// monotonically even with ties, repeated probes or a constant dimension.
__global__ void quantiles(const float *rows, Id n, Id width, Id *cuts) {
  using Sort = cub::BlockRadixSort<Id, 256, 4>;
  __shared__ typename Sort::TempStorage temp;
  Id values[4];
  for (int j = 0; j < 4; ++j) {
    const Id i = (size_t(4 * threadIdx.x + j) * n) / 1024;
    values[j] = comparison_key(rows[size_t(i) * width + blockIdx.x]);
  }
  Sort(temp).Sort(values);
  if (threadIdx.x % 8 == 7) cuts[blockIdx.x * bins + threadIdx.x / 8] = values[3];
}

__global__ void encode(const float *rows, size_t count, Id width, const Id *cuts, Bin *codes) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(blockDim.x) * gridDim.x) {
    const Id key = comparison_key(rows[i]);
    const Id *base = cuts + (i % width) * bins;
    Id pos = 0;
    for (Id step = 16; step; step >>= 1) {
      if (base[pos + step - 1] < key) pos += step;
    }
    codes[i] = pos;
  }
}

__device__ uint3 axes(const Bin *row, Id width, Id j) {
  const Id i = j * 3;
  return make_uint3(row[i % width], row[(i + 1) % width], row[(i + 2) % width]);
}

__device__ Id spread(Id x) {
  x = (x | (x << 8)) & 0x100f;
  x = (x | (x << 4)) & 0x10c3;
  return (x | (x << 2)) & 0x1249;
}

__global__ void morton(const Bin *codes, Id n, Id width, Id projections, Id *keys, Id *ids) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto *row = codes + size_t(i) * width;
  Id best = ~0u;
  for (Id j = 0; j < projections; ++j) {
    const auto v = axes(row, width, j);
    const Id key = spread(v.x) | (spread(v.y) << 1) | (spread(v.z) << 2);
    keys[size_t(j) * n + i] = key;
    const Id score = (v.x + 1) * (v.y + 1) * (v.z + 1);
    if (score < best) {
      best = score;
      keys[size_t(projections) * n + i] = (j << 15) | key;
    }
  }
  ids[i] = i;
}

// Each output word identifies 32 rows in Morton order. Five ballots
// describe all threshold tests. Each lane constructs one inclusive prefix.
__global__ void prefixes(const Bin *codes, const Id *order, Id n, Id width, Id words, Id *masks) {
  const Id lane = threadIdx.x % 32;
  // Traverse several axes of the same Morton segment while its rows are cached.
  const size_t linear = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
  const Id segment = linear / width;
  const Id i = segment * blockDim.x + threadIdx.x;
  const Id j = blockIdx.z, d = linear % width;
  __shared__ Id local[8][33];
  const bool valid = i < n;
  const Id id = valid ? order[size_t(j) * n + i] : 0;
  const Id value = codes[size_t(id) * width + d];
  Id eq = __ballot_sync(full, valid), lt = 0;
  for (int bit = 16; bit; bit >>= 1) {
    const Id one = __ballot_sync(full, value & bit);
    if (lane & bit) {
      lt |= eq & ~one;
      eq &= one;
    } else {
      eq &= ~one;
    }
  }
  const size_t start = (size_t(j) * width + d) * bins;
  // Transpose thresholds within the CTA so a sector contains eight consecutive words.
  local[threadIdx.x / 32][lane] = lt | eq;
  __syncthreads();
  const Id word = segment * 8 + threadIdx.x % 8;
  const Id threshold = threadIdx.x / 8;
  if (word < words) masks[(start + threshold) * words + word] = local[threadIdx.x % 8][threshold];
}

// Rows in a tile are bounded below by the componentwise minima. Separate
// projections occupy disjoint X intervals of length 128 in a single GAS.
__global__ void triangles(const Bin *codes, const Id *order, Id n, Id width, Id tiles, Vertex *out) {
  const Id j = blockIdx.y;
  Id x = bins, y = bins, z = bins;
  for (Id i = blockIdx.x * tile + threadIdx.x; i < min(n, (blockIdx.x + 1) * tile); i += 32) {
    const Id id = order[size_t(j) * n + i];
    const auto v = axes(codes + size_t(id) * width, width, j);
    x = min(x, v.x);
    y = min(y, v.y);
    z = min(z, v.z);
  }
  x = __reduce_min_sync(full, x);
  y = __reduce_min_sync(full, y);
  z = __reduce_min_sync(full, z);
  if (!threadIdx.x) {
    auto *p = out + 3 * (j * tiles + blockIdx.x);
    const float a = float(j * 128 + x) - 0.25f, b = float(y) - 0.25f, c = float(z + 1);
    p[0] = {a, b, c};
    p[1] = {a + 64, b, c};
    p[2] = {a, b + 64, c};
  }
}

// The sorted projection number is nondecreasing. Adding it to the
// bundle number leaves a unique slot even when a bundle crosses a band.
__global__ void envelopes(const Id *keys, Id n, Id bundle, Ray *rays, Id *crossings) {
  const Id i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Id j = keys[i] >> 15;
  if (i % bundle && keys[i - 1] >> 15 == j) return;
  SKYRAY_RECORD(if (i % bundle) atomicAdd(crossings, 1u);)
  Id x = 0, y = 0, z = 0;
  for (Id t = i; t < min(n, (i / bundle + 1) * bundle) && keys[t] >> 15 == j; ++t) {
    Id a = 0, b = 0, c = 0;
    for (int k = 0; k < 5; ++k) {
      a |= ((keys[t] >> (3 * k)) & 1u) << k;
      b |= ((keys[t] >> (3 * k + 1)) & 1u) << k;
      c |= ((keys[t] >> (3 * k + 2)) & 1u) << k;
    }
    x = max(x, a);
    y = max(y, b);
    z = max(z, c);
  }
  rays[i / bundle + j] = {float(128 * j + x), float(y), float(z) + 1.25f};
}

// Only exact duplicates share one witness. Query IDs and rays remain distinct.
__global__ void uniform_tiles(const float *rows, const Id *order, Id n, Id width, Id tiles, Id *uniform) {
  const size_t base = size_t(blockIdx.y) * n + blockIdx.x * tile;
  const auto *p = rows + size_t(order[base]) * width;
  const Id size = min(tile, n - blockIdx.x * tile);
  bool different = false;
  for (Id i = threadIdx.x; i < size && !different; i += blockDim.x) {
    const auto *q = rows + size_t(order[base + i]) * width;
    for (Id d = 0; d < width; ++d) {
      if (comparison_key(p[d]) != comparison_key(q[d])) {
        different = true;
        break;
      }
    }
  }
  const int any = __syncthreads_or(different);
  if (!threadIdx.x) uniform[blockIdx.y * tiles + blockIdx.x] = !any;
}

template<bool Uniform>
__global__ void verify(const float *rows, const Bin *codes, const Id *order, const Id *keys,
                       const Id *queries, const Id *masks, const Id *hits, Id n, Id width, Id tiles,
                       Id bundle, unsigned char *flags, const Id *uniform) {
  const Id i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (i >= n) return;
  const Id lane = threadIdx.x % 32, id = queries[i], j = keys[i] >> 15;
  const Id stride = (tiles + 31) / 32, words = (n + 31) / 32;
  const auto *list = hits + size_t(i / bundle + j) * stride;
  const auto *target = codes + size_t(id) * width;
  const auto *table = masks + size_t(j) * width * bins * words;
  const auto *members = order + size_t(j) * n;
  // Projection axes are often satisfied within a hit tile. Prefer four
  // low thresholds on other axes where possible. Widths above warp size
  // still test every later axis, then check survivors in original precision.
  Id score = lane < width ? target[lane] * 32 + lane : full;
  const Id offset = (lane + width - 3 * j) % width;
  if (lane < width && width >= 8 && offset < 3) score += 1024;
  Id priority[4];
  Id seen = 0;
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    const Id low = __reduce_min_sync(full, score);
    const Id axis = low % 32;
    priority[k] = axis * bins + (low / 32) % bins;
    seen |= 1u << axis;
    if (low == score) score = full;
  }
  bool found = false;
  for (Id k = 0; k < stride && !found; ++k) {
    Id pending = list[k];
    while (pending && !found) {
      const Id block = k * 32 + __ffs(pending) - 1;
      pending &= pending - 1;
      const Id word = block * (tile / 32) + lane;
      Id remain = word < words ? full : 0;
      if constexpr (Uniform) {
        if (uniform[j * tiles + block]) remain = lane ? 0u : 1u;
      }
      if (remain) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          remain &= table[size_t(priority[k]) * words + word];
        }
      }
      for (Id d = 0; remain && d < width; ++d) {
        if (d >= 32 || !(seen & (1u << d))) {
          remain &= table[(size_t(d) * bins + target[d]) * words + word];
        }
      }
      while (remain) {
        const Id p = members[word * 32 + __ffs(remain) - 1];
        remain &= remain - 1;
        if (p != id && dominates(rows + size_t(p) * width, rows + size_t(id) * width, width)) {
          found = true;
          break;
        }
      }
      found = __any_sync(full, found);
    }
  }
  if (!lane) flags[id] = !found;
}
} // namespace

Blocks::Blocks(Runtime &rt) : rt_(rt), uniform_(rt.memory), keys_(rt.memory), bins_(rt.memory), order_(rt.memory), masks_(rt.memory),
    queries_(rt.memory), rays_(rt.memory), hits_(rt.memory), gas_(rt.memory) {}

void Blocks::build(const float *rows, Id n, int width, Id bundle, Id projections, bool audit, std::map<std::string, double> &m,
                   Buffer &spare, bool refine) {
  if (width < 4 || width > 65535 || !bundle || !projections || projections > 8)
    throw std::invalid_argument("Invalid tile geometry or CUDA grid dimensions");
  n_ = n;
  size_t used = 0;
  SKYRAY_RECORD(audit_ = audit;)
  width_ = width;
  projections_ = std::min<Id>(projections, (width_ + 2) / 3);
  tiles_ = (n + tile - 1) / tile;
  bundle_ = bundle;
  slots_ = (n + bundle - 1) / bundle + projections_ - 1;
  const auto stream = rt_.stream;
  const Id words = (n + 31) / 32;
  const size_t bytes = size_t(n) * sizeof(Id);
  Buffer cuts(rt_.memory), ids(rt_.memory), keys(rt_.memory), sorted(rt_.memory), temp(rt_.memory), vertices(rt_.memory);
  SKYRAY_RECORD(auto started = std::chrono::steady_clock::now();)
  cuts.place(size_t(width) * bins * sizeof(Id), spare, used);
  bins_.place(size_t(n) * width, spare, used);
  keys.place(bytes * (projections_ + 1), spare, used);
  ids.place(bytes, spare, used);
  sorted.place(bytes, spare, used);
  order_.place(bytes * projections_, spare, used);
  queries_.place(bytes, spare, used);
  masks_.place(size_t(words) * bins * width * projections_ * sizeof(Id), spare, used);
  vertices.place(size_t(tiles_) * projections_ * 3 * sizeof(Vertex), spare, used);
  rays_.place(size_t(slots_) * sizeof(Ray), spare, used);
  hits_.place(size_t(slots_) * ((tiles_ + 31) / 32) * sizeof(Id), spare, used);
  SKYRAY_RECORD(m["time_allocate_blocks"] = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - started).count();)
  SKYRAY_RECORD(m["time_bins"] =) rt_.measure([&] {
    quantiles<<<width, 256, 0, stream>>>(rows, n, width, cuts.as<Id>());
    encode<<<std::min<size_t>(65535, (size_t(n) * width + 255) / 256), 256, 0, stream>>>(
        rows, size_t(n) * width, width, cuts.as<Id>(), bins_.as<Bin>());
    morton<<<(n + 255) / 256, 256, 0, stream>>>(bins_.as<Bin>(), n, width, projections_, keys.as<Id>(), ids.as<Id>());
    check(cudaGetLastError());
  });
  size_t storage = 0;
  auto sort = [&](void *scratch, Id j, Id *out) {
    check(cub::DeviceRadixSort::SortPairs(scratch, storage, keys.as<Id>() + size_t(j) * n, sorted.as<Id>(),
                                          ids.as<Id>(), out, n, 0, 18, stream));
  };
  sort(nullptr, 0, order_.as<Id>());
  temp.place(storage, spare, used);
  SKYRAY_RECORD(m["time_sort"] =) rt_.measure([&] {
    for (Id j = 0; j < projections_; ++j) sort(temp.as<void>(), j, order_.as<Id>() + size_t(j) * n);
    sort(temp.as<void>(), projections_, queries_.as<Id>());
  });
  if (refine && check_uniform(width, n)) {
    uniform_.place(size_t(tiles_) * projections_ * sizeof(Id), spare, used);
    SKYRAY_RECORD(m["time_uniform"] =) rt_.measure([&] {
      uniform_tiles<<<dim3(tiles_, projections_), 128, 0, stream>>>(
          rows, order_.as<Id>(), n, width, tiles_, uniform_.as<Id>());
      check(cudaGetLastError());
    });
  }
  SKYRAY_RECORD(m["time_masks"] =) rt_.measure([&] {
    prefixes<<<dim3((n + 255) / 256, width, projections_), 256, 0, stream>>>(
        bins_.as<Bin>(), order_.as<Id>(), n, width, words, masks_.as<Id>());
    check(cudaGetLastError());
  });
  SKYRAY_RECORD(m["time_geometry"] =) rt_.measure([&] {
    triangles<<<dim3(tiles_, projections_), 32, 0, stream>>>(
        bins_.as<Bin>(), order_.as<Id>(), n, width, tiles_, vertices.as<Vertex>());
    check(cudaMemsetAsync(rays_.as<void>(), 0, rays_.size(), stream));
    SKYRAY_RECORD(check(cudaMemsetAsync(ids.as<void>(), 0, sizeof(Id), stream));)
    envelopes<<<(n + 127) / 128, 128, 0, stream>>>(sorted.as<Id>(), n, bundle, rays_.as<Ray>(), ids.as<Id>());
    check(cudaGetLastError());
  });
#ifndef SKYRAY_TIMING
  Id crossings = 0;
  m["time_device_host_build"] += rt_.measure([&] {
    check(cudaMemcpyAsync(&crossings, ids.as<void>(), sizeof(Id), cudaMemcpyDeviceToHost, stream));
  });
  m["bytes_device_host_build"] += sizeof(Id);
  active_ = (n + bundle - 1) / bundle + crossings;
#endif
  keys_.swap_storage(sorted);
  SKYRAY_RECORD(m["time_bvh"] =) rt_.build(vertices, gas_, handle_, &temp);
#ifndef SKYRAY_TIMING
  m["bytes_gas"] = gas_.size();
  m["bytes_masks"] = masks_.size();
  m["bytes_uniform"] = uniform_.size();
  m["bytes_tile_hits"] = hits_.size();
  m["queries"] = n_;
  m["projection_count"] = projections_;
  m["tiles"] = tiles_;
  m["bundle"] = bundle_;
  m["slots"] = slots_;
#endif
}

void Blocks::query(const float *rows, unsigned char *flags, std::map<std::string, double> &m) {
#ifndef SKYRAY_TIMING
  Launch args{};
#else
  auto &args = params_;
#endif
  args.gas = handle_;
  args.rays = rays_.as<Ray>();
  args.tile_hits = hits_.as<Id>();
  args.words = (tiles_ + 31) / 32;
  args.tile_count = tiles_;
  SKYRAY_RECORD(m["time_clear"] =) rt_.measure([&] { check(cudaMemsetAsync(hits_.as<void>(), 0, hits_.size(), rt_.stream)); });
#ifndef SKYRAY_TIMING
  m["time_param"] = 0;
  m["time_traversal"] = rt_.trace(args, slots_, m["time_param"]);
  m["batches"] = 1;
  m["rays_done"] = active_;
  if (audit_) check_tiles_(rows, m);
#else
  rt_.trace(args, slots_);
#endif
  SKYRAY_RECORD(m["time_verify"] =) rt_.measure([&] {
    if (uniform_.size()) {
      verify<true><<<(n_ + threads / 32 - 1) / (threads / 32), threads, 0, rt_.stream>>>(
          rows, bins_.as<Bin>(), order_.as<Id>(), keys_.as<Id>(), queries_.as<Id>(), masks_.as<Id>(), hits_.as<Id>(),
          n_, width_, tiles_, bundle_, flags, uniform_.as<Id>());
    } else {
      verify<false><<<(n_ + threads / 32 - 1) / (threads / 32), threads, 0, rt_.stream>>>(
          rows, bins_.as<Bin>(), order_.as<Id>(), keys_.as<Id>(), queries_.as<Id>(), masks_.as<Id>(), hits_.as<Id>(),
          n_, width_, tiles_, bundle_, flags, uniform_.as<Id>());
    }
    check(cudaGetLastError());
  });
}
} // namespace fusion
