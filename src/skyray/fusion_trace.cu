#include <optix_device.h>
#include "direct_geometry.h"

extern "C" {
__constant__ fusion::Launch params;
}

namespace {
using fusion::Id;

// Only the opt-in module can encounter narrowed bounds.
#ifdef SKYRAY_IQR
constexpr bool support_iqr = true;
#else
constexpr bool support_iqr = false;
#endif

__device__ Id query_id(Id i) {
  return params.queries ? params.queries[i] : params.first + i;
}

template<bool Count> __device__ void raygen() {
  const Id i = optixGetLaunchIndex().x;
  if (params.tile_hits) {
    const auto r = params.rays[i];
    if (r.tmax > 0) {
      Id witness = fusion::no_witness;
      optixTrace(params.gas, make_float3(r.x, r.y, r.tmax), make_float3(0, 0, -1), 0.0f, r.tmax, 0.0f,
                 OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, witness);
    }
    return;
  }
  const Id q = query_id(i);
  float x, y, origin_z;
  if (!params.rays) {
    const auto *row = params.rows_float + size_t(q) * params.width;
    const auto p = support_iqr && params.direct.clamp ? fusion::project_direct<true>(params.direct, row)
                                                      : fusion::project_direct<false>(params.direct, row);
    x = p.x;
    y = p.y;
    origin_z = p.z + fusion::direct_margin;
  } else {
    const auto ray = params.rays[params.group[q]];
    x = ray.x;
    y = ray.y;
    // Rank geometry includes equal projections and excludes the next plane.
    origin_z = ray.tmax + 1.0f;
  }
  Id witness = fusion::no_witness;
  optixTrace(params.gas, make_float3(x, y, origin_z), make_float3(0, 0, -1), 0.0f, origin_z, 0.0f,
             OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, witness);
  params.flags[q] = witness == fusion::no_witness;
  if constexpr (Count) {
    params.counts[i].query = q;
    params.counts[i].witness = witness;
  }
}

template<bool Count, class T> __device__ void verify_ranked(Id i, Id q, const T *rows) {
  const Id g = optixGetPrimitiveIndex() / 2;
  const bool different = g != params.group[q];
  bool fresh = false;
  if constexpr (Count) {
    auto &c = params.counts[i];
    ++c.callbacks;
    auto &word = params.seen[size_t(i) * params.words + g / 32];
    const Id mask = 1u << (g % 32);
    fresh = !(word & mask);
    word |= mask;
    c.unique_groups += fresh;
  }
  const T *target = rows + size_t(q) * params.width;
  for (Id pos = params.offsets[g]; pos < params.offsets[g + 1]; ++pos) {
    const Id p = params.members[pos];
    if (p == q) continue;
    if constexpr (Count) {
      ++params.counts[i].tested_rows;
      params.counts[i].unique_rows += fresh;
    }
    const T *candidate = rows + size_t(p) * params.width;
    bool weak = true, strict = different;
    for (int j = 0; j < params.width - 3; ++j) {
      const int d = params.complement[j];
      if constexpr (Count) ++params.counts[i].coordinates;
      const auto a = fusion::comparison_key(candidate[d]), b = fusion::comparison_key(target[d]);
      if (a > b) {
        weak = false;
        break;
      }
      strict |= a < b;
    }
    if (weak && strict) {
      optixSetPayload_0(p);
      optixTerminateRay();
    }
  }
  optixIgnoreIntersection();
}

template<bool Count> __device__ void verify() {
  const Id i = optixGetLaunchIndex().x;
  if (params.tile_hits) {
    const Id tile = optixGetPrimitiveIndex() % params.tile_count;
    atomicOr(params.tile_hits + size_t(i) * params.words + tile / 32, 1u << (tile % 32));
    optixIgnoreIntersection();
    return;
  }
  const Id q = query_id(i);
  if (!params.rays) {
    const Id primitive = optixGetPrimitiveIndex();
    const Id p = params.members ? params.members[primitive] : primitive;
    const auto *rows = params.rows_float;
    auto *counts = Count ? params.counts + i : nullptr;
    if constexpr (Count) {
      // Each row has one triangle and the GAS requests a single any-hit per primitive.
      ++counts->callbacks;
      ++counts->unique_groups;
      counts->tested_rows += p != q;
      counts->unique_rows += p != q;
    }
    if (p != q && fusion::dominates<Count>(rows + size_t(p) * params.width, rows + size_t(q) * params.width,
                                            params.width, counts)) {
      optixSetPayload_0(p);
      optixTerminateRay();
    }
    optixIgnoreIntersection();
    return;
  }
  if (params.rows_float) verify_ranked<Count>(i, q, params.rows_float);
  else verify_ranked<Count>(i, q, params.rows);
}
} // namespace

extern "C" __global__ void __raygen__fusion() {
  raygen<false>();
}
extern "C" __global__ void __raygen__counts() {
  raygen<true>();
}
extern "C" __global__ void __anyhit__verify() {
  verify<false>();
}
extern "C" __global__ void __anyhit__counts() {
  verify<true>();
}
extern "C" __global__ void __miss__fusion() {
  optixSetPayload_0(fusion::no_witness);
}
