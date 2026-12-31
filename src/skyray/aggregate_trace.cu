#include <optix_device.h>
#include "direct_geometry.h"

extern "C" {
__constant__ fusion::Launch params;
}

namespace {
using fusion::Id;

__device__ Id query_id(Id i) {
  return params.queries ? params.queries[i] : params.first + i;
}

template<bool Count> __device__ void raygen() {
  const Id i = optixGetLaunchIndex().x;
  const Id q = query_id(i);
  const auto ray = params.rays[params.group[q]];
  // Dense geometry stores tmax=R-0.5. Descend from R+0.5 to z=0:
  // the equal projection is included and the next plane is above the origin.
  const float origin_z = ray.tmax + 1.0f;
  Id witness = fusion::no_witness;
  optixTrace(params.gas, make_float3(ray.x, ray.y, origin_z), make_float3(0, 0, -1), 0.0f, origin_z, 0.0f,
             OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT, 0, 1, 0, witness);
  if constexpr (Count) {
    if (params.flags) params.flags[q] = witness == fusion::no_witness;
  } else {
    params.flags[q] = witness == fusion::no_witness;
  }
  if constexpr (Count) {
    params.counts[i].query = q;
    params.counts[i].witness = witness;
  }
}

template<bool Count, class T> __device__ void verify(const T *rows) {
  const Id i = optixGetLaunchIndex().x;
  const Id q = query_id(i);
  const Id g = optixGetPrimitiveIndex() / 2;
  bool fresh = false;
  if constexpr (Count) {
    auto &c = params.counts[i];
    ++c.callbacks;
    auto &word = params.seen[size_t(i) * params.words + g / 32];
    const Id mask = 1u << (g % 32);
    fresh = !(word & mask);
    word |= mask;
    c.unique_groups += fresh;
    // In the exhaustive diagnostic, count all CSR members once and continue traversal.
    if (!params.flags) {
      if (fresh) c.unique_rows += params.offsets[g + 1] - params.offsets[g];
      optixIgnoreIntersection();
    }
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
    bool weak = true, strict = false;
    for (int d = 0; d < params.width; ++d) {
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
} // namespace

extern "C" __global__ void __raygen__fusion() {
  raygen<false>();
}
extern "C" __global__ void __raygen__counts() {
  raygen<true>();
}
extern "C" __global__ void __anyhit__verify() {
  if (params.rows_float) verify<false>(params.rows_float);
  else verify<false>(params.rows);
}
extern "C" __global__ void __anyhit__counts() {
  if (params.rows_float) verify<true>(params.rows_float);
  else verify<true>(params.rows);
}
extern "C" __global__ void __miss__fusion() {
  optixSetPayload_0(fusion::no_witness);
}
