// The residual pass shares the ray generation and miss programs in occlusion.cu.
#include "occlusion.cu"

extern "C" __global__ void __raygen__sample() {
  const unsigned int i = optixGetLaunchIndex().x;
  const auto q = params.rays[i];
  unsigned int hit = 0;
  // A half coordinate denotes a zero count. No sample rectangle can dominate.
  if (q.x > 0.5f && q.y > 0.5f && q.tmax > 0.5f) {
    hit = 1;
    optixTrace(params.gas, make_float3(q.x, q.y, 0), make_float3(0, 0, 1), 0.0f, q.tmax, 0.0f, OptixVisibilityMask(255),
               OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT |
                   OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
               0, 1, 0, hit);
  }
  params.flags[i] = static_cast<unsigned char>(hit == 0);
}
