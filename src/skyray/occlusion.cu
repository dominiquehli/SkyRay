#include <optix_device.h>
#include "launch.h"

extern "C" {
__constant__ skyray::Launch params;
}

extern "C" __global__ void __raygen__skyline() {
  const unsigned int i = optixGetLaunchIndex().x;
  const auto q = params.rays[i];
  unsigned int hit = 1;
  optixTrace(params.gas, make_float3(q.x, q.y, 0), make_float3(0, 0, 1), 0.0f, q.tmax, 0.0f, OptixVisibilityMask(255),
             OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT,
             0, 1, 0, hit);
  params.flags[i] = static_cast<unsigned char>(hit == 0);
}

extern "C" __global__ void __miss__skyline() {
  optixSetPayload_0(0);
}
