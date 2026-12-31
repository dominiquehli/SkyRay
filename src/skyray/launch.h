#pragma once

#include <optix.h>
#include "geometry.h"

namespace skyray {

struct Launch {
  OptixTraversableHandle gas;
  const Ray *rays;
  unsigned char *flags;
};

} // namespace skyray
