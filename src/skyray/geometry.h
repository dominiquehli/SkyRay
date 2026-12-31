#pragma once

namespace skyray {

struct Vertex {
  float x, y, z;
};

struct Ray {
  float x, y, tmax;
};

static_assert(sizeof(Vertex) == 3 * sizeof(float));
static_assert(sizeof(Ray) == 3 * sizeof(float));

} // namespace skyray
