#pragma once

#include <cstdint>
#include <optix.h>
#include "geometry.h"

namespace fusion {

using Id = unsigned int;
constexpr Id no_witness = ~Id{0};

struct Axes {
  int x, y, z;
};

struct DirectAxes {
  Axes axes;
  bool clamp;
  double lower[3], inverse_span[3];
};

struct Counts {
  uint64_t callbacks, unique_groups, tested_rows, unique_rows, coordinates;
  Id query, witness;
};

struct Launch {
  OptixTraversableHandle gas;
  const double *rows;
  const float *rows_float;
  DirectAxes direct;
  const skyray::Ray *rays;
  const Id *group, *offsets, *members, *queries;
  const int *complement;
  unsigned char *flags;
  Counts *counts;
  Id *seen;
  Id first, words;
  Id *tile_hits;
  Id tile_count;
  int width;
};

} // namespace fusion
