#pragma once

#include <cstdint>
#include "rank.h"
#include "fusion_launch.h"

namespace aggregate {
using fusion::Id;
using Key = int64_t;

struct Triple {
  Key axis[3];
};

struct Status {
  resident::Totals ranks;
  Id overflow;
};

struct Scale {
  double maximum;
  Key total_max;
  int shift;
};

template<class T>
cudaError_t maximum(void *scratch, size_t &bytes, const T *rows, size_t size, Scale *scale, cudaStream_t stream);
template<class T>
cudaError_t transform(const T *rows, Id n, int width, Scale *scale, Triple *out, Status *status,
                      cudaStream_t stream);
cudaError_t total_max(void *scratch, size_t &bytes, const Triple *rows, Id n, Scale *scale, cudaStream_t stream);
cudaError_t keys(const Triple *rows, Id *order, Key *out, Id n, int axis, cudaStream_t stream);
cudaError_t sort(void *scratch, size_t &bytes, Key *keys, Key *sorted, Id *order, Id *next, Id n, cudaStream_t stream);
cudaError_t boundaries(const Triple *rows, const Id *order, const Key *sorted, Id *heads, Id n, int axis,
                       cudaStream_t stream);
cudaError_t unique_keys(const Key *sorted, const Id *ranks, Key *unique, Id n, cudaStream_t stream);
cudaError_t geometry(const Triple *rows, const Scale *scale, const Id *xs, const Id *ys, const Id *reps, const Key *ux,
                     const Key *uy, resident::Totals dims, bool bounded, skyray::Vertex *vertices, skyray::Ray *rays,
                     cudaStream_t stream);
} // namespace aggregate
