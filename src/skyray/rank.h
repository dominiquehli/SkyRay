#pragma once

#include <cstddef>
#include "device.h"

namespace resident {

using sample::Triple;
using Id = unsigned int;
struct Totals {
  Id axis[3];
  Id invalid;
};

template<class T>
cudaError_t gather_rows(const Triple<T> *raw, const Id *original, Triple<T> *rows, Id n, cudaStream_t stream);
template<class T>
cudaError_t make_keys(const Triple<T> *rows, Id *order, T *keys, Id n, int axis, Totals *totals, cudaStream_t stream);
template<class T>
cudaError_t sort_pairs(void *temp, size_t &bytes, T *keys, T *sorted, Id *order, Id *next, Id n,
                       cudaStream_t stream);
template<class T>
cudaError_t boundaries(const Triple<T> *rows, const Id *sorted_ids, const T *sorted, Id *heads, Id n, int axis,
                       cudaStream_t stream);
cudaError_t dense_scan(void *temp, size_t &bytes, Id *heads, Id n, cudaStream_t stream);
cudaError_t scatter_ranks(const Id *order, const Id *ranks, Id *by_row, Id *representatives, Totals *totals, Id n,
                          int axis, cudaStream_t stream);
cudaError_t encode_groups(const Id *xs, const Id *ys, const Id *representatives, Totals totals,
                          skyray::Vertex *vertices, skyray::Ray *rays, cudaStream_t stream);

} // namespace resident
