#pragma once

#include <map>
#include <string>
#include <vector>
#include "runtime.h"
#include "../skyray.h"

namespace fusion {

struct PruneWork {
  Id first, second;
  uint64_t coordinates;
  Id removed;
};

// Populated only by separate diagnostics. All exported ID vectors use original IDs.
struct SamplingAudit {
  bool supplied = false, prune_only = false, count = true;
  std::vector<Id> a, b, first, second, t, residual;
  std::vector<PruneWork> work;
};

Id prune(Runtime &rt, Buffer &raw, Buffer &original, Buffer &scratch, Buffer &size_word,
         const float *rows, int width, Id n, const skyray::Options &options,
         std::map<std::string, double> &metrics, Buffer &spare);

cudaError_t filter_rows(const float *rows, int width, const Id *input, Id n, const Id *keys,
                        Id first, Id second, bool next, unsigned char *keep, PruneWork *work,
                        cudaStream_t stream);
cudaError_t sample_members(const Id *members, const Id *positions, Id *selected, Id n, cudaStream_t stream);
cudaError_t gather_rows(const float *rows, int width, const Id *ids, Id n, float *out, cudaStream_t stream);

} // namespace fusion
