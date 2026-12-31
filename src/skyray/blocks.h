#pragma once

#include <map>
#include <string>
#include "runtime.h"

namespace fusion {
class Blocks {
public:
  explicit Blocks(Runtime &rt);
  Id projection_count() const { return projections_; }
  void build(const float *rows, Id n, int width, Id bundle, Id projections, bool audit, std::map<std::string, double> &m,
             Buffer &spare, bool refine);
  void query(const float *rows, unsigned char *flags, std::map<std::string, double> &m);

private:
  void check_tiles_(const float *rows, std::map<std::string, double> &m);
#ifdef SKYRAY_TIMING
  // Keep the launch block alive until compaction reads the count on this stream.
  Launch params_{};
#else
  bool audit_ = false;
  Id active_ = 0;
#endif
  Runtime &rt_;
  Buffer uniform_, keys_, bins_, order_, masks_, queries_, rays_, hits_, gas_;
  OptixTraversableHandle handle_ = 0;
  Id n_ = 0, width_ = 0, projections_ = 0, tiles_ = 0, bundle_ = 0, slots_ = 0;
};
} // namespace fusion
