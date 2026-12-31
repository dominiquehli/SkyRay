#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "encoding.h"

namespace sample {

enum class Mode { Compact, Sample, Direct };

struct Diagnostics {
  std::vector<unsigned int> sample_ids;
  std::vector<unsigned int> survivors;
  std::vector<skyray::Ray> rays;
  bool use_supplied_sample = true;
};

class SampleIndex {
public:
  SampleIndex();
  ~SampleIndex();
  template<class T = double>
  void build(const std::vector<std::array<T, 3>> &points, Mode mode, unsigned int sample_size, uint64_t seed,
             Diagnostics *diagnostics = nullptr);
  Indices<> query();
  const std::map<std::string, double> &metrics() const;

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace sample
