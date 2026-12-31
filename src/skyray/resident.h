#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "encoding.h"

namespace resident {

enum class Mode { Basic, Sample, Direct, Adaptive };

struct Diagnostics {
  std::vector<unsigned int> sample_ids;
  std::vector<unsigned int> survivors;
  std::vector<skyray::Ray> rays;
  std::vector<unsigned int> x, y, group;
  std::vector<skyray::Vertex> vertices;
  std::vector<skyray::Ray> dense_rays;
  bool use_supplied_sample = true;
};

// Non-owning input for one synchronous build. Sampling reads within the original row objects.
template<class T>
class PointRows {
public:
  explicit PointRows(const std::vector<std::array<T, 3>> &points)
      : points_(points.data()), size_(points.size()) {}
  explicit PointRows(const std::vector<T> &flat);

  size_t size() const { return size_; }
  const void *data() const { return points_ ? static_cast<const void *>(points_) : flat_; }
  std::array<T, 3> at(size_t i) const;

private:
  const std::array<T, 3> *points_ = nullptr;
  const T *flat_ = nullptr;
  size_t size_;
};

class ResidentIndex {
public:
  explicit ResidentIndex(unsigned int cutoff = 0);
  ~ResidentIndex();
  template<class T = double>
  void build(const std::vector<std::array<T, 3>> &points, Mode mode, unsigned int sample_size, uint64_t seed,
             Diagnostics *diagnostics = nullptr);
  template<class T>
  void build_rows(PointRows<T> points, Mode mode, unsigned int sample_size, uint64_t seed,
                  Diagnostics *diagnostics = nullptr);
  Indices<> query();
  const std::map<std::string, double> &metrics() const;

private:
  struct State;
  std::unique_ptr<State> state_;
};

} // namespace resident
