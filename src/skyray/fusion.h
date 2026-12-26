#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>
#include "fusion_launch.h"
#include "../skyray.h"

namespace fusion {
struct Observation {
  Axes axes;
  Counts counts;
};

class Fusion {
public:
  explicit Fusion(bool iqr = false);
  ~Fusion();
  template<class T = double>
  void build(const std::vector<T> &rows, int width, bool selective, Axes fixed = {0, 1, 2});
  void build_direct(const std::vector<float> &rows, int width, const skyray::Options &options);
  void build_direct(const std::vector<std::array<float, 3>> &points, const skyray::Options &options);
  std::vector<size_t> query(double limit = 0);
  std::vector<Observation> inspect(const std::vector<Id> &sample);
  const std::map<std::string, double> &metrics() const;

private:
  template<class Rows> void build_direct_(const Rows &rows, size_t count, int width, const skyray::Options &options);
  struct State;
  std::unique_ptr<State> state_;
};
} // namespace fusion
