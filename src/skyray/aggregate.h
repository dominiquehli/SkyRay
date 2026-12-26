#pragma once

#include <map>
#include <memory>
#include <vector>
#include "aggregate_device.h"

namespace aggregate {

struct Snapshot {
  Scale scale{};
  std::vector<Triple> triples;
  std::vector<Id> group, offsets, members;
  std::vector<skyray::Vertex> vertices;
  std::vector<skyray::Ray> rays;
};

class Aggregate {
public:
  Aggregate();
  ~Aggregate();
  template<class T> void build(const std::vector<T> &rows, int width, bool bounded, Snapshot *snapshot = nullptr);
  std::vector<size_t> query(double limit = 0);
  std::vector<fusion::Counts> inspect(const std::vector<Id> &sample, bool exhaustive);
  const std::map<std::string, double> &metrics() const;

private:
  struct State;
  std::unique_ptr<State> state_;
};
} // namespace aggregate
