#pragma once

#include <array>
#include <cstdint>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace fusion { struct SamplingAudit; }

namespace skyray {
enum class Prune { Single, Union, Fused, Split, Reduced };
enum class Method {
  Basic,
  BasicCompact,
  Sample,
  BasicGPU,
  SampleGPU,
  DirectCUDA,
  Adaptive,
  Fixed,
  Selective,
  Aggregate,
  AggregateBounded,
  SampleSelective
};

struct Options {
  Method method = Method::SampleGPU;
  unsigned int sample_size = 4096;
  uint64_t seed = 15485863;
  unsigned int cutoff = 11;
  double limit_query = 0;
  bool rank = false;
  bool iqr = false;
  unsigned bundle = 0, projections = 8;
  bool check_tiles = false;
  Prune prune = Prune::Single;
  unsigned sample_size_first = 256;
  uint64_t seed_nested = 15485864;
  bool nested = false, ordered = false;
  fusion::SamplingAudit *audit = nullptr;
  bool refine = false;
};

struct InputMetrics {
  double time_prepare = 0;
  double time_conversion = 0;
  size_t bytes_conversion = 0;
};

Method parse_method(const std::string &name);
bool uses_projection(Method method);

// Both build overloads require finite coordinates supplied by the caller.
// The CSV front end checks this during parsing. The library does not rescan inputs.
template<class T = float>
class SkyRay {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
public:
  explicit SkyRay(Options options = {});
  ~SkyRay();
  void build(const std::vector<std::array<T, 3>> &points);
  void build(const std::vector<T> &rows, int width);
  std::vector<size_t> query();
  const InputMetrics &input_metrics() const;
  const std::map<std::string, double> &metrics() const;

private:
  struct State;
  std::unique_ptr<State> state_;
};
} // namespace skyray
