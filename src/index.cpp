#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include "skyray.h"
#include "skyray/observation.h"
#include "skyray/aggregate.h"
#include "skyray/fusion.h"
#include "skyray/resident.h"
#include "skyray/rt.h"
#include "skyray/launch.h"
#include "skyray/sample.h"

namespace skyray {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
} // namespace

Method parse_method(const std::string &name) {
  static const std::map<std::string, Method> methods{{"basic", Method::Basic},
                                                     {"basic-compact", Method::BasicCompact},
                                                     {"sample", Method::Sample},
                                                     {"basic-gpu", Method::BasicGPU},
                                                     {"sample-gpu", Method::SampleGPU},
                                                     {"direct-cuda", Method::DirectCUDA},
                                                     {"adaptive", Method::Adaptive},
                                                     {"fixed", Method::Fixed},
                                                     {"selective", Method::Selective},
                                                     {"sample-selective", Method::SampleSelective},
                                                     {"aggregate", Method::Aggregate},
                                                     {"aggregate-bounded", Method::AggregateBounded}};
  auto it = methods.find(name);
  if (it == methods.end()) throw std::invalid_argument("Unknown SkyRay method: " + name);
  return it->second;
}

bool uses_projection(Method method) {
  return method == Method::Fixed || method == Method::Selective ||
         method == Method::SampleSelective || method == Method::Aggregate ||
         method == Method::AggregateBounded;
}

template<class T>
struct SkyRay<T>::State {
  explicit State(Options selected) : options(selected) {}
  void build_resident(resident::PointRows<T> rows, Clock::time_point start) {
#ifndef SKYRAY_TIMING
    input.time_prepare = elapsed(start);
#endif
    auto mode = resident::Mode::Sample;
    if (options.method == Method::BasicGPU) mode = resident::Mode::Basic;
    if (options.method == Method::DirectCUDA) mode = resident::Mode::Direct;
    if (options.method == Method::Adaptive) mode = resident::Mode::Adaptive;
    device_rank->build_rows(rows, mode, options.sample_size, options.seed);
    built = true;
  }

  Options options;
  InputMetrics input;
  std::unique_ptr<TriangleIndex> basic;
  std::unique_ptr<sample::SampleIndex> host_rank;
  std::unique_ptr<resident::ResidentIndex> device_rank;
  std::unique_ptr<fusion::Fusion> fusion;
  std::unique_ptr<aggregate::Aggregate> aggregate;
  Ranks ranks;
  std::map<std::string, double> stages;
  bool built = false;
};

template<class T>
SkyRay<T>::SkyRay(Options options) : state_(std::make_unique<State>(options)) {
  auto &s = *state_;
#ifdef SKYRAY_TIMING
  if (options.check_tiles || options.audit)
    throw std::invalid_argument("Diagnostic options require a diagnostic build");
#endif
  if (options.iqr && (!std::is_same_v<T, float> || options.rank ||
                      options.method == Method::Aggregate || options.method == Method::AggregateBounded)) {
    throw std::invalid_argument("--iqr requires float Direct Encoding");
  }
  if (options.iqr && options.method == Method::SampleSelective) {
    throw std::invalid_argument("--iqr is unavailable for sample-selective");
  }
  if ((!options.bundle && options.check_tiles) || options.bundle > 256 || !options.projections || options.projections > 8 ||
      (options.bundle && options.method != Method::SampleSelective))
    throw std::invalid_argument("Invalid block options");
  if (options.method == Method::SampleSelective &&
      (options.prune < Prune::Single || options.prune > Prune::Reduced ||
       options.rank || !std::is_same_v<T, float> || options.sample_size_first > 16384 ||
       (options.nested && (options.sample_size_first > options.sample_size || options.prune == Prune::Single)))) {
    throw std::invalid_argument("Invalid sampling plan or non-Direct precision");
  }
  if (options.refine && (options.method != Method::SampleSelective || !std::is_same_v<T, float> ||
                         options.rank || options.prune != Prune::Single || options.audit)) {
    throw std::invalid_argument("Refinement requires float Direct sample-selective and single pruning without a supplied sample");
  }
  if (options.sample_size > 16384 || !std::isfinite(options.limit_query) || options.limit_query < 0) {
    throw std::invalid_argument("Invalid sample size or query limit");
  }
  if (options.limit_query != 0 && !uses_projection(options.method)) {
    throw std::invalid_argument("Query limits require a high-dimensional method");
  }
  if (options.method < Method::Basic || options.method > Method::SampleSelective)
    throw std::invalid_argument("Unsupported SkyRay method");
  if constexpr (std::is_same_v<T, float>) {
    if (!options.rank && options.method != Method::Aggregate && options.method != Method::AggregateBounded) {
      s.fusion = std::make_unique<fusion::Fusion>(options.iqr);
      return;
    }
  }
  switch (options.method) {
  case Method::Basic:
    s.basic = std::make_unique<TriangleIndex>();
    break;
  case Method::BasicCompact:
  case Method::Sample:
    s.host_rank = std::make_unique<sample::SampleIndex>();
    break;
  case Method::Fixed:
  case Method::Selective:
    s.fusion = std::make_unique<fusion::Fusion>();
    break;
  case Method::Aggregate:
  case Method::AggregateBounded:
    s.aggregate = std::make_unique<aggregate::Aggregate>();
    break;
  case Method::BasicGPU:
  case Method::SampleGPU:
  case Method::DirectCUDA:
  case Method::Adaptive:
    s.device_rank = std::make_unique<resident::ResidentIndex>(options.cutoff);
    break;
  default:
    throw std::invalid_argument("Unsupported SkyRay method");
  }
}
template<class T>
SkyRay<T>::~SkyRay() = default;

template<class T>
void SkyRay<T>::build(const std::vector<std::array<T, 3>> &points) {
  auto &s = *state_;
  s.built = false;
  Clock::time_point prepare{};
  SKYRAY_RECORD(prepare = Clock::now();)
  s.input = {};
  const auto method = s.options.method;
  if (uses_projection(method)) throw std::invalid_argument("This method requires at least four dimensions");
  if (points.size() > (1u << 30)) throw std::length_error("Row count exceeds launch limit");
  if constexpr (std::is_same_v<T, float>) {
    if (!s.options.rank) {
      s.fusion->build_direct(points, s.options);
      s.built = true;
      return;
    }
  }
  if (s.device_rank) {
    s.build_resident(resident::PointRows(points), prepare);
    return;
  }
#ifndef SKYRAY_TIMING
  s.input.time_prepare = elapsed(prepare);
#endif
  if (s.basic) {
    s.stages.clear();
#ifndef SKYRAY_TIMING
    auto start = Clock::now();
#endif
    s.ranks = rank_points(points);
#ifndef SKYRAY_TIMING
    s.stages["time_rank"] = elapsed(start);
    start = Clock::now();
#endif
    const auto geometry = encode(s.ranks);
#ifndef SKYRAY_TIMING
    s.stages["time_geometry"] = elapsed(start);
#endif
    s.basic->build(geometry.vertices, false);
    s.basic->prepare(geometry.rays);
#ifndef SKYRAY_TIMING
    s.stages["bytes_host_device_build"] = geometry.vertices.size() * sizeof(Vertex) +
        geometry.rays.size() * sizeof(Ray) + (geometry.rays.empty() ? 0 : sizeof(Launch));
    s.stages["bytes_device_host_query"] = geometry.rays.size();
#endif
  } else {
    s.host_rank->build(points, method == Method::Sample ? sample::Mode::Sample : sample::Mode::Compact,
                       s.options.sample_size, s.options.seed);
  }
  s.built = true;
}

template<class T>
void SkyRay<T>::build(const std::vector<T> &rows, int width) {
  auto &s = *state_;
  s.built = false;
  Clock::time_point prepare{};
  SKYRAY_RECORD(prepare = Clock::now();)
  s.input = {};
  if (width <= 0 || rows.size() % width) throw std::invalid_argument("Invalid row shape");
  const size_t n = rows.size() / width;
  if (n > (1u << 30)) throw std::length_error("Row count exceeds launch limit");
  if constexpr (std::is_same_v<T, float>) {
    if (!s.options.rank && s.fusion) {
      if (width < 3 || ((width == 3) == uses_projection(s.options.method)))
        throw std::invalid_argument("Invalid row shape for the selected method");
      s.fusion->build_direct(rows, width, s.options);
      s.built = true;
      return;
    }
  }
  if (width == 3 && !uses_projection(s.options.method)) {
    if (s.device_rank) {
      s.build_resident(resident::PointRows(rows), prepare);
      return;
    }
#ifndef SKYRAY_TIMING
    const auto convert = Clock::now();
#endif
    std::vector<std::array<T, 3>> points(n);
    for (size_t i = 0; i < n; ++i) {
      std::copy_n(rows.data() + 3 * i, 3, points[i].begin());
    }
#ifndef SKYRAY_TIMING
    const double time_conversion = elapsed(convert);
    const double time_prepare = elapsed(prepare);
#endif
    build(points);
#ifndef SKYRAY_TIMING
    s.input = {time_prepare, time_conversion, n * sizeof(std::array<T, 3>)};
#endif
    return;
  }
  if (width < 4 || !uses_projection(s.options.method)) {
    throw std::invalid_argument(
        "Use a 3D method for D=3; for D>=4 choose fixed, selective, aggregate or aggregate-bounded");
  }
#ifndef SKYRAY_TIMING
  s.input.time_prepare = elapsed(prepare);
#endif
  if (s.fusion)
    s.fusion->build(rows, width, s.options.method == Method::Selective);
  else
    s.aggregate->build(rows, width, s.options.method == Method::AggregateBounded);
  s.built = true;
}

template<class T>
std::vector<size_t> SkyRay<T>::query() {
  auto &s = *state_;
  if (!s.built) throw std::logic_error("Build the index before querying");
  if (s.fusion) return s.fusion->query(s.options.limit_query);
  if (s.aggregate) return s.aggregate->query(s.options.limit_query);
  if (s.host_rank) return s.host_rank->query();
  if (s.device_rank) return s.device_rank->query();
  SKYRAY_RECORD(s.stages["time_kernel"] =) s.basic->query();
  auto flags = s.basic->download();
#ifndef SKYRAY_TIMING
  auto start = Clock::now();
#endif
  auto ids = gather(s.ranks, flags);
#ifndef SKYRAY_TIMING
  s.stages["time_extract"] = elapsed(start);
  const auto &m = s.basic->metrics();
  s.stages["time_bvh"] = m.time_bvh;
  s.stages["bytes_gas"] = m.bytes_gas;
  s.stages["time_host_device"] = m.time_host_device;
  s.stages["time_device_host"] = m.time_device_host;
  s.stages["bytes_allocation_device_peak"] = m.bytes_peak_explicit;
#endif
  return ids;
}

template<class T>
const InputMetrics &SkyRay<T>::input_metrics() const {
  return state_->input;
}

template<class T>
const std::map<std::string, double> &SkyRay<T>::metrics() const {
  const auto &s = *state_;
  if (s.fusion) return s.fusion->metrics();
  if (s.aggregate) return s.aggregate->metrics();
  if (s.host_rank) return s.host_rank->metrics();
  if (s.device_rank) return s.device_rank->metrics();
  return s.stages;
}
template class SkyRay<float>;
template class SkyRay<double>;
} // namespace skyray
