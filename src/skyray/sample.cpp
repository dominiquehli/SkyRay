#include "sample_common.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <tuple>
#include <cuda_runtime.h>
#include "device.h"
#include "sample.h"
#include "rt.h"

namespace sample {
using namespace sample_detail;

struct SampleIndex::State {
  skyray::TriangleIndex engine;
  cudaStream_t stream = engine.stream();
  Timer timer{stream};
  Usage usage{engine};
  Buffer groups{usage}, original{usage}, output{usage}, counts{usage}, temp{usage};
  std::map<std::string, double> m;
  unsigned int residual_n = 0;
  bool built = false;

  void upload(Buffer &dst, const void *src, size_t bytes) {
    dst.resize(bytes);
    if (bytes) check(cudaMemcpyAsync(dst.as<void>(), src, bytes, cudaMemcpyHostToDevice, stream));
  }

  void prepare_select(unsigned int n, const unsigned char *flags, const unsigned int *group, const unsigned int *ids,
                      Buffer &out) {
    out.resize(size_t(n) * sizeof(unsigned int));
    counts.resize(2 * sizeof(unsigned int));
    size_t bytes = 0;
    check(select_ids(nullptr, bytes, flags, group, ids, out.as<unsigned int>(), counts.as<unsigned int>(), n, stream));
    temp.resize(std::max<size_t>(1, bytes));
  }

  std::vector<unsigned int> select(unsigned int n, const unsigned char *flags, const unsigned int *group,
                                   const unsigned int *ids, Buffer &out, bool first) {
#ifndef SKYRAY_TIMING
    const char *compaction = first ? "time_compact_survivor" : "time_compact_final";
    const char *count_time = first ? "time_device_host_count_survivor" : "time_device_host_count_final";
    const char *transfer = first ? "time_device_host_ids_survivor" : "time_device_host_ids_final";
#endif
    size_t bytes = temp.size();
    SKYRAY_RECORD(m[compaction] =) timer.measure([&] {
      check(select_ids(temp.as<void>(), bytes, flags, group, ids, out.as<unsigned int>(), counts.as<unsigned int>(), n,
                       stream));
    });
    unsigned int host[2]{};
    const size_t bytes_count = first ? sizeof(host) : sizeof(host[0]);
    SKYRAY_RECORD(m[count_time] =) timer.readback(
        [&] { check(cudaMemcpyAsync(host, counts.as<void>(), bytes_count, cudaMemcpyDeviceToHost, stream)); });
    if (first && host[1]) throw std::invalid_argument("Non-finite coordinate");
    if (host[0] > n) throw std::runtime_error("Invalid selection count");
    std::vector<unsigned int> result(host[0]);
#ifndef SKYRAY_TIMING
    if (result.empty()) m[transfer] = 0;
#endif
    if (!result.empty()) SKYRAY_RECORD(m[transfer] =) timer.readback([&] {
      check(cudaMemcpyAsync(result.data(), out.as<void>(), result.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost,
                            stream));
    });
#ifndef SKYRAY_TIMING
    m[first ? "bytes_device_host_survivor" : "bytes_device_host_final"] = bytes_count + result.size() * sizeof(unsigned int);
#endif
    return result;
  }

  template<class T>
  std::vector<unsigned int> prune(const std::vector<std::array<T, 3>> &points, Mode mode, unsigned int size, uint64_t seed,
                                  Diagnostics *diag) {

#ifndef SKYRAY_TIMING
    auto start = Clock::now();
#endif
    const auto ids = diag && diag->use_supplied_sample ? diag->sample_ids : sample_ids(points.size(), size, seed);
    if (ids.size() != size) throw std::invalid_argument("Sample size mismatch");
    std::vector<std::array<T, 3>> sample;
    sample.reserve(size);
    for (unsigned int i : ids) {
      sample.push_back(points.at(i));
    }
#ifndef SKYRAY_TIMING
    m["time_select_sample"] = elapsed(start);
    start = Clock::now();
#endif
    const auto sample_sky = sample_detail::sample_skyline(sample);
    std::vector<std::array<T, 3>> skyline;
    skyline.reserve(sample_sky.size());
    for (auto i : sample_sky) {
      skyline.push_back(sample[i]);
    }
#ifndef SKYRAY_TIMING
    m["time_skyline_sample"] = elapsed(start);
    m["sample_skyline_n"] = skyline.size();
#endif
    const Tables tables(skyline, mode == Mode::Sample);
#ifndef SKYRAY_TIMING
    m["time_rank_sample"] = tables.time_rank;
    if (mode == Mode::Sample) m["time_geometry_sample"] = tables.time_geometry;
    m["sample_distinct_n"] = tables.keys.size();
#endif
    Buffer raw(usage), xs(usage), ys(usage), keys(usage), direct_flags(usage);
    raw.resize(points.size() * sizeof(std::array<T, 3>));
    keys.resize(tables.keys.size() * sizeof(std::array<T, 3>));
    xs.resize(tables.xs.size() * sizeof(T));
    ys.resize(tables.ys.size() * sizeof(T));
    SKYRAY_RECORD(m["time_host_device_raw"] =) timer.measure([&] { upload(raw, points.data(), points.size() * sizeof(std::array<T, 3>)); });
#ifndef SKYRAY_TIMING
    m["bytes_host_device_raw"] = raw.size();
#endif
    SKYRAY_RECORD(m["time_host_device_tables"] =) timer.measure([&] {
      upload(keys, tables.keys.data(), tables.keys.size() * sizeof(std::array<T, 3>));
      if (mode == Mode::Sample) {
        upload(xs, tables.xs.data(), tables.xs.size() * sizeof(T));
        upload(ys, tables.ys.data(), tables.ys.size() * sizeof(T));
      }
    });
#ifndef SKYRAY_TIMING
    m["bytes_host_device_tables"] = xs.size() + ys.size() + keys.size();
#endif
    counts.resize(2 * sizeof(unsigned int));
    check(cudaMemsetAsync(counts.as<unsigned int>() + 1, 0, sizeof(unsigned int), stream));
    const unsigned int n = static_cast<unsigned int>(points.size());
    const unsigned char *flags = nullptr;
    if (mode == Mode::Sample) {
      engine.build(tables.geometry.vertices, false);
      engine.prepare_sample(n);
#ifndef SKYRAY_TIMING
      const auto &rt = engine.metrics();
      usage.combined = std::max(usage.combined, usage.live + rt.bytes_peak_explicit);
      m["time_bvh_first"] = rt.time_bvh;
      m["bytes_gas_first"] = rt.bytes_gas;
      m["time_host_device_geometry_first"] = rt.time_host_device;
      m["bytes_host_device_geometry_first"] = tables.geometry.vertices.size() * sizeof(skyray::Vertex) + bytes_launch;
#endif
      SKYRAY_RECORD(m["time_threshold"] =) timer.measure([&] {
        check(encode_thresholds(raw.as<Triple<T>>(), n, xs.as<T>(), tables.xs.size(), ys.as<T>(),
                                tables.ys.size(), keys.as<Triple<T>>(), tables.keys.size(), engine.device_rays(),
                                counts.as<unsigned int>() + 1, stream));
      });
      SKYRAY_RECORD(m["time_rt_first"] =) engine.query();
      flags = engine.device_flags();
    } else {
      direct_flags.resize(n);
      SKYRAY_RECORD(m["time_shadow_direct"] =) timer.measure([&] {
        check(direct_shadow(raw.as<Triple<T>>(), n, keys.as<Triple<T>>(), tables.keys.size(),
                            direct_flags.as<unsigned char>(), counts.as<unsigned int>() + 1, stream));
      });
      flags = direct_flags.as<unsigned char>();
    }
    prepare_select(n, flags, nullptr, nullptr, original);
    auto candidates = select(n, flags, nullptr, nullptr, original, true);
    if (diag) {
      diag->sample_ids = ids;
      diag->survivors = candidates;
      if (mode == Mode::Sample) {
        diag->rays.resize(n);
        check(cudaMemcpy(diag->rays.data(), engine.device_rays(), n * sizeof(skyray::Ray), cudaMemcpyDeviceToHost));
      }
    }

    return candidates;
  }

  template<class T>
  void dense(const std::vector<std::array<T, 3>> &points) {
    residual_n = static_cast<unsigned int>(points.size());
#ifndef SKYRAY_TIMING
    m["candidate_n"] = residual_n;
    auto start = Clock::now();
#endif
    auto ranks = skyray::rank_points(points);
#ifndef SKYRAY_TIMING
    m["time_rank"] = elapsed(start);
    m["residual_distinct_n"] = ranks.distinct.size();
    start = Clock::now();
#endif
    auto geometry = skyray::encode(ranks);
#ifndef SKYRAY_TIMING
    m["time_geometry"] = elapsed(start);
#endif
    engine.build(geometry.vertices, false);
    engine.prepare(geometry.rays);
#ifndef SKYRAY_TIMING
    const auto &rt = engine.metrics();
    usage.combined = std::max(usage.combined, usage.live + rt.bytes_peak_explicit);
    m["time_bvh"] = rt.time_bvh;
    m["bytes_gas"] = rt.bytes_gas;
    m["time_host_device_geometry_residual"] = rt.time_host_device;
    m["bytes_host_device_geometry_residual"] = geometry.vertices.size() * sizeof(skyray::Vertex) +
                                       geometry.rays.size() * sizeof(skyray::Ray) + (residual_n ? bytes_launch : 0);
#endif
    if (residual_n) {
      groups.resize(ranks.group.size() * sizeof(unsigned int));
      SKYRAY_RECORD(m["time_host_device_group"] =) timer.readback([&] { upload(groups, ranks.group.data(), ranks.group.size() * sizeof(unsigned int)); });
#ifndef SKYRAY_TIMING
      m["bytes_host_device_group"] = groups.size();
      start = Clock::now();
#endif
      prepare_select(residual_n, engine.device_flags(), groups.as<unsigned int>(), original.as<unsigned int>(), output);
#ifndef SKYRAY_TIMING
      m["time_compact_setup"] = elapsed(start);
#endif
    }
#ifndef SKYRAY_TIMING
    m["bytes_engine_residual_peak"] = rt.bytes_peak_explicit;
    m["bytes_aux_peak"] = usage.peak;
    m["bytes_allocation_device_peak"] = usage.combined;
#endif
  }
};

SampleIndex::SampleIndex() : state_(std::make_unique<State>()) {}
SampleIndex::~SampleIndex() = default;
const std::map<std::string, double> &SampleIndex::metrics() const {
  return state_->m;
}

template<class T>
void SampleIndex::build(const std::vector<std::array<T, 3>> &points, Mode mode, unsigned int sample_size, uint64_t seed,
                        Diagnostics *diag) {
  auto &s = *state_;
  s.built = false;
  if (points.size() > (1u << 30) || sample_size > 16384) throw std::length_error("Unsupported launch or sample size");
  s.original.clear();
  s.groups.clear();
  s.output.clear();
  s.temp.clear();
  s.counts.clear();
  s.m.clear();
#ifndef SKYRAY_TIMING
  s.usage.peak = 0;
  s.usage.combined = s.engine.bytes_live();
#endif
  if (diag) {
    diag->survivors.clear();
    diag->rays.clear();
  }
  const unsigned int m = std::min<size_t>(sample_size, points.size());
#ifndef SKYRAY_TIMING
  s.m["sample_n"] = mode == Mode::Compact ? 0 : m;
#endif
  if (mode == Mode::Compact || !m) {
    if (diag && mode != Mode::Compact) {
      diag->survivors.resize(points.size());
      std::iota(diag->survivors.begin(), diag->survivors.end(), 0u);
    }
    s.dense(points);
  } else {
#ifndef SKYRAY_TIMING
    auto start = Clock::now();
#endif
    const auto ids = s.prune(points, mode, m, seed, diag);
#ifndef SKYRAY_TIMING
    s.m["time_pass_first"] = elapsed(start);
    start = Clock::now();
#endif
    std::vector<std::array<T, 3>> candidates;
    candidates.reserve(ids.size());
    for (auto id : ids) {
      candidates.push_back(points[id]);
    }
#ifndef SKYRAY_TIMING
    s.m["time_gather_candidate"] = elapsed(start);
#endif
    s.dense(candidates);
  }
#ifdef SKYRAY_TIMING
  check(cudaStreamSynchronize(s.stream));
#endif
  s.built = true;
}

template void SampleIndex::build(const std::vector<std::array<float, 3>> &, Mode, unsigned int, uint64_t, Diagnostics *);
template void SampleIndex::build(const std::vector<std::array<double, 3>> &, Mode, unsigned int, uint64_t, Diagnostics *);

Indices<> SampleIndex::query() {
  auto &s = *state_;
  if (!s.built) throw std::logic_error("Build the index before querying");
  if (!s.residual_n) return {};
  SKYRAY_RECORD(s.m["time_kernel"] =) s.engine.query();
  auto ids = s.select(s.residual_n, s.engine.device_flags(), s.groups.as<unsigned int>(), s.original.as<unsigned int>(),
                      s.output, false);
#ifndef SKYRAY_TIMING
  auto start = Clock::now();
#endif
  Indices<> result(ids.begin(), ids.end());
#ifndef SKYRAY_TIMING
  s.m["time_extract"] = elapsed(start);
#endif
  return result;
}

} // namespace sample
