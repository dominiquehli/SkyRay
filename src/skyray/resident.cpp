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
#include <type_traits>
#include <cuda_runtime.h>
#include "device.h"
#include "resident.h"
#include "rank.h"
#include "rt.h"

namespace resident {
using sample::direct_shadow;
using sample::encode_thresholds;
using sample::select_ids;
using sample::Triple;
using namespace sample_detail;


template<class T>
PointRows<T>::PointRows(const std::vector<T> &flat) : flat_(flat.data()), size_(flat.size() / 3) {
  if (flat.size() % 3) throw std::invalid_argument("Incomplete 3D row");
}

template<class T>
std::array<T, 3> PointRows<T>::at(size_t i) const {
  if (i >= size_) throw std::out_of_range("Sample row outside input");
  if (points_) return points_[i];
  const T *row = flat_ + 3 * i;
  return {row[0], row[1], row[2]};
}

struct ResidentIndex::State {
  skyray::TriangleIndex engine;
  cudaStream_t stream = engine.stream();
  Timer timer{stream};
  Usage usage{engine};
  Buffer groups{usage}, original{usage}, output{usage}, counts{usage}, temp{usage};
  std::map<std::string, double> m;
  Buffer rays{usage};
  unsigned int cutoff = 0;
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

  unsigned int select(unsigned int n, const unsigned char *flags, const unsigned int *group, const unsigned int *ids,
                      Buffer &out, bool first) {
#ifndef SKYRAY_TIMING
    const char *compaction = first ? "time_compact_survivor" : "time_compact_final";
    const char *count_time = first ? "time_device_host_count_survivor" : "time_device_host_count_final";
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
#ifndef SKYRAY_TIMING
    m[first ? "bytes_device_host_survivor" : "bytes_device_host_count_final"] = bytes_count;
#endif
    return host[0];
  }

  template<class T>
  unsigned int prune(Buffer &raw, PointRows<T> points, Mode mode, unsigned int size, uint64_t seed,
                     Diagnostics *diag) {

#ifndef SKYRAY_TIMING
    auto start = Clock::now();
#endif
    const auto ids = diag && diag->use_supplied_sample ? diag->sample_ids : sample_ids(points.size(), size, seed);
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
    const bool trace = mode == Mode::Sample || (mode == Mode::Adaptive && skyline.size() > cutoff);
#ifndef SKYRAY_TIMING
    m["rt_prune"] = trace;
#endif
    const Tables tables(skyline, trace);
#ifndef SKYRAY_TIMING
    m["time_rank_sample"] = tables.time_rank;
    if (trace) m["time_geometry_sample"] = tables.time_geometry;
    m["sample_distinct_n"] = tables.keys.size();
#endif
    Buffer xs(usage), ys(usage), keys(usage), direct_flags(usage);
    keys.resize(tables.keys.size() * sizeof(std::array<T, 3>));
    xs.resize(tables.xs.size() * sizeof(T));
    ys.resize(tables.ys.size() * sizeof(T));
    SKYRAY_RECORD(m["time_host_device_tables"] =) timer.measure([&] {
      upload(keys, tables.keys.data(), tables.keys.size() * sizeof(std::array<T, 3>));
      if (trace) {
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
    if (trace) {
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
      diag->survivors.resize(candidates);
      if (candidates)
        check(cudaMemcpy(diag->survivors.data(), original.as<void>(), size_t(candidates) * sizeof(Id),
                         cudaMemcpyDeviceToHost));
      if (trace) {
        diag->rays.resize(n);
        check(cudaMemcpy(diag->rays.data(), engine.device_rays(), n * sizeof(skyray::Ray), cudaMemcpyDeviceToHost));
      }
    }

    return candidates;
  }

  template<class T>
  void rank_geometry(const Triple<T> *rows, Id n, Buffer &vertices, Diagnostics *diag) {
#ifndef SKYRAY_TIMING
    auto wall = Clock::now();
#endif
    if (!n) {
      if (diag) {
        diag->x.clear();
        diag->y.clear();
        diag->group.clear();
        diag->vertices.clear();
        diag->dense_rays.clear();
      }
#ifndef SKYRAY_TIMING
      m["residual_distinct_n"] = 0;
#endif
      return;
    }
    Buffer keys(usage), sorted(usage), ids(usage), next(usage), heads(usage), xs(usage), ys(usage);
    Buffer reps(usage), counters(usage), scratch(usage);
    keys.resize(size_t(n) * sizeof(T));
    sorted.resize(keys.size());
    const size_t bytes_id = size_t(n) * sizeof(Id);
    for (Buffer *buffer : {&ids, &next, &heads, &xs, &ys, &reps, &groups}) {
      buffer->resize(bytes_id);
    }
    counters.resize(sizeof(Totals));
    check(cudaMemsetAsync(counters.as<void>(), 0, sizeof(Totals), stream));
    Id *order = ids.as<Id>(), *sorted_ids = next.as<Id>();
    size_t bytes_sort = 0, bytes_scan = 0;
    check(sort_pairs(nullptr, bytes_sort, keys.as<T>(), sorted.as<T>(), order, sorted_ids, n, stream));
    check(dense_scan(nullptr, bytes_scan, heads.as<Id>(), n, stream));
    scratch.resize(std::max({size_t{1}, bytes_sort, bytes_scan}));
#ifndef SKYRAY_TIMING
    m["time_allocate_rank"] = elapsed(wall);
    m["bytes_scratch_rank"] = scratch.size();
#endif
    for (const int axis : {1, 0, 2}) {
#ifndef SKYRAY_TIMING
      const std::string suffix = std::string("_") + "xyz"[axis];
#endif
      SKYRAY_RECORD(m["time_rank_keys" + suffix] =) timer.measure(
          [&] { check(make_keys(rows, order, keys.as<T>(), n, axis, counters.as<Totals>(), stream)); });
      SKYRAY_RECORD(m["time_rank_sort" + suffix] =) timer.measure([&] {
        check(sort_pairs(scratch.as<void>(), bytes_sort, keys.as<T>(), sorted.as<T>(), order, sorted_ids, n,
                         stream));
      });
      SKYRAY_RECORD(m["time_rank_heads" + suffix] =) timer.measure(
          [&] { check(boundaries(rows, sorted_ids, sorted.as<T>(), heads.as<Id>(), n, axis, stream)); });
      SKYRAY_RECORD(m["time_rank_scan" + suffix] =) timer.measure([&] { check(dense_scan(scratch.as<void>(), bytes_scan, heads.as<Id>(), n, stream)); });
      Id *destination = axis == 1 ? ys.as<Id>() : axis == 0 ? xs.as<Id>() : groups.as<Id>();
      SKYRAY_RECORD(m["time_rank_scatter" + suffix] =) timer.measure([&] {
        check(scatter_ranks(sorted_ids, heads.as<Id>(), destination, reps.as<Id>(), counters.as<Totals>(), n, axis,
                            stream));
      });
      std::swap(order, sorted_ids);
    }
    Totals totals{};
    SKYRAY_RECORD(m["time_device_host_status_rank"] =) timer.readback(
        [&] { check(cudaMemcpyAsync(&totals, counters.as<void>(), sizeof(totals), cudaMemcpyDeviceToHost, stream)); });
#ifndef SKYRAY_TIMING
    m["bytes_device_host_status_rank"] = sizeof(totals);
#endif
    if (totals.invalid) throw std::invalid_argument("Non-finite coordinate");
    const Id distinct = totals.axis[2];
    if (distinct > skyray::max_distinct) throw std::length_error("Distinct rank limit exceeded");
#ifndef SKYRAY_TIMING
    m["time_rank"] = elapsed(wall);
    m["residual_distinct_n"] = distinct;
    m["kx"] = totals.axis[0];
    m["ky"] = totals.axis[1];
#endif
    // Free sort storage before allocating the unindexed triangle list.
    for (Buffer *buffer : {&keys, &sorted, &ids, &next, &heads, &scratch}) {
      buffer->clear();
    }
    vertices.resize(size_t(distinct) * 6 * sizeof(skyray::Vertex));
    rays.resize(size_t(distinct) * sizeof(skyray::Ray));
    SKYRAY_RECORD(m["time_geometry"] =) timer.measure([&] {
      check(encode_groups(xs.as<Id>(), ys.as<Id>(), reps.as<Id>(), totals, vertices.as<skyray::Vertex>(),
                          rays.as<skyray::Ray>(), stream));
    });
    if (diag) {
      auto read = [&](auto &host, const Buffer &device, size_t count) {
        host.resize(count);
        check(cudaMemcpy(host.data(), device.as<void>(), device.size(), cudaMemcpyDeviceToHost));
      };
      read(diag->x, xs, n);
      read(diag->y, ys, n);
      read(diag->group, groups, n);
      read(diag->vertices, vertices, size_t(distinct) * 6);
      read(diag->dense_rays, rays, distinct);
    }
  }

  template<class T>
  void dense(Buffer &raw, Id n, Diagnostics *diag) {
    residual_n = n;
#ifndef SKYRAY_TIMING
    m["candidate_n"] = n;
#endif
    Buffer subset(usage), vertices(usage);
    const Triple<T> *rows = raw.as<Triple<T>>();
    if (original.size() && n) {
      subset.resize(size_t(n) * sizeof(Triple<T>));
      SKYRAY_RECORD(m["time_gather_device"] =) timer.measure([&] { check(gather_rows(rows, original.as<Id>(), subset.as<Triple<T>>(), n, stream)); });
      rows = subset.as<Triple<T>>();
      raw.clear();
    }
#ifndef SKYRAY_TIMING
    auto start = Clock::now();
#endif
    rank_geometry(rows, n, vertices, diag);
    subset.clear();
    raw.clear();
#ifndef SKYRAY_TIMING
    m["time_rank_geometry_wall"] = elapsed(start);
#endif
    const Id distinct = rays.size() / sizeof(skyray::Ray);
    engine.build_device(vertices.as<skyray::Vertex>(), size_t(distinct) * 6);
#ifndef SKYRAY_TIMING
    usage.combined = std::max(usage.combined, usage.live + engine.metrics().bytes_peak_explicit);
#endif
    vertices.clear();
    engine.prepare_resident(rays.as<skyray::Ray>(), distinct);
#ifndef SKYRAY_TIMING
    usage.combined = std::max(usage.combined, usage.live + engine.bytes_live());
    m["time_bvh"] = engine.metrics().time_bvh;
    m["bytes_gas"] = engine.metrics().bytes_gas;
    m["time_host_device_params_residual"] = engine.metrics().time_host_device;
    m["bytes_host_device_params_residual"] = distinct ? bytes_launch : 0;
#endif
    if (n) {
#ifndef SKYRAY_TIMING
      start = Clock::now();
#endif
      prepare_select(n, engine.device_flags(), groups.as<Id>(), original.as<Id>(), output);
#ifndef SKYRAY_TIMING
      m["time_compact_setup"] = elapsed(start);
#endif
    }
#ifndef SKYRAY_TIMING
    m["bytes_aux_peak"] = usage.peak;
    m["bytes_allocation_device_peak"] = usage.combined;
#endif
  }
};

ResidentIndex::ResidentIndex(unsigned int cutoff) : state_(std::make_unique<State>()) {
  state_->cutoff = cutoff;
}
ResidentIndex::~ResidentIndex() = default;
const std::map<std::string, double> &ResidentIndex::metrics() const {
  return state_->m;
}

template<class T>
void ResidentIndex::build(const std::vector<std::array<T, 3>> &points, Mode mode, unsigned int sample_size, uint64_t seed,
                          Diagnostics *diag) {
  build_rows(PointRows(points), mode, sample_size, seed, diag);
}

template<class T>
void ResidentIndex::build_rows(PointRows<T> points, Mode mode, unsigned int sample_size, uint64_t seed,
                               Diagnostics *diag) {
  auto &s = *state_;
  s.built = false;
  if (points.size() > (1u << 30) || sample_size > 16384) throw std::length_error("Unsupported launch or sample size");
  const unsigned int m = std::min<size_t>(sample_size, points.size());
  if (diag && diag->use_supplied_sample && mode != Mode::Basic && m) {
    if (diag->sample_ids.size() != m) throw std::invalid_argument("Sample size mismatch");
    for (const auto i : diag->sample_ids) {
      if (i >= points.size()) throw std::out_of_range("Sample row outside input");
    }
  }
  s.original.clear();
  s.groups.clear();
  s.rays.clear();
  s.output.clear();
  s.temp.clear();
  s.counts.clear();
  s.m.clear();
#ifndef SKYRAY_TIMING
  s.usage.peak = 0;
  s.usage.combined = s.engine.bytes_live();
#endif
  if (diag) {
    if (!diag->use_supplied_sample || mode == Mode::Basic) diag->sample_ids.clear();
    diag->survivors.clear();
    diag->rays.clear();
  }
#ifndef SKYRAY_TIMING
  s.m["sample_n"] = mode == Mode::Basic ? 0 : m;
  const auto pass_start = Clock::now();
#endif
  Buffer raw(s.usage);
  static_assert(sizeof(std::array<T, 3>) == sizeof(Triple<T>));
  raw.resize(points.size() * sizeof(std::array<T, 3>));
#ifndef SKYRAY_TIMING
  s.m["bytes_host_device_raw"] = raw.size();
#endif
  if (raw.size()) {
    SKYRAY_RECORD(s.m["time_host_device_raw"] =) s.timer.measure([&] { s.upload(raw, points.data(), raw.size()); });
  }
  Id n = points.size();
  if (mode != Mode::Basic && m) {
    n = s.prune(raw, points, mode, m, seed, diag);
#ifndef SKYRAY_TIMING
    s.m["time_pass_first"] = elapsed(pass_start);
#endif
  } else if (diag && mode != Mode::Basic) {
    diag->survivors.resize(n);
    std::iota(diag->survivors.begin(), diag->survivors.end(), 0u);
  }
  s.dense<T>(raw, n, diag);
#ifdef SKYRAY_TIMING
  check(cudaStreamSynchronize(s.stream));
#endif
  s.built = true;
}

template class PointRows<float>;
template class PointRows<double>;
template void ResidentIndex::build(const std::vector<std::array<float, 3>> &, Mode, unsigned int, uint64_t, Diagnostics *);
template void ResidentIndex::build(const std::vector<std::array<double, 3>> &, Mode, unsigned int, uint64_t, Diagnostics *);
template void ResidentIndex::build_rows(PointRows<float>, Mode, unsigned int, uint64_t, Diagnostics *);
template void ResidentIndex::build_rows(PointRows<double>, Mode, unsigned int, uint64_t, Diagnostics *);

Indices<> ResidentIndex::query() {
  auto &s = *state_;
  if (!s.built) throw std::logic_error("Build the index before querying");
  if (!s.residual_n) return {};
  SKYRAY_RECORD(s.m["time_kernel"] =) s.engine.query();
  auto count = s.select(s.residual_n, s.engine.device_flags(), s.groups.as<unsigned int>(),
                        s.original.as<unsigned int>(), s.output, false);
  std::vector<Id> ids(count);
#ifndef SKYRAY_TIMING
  if (!count) s.m["time_device_host_ids_final"] = 0;
#endif
  if (count) SKYRAY_RECORD(s.m["time_device_host_ids_final"] =) s.timer.readback([&] {
    check(
        cudaMemcpyAsync(ids.data(), s.output.as<void>(), size_t(count) * sizeof(Id), cudaMemcpyDeviceToHost, s.stream));
  });
#ifndef SKYRAY_TIMING
  s.m["bytes_device_host_final"] = size_t(count) * sizeof(Id) + sizeof(Id);
  auto start = Clock::now();
#endif
  Indices<> result(ids.begin(), ids.end());
#ifndef SKYRAY_TIMING
  s.m["time_extract"] = elapsed(start);
#endif
  return result;
}

} // namespace resident
