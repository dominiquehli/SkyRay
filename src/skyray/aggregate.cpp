#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <type_traits>
#include <cuda_runtime.h>
#include "aggregate.h"
#include "encoding.h"
#include "fusion_device.h"
#include "runtime.h"

namespace aggregate {
using fusion::Buffer;
using fusion::check;
using Clock = std::chrono::steady_clock;

namespace {
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template<class T> void snapshot_buffer(const Buffer &src, std::vector<T> &out) {
  out.resize(src.size() / sizeof(T));
  check(cudaMemcpy(out.data(), src.as<T>(), src.size(), cudaMemcpyDeviceToHost));
}
} // namespace

struct Aggregate::State {
  fusion::Runtime rt;
  Buffer raw{rt.memory}, group{rt.memory}, offsets{rt.memory}, members{rt.memory}, rays{rt.memory}, gas{rt.memory};
  Buffer flags{rt.memory}, scratch{rt.memory}, result{rt.memory}, size_word{rt.memory};
  std::map<std::string, double> m;
  OptixTraversableHandle handle = 0;
  Id n = 0, distinct = 0;
  int width = 0;
  bool built = false, single_precision = false;

  fusion::Launch launch() {
    fusion::Launch args{};
    args.gas = handle;
    if (single_precision) args.rows_float = raw.as<float>();
    else args.rows = raw.as<double>();
    args.rays = rays.as<skyray::Ray>();
    args.group = group.as<Id>();
    args.offsets = offsets.as<Id>();
    args.members = members.as<Id>();
    args.flags = flags.as<unsigned char>();
    args.width = width;
    return args;
  }
};

Aggregate::Aggregate() : state_(std::make_unique<State>()) {
  state_->rt.init(fusion::Program::Aggregate);
}
Aggregate::~Aggregate() = default;
const std::map<std::string, double> &Aggregate::metrics() const {
  return state_->m;
}

template<class T>
void Aggregate::build(const std::vector<T> &rows, int width, bool bounded, Snapshot *snapshot) {
  auto &s = *state_;
  s.built = false;
  if (width < 4 || width > 1024 || rows.size() % width || rows.size() / width > (1u << 30)) {
    throw std::invalid_argument("Unsupported aggregate input shape");
  }
  if (snapshot) *snapshot = {};
  for (auto *b :
       {&s.raw, &s.group, &s.offsets, &s.members, &s.rays, &s.gas, &s.flags, &s.scratch, &s.result, &s.size_word}) {
    b->clear();
  }
  s.rt.memory.peak = s.rt.memory.live;
  auto &m = s.m;
  m.clear();
  s.width = width;
  s.single_precision = std::is_same_v<T, float>;
  s.n = rows.size() / width;
  const Id n = s.n;
  s.distinct = 0;
  if (!n) {
    s.built = true;
    return;
  }
  auto &rt = s.rt;
  auto stream = rt.stream;
  s.raw.resize(rows.size() * sizeof(T));
  SKYRAY_RECORD(m["time_host_device"] =) rt.measure(
      [&] { check(cudaMemcpyAsync(s.raw.as<void>(), rows.data(), s.raw.size(), cudaMemcpyHostToDevice, stream)); });
#ifndef SKYRAY_TIMING
  m["bytes_host_device_build"] = s.raw.size();
#endif
  s.flags.resize(n);
  s.result.resize(size_t(n) * sizeof(Id));
  s.size_word.resize(sizeof(Id));
  Buffer vertices(rt.memory);
  {
    Buffer triples(rt.memory), scale(rt.memory), totals(rt.memory), xs(rt.memory), ys(rt.memory), reps(rt.memory);
    Buffer keys_in(rt.memory), sorted(rt.memory), order(rt.memory), scan(rt.memory), ux(rt.memory), uy(rt.memory);
    triples.resize(size_t(n) * sizeof(Triple));
    scale.resize(sizeof(Scale));
    totals.resize(sizeof(Status));
    check(cudaMemsetAsync(totals.as<void>(), 0, totals.size(), stream));
    for (auto *b : {&xs, &ys, &reps, &order, &scan, &s.members, &s.group})
      b->resize(size_t(n) * sizeof(Id));
    keys_in.resize(size_t(n) * sizeof(Key));
    sorted.resize(keys_in.size());
    if (bounded) {
      ux.resize(keys_in.size());
      uy.resize(keys_in.size());
    }
    auto *p = triples.as<Triple>();
    auto *scale_ptr = scale.as<Scale>();
    // A diagnostic snapshot copies the complete object, including tail padding.
    if (snapshot) check(cudaMemsetAsync(scale_ptr, 0, sizeof(Scale), stream));
    auto *status = totals.as<Status>();
    auto *ids = order.as<Id>(), *next = s.members.as<Id>();
    size_t bytes_max = 0, bytes_total = 0, bytes_sort = 0, bytes_scan = 0;
    check(maximum(nullptr, bytes_max, s.raw.as<T>(), rows.size(), scale_ptr, stream));
    // Only bounded rectangles and diagnostic snapshots consume this statistic.
    const bool need_total = bounded || snapshot != nullptr;
    if (need_total) check(total_max(nullptr, bytes_total, p, n, scale_ptr, stream));
    check(sort(nullptr, bytes_sort, keys_in.as<Key>(), sorted.as<Key>(), ids, next, n, stream));
    check(resident::dense_scan(nullptr, bytes_scan, scan.as<Id>(), n, stream));
    s.scratch.resize(std::max({size_t{1}, bytes_max, bytes_total, bytes_sort, bytes_scan}));
    SKYRAY_RECORD(m["time_reduce_scale"] =) rt.measure(
        [&] { check(maximum(s.scratch.as<void>(), bytes_max, s.raw.as<T>(), rows.size(), scale_ptr, stream)); });
    SKYRAY_RECORD(m["time_aggregate"] =) rt.measure([&] { check(transform(s.raw.as<T>(), n, width, scale_ptr, p, status, stream)); });
    if (need_total) {
      SKYRAY_RECORD(m["time_reduce_total"] =) rt.measure([&] { check(total_max(s.scratch.as<void>(), bytes_total, p, n, scale_ptr, stream)); });
    } else {
#ifndef SKYRAY_TIMING
      m["time_reduce_total"] = 0;
#endif
    }
    for (int axis : {1, 0, 2}) {
      SKYRAY_RECORD(m["time_rank_kernels"] +=) rt.measure([&] {
        check(keys(p, ids, keys_in.as<Key>(), n, axis, stream));
        check(sort(s.scratch.as<void>(), bytes_sort, keys_in.as<Key>(), sorted.as<Key>(), ids, next, n, stream));
        check(boundaries(p, next, sorted.as<Key>(), scan.as<Id>(), n, axis, stream));
        check(resident::dense_scan(s.scratch.as<void>(), bytes_scan, scan.as<Id>(), n, stream));
        Id *dst = axis == 1 ? ys.as<Id>() : axis == 0 ? xs.as<Id>() : s.group.as<Id>();
        check(resident::scatter_ranks(next, scan.as<Id>(), dst, reps.as<Id>(), &status->ranks, n, axis, stream));
      });
      if (bounded && axis < 2) {
        SKYRAY_RECORD(m["time_keys_unique"] +=) rt.measure(
            [&] { check(unique_keys(sorted.as<Key>(), scan.as<Id>(), (axis ? uy : ux).as<Key>(), n, stream)); });
      }
      std::swap(ids, next);
    }
    Status result{};
    SKYRAY_RECORD(m["time_device_host_build"] =) rt.readback([&] { check(cudaMemcpyAsync(&result, status, sizeof(result), cudaMemcpyDeviceToHost, stream)); });
#ifndef SKYRAY_TIMING
    m["bytes_device_host_build"] = sizeof(result);
#endif
    if (result.overflow) throw std::invalid_argument("Invalid quantization");
    const auto &dims = result.ranks;
    s.distinct = dims.axis[2];
    if (s.distinct > skyray::max_distinct) throw std::length_error("Distinct aggregate rank limit exceeded");
    s.offsets.resize((size_t(s.distinct) + 1) * sizeof(Id));
    SKYRAY_RECORD(m["time_csr"] =) rt.measure([&] { check(fusion::group_offsets(scan.as<Id>(), s.offsets.as<Id>(), n, stream)); });
    for (auto *b : {&keys_in, &sorted, &order, &scan})
      b->clear();
    vertices.resize(size_t(s.distinct) * 6 * sizeof(skyray::Vertex));
    s.rays.resize(size_t(s.distinct) * sizeof(skyray::Ray));
    SKYRAY_RECORD(m["time_geometry"] =) rt.measure([&] {
      check(geometry(p, scale_ptr, xs.as<Id>(), ys.as<Id>(), reps.as<Id>(), ux.as<Key>(), uy.as<Key>(), dims, bounded,
                     vertices.as<skyray::Vertex>(), s.rays.as<skyray::Ray>(), stream));
    });
    if (snapshot) {
      check(cudaMemcpy(&snapshot->scale, scale_ptr, sizeof(Scale), cudaMemcpyDeviceToHost));
      snapshot_buffer(triples, snapshot->triples);
      snapshot_buffer(s.group, snapshot->group);
      snapshot_buffer(s.offsets, snapshot->offsets);
      snapshot_buffer(s.members, snapshot->members);
      snapshot_buffer(vertices, snapshot->vertices);
      snapshot_buffer(s.rays, snapshot->rays);
    }
  }
  SKYRAY_RECORD(m["time_bvh"] =) rt.build(vertices, s.gas, s.handle);
  vertices.clear();
  size_t bytes = 0;
  check(sample::select_ids(nullptr, bytes, s.flags.as<unsigned char>(), nullptr, nullptr, s.result.as<Id>(),
                           s.size_word.as<Id>(), n, stream));
  s.scratch.resize(std::max(size_t{1}, bytes));
#ifndef SKYRAY_TIMING
  m["bytes_gas"] = s.gas.size();
  m["groups"] = s.distinct;
  m["bytes_retained"] = rt.memory.live;
  m["bytes_allocation_device_peak"] = rt.memory.peak;
#endif
#ifdef SKYRAY_TIMING
  rt.finish();
#endif
  s.built = true;
}

std::vector<size_t> Aggregate::query(double limit) {
  auto &s = *state_;
  if (!s.built) throw std::logic_error("Build the index before query");
  if (!s.n) {
#ifndef SKYRAY_TIMING
    s.m["time_traversal"] = s.m["batches"] = s.m["rays_done"] = 0;
    s.m["bytes_host_device_query"] = s.m["bytes_device_host_query"] = 0;
#endif
    return {};
  }
  const auto start = limit > 0 ? Clock::now() : Clock::time_point{};
  auto deadline = [&] {
    if (limit > 0 && elapsed(start) > 1000 * limit) throw std::runtime_error("QUERY_TIMEOUT");
  };
  auto &m = s.m;
#ifndef SKYRAY_TIMING
  m["time_traversal"] = m["time_param"] = m["batches"] = m["rays_done"] = 0;
#endif
  auto args = s.launch();
  {
    Id chunk = 256;
    for (Id first = 0; first < s.n;) {
      const Id count = std::min(chunk, s.n - first);
      args.first = first;
#ifndef SKYRAY_TIMING
      const double time_trace = s.rt.trace(args, count, m["time_param"]);
      m["time_traversal"] += time_trace;
      ++m["batches"];
      m["rays_done"] += count;
#else
      double time_trace = 0;
      s.rt.trace(args, count, first + count < s.n ? &time_trace : nullptr);
#endif
      first += count;
      deadline();
      if (first == s.n) break;
      // Limit the duration of a submission on a shared workstation. No ray is skipped.
      chunk = static_cast<Id>(std::clamp(count * 25.0 / std::max(time_trace, 0.001), 16.0, 65536.0));
    }
  }
  size_t bytes = s.scratch.size();
  SKYRAY_RECORD(m["time_compact"] =) s.rt.measure([&] {
    check(sample::select_ids(s.scratch.as<void>(), bytes, s.flags.as<unsigned char>(), nullptr, nullptr,
                             s.result.as<Id>(), s.size_word.as<Id>(), s.n, s.rt.stream));
  });
  Id k = 0;
  SKYRAY_RECORD(m["time_device_host_count"] =) s.rt.readback(
      [&] { check(cudaMemcpyAsync(&k, s.size_word.as<void>(), sizeof(k), cudaMemcpyDeviceToHost, s.rt.stream)); });
  if (k > s.n) throw std::runtime_error("Invalid selection count");
  std::vector<Id> compact(k);
  SKYRAY_RECORD(m["time_device_host_ids"] =) s.rt.readback([&] {
    check(cudaMemcpyAsync(compact.data(), s.result.as<void>(), size_t(k) * sizeof(Id), cudaMemcpyDeviceToHost,
                          s.rt.stream));
  });
#ifndef SKYRAY_TIMING
  auto widen = Clock::now();
#endif
  std::vector<size_t> ids(compact.begin(), compact.end());
#ifndef SKYRAY_TIMING
  m["time_widen"] = elapsed(widen);
  m["bytes_host_device_query"] = m["batches"] * sizeof(fusion::Launch);
  m["bytes_device_host_query"] = sizeof(Id) * (size_t(k) + 1);
#endif
  deadline();
  return ids;
}

#ifndef SKYRAY_TIMING
std::vector<fusion::Counts> Aggregate::inspect(const std::vector<Id> &sample, bool exhaustive) {
  auto &s = *state_;
  if (!s.built) throw std::logic_error("Build the index before diagnosis");
  if (sample.empty()) return {};
  if (sample.size() > 1024 || *std::max_element(sample.begin(), sample.end()) >= s.n)
    throw std::invalid_argument("Invalid diagnostic rows");
  Buffer input(s.rt.memory), seen(s.rt.memory), counters(s.rt.memory);
  auto args = s.launch();
  if (exhaustive) args.flags = nullptr;
  args.words = (s.distinct + 31) / 32;
  input.resize(sample.size() * sizeof(Id));
  counters.resize(sample.size() * sizeof(fusion::Counts));
  seen.resize(sample.size() * args.words * sizeof(Id));
  check(cudaMemcpyAsync(input.as<void>(), sample.data(), input.size(), cudaMemcpyHostToDevice, s.rt.stream));
  check(cudaMemsetAsync(counters.as<void>(), 0, counters.size(), s.rt.stream));
  check(cudaMemsetAsync(seen.as<void>(), 0, seen.size(), s.rt.stream));
  args.queries = input.as<Id>();
  args.counts = counters.as<fusion::Counts>();
  args.seen = seen.as<Id>();
  double time_param = 0;
  s.m[exhaustive ? "time_trace_sample_exhaustive" : "time_trace_sample"] = s.rt.trace(args, sample.size(), time_param);
  std::vector<fusion::Counts> out;
  snapshot_buffer(counters, out);
  return out;
}
#endif
template void Aggregate::build(const std::vector<float> &, int, bool, Snapshot *);
template void Aggregate::build(const std::vector<double> &, int, bool, Snapshot *);
} // namespace aggregate
