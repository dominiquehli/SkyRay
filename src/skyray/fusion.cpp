#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <cuda_runtime.h>
#include "fusion_device.h"
#include "encoding.h"
#include "fusion.h"
#include "blocks.h"
#include "upload.h"
#include "prune.h"
#include "runtime.h"
#include "direct_geometry.h"
#include "sample_common.h"
namespace fusion {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

// Invert the order-preserving key for the geometric extent.
double decode_bound(Id key) {
  const Id bits = (key & 0x80000000u) ? key ^ 0x80000000u : ~key;
  float value;
  static_assert(sizeof(value) == sizeof(bits));
  std::memcpy(&value, &bits, sizeof(value));
  return coordinate_value(value);
}

struct Projection {
  explicit Projection(Ledger &m, Axes a)
      : axes(a), gas(m), groups(m), offsets(m), members(m), rays(m), complement(m) {}
  Axes axes;
  DirectAxes direct{};
#ifdef SKYRAY_TIMING
  // A final asynchronous launch can outlive its projection loop iteration.
  Launch params{};
#endif
  Buffer gas, groups, offsets, members, rays, complement;
  OptixTraversableHandle handle = 0;
  Id distinct = 0, assigned = 0, begin = 0;
};
} // namespace

struct Fusion::State {
  explicit State(bool enable_iqr) : iqr(enable_iqr) {
    rt.init(iqr ? Program::FusionIQR : Program::Fusion);
  }

  Runtime rt;
  const bool iqr;
  std::unique_ptr<Blocks> blocks;
  Buffer spare{rt.memory}, raw{rt.memory}, original{rt.memory}, flags{rt.memory}, choice{rt.memory}, result{rt.memory};
  Buffer size_word{rt.memory}, scratch{rt.memory}, query_ids{rt.memory};
  std::vector<std::unique_ptr<Projection>> projections;
  std::map<std::string, double> m;
  int width = 0;
  Id n = 0;
#ifdef SKYRAY_TIMING
  Id sample_count = 0, sample_skyline = 0, candidates = 0;
  bool trace_sample = false;
#endif
  bool selective = false, built = false, direct = false, host_flags = false, single_precision = false;

  template<class T> void upload(Buffer &dst, const std::vector<T> &src) {
    dst.resize(src.size() * sizeof(T));
    if (dst.size()) {
      SKYRAY_RECORD(m["time_host_device"] +=) rt.measure(
          [&] { check(cudaMemcpyAsync(dst.as<void>(), src.data(), dst.size(), cudaMemcpyHostToDevice, rt.stream)); });
#ifndef SKYRAY_TIMING
      m["bytes_host_device_build"] += dst.size();
#endif
    }
  }

  void reset(Id count, int dimensions, bool select) {
    blocks.reset();
    projections.clear();
    for (auto *b : {&raw, &original, &flags, &choice, &result, &size_word, &scratch, &query_ids, &spare}) b->clear();
#ifndef SKYRAY_TIMING
    rt.memory.peak = rt.memory.live;
#endif
    m.clear();
    n = count;
#ifdef SKYRAY_TIMING
    candidates = n;
    sample_count = sample_skyline = 0;
    trace_sample = false;
#endif
    width = dimensions;
    selective = select;
    direct = host_flags = built = single_precision = false;
  }

  // The selector no longer needs its double scores. Reuse exactly 2N
  // ID slots, with persistent query IDs followed by a disjoint output.
  Id *output() const {
    return selective ? query_ids.as<Id>() + n : result.as<Id>();
  }

  void assign_queries(Buffer &best) {
    static_assert(sizeof(double) == 2 * sizeof(Id));
    if (selective) {
      if (best.size() != size_t(n) * 2 * sizeof(Id)) throw std::logic_error("Invalid selection workspace");
      query_ids.swap_storage(best);
    }
    Id assigned = 0;
    // The per-projection selections are disjoint, stable and cover [0,n).
    for (size_t j = 0; j < projections.size(); ++j) {
      auto &p = *projections[j];
      p.assigned = n;
      if (selective) {
#ifndef SKYRAY_TIMING
        auto start = Clock::now();
#endif
        p.begin = assigned;
        p.assigned = 0;
        if (assigned < n) {
          p.assigned = partition(nullptr, n, j, query_ids.as<Id>() + assigned);
          if (p.assigned > n - assigned) throw std::logic_error("Invalid projection size");
#ifndef SKYRAY_TIMING
          m["bytes_device_host_build"] += sizeof(Id);
#endif
        }
#ifndef SKYRAY_TIMING
        m["time_partition"] += elapsed(start);
#endif
      }
#ifndef SKYRAY_TIMING
      m["assigned_" + std::to_string(j)] = p.assigned;
#endif
      assigned += p.assigned;
    }
    if (assigned != n) throw std::runtime_error("Projection assignment count mismatch");
  }

  void prepare_compaction(Id size, const Id *members = nullptr) {
    size_t bytes = 0;
    check(sample::select_ids(nullptr, bytes, flags.as<unsigned char>(), members, original.size() ? original.as<Id>() : members, output(),
                             size_word.as<Id>(), size, rt.stream));
    if (width > 3) scratch.resize(std::max<size_t>(1, bytes));
    else scratch.reserve(std::max<size_t>(1, bytes));
  }

  template<class T>
  void index(Projection &p, Id number, Buffer &best, Buffer &product) {
    using namespace resident;
#ifndef SKYRAY_TIMING
    auto start = Clock::now();
#endif
    std::vector<int> rest;
    for (int d = 0; d < width; ++d) {
      if (d != p.axes.x && d != p.axes.y && d != p.axes.z) rest.push_back(d);
    }
    upload(p.complement, rest);
    Buffer vertices(rt.memory);
    {
      Buffer triples(rt.memory), keys(rt.memory), sorted(rt.memory), ids(rt.memory), scan(rt.memory);
      Buffer xs(rt.memory), ys(rt.memory), reps(rt.memory), totals(rt.memory);
      triples.resize(size_t(n) * sizeof(Triple<T>));
      keys.resize(size_t(n) * sizeof(T));
      sorted.resize(keys.size());
      for (auto *b : {&ids, &scan, &xs, &ys, &reps, &p.groups, &p.members})
        b->resize(size_t(n) * sizeof(Id));
      totals.resize(sizeof(Totals));
      SKYRAY_RECORD(m["time_project"] +=) rt.measure([&] { check(project(raw.as<T>(), width, n, p.axes, triples.as<Triple<T>>(), rt.stream)); });
      Id *order = ids.as<Id>(), *next = p.members.as<Id>();
      size_t bytes_sort = 0, bytes_scan = 0;
      check(sort_pairs(nullptr, bytes_sort, keys.as<T>(), sorted.as<T>(), order, next, n, rt.stream));
      check(dense_scan(nullptr, bytes_scan, scan.as<Id>(), n, rt.stream));
      scratch.reserve(std::max({size_t{1}, bytes_sort, bytes_scan}));
      for (int axis : {1, 0, 2}) {
        SKYRAY_RECORD(m["time_rank_kernels"] +=) rt.measure([&] {
          check(make_keys(triples.as<Triple<T>>(), order, keys.as<T>(), n, axis, rt.stream));
          check(sort_pairs(scratch.as<void>(), bytes_sort, keys.as<T>(), sorted.as<T>(), order, next, n,
                           rt.stream));
          check(boundaries(triples.as<Triple<T>>(), next, sorted.as<T>(), scan.as<Id>(), n, axis, rt.stream));
          check(dense_scan(scratch.as<void>(), bytes_scan, scan.as<Id>(), n, rt.stream));
          Id *dst = axis == 1 ? ys.as<Id>() : axis == 0 ? xs.as<Id>() : p.groups.as<Id>();
          check(scatter_ranks(next, scan.as<Id>(), dst, reps.as<Id>(), totals.as<Totals>(), n, axis, rt.stream));
        });
        if (selective) {
          SKYRAY_RECORD(m["time_selector"] +=) rt.measure(
              [&] { check(prefix_product(sorted.as<T>(), next, n, axis, product.as<double>(), rt.stream)); });
        }
        std::swap(order, next);
      }
      if (selective) {
        SKYRAY_RECORD(m["time_selector"] +=) rt.measure(
            [&] { check(choose(product.as<double>(), n, number, best.as<double>(), choice.as<Id>(), rt.stream)); });
      }
      Totals dimensions{};
      SKYRAY_RECORD(m["time_device_host_build"] +=) rt.readback([&] {
        check(cudaMemcpyAsync(&dimensions, totals.as<void>(), sizeof(dimensions), cudaMemcpyDeviceToHost, rt.stream));
      });
#ifndef SKYRAY_TIMING
      m["bytes_device_host_build"] += sizeof(dimensions);
#endif
      p.distinct = dimensions.axis[2];
      if (p.distinct > skyray::max_distinct) throw std::length_error("Distinct projected rank limit exceeded");
      // The third stable sort ends in p.members. Its contiguous runs are the CSR entries.
      p.offsets.resize((size_t(p.distinct) + 1) * sizeof(Id));
      SKYRAY_RECORD(m["time_csr"] +=) rt.measure([&] { check(group_offsets(scan.as<Id>(), p.offsets.as<Id>(), n, rt.stream)); });
      for (auto *b : {&triples, &keys, &sorted, &ids, &scan})
        b->clear();
      vertices.resize(size_t(p.distinct) * 6 * sizeof(skyray::Vertex));
      p.rays.resize(size_t(p.distinct) * sizeof(skyray::Ray));
      SKYRAY_RECORD(m["time_geometry"] +=) rt.measure([&] {
        check(encode_groups(xs.as<Id>(), ys.as<Id>(), reps.as<Id>(), dimensions, vertices.as<skyray::Vertex>(),
                            p.rays.as<skyray::Ray>(), rt.stream));
      });
    }
    SKYRAY_RECORD(m["time_bvh"] +=) rt.build(vertices, p.gas, p.handle);
#ifndef SKYRAY_TIMING
    m["bytes_gas"] += p.gas.size();
    m["time_build_projection_wall"] += elapsed(start);
    m["groups_" + std::to_string(number)] = p.distinct;
#endif
  }

  // Inclusive empirical prefixes select a projection. They never supply its geometry.
  void select_direct(Axes axes, Id projection, Buffer &best, Buffer &product, Buffer &workspace) {
    // The GAS build has completed. Its input vertices are dead until the next
    // projection writes them again. Four nonoverlapping arrays use 16 of 36 bytes/row.
    const size_t count = n;
    if (workspace.size() < count * (2 * sizeof(float) + 2 * sizeof(Id)))
      throw std::logic_error("Insufficient selector workspace");
    float *keys = workspace.as<float>(), *sorted = keys + count;
    Id *ids = reinterpret_cast<Id *>(sorted + count), *order = ids + count;
    size_t bytes = 0;
    check(resident::sort_pairs(nullptr, bytes, keys, sorted, ids, order, n, rt.stream));
    scratch.reserve(std::max<size_t>(1, bytes));
    SKYRAY_RECORD(m["time_selector"] +=) rt.measure([&] {
      const int dimensions[] = {axes.x, axes.y, axes.z};
      for (int axis : {1, 0, 2}) {
        check(selector_keys(raw.as<float>(), width, dimensions[axis], n, keys, ids, rt.stream));
        check(resident::sort_pairs(scratch.as<void>(), bytes, keys, sorted, ids, order, n, rt.stream));
        check(prefix_product(sorted, order, n, axis, product.as<double>(), rt.stream));
      }
      check(choose(product.as<double>(), n, projection, best.as<double>(), choice.as<Id>(), rt.stream));
    });
  }

  Id partition(const Id *input, Id count, Id projection, Id *out) {
    size_t bytes = 0;
    check(batch(nullptr, bytes, input, count, choice.as<Id>(), projection, out, size_word.as<Id>(), rt.stream));
    scratch.reserve(std::max<size_t>(1, bytes));
    check(batch(scratch.as<void>(), bytes, input, count, choice.as<Id>(), projection, out, size_word.as<Id>(),
                rt.stream));
    Id selected = 0;
    SKYRAY_RECORD(const double transfer =) rt.readback([&] {
      check(cudaMemcpyAsync(&selected, size_word.as<void>(), sizeof(Id), cudaMemcpyDeviceToHost, rt.stream));
    });
#ifndef SKYRAY_TIMING
    if (!built) m["time_device_host_build"] += transfer;
#endif
    return selected;
  }

  Launch launch(const Projection &p) {
    Launch args{};
    args.gas = p.handle;
    if (direct || single_precision) {
      args.rows_float = raw.as<float>();
      if (direct) args.direct = p.direct;
    } else {
      args.rows = raw.as<double>();
    }
    args.rays = p.rays.as<skyray::Ray>();
    args.group = p.groups.as<Id>();
    args.offsets = p.offsets.as<Id>();
    args.members = p.members.as<Id>();
    args.complement = p.complement.as<int>();
    args.flags = flags.as<unsigned char>();
    args.width = width;
    return args;
  }
};

Fusion::Fusion(bool iqr) : state_(std::make_unique<State>(iqr)) {}
Fusion::~Fusion() = default;
const std::map<std::string, double> &Fusion::metrics() const {
#ifdef SKYRAY_TIMING
  // Materialize the CLI summary only after all original IDs are on the host.
  auto &s = *state_;
  s.m["candidate_n"] = s.candidates;
  s.m["projection_count"] = s.blocks ? s.blocks->projection_count() : s.projections.size();
  if (s.width == 3) {
    s.m["sample_n"] = s.sample_count;
    if (s.sample_count) {
      s.m["sample_skyline_n"] = s.sample_skyline;
      s.m["rt_prune"] = s.trace_sample;
    }
  }
#endif
  return state_->m;
}

template<class T>
void Fusion::build(const std::vector<T> &rows, int width, bool selective, Axes fixed) {
  if (state_->iqr) state_ = std::make_unique<State>(false);
  auto &s = *state_;
  s.built = false;
  if (width < 4 || rows.size() % width || rows.size() / width > (1u << 30))
    throw std::invalid_argument("Invalid full-D shape");
  if (std::min({fixed.x, fixed.y, fixed.z}) < 0 || std::max({fixed.x, fixed.y, fixed.z}) >= width ||
      fixed.x == fixed.y || fixed.y == fixed.z || fixed.x == fixed.z)
    throw std::invalid_argument("Invalid projection");
  s.reset(rows.size() / width, width, selective);
  s.single_precision = std::is_same_v<T, float>;
  s.upload(s.raw, rows);
  s.flags.resize(s.n);
  if (!selective) s.result.resize(size_t(s.n) * sizeof(Id));
  s.size_word.resize(sizeof(Id));
  if (s.n) {
    Buffer best(s.rt.memory), product(s.rt.memory);
    const int count = selective ? std::min<size_t>(8, (size_t(width) + 2) / 3) : 1;
    if (selective) {
      s.choice.resize(size_t(s.n) * sizeof(Id));
      best.resize(size_t(s.n) * sizeof(double));
      product.resize(best.size());
    }
    for (int j = 0; j < count; ++j) {
      Axes a = selective ? Axes{3 * j % width, (3 * j + 1) % width, (3 * j + 2) % width} : fixed;
      auto p = std::make_unique<Projection>(s.rt.memory, a);
      s.index<T>(*p, j, best, product);
      s.projections.push_back(std::move(p));
    }
    product.clear();
    s.assign_queries(best);
    s.prepare_compaction(s.n);
  }
#ifndef SKYRAY_TIMING
  s.m["projection_count"] = s.projections.size();
  s.m["bytes_allocation_device_peak"] = s.rt.memory.peak;
  s.m["bytes_retained"] = s.rt.memory.live;
#endif
#ifdef SKYRAY_TIMING
  s.rt.finish();
#endif
  s.built = true;
}

template void Fusion::build(const std::vector<float> &, int, bool, Axes);
template void Fusion::build(const std::vector<double> &, int, bool, Axes);

namespace {
const float *row_at(const std::vector<float> &rows, int width, Id i) {
  return rows.data() + size_t(i) * width;
}

const float *row_at(const std::vector<std::array<float, 3>> &rows, int, Id i) {
  return rows[i].data();
}

template<bool Clamp, class Rows>
void host_vertices(skyray::Vertex *vertices, const DirectAxes &axes, const Rows &rows, int width,
                   const std::vector<Id> &members, Id size) {
  for (Id i = 0; i < size; ++i) {
    const auto *row = row_at(rows, width, members.empty() ? i : members[i]);
    direct_triangle<Clamp>(vertices + size_t(i) * 3, axes, row);
  }
}

Id device_sample_skyline(Runtime &rt, const float *rows, const std::vector<Id> &ids, Buffer &spare, size_t &used,
                         Buffer &result, Buffer &flags, Buffer &scratch, Buffer &size_word, Buffer &members,
                         std::map<std::string, double> &m) {
  const Id n = ids.size();
  // The selected IDs outlive the sample scene. Only the key slice after
  // them can be reclaimed at count readback. The draw borrows the result buffer.
  members.place(size_t(n) * sizeof(Id), spare, used);
  size_t cursor = used;
  Buffer keys(rt.memory);
  keys.place(size_t(n) * sizeof(sample::Triple<Id>), spare, cursor);
  size_t bytes = 0;
  auto compact = [&](void *temp) {
    check(sample::select_ids(temp, bytes, flags.as<unsigned char>(), nullptr, result.as<Id>(), members.as<Id>(),
                             size_word.as<Id>(), n, rt.stream));
  };
  compact(nullptr);
  scratch.reserve(std::max<size_t>(bytes, 1));
  SKYRAY_RECORD(m["time_host_device"] +=) rt.measure([&] {
    check(cudaMemcpyAsync(result.as<void>(), ids.data(), size_t(n) * sizeof(Id), cudaMemcpyHostToDevice, rt.stream));
  });
  check(sample_keys(rows, result.as<Id>(), n, keys.as<sample::Triple<Id>>(), rt.stream));
  check(mark_sample_skyline(keys.as<sample::Triple<Id>>(), n, flags.as<unsigned char>(), rt.stream));
  compact(scratch.as<void>());
  Id k = 0;
  SKYRAY_RECORD(m["time_device_host_build"] +=) rt.readback([&] {
    check(cudaMemcpyAsync(&k, size_word.as<void>(), sizeof(Id), cudaMemcpyDeviceToHost, rt.stream));
  });
  if (!k || k > n) throw std::logic_error("Invalid device sample skyline count");
#ifndef SKYRAY_TIMING
  m["bytes_host_device_build"] += size_t(n) * sizeof(Id);
  m["bytes_device_host_build"] += sizeof(Id);
#endif
  return k;
}

// A prefix overflow requests a fresh computation over the complete sample.
std::vector<size_t> adaptive_skyline(const std::vector<skyray::Point> &sample, bool &overflow) {
  std::vector<size_t> sky;
  sky.reserve(96);
  for (size_t i = 0; i < sample.size(); ++i) {
    const auto &q = sample[i];
    bool removed = false;
    for (auto k : sky) {
      const auto &p = sample[k];
      if (p[0] <= q[0] && p[1] <= q[1] && p[2] <= q[2] && p != q) {
        removed = true;
        break;
      }
    }
    if (removed) continue;
    sky.erase(std::remove_if(sky.begin(), sky.end(), [&](size_t k) {
      const auto &p = sample[k];
      return q[0] <= p[0] && q[1] <= p[1] && q[2] <= p[2] && p != q;
    }), sky.end());
    sky.push_back(i);
    if (sky.size() > 96) {
      overflow = true;
      return {};
    }
  }
  return sky;
}

// Intersect the sampled quartile fences with the valid scene interval.
// In particular, never invert a residual interval after pruning.
bool narrow_bounds(std::vector<double> &column, double &lower, double &upper) {
  auto q1 = column.begin() + column.size() / 4;
  auto q3 = column.begin() + 3 * column.size() / 4;
  std::nth_element(column.begin(), q1, column.end());
  std::nth_element(q1 + 1, q3, column.end());
  const double spread = *q3 - *q1;
  if (spread == 0) return false;
  const double lo = std::max(lower, *q1 - 1.5 * spread);
  const double hi = std::min(upper, *q3 + 1.5 * spread);
  if (lo >= hi || (lo == lower && hi == upper)) return false;
  lower = lo;
  upper = hi;
  return true;
}
} // namespace

template<class Rows>
void Fusion::build_direct_(const Rows &rows, size_t count, int width, const skyray::Options &options) {
  using skyray::Method;
  // SkyRay fixes the module at setup. A standalone Fusion may change modes between builds.
  if (state_->iqr != options.iqr) state_ = std::make_unique<State>(options.iqr);
  auto &s = *state_;
  s.built = false;
  if (count > (1u << 30)) throw std::length_error("Row count exceeds launch limit");
  const auto method = options.method;
#ifndef SKYRAY_TIMING
  const auto begin = Clock::now();
#endif
  const bool high = method == Method::SampleSelective;
  s.reset(static_cast<Id>(count), width, high || method == Method::Selective);
  s.direct = true;
  s.host_flags = method == Method::Basic;
  if (!count) {
    s.built = true;
    return;
  }
  SKYRAY_RECORD(auto upload_start = Clock::now();)
  const bool pooled = method == Method::Adaptive && width == 3;
  size_t used = 0;
  if (pooled) {
    // All slices share the lifetime of the index. The ID slice moves into
    // residual->members after stable compaction.
    constexpr size_t row_bytes = 3 * sizeof(float) + sizeof(Id) + sizeof(unsigned char);
    s.spare.resize(count * row_bytes + (2u << 20));
    s.raw.place(count * 3 * sizeof(float), s.spare, used);
    s.flags.place(count, s.spare, used);
    s.result.place(count * sizeof(Id), s.spare, used);
    s.size_word.place(sizeof(Id), s.spare, used);
    s.scratch.place(1u << 20, s.spare, used);
  }
  s.raw.resize(count * width * sizeof(float));
  SKYRAY_RECORD(s.m["time_allocate_raw"] = elapsed(upload_start);)
  SKYRAY_RECORD(s.m["time_host_device"] +=) s.rt.measure([&] {
    SKYRAY_RECORD(auto submit = Clock::now();)
    upload_rows(s.raw.as<void>(), rows.data(), s.raw.size(), s.rt.stream);
    SKYRAY_RECORD(s.m["time_submit_raw"] = elapsed(submit);)
  });
#ifndef SKYRAY_TIMING
  s.m["bytes_host_device_build"] += s.raw.size();
  s.m["bytes_host_device_raw"] = s.raw.size();
  s.m["time_host_device_raw"] = s.m["time_host_device"];
#endif
  if (high) {
    s.size_word.resize(sizeof(Id));
    s.n = prune(s.rt, s.raw, s.original, s.scratch, s.size_word, row_at(rows, width, 0), width, s.n, options, s.m, s.spare);
    count = s.n;
#ifdef SKYRAY_TIMING
    s.candidates = count;
#else
    s.m["candidate_n"] = count;
    s.m["time_front"] = elapsed(begin);
#endif
    SKYRAY_RECORD(if (options.audit && options.audit->prune_only) return;)
  }
  s.flags.resize(s.n);
  if (!s.host_flags) {
    s.size_word.resize(sizeof(Id));
    if (!s.selective) {
      s.result.resize(count * sizeof(Id));
      s.prepare_compaction(s.n);
    }
  }
  const bool host_geometry = s.host_flags || method == Method::BasicCompact || method == Method::Sample;
  auto stream = s.rt.stream;
  auto &memory = s.rt.memory;
  std::vector<double> lower(width), upper(width);
  auto bounds = [&](const Id *members, Id size) {
#ifndef SKYRAY_TIMING
    const auto start = Clock::now();
#endif
    std::vector<Id> keys(2 * size_t(width));
    const auto bytes = keys.size() * sizeof(Id);
    // Compaction, sorting and this reduction run sequentially on the same stream.
    s.scratch.reserve(bytes);
    check(direct_bounds(s.raw.as<float>(), width, members, size, s.scratch.as<Id>(), stream));
    SKYRAY_RECORD(const double transfer =) s.rt.readback([&] {
      check(cudaMemcpyAsync(keys.data(), s.scratch.as<void>(), bytes, cudaMemcpyDeviceToHost, stream));
    });
    for (int d = 0; d < width; ++d) {
      lower[d] = decode_bound(~keys[d]);
      upper[d] = decode_bound(keys[size_t(width) + d]);
    }
#ifndef SKYRAY_TIMING
    s.m["bounds_n"] = size;
    s.m["time_bounds"] = elapsed(start);
    s.m["time_device_host_bounds"] = transfer;
    s.m["bytes_device_host_bounds"] = bytes;
    s.m["time_device_host_build"] += transfer;
    s.m["bytes_device_host_build"] += bytes;
#endif
  };
  const int num = s.selective ? std::min<size_t>(8, (size_t(width) + 2) / 3) : 1;
  int narrowed = 0;
  auto apply_iqr = [&](const std::vector<Id> &ids) {
#ifndef SKYRAY_TIMING
    const auto start = Clock::now();
#endif
    if (ids.size() >= 4) {
      std::vector<double> column(ids.size());
      // Only the axes used by the cyclic triplets need quartiles.
      for (int d = 0; d < std::min(width, 3 * num); ++d) {
        for (size_t i = 0; i < ids.size(); ++i) {
          column[i] = coordinate_value(row_at(rows, width, ids[i])[d]);
        }
        if (narrow_bounds(column, lower[d], upper[d])) ++narrowed;
      }
    }
#ifndef SKYRAY_TIMING
    s.m["time_iqr"] = elapsed(start);
    s.m["iqr_sample_n"] = ids.size();
    s.m["iqr_axes"] = narrowed;
#endif
  };
  auto configure = [&](Projection &p) {
    p.direct.axes = p.axes;
    p.direct.clamp = narrowed != 0;
    int j = 0;
    for (int d : {p.axes.x, p.axes.y, p.axes.z}) {
      p.direct.lower[j] = lower[d];
      p.direct.inverse_span[j++] = upper[d] == lower[d] ? 0 : 1.0 / (upper[d] - lower[d]);
    }
  };
  Buffer vertices(memory);
  auto geometry = [&](Projection &p, Id size, const std::vector<Id> &host_members, bool first_pass) {
#ifndef SKYRAY_TIMING
    const auto before = Clock::now();
#endif
    if (host_geometry) {
      std::vector<skyray::Vertex> v(size_t(size) * 3);
      const auto encode = p.direct.clamp ? host_vertices<true, Rows> : host_vertices<false, Rows>;
      encode(v.data(), p.direct, rows, width, host_members, size);
      s.upload(vertices, v);
#ifdef SKYRAY_TIMING
      s.rt.finish(); // Host vertices go out of scope here.
#endif
    } else {
      const size_t bytes = size_t(size) * 3 * sizeof(skyray::Vertex);
      if (pooled) vertices.place(bytes, s.spare, used);
      else vertices.resize(bytes);
      check(direct_vertices(s.raw.as<float>(), width, p.direct, p.members.as<Id>(), size,
                            vertices.as<skyray::Vertex>(), stream));
      SKYRAY_RECORD(check(cudaStreamSynchronize(stream));)
    }
#ifndef SKYRAY_TIMING
    s.m[first_pass ? "time_geometry_sample" : "time_geometry"] += elapsed(before);
#endif
    // A small residual GAS serves only one query per surviving row.
    const bool fast_build = fast_residual(method == Method::Adaptive, first_pass, size);
    SKYRAY_RECORD(if (!first_pass) s.m["fast_build"] = fast_build;)
    SKYRAY_RECORD(s.m[first_pass ? "time_bvh_first" : "time_bvh"] +=)
    s.rt.build(vertices, p.gas, p.handle, &s.scratch, fast_build);
#ifndef SKYRAY_TIMING
    if (first_pass) s.m["bytes_gas_first"] = p.gas.size();
#endif
    p.distinct = size;
  };

  const bool sampled = method == Method::Sample || method == Method::SampleGPU ||
                       method == Method::DirectCUDA || method == Method::Adaptive;
  const Id sample_count = sampled ? std::min(s.n, options.sample_size) : 0;
  std::unique_ptr<Projection> residual;
  std::vector<Id> host_survivors;
  Id remaining = s.n;
#ifndef SKYRAY_TIMING
  if (!high) s.m["sample_n"] = sample_count;
#endif
  // GRT computes its own per-axis quantiles and never consumes Direct extents.
  if (!sample_count && !options.bundle) bounds(nullptr, s.n);
  if (options.iqr && !sample_count) {
    apply_iqr(sample_detail::sample_ids(s.n, std::min(s.n, options.sample_size), options.seed));
  }
  if (options.bundle) {
    s.selective = false;
    s.result.resize(count * sizeof(Id));
    s.prepare_compaction(s.n);
    s.blocks = std::make_unique<Blocks>(s.rt);
    s.blocks->build(s.raw.as<float>(), s.n, width, options.bundle, options.projections, options.check_tiles, s.m,
                    s.spare, options.refine);
#ifdef SKYRAY_TIMING
    s.rt.finish();
#else
    s.m["candidate_n"] = s.n;
    s.m["time_host_device_build"] = s.m["time_host_device"];
    s.m["bytes_allocation_device_peak"] = memory.peak;
    s.m["bytes_retained"] = memory.live;
#endif
    s.built = true;
    return;
  }
  if (sample_count) {
#ifndef SKYRAY_TIMING
    auto before = Clock::now();
#endif
    const auto ids = sample_detail::sample_ids(s.n, sample_count, options.seed);
    std::vector<skyray::Point> sample;
    sample.reserve(ids.size());
    for (Id id : ids) {
      const auto *r = row_at(rows, width, id);
      sample.push_back({coordinate_value(r[0]), coordinate_value(r[1]), coordinate_value(r[2])});
    }
#ifndef SKYRAY_TIMING
    s.m["time_select_sample"] = elapsed(before);
    before = Clock::now();
#endif
    bool overflow = false;
    auto sample_sky = method == Method::Adaptive ? adaptive_skyline(sample, overflow)
                                                 : sample_detail::sample_skyline(sample);
    const bool device_sample = overflow && !options.iqr && width == 3;
    Projection first(memory, {0, 1, 2});
    std::vector<Id> members;
    Id k = 0;
    if (device_sample) {
      k = device_sample_skyline(s.rt, s.raw.as<float>(), ids, s.spare, used, s.result, s.flags, s.scratch,
                                s.size_word, first.members, s.m);
    } else {
      if (overflow) sample_sky = sample_detail::sample_skyline(sample);
      members.reserve(sample_sky.size());
      for (size_t i : sample_sky) members.push_back(ids[i]);
      k = members.size();
    }
#ifndef SKYRAY_TIMING
    s.m["time_skyline_sample"] = elapsed(before);
    s.m["sample_skyline_n"] = k;
#endif
    const bool trace = method != Method::DirectCUDA && (method != Method::Adaptive || k > options.cutoff);
#ifdef SKYRAY_TIMING
    s.sample_count = sample_count;
    s.sample_skyline = k;
    s.trace_sample = trace;
#else
    s.m["rt_prune"] = trace;
#endif
    // RT and opt-in IQR both need the original full-input interval.
    if (trace || options.iqr) bounds(nullptr, s.n);
    if (options.iqr) apply_iqr(ids);
    // The following count readback also completes the CUDA sample upload and shadow pass.
    Buffer packed(memory);
    std::vector<sample::Triple<Id>> keys;
    if (trace) {
      configure(first);
      if (!device_sample) s.upload(first.members, members);
      geometry(first, k, members, true);
#ifdef SKYRAY_TIMING
      first.params = s.launch(first);
      s.rt.trace(first.params, s.n);
#else
      double param = 0;
      s.m["time_rt_first"] = s.rt.trace(s.launch(first), s.n, param);
      s.m["time_host_device"] += param;
      s.m["bytes_host_device_build"] += sizeof(Launch);
#endif
    } else {
      if (device_sample) {
        packed.place(size_t(k) * sizeof(sample::Triple<Id>), s.spare, used);
        check(sample_keys(s.raw.as<float>(), first.members.as<Id>(), k, packed.as<sample::Triple<Id>>(), stream));
      } else {
        keys.reserve(members.size());
        for (Id id : members) {
          const auto *r = row_at(rows, width, id);
          keys.push_back({comparison_key(r[0]), comparison_key(r[1]), comparison_key(r[2])});
        }
        if (pooled) packed.place(keys.size() * sizeof(keys[0]), s.spare, used);
        s.upload(packed, keys);
      }
      SKYRAY_RECORD(s.m["time_shadow_direct"] =) s.rt.measure([&] {
        check(sample_shadow(s.raw.as<float>(), s.n, packed.as<sample::Triple<Id>>(), k,
                            s.flags.as<unsigned char>(), stream));
      });
    }
    residual = std::make_unique<Projection>(memory, Axes{0, 1, 2});
    // Write directly to the member array that will own these IDs through query().
    // Reuse the full-size result buffer, then allocate only C output slots.
    residual->members.swap_storage(s.result);
    size_t bytes = s.scratch.size();
#ifndef SKYRAY_TIMING
    const auto select_start = Clock::now();
#endif
    check(sample::select_ids(s.scratch.as<void>(), bytes, s.flags.as<unsigned char>(), nullptr, nullptr,
                             residual->members.as<Id>(), s.size_word.as<Id>(), s.n, stream));
    SKYRAY_RECORD(s.m["time_device_host_build"] +=) s.rt.readback([&] {
      check(cudaMemcpyAsync(&remaining, s.size_word.as<void>(), sizeof(Id), cudaMemcpyDeviceToHost, stream));
    });
#ifndef SKYRAY_TIMING
    s.m["bytes_device_host_build"] += sizeof(Id);
    s.m["time_select_count_wall"] = elapsed(select_start);
#endif
    if (!remaining || remaining > count) throw std::logic_error("Invalid strict sample survivor count");
    if (host_geometry && remaining != s.n) {
      host_survivors.resize(remaining);
      const auto bytes_host = size_t(remaining) * sizeof(Id);
      SKYRAY_RECORD(s.m["time_device_host_build"] +=) s.rt.readback([&] {
        check(cudaMemcpyAsync(host_survivors.data(), residual->members.as<void>(), bytes_host, cudaMemcpyDeviceToHost, stream));
      });
#ifndef SKYRAY_TIMING
      s.m["bytes_device_host_build"] += bytes_host;
#endif
    }
    if (remaining == s.n) {
      // Stable selection retained every row in input order. Use the implicit identity map.
      residual->members.swap_storage(s.result);
    } else {
      if (pooled) s.result.place(size_t(remaining) * sizeof(Id), s.spare, used);
      else s.result.resize(size_t(remaining) * sizeof(Id));
      s.prepare_compaction(remaining, residual->members.as<Id>());
    }
    // CUDA pruning uses only original coordinates. Its first scene is residual.
    if (!trace && !options.iqr) bounds(residual->members.as<Id>(), remaining);
  }
#ifdef SKYRAY_TIMING
  s.candidates = remaining;
#else
  s.m["candidate_n"] = remaining;
#endif
  Buffer best(memory), product(memory);
  if (s.selective) {
    s.choice.resize(count * sizeof(Id));
    best.resize(count * sizeof(double));
    product.resize(best.size());
  }
  for (int j = 0; j < num; ++j) {
    const Axes axes{3 * j % width, (3 * j + 1) % width, (3 * j + 2) % width};
    auto p = residual ? std::move(residual) : std::make_unique<Projection>(memory, axes);
    configure(*p);
    geometry(*p, remaining, host_survivors, false);
#ifndef SKYRAY_TIMING
    s.m["bytes_gas"] += p->gas.size();
#endif
    p->assigned = remaining;
    if (s.selective) s.select_direct(axes, j, best, product, vertices);
    s.projections.push_back(std::move(p));
  }
  vertices.clear();
  product.clear();
  if (s.selective) {
    s.assign_queries(best);
    s.prepare_compaction(s.n);
  }
#ifndef SKYRAY_TIMING
  s.m["projection_count"] = num;
  s.m["time_host_device_build"] = s.m["time_host_device"];
  s.m["bytes_allocation_device_peak"] = memory.peak;
  s.m["bytes_retained"] = memory.live;
#endif
#ifdef SKYRAY_TIMING
  s.rt.finish();
#endif
  s.built = true;
}

void Fusion::build_direct(const std::vector<float> &rows, int width, const skyray::Options &options) {
  if (width < 3 || rows.size() % width) throw std::invalid_argument("Invalid row shape");
  build_direct_(rows, rows.size() / width, width, options);
}

void Fusion::build_direct(const std::vector<std::array<float, 3>> &points, const skyray::Options &options) {
  static_assert(sizeof(points[0]) == 3 * sizeof(float));
  build_direct_(points, points.size(), 3, options);
}

std::vector<size_t> Fusion::query(double limit) {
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
  if (s.blocks) {
    s.blocks->query(s.raw.as<float>(), s.flags.as<unsigned char>(), m);
    deadline();
  }
  for (const auto &ptr : s.projections) {
    auto &p = *ptr;
#ifdef SKYRAY_TIMING
    auto &args = p.params;
    args = s.launch(p);
#else
    auto args = s.launch(p);
#endif
    // A 3D query has the same launch bound as the existing sample pass.
    // Keep timed, adaptive batches for expensive full-space verification.
    const bool single_launch = s.direct && s.width == 3 && limit == 0;
    Id chunk = single_launch ? p.assigned : 256;
    for (Id first = 0; first < p.assigned;) {
      const Id count = std::min(chunk, p.assigned - first);
      args.first = first;
      const Id *queries = s.selective ? s.query_ids.as<Id>() + p.begin : (s.direct ? p.members.as<Id>() : nullptr);
      args.queries = queries ? queries + first : nullptr;
#ifndef SKYRAY_TIMING
      const double time_trace = s.rt.trace(args, count, m["time_param"]);
      m["time_traversal"] += time_trace;
      ++m["batches"];
      m["rays_done"] += count;
#else
      double time_trace = 0;
      s.rt.trace(args, count, first + count < p.assigned ? &time_trace : nullptr);
#endif
      first += count;
      deadline();
      if (first == p.assigned) break;
      // Limit the duration of a submission on a shared workstation. No ray is skipped.
      chunk = static_cast<Id>(std::clamp(count * 25.0 / std::max(time_trace, 0.001), 16.0, 65536.0));
    }
  }
  if (s.host_flags) {
    std::vector<unsigned char> flags(s.n);
    SKYRAY_RECORD(m["time_device_host_flags"] =) s.rt.readback([&] {
      check(cudaMemcpyAsync(flags.data(), s.flags.as<void>(), s.n, cudaMemcpyDeviceToHost, s.rt.stream));
    });
#ifndef SKYRAY_TIMING
    const auto gather = Clock::now();
#endif
    std::vector<size_t> ids;
    for (size_t i = 0; i < flags.size(); ++i) {
      if (flags[i]) ids.push_back(i);
    }
#ifndef SKYRAY_TIMING
    m["time_extract"] = elapsed(gather);
    m["bytes_host_device_query"] = m["batches"] * sizeof(Launch);
    m["bytes_device_host_query"] = s.n;
#endif
    return ids;
  }
  const auto *p = s.blocks ? nullptr : s.projections.front().get();
  const bool subset = p && s.direct && s.width == 3 && p->members.size();
  const Id size = subset ? p->assigned : s.n;
  // Raygen stores flags by original ID. The same mapping is needed for
  // both the flag lookup and the output ID. Never use ranked CSR members here.
  const Id *members = subset ? p->members.as<Id>() : nullptr;
#ifndef SKYRAY_TIMING
  m["compact_n"] = size;
#endif
  size_t bytes = s.scratch.size();
  SKYRAY_RECORD(m["time_compact"] =) s.rt.measure([&] {
    check(sample::select_ids(s.scratch.as<void>(), bytes, s.flags.as<unsigned char>(), members,
                             s.original.size() ? s.original.as<Id>() : members,
                             s.output(), s.size_word.as<Id>(), size, s.rt.stream));
  });
  Id k = 0;
  SKYRAY_RECORD(m["time_device_host_count"] =) s.rt.readback(
      [&] { check(cudaMemcpyAsync(&k, s.size_word.as<void>(), sizeof(k), cudaMemcpyDeviceToHost, s.rt.stream)); });
  if (k > size) throw std::runtime_error("Invalid selection count");
  std::vector<Id> compact(k);
  SKYRAY_RECORD(m["time_device_host_ids"] =) s.rt.readback([&] {
    check(cudaMemcpyAsync(compact.data(), s.output(), size_t(k) * sizeof(Id), cudaMemcpyDeviceToHost,
                          s.rt.stream));
  });
#ifndef SKYRAY_TIMING
  auto widen = Clock::now();
#endif
  std::vector<size_t> ids(compact.begin(), compact.end());
#ifndef SKYRAY_TIMING
  m["time_widen"] = elapsed(widen);
  m["bytes_host_device_query"] = m["batches"] * sizeof(Launch);
  m["bytes_device_host_query"] = sizeof(Id) * (size_t(k) + 1);
#endif
  deadline();
  return ids;
}

#ifndef SKYRAY_TIMING
std::vector<Observation> Fusion::inspect(const std::vector<Id> &sample) {
  auto &s = *state_;
  if (!s.built) throw std::logic_error("Build the index before diagnostics");
  if (sample.empty()) return {};
  if (sample.size() > 512 || *std::max_element(sample.begin(), sample.end()) >= s.n)
    throw std::invalid_argument("Invalid diagnostic rows");
  Buffer input(s.rt.memory), selected(s.rt.memory), counters(s.rt.memory), seen(s.rt.memory);
  input.resize(sample.size() * sizeof(Id));
  check(cudaMemcpyAsync(input.as<void>(), sample.data(), input.size(), cudaMemcpyHostToDevice, s.rt.stream));
  selected.resize(input.size());
  std::vector<Observation> records;
  for (size_t j = 0; j < s.projections.size(); ++j) {
    auto &p = *s.projections[j];
    const Id count = s.selective ? s.partition(input.as<Id>(), sample.size(), j, selected.as<Id>()) : sample.size();
    if (!count) continue;
    auto args = s.launch(p);
    args.queries = s.selective ? selected.as<Id>() : input.as<Id>();
    args.words = (p.distinct + 31) / 32;
    seen.resize(size_t(count) * args.words * sizeof(Id));
    counters.resize(size_t(count) * sizeof(Counts));
    check(cudaMemsetAsync(seen.as<void>(), 0, seen.size(), s.rt.stream));
    check(cudaMemsetAsync(counters.as<void>(), 0, counters.size(), s.rt.stream));
    args.seen = seen.as<Id>();
    args.counts = counters.as<Counts>();
    double unused = 0;
    s.rt.trace(args, count, unused);
    std::vector<Counts> host(count);
    check(cudaMemcpy(host.data(), counters.as<void>(), counters.size(), cudaMemcpyDeviceToHost));
    for (const auto &c : host)
      records.push_back({p.axes, c});
  }
  return records;
}
#endif
} // namespace fusion
