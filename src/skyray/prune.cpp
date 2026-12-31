#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include "prune.h"
#include "policy.h"
#include "sample_common.h"
#include "direct_geometry.h"

namespace fusion {
namespace {
using Ids = std::vector<Id>;
using skyray::Prune;
using sample_detail::Clock;
using sample_detail::elapsed;

struct Sample {
  const float *rows;
  int width;

  const float *row(Id i) const {
    return rows + size_t(i) * width;
  }

  bool survives(Id id, const Ids &sky) const {
    for (Id p : sky) {
      if (dominates(row(p), row(id), width)) return false;
    }
    return true;
  }

  Ids skyline(const Ids &ids) const {
    Ids order = ids, sky;
    std::sort(order.begin(), order.end(), [&](Id a, Id b) {
      for (int j = 0; j < width; ++j) {
        if (row(a)[j] != row(b)[j]) return row(a)[j] < row(b)[j];
      }
      return a < b;
    });
    // Lexicographic order places every strict dominator before its target.
    for (Id id : order) {
      if (survives(id, sky)) sky.push_back(id);
    }
    return sky;
  }

  void prioritize(Ids &sky, const Ids &sample) const {
    std::vector<std::pair<Id, Id>> scores;
    for (Id id : sky) {
      Id coverage = 0;
      for (Id target : sample) coverage += dominates(row(id), row(target), width);
      scores.emplace_back(coverage, id);
    }
    std::stable_sort(scores.begin(), scores.end(), [](auto a, auto b) { return a.first > b.first; });
    for (size_t i = 0; i < sky.size(); ++i) sky[i] = scores[i].second;
  }
};
} // namespace

Id prune(Runtime &rt, Buffer &raw, Buffer &original, Buffer &scratch, Buffer &size_word,
         const float *rows, int width, Id n, const skyray::Options &options,
         std::map<std::string, double> &m, Buffer &spare) {
  const Sample sample{rows, width};
#ifdef SKYRAY_TIMING
  constexpr SamplingAudit *audit = nullptr;
#else
  auto *audit = options.audit;
#endif
  const auto mode = options.prune;
  const bool single = mode == Prune::Single;
#ifndef SKYRAY_TIMING
  auto start = Clock::now();
#endif
  Ids a, b;
  if (audit && audit->supplied) {
    a = audit->a;
    b = audit->b;
  } else {
    b = sample_detail::sample_ids(n, std::min(n, options.sample_size), options.seed);
    if (!single) {
      if (options.nested) {
        a = sample_detail::sample_ids(b.size(), std::min<Id>(b.size(), options.sample_size_first), options.seed_nested);
        for (auto &id : a) id = b[id];
      } else {
        a = sample_detail::sample_ids(n, std::min(n, options.sample_size_first), options.seed);
      }
    }
  }
  for (const auto *part : {&a, &b}) {
    for (Id id : *part) {
      if (id >= n) throw std::invalid_argument("Invalid sample ID");
    }
  }
  Ids sorted = a, rest;
  std::sort(sorted.begin(), sorted.end());
  for (Id id : b) {
    if (!std::binary_search(sorted.begin(), sorted.end(), id)) rest.push_back(id);
  }
#ifndef SKYRAY_TIMING
  m["sample_first_n"] = a.size();
  m["sample_n"] = b.size();
  m["sample_union_n"] = a.size() + rest.size();
  m["time_select_sample"] = elapsed(start);
#endif
  Ids first, second, t;
  if (single || mode == Prune::Union) {
#ifndef SKYRAY_TIMING
    start = Clock::now();
#endif
    if (single) {
      first = sample.skyline(b);
    } else {
      auto u = a;
      u.insert(u.end(), rest.begin(), rest.end());
      first = sample.skyline(u);
    }
#ifndef SKYRAY_TIMING
    m["time_skyline_sample"] = elapsed(start);
#endif
  } else {
#ifndef SKYRAY_TIMING
    start = Clock::now();
#endif
    first = sample.skyline(a);
#ifndef SKYRAY_TIMING
    m["time_skyline_sample_first"] = elapsed(start);
    start = Clock::now();
#endif
    for (Id id : rest) {
      if (sample.survives(id, first)) t.push_back(id);
    }
#ifndef SKYRAY_TIMING
    m["time_sample_prefilter"] = elapsed(start);
    m["sample_prefilter_n"] = t.size();
    start = Clock::now();
#endif
    second = sample.skyline(t);
#ifndef SKYRAY_TIMING
    m["time_skyline_sample_second"] = elapsed(start);
#endif
    if (mode == Prune::Reduced) {
#ifndef SKYRAY_TIMING
      start = Clock::now();
#endif
      first.erase(std::remove_if(first.begin(), first.end(), [&](Id id) {
        return !sample.survives(id, second);
      }), first.end());
#ifndef SKYRAY_TIMING
      m["time_sample_reduce"] = elapsed(start);
#endif
    }
  }
  // Add a low-sum witness only when the sample frontier is small. Neither
  // its score nor the trigger can remove a row without exact verification.
  if (options.refine && probe_input(width, raw.size(), first.size(), b.size())) {
    SKYRAY_RECORD(start = Clock::now();)
    const auto probe = sample_detail::sample_ids(n, std::min(n, 4096u), options.seed);
    double best = std::numeric_limits<double>::infinity();
    Id witness = 0;
    for (Id id : probe) {
      double score = 0;
      for (int d = 0; d < width; ++d) score += coordinate_value(sample.row(id)[d]);
      if (score < best) {
        best = score;
        witness = id;
      }
    }
    first.insert(first.begin(), witness);
    SKYRAY_RECORD(m["extra_sample_n"] = probe.size();)
    SKYRAY_RECORD(m["time_extra_sample"] = elapsed(start);)
  }
  if (options.ordered) {
#ifndef SKYRAY_TIMING
    start = Clock::now();
#endif
    auto u = a;
    u.insert(u.end(), rest.begin(), rest.end());
    sample.prioritize(first, u);
    sample.prioritize(second, u);
#ifndef SKYRAY_TIMING
    m["time_sample_order"] = elapsed(start);
#endif
  }
  if (audit) {
    audit->a = a;
    audit->b = b;
    audit->first = first;
    audit->second = second;
    audit->t = t;
    audit->residual.clear();
    audit->work.clear();
  }
#ifndef SKYRAY_TIMING
  m["witness_first_n"] = first.size();
  m["witness_second_n"] = second.size();
#endif
  if (first.empty() && second.empty()) {
    if (audit) {
      audit->residual.resize(n);
      std::iota(audit->residual.begin(), audit->residual.end(), 0);
    }
    return n;
  }
#ifndef SKYRAY_TIMING
  start = Clock::now();
#endif
  Ids keys;
  keys.reserve((first.size() + second.size()) * width);
  for (const auto *part : {&first, &second}) {
    for (Id id : *part) {
      for (int j = 0; j < width; ++j) keys.push_back(comparison_key(sample.row(id)[j]));
    }
  }
#ifndef SKYRAY_TIMING
  m["time_sample_pack"] = elapsed(start);
#endif
  Buffer packed(rt.memory), flags(rt.memory), work(rt.memory), intermediate(rt.memory);
  packed.resize(keys.size() * sizeof(Id));
  flags.resize(n);
  if (audit && audit->count) work.resize(size_t(n) * sizeof(PruneWork));
  SKYRAY_RECORD(const double upload =) rt.measure([&] {
    check(cudaMemcpyAsync(packed.as<void>(), keys.data(), packed.size(), cudaMemcpyHostToDevice, rt.stream));
  });
#ifndef SKYRAY_TIMING
  m["time_host_device_sample"] = upload;
  m["time_host_device"] += upload;
  m["bytes_host_device_sample"] = packed.size();
  m["bytes_host_device_build"] += packed.size();
#endif
  auto pass = [&](const Id *input, Id size, Buffer &out, Id offset, Id left, Id right, const char *suffix) {
    out.resize(size_t(size) * sizeof(Id));
    const auto *p = packed.as<Id>() + size_t(offset) * width;
    SKYRAY_RECORD(m[std::string("time_filter_") + suffix] =) rt.measure([&] {
      check(filter_rows(raw.as<float>(), width, input, size, p, left, right, input != nullptr,
                        flags.as<unsigned char>(), work.as<PruneWork>(), rt.stream));
    });
    size_t bytes = 0;
    auto compact = [&](void *temp) {
      check(sample::select_ids(temp, bytes, flags.as<unsigned char>(), nullptr, input,
                               out.as<Id>(), size_word.as<Id>(), size, rt.stream));
    };
    compact(nullptr);
    scratch.reserve(std::max<size_t>(1, bytes));
#ifndef SKYRAY_TIMING
    const auto begin = Clock::now();
#endif
    compact(scratch.as<void>());
    Id remaining = 0;
    SKYRAY_RECORD(const auto readback =) rt.readback([&] {
      check(cudaMemcpyAsync(&remaining, size_word.as<void>(), sizeof(Id), cudaMemcpyDeviceToHost, rt.stream));
    });
#ifndef SKYRAY_TIMING
    m[std::string("time_compact_") + suffix + "_wall"] = elapsed(begin);
    m["time_device_host_build"] += readback;
    m["bytes_device_host_build"] += sizeof(Id);
#endif
    if (!remaining || remaining > size) throw std::logic_error("Invalid candidate count");
    return remaining;
  };
  Id count;
  if (mode == Prune::Split && !first.empty() && !second.empty()) {
    Id left = pass(nullptr, n, intermediate, 0, first.size(), 0, "first");
#ifndef SKYRAY_TIMING
    m["candidate_first_n"] = left;
#endif
    count = pass(intermediate.as<Id>(), left, original, first.size(), 0, second.size(), "second");
  } else {
    count = pass(nullptr, n, original, 0, first.size(), second.size(), "fused");
  }
  // Resample stable survivors only at intermediate selectivity. A score chooses
  // a witness, never a deletion. Every removal still requires strict dominance.
  if (options.refine && probe_survivors(width, count, n)) {
    SKYRAY_RECORD(const auto begin = Clock::now();)
    const Id draws = std::min<Id>(count, 2048);
    const auto positions = sample_detail::sample_ids(count, draws, options.seed);
    const auto bytes = size_t(draws) * sizeof(Id);
    scratch.reserve(2 * bytes);
    auto *offsets = scratch.as<Id>();
    Ids selected(draws);
    SKYRAY_RECORD(m["time_probe_upload"] =) rt.measure([&] {
      check(cudaMemcpyAsync(offsets, positions.data(), bytes, cudaMemcpyHostToDevice, rt.stream));
    });
    check(sample_members(original.as<Id>(), offsets, offsets + draws, draws, rt.stream));
    SKYRAY_RECORD(m["time_probe_download"] =) rt.readback([&] {
      check(cudaMemcpyAsync(selected.data(), offsets + draws, bytes, cudaMemcpyDeviceToHost, rt.stream));
    });
    double best = std::numeric_limits<double>::infinity();
    Id witness = selected.front();
    for (Id id : selected) {
      double score = 0;
      for (int d = 0; d < width; ++d) score += coordinate_value(sample.row(id)[d]);
      if (score < best) {
        best = score;
        witness = id;
      }
    }
    Id covered = 0;
    for (Id id : selected) covered += dominates(sample.row(witness), sample.row(id), width);
#ifndef SKYRAY_TIMING
    m["candidate_first_n"] = count;
    m["probe_n"] = draws;
    m["probe_covered"] = covered;
    m["time_probe"] = elapsed(begin);
    m["time_host_device"] += m["time_probe_upload"];
    m["time_device_host_build"] += m["time_probe_download"];
    m["bytes_host_device_build"] += bytes;
    m["bytes_device_host_build"] += bytes;
#endif
    if (sufficient_coverage(covered, draws)) {
      for (int d = 0; d < width; ++d) keys[d] = comparison_key(sample.row(witness)[d]);
      SKYRAY_RECORD(m["time_witness_upload"] =) rt.measure([&] {
        check(cudaMemcpyAsync(packed.as<void>(), keys.data(), size_t(width) * sizeof(Id), cudaMemcpyHostToDevice, rt.stream));
      });
      SKYRAY_RECORD(m["time_host_device"] += m["time_witness_upload"];)
      SKYRAY_RECORD(m["bytes_host_device_build"] += size_t(width) * sizeof(Id);)
      SKYRAY_RECORD(m["witness_second_n"] = 1;)
      count = pass(original.as<Id>(), count, intermediate, 0, 0, 1, "second");
      original.swap_storage(intermediate);
    }
    SKYRAY_RECORD(m["time_refine"] = elapsed(begin);)
  }
  if (audit) {
    audit->residual.resize(count);
    check(cudaMemcpy(audit->residual.data(), original.as<void>(), count * sizeof(Id), cudaMemcpyDeviceToHost));
    if (audit->count) {
      audit->work.resize(n);
      check(cudaMemcpy(audit->work.data(), work.as<void>(), work.size(), cudaMemcpyDeviceToHost));
    }
  }
  if (count == n) {
    original.clear();
  } else {
    Buffer compact(rt.memory);
    compact.resize(size_t(count) * width * sizeof(float));
    SKYRAY_RECORD(m["time_gather"] =) rt.measure([&] {
      check(gather_rows(raw.as<float>(), width, original.as<Id>(), count, compact.as<float>(), rt.stream));
    });
#ifndef SKYRAY_TIMING
    m["bytes_gather"] = compact.size();
#endif
    raw.swap_storage(compact);
    // The gather precedes every new user of the old rows on the same stream.
    if (options.bundle && size_t(count) * 4 <= n) spare.swap_storage(compact);
  }
  return count;
}
} // namespace fusion
