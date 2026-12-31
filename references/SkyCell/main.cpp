#include <algorithm>
#include <array>
#include <cmath>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <nvtx3/nvToolsExt.h>
#include "DataSet3.h"
#include "runtime.h"
#include "metrics.h"
#ifndef SKYRAY_TIMING
#include "../../workloads/validation/reference3d.h"
#endif
#include "binary_io.h"
#include "dataset.h"
#include "skyline.h"

namespace skycell_bench {
#ifndef SKYRAY_TIMING
namespace {
double time_build = 0, time_input = 0, time_setup = 0;
}
#endif

// The enclosing process owns the watchdog. The algorithm keeps its native stage calls.
void checkpoint(const char *) {}

using bench::Ids;

Ids query(DataSet3 &index, double &time_extract) {
  // The range table and all seven occupancy layers are reusable.
#ifndef SKYRAY_TIMING
  auto time_adapt = stages.time_adapt, time_sort = stages.time_sort, time_grid = stages.time_grid;
  auto occupied = stages.occupied;
  stages = {};
  stages.time_adapt = time_adapt; stages.time_sort = time_sort; stages.time_grid = time_grid; stages.occupied = occupied;
#endif
  if (!index.kDataPointNum) return {};
  checkpoint("starting_shrink");
  auto points = index.skyline_parallel();
#ifndef SKYRAY_TIMING
  auto start = Clock::now();
#endif
  Ids ids;
  ids.reserve(points.size());
  for (const auto &p : points) {
    ids.push_back(p.id);
  }
#ifndef SKYRAY_TIMING
  time_extract = elapsed(start);
#endif
  return ids;
}

#ifndef SKYRAY_TIMING
void emit(const Stages &s, const std::string &suffix) {
  auto field = [&](const char *name, auto value) { std::cout << name << suffix << '=' << value << '\n'; };
  field("time_adapt",s.time_adapt); field("time_sort",s.time_sort); field("time_grid",s.time_grid);
  field("occupied_leaves",s.occupied); field("time_expand",s.time_expand); field("time_shrink",s.time_shrink);
  field("time_region_gpu",s.time_region_gpu); field("time_host_device",s.time_host_device); field("time_device_host",s.time_device_host);
  field("bytes_host_device",s.bytes_host_device); field("bytes_device_host_cell",s.bytes_device_host);
  field("time_gather_candidate",s.time_gather_candidate); field("time_refine",s.time_refine);
  field("candidate_cells",s.candidate_cells); field("candidate_n",s.candidates);
  field("expanded_cells",s.level_cells); field("levels",s.levels);
  field("bytes_vector_peak",s.bytes_vector_peak); field("bytes_device_used",s.bytes_device_used);
  for (int l = 0; l < s.levels; ++l) {
    std::cout << "cells_expanded_level_" << l+1 << suffix << '=' << s.expanded[l] << '\n';
    std::cout << "cells_kept_level_" << l+1 << suffix << '=' << s.kept[l] << '\n';
  }
}

void run(const std::string &path, size_t n, int layer, const std::string &out, bool one, bool profile) {
  bench::Options options{path,out,"SkyCell",n,3,1,25};
  const auto cold = Clock::now();
  const auto points = bench::load<Point>(options);
  time_input = elapsed(cold);
  auto start = Clock::now();
  Runtime runtime;
  time_setup = elapsed(start);
  auto ready = Clock::now();
  DataSet3 index(points, layer);
  time_build = elapsed(ready);
  if (profile) {
    for (int repeat = 0; repeat < 6; ++repeat) {
      stages = {};
      std::string name = "cells-" + std::to_string(repeat);
      nvtxRangePushA(name.c_str());
      size_t count = profile_cells(index);
      nvtxRangePop();
      std::cout << name << "_result=" << count << '\n';
      emit(stages,name+"_");
    }
    return;
  }
  double time_extract = 0;
  start = Clock::now();
  auto first = query(index, time_extract);
  auto time_query_first = elapsed(start), time_total = elapsed(ready), time_total_cold = elapsed(cold);
  std::cout << std::fixed << std::setprecision(6) << "time_input=" << time_input << "\ntime_setup=" << time_setup
            << "\ntime_build=" << time_build << "\ntime_query_first=" << time_query_first
            << "\ntime_total=" << time_total << "\ntime_total_cold=" << time_total_cold
            << "\ntime_extract_first=" << time_extract << "\nskyline_n=" << first.size() << '\n';
  emit(stages,"_first");
  std::cout.flush();
  bench::save_ids(out+".first",first);
  if (!one) {
    start = Clock::now();
    auto warm = query(index, time_extract);
    auto time_query_retained = elapsed(start);
    std::cout << "time_query_retained=" << time_query_retained << "\ntime_extract=" << time_extract << '\n';
    emit(stages,"");
    bench::save_ids(out+".warm",warm);
  }
  // Validate that adaptation and sorting carried every original coordinate with its ID.
  std::vector<unsigned char> seen(n);
  for (const auto &p : *index.data_points) {
    if (p.id >= n || seen[p.id]++) throw std::runtime_error("Row identity changed");
    for (int d = 0; d < 3; ++d) {
#ifdef SKYCELL_NATIVE
      if (p[d] != points[p.id][d]) throw std::runtime_error("Integer coordinate changed");
#else
      if (std::memcmp(&p.indices[d],&points[p.id][d],sizeof(p.indices[d]))) throw std::runtime_error("Coordinate bits changed");
#endif
    }
  }
  std::cout << "input_identity=PASS\n";

}

void audit_grid(const std::string &path, size_t n) {
  bench::Options o{path,"","grid-audit",n,3,1,25};
  auto rows = bench::load<Point>(o);
  DataSet3 index(rows,7);
  std::array<std::array<float,128>,3> minimum, maximum;
  for (int d = 0; d < 3; ++d) {
    minimum[d].fill(std::numeric_limits<float>::infinity());
    maximum[d].fill(-std::numeric_limits<float>::infinity());
  }
  std::vector<unsigned char> seen(n);
  for (const auto &p : *index.data_points) {
    if (p.id >= n || seen[p.id]++) throw std::runtime_error("Invalid input row ID");
    for (int d = 0; d < 3; ++d) {
      const auto v = rows[p.id][d];
#ifdef SKYCELL_NATIVE
      if (p[d] != v) throw std::runtime_error("Changed native value");
#else
      if (std::memcmp(&v,&p.indices[d],sizeof(v))) throw std::runtime_error("Changed original float");
#endif
      minimum[d][p.leaf[d]] = std::min(v,minimum[d][p.leaf[d]]);
      maximum[d][p.leaf[d]] = std::max(v,maximum[d][p.leaf[d]]);
    }
  }
  std::cout << std::setprecision(17);
  for (int d = 0; d < 3; ++d) {
    float previous = -std::numeric_limits<float>::infinity();
    int occupied = 0;
    for (int j = 0; j < 128; ++j) {
      if (!std::isfinite(minimum[d][j])) continue;
      if (previous >= minimum[d][j]) throw std::runtime_error("Cell extent overlaps a preceding occupied bin");
      previous = maximum[d][j];
      ++occupied;
    }
    std::cout << "axis" << d << "_min=" << *std::min_element(minimum[d].begin(),minimum[d].end())
              << "\naxis" << d << "_max=" << previous << "\naxis" << d << "_bins=" << occupied << '\n';
  }
  std::cout << "occupied_leaves=" << stages.occupied << "\nverified_rows=" << n << "\ninput_identity=PASS\n";
}

void test_case(const std::vector<Point> &points, int layer, size_t number) {
  auto expected = reference3d::skyline(points);
  Ids brute;
  for (size_t i = 0; i < points.size(); ++i) {
    const auto &q = points[i];
    bool hit = std::any_of(points.begin(),points.end(),[&](const Point &p) {
      return p[0]<=q[0] && p[1]<=q[1] && p[2]<=q[2] && p!=q;
    });
    if (!hit) brute.push_back(i);
  }
  if (brute != expected) throw std::runtime_error("Gate oracle disagreement");
  stages = {};
  DataSet3 index(points,layer);
  double time_extract = 0;
  for (int repeat = 0; repeat < 2; ++repeat) {
    auto got = query(index,time_extract);
    std::sort(got.begin(),got.end());
    if (got != expected) {
      const auto name = "skycell-failure-"+std::to_string(number)+"-L"+std::to_string(layer);
      std::ofstream file(name+".f32",std::ios::binary);
      file.write(reinterpret_cast<const char *>(points.data()),points.size()*sizeof(Point));
      bench::save_ids(name+".expected",expected);
      bench::save_ids(name+".actual",got);
      throw std::runtime_error(name+" returned "+std::to_string(got.size())+" IDs; expected "+std::to_string(expected.size()));
    }
  }
}

void gates() {
  Runtime runtime;
  size_t count = 0;
  std::vector<std::vector<Point>> sets{{},{{0,0,0}},{{0,0,0},{0,0,0},{1,1,1}},
    {{0,32767,0},{32767,0,0},{0,0,32767},{32767,32767,32767}},std::vector<Point>(32,{17,17,17})};
  std::vector<Point> chain, antichain;
  for (int i=0; i<35; ++i) { chain.push_back({float(i),float(i),float(i)}); antichain.push_back({float(i),float(35-i),5}); }
  sets.push_back(chain); sets.push_back(antichain);
#ifndef SKYCELL_NATIVE
  auto x = std::numeric_limits<float>::max(), near = std::nextafter(1.f,2.f);
  sets.push_back({{1.,1.,near},{1.,1.,1.},{1.,1.,1.},{near,1.,1.},{1.,near,1.}});
  sets.push_back({{x,x,2},{x,x,1},{-x,-x,5},{-x,0.,0.},{-0.,0.,0.},{0.,-0.,0.}});
#endif
  std::mt19937_64 rng(20261204);
  for (int t = 0; t < 140; ++t) {
    std::vector<Point> pts(8+rng()%65);
    for (auto &p : pts) {
      for (auto &v : p) {
#ifdef SKYCELL_NATIVE
        v = t%2 ? double((rng()%6)*6000) : double(rng()%32768);
#else
        v = t%2 ? double(int(rng()%7)-3) : double(rng()>>11)*0x1p-53;
#endif
      }
    }
    sets.push_back(pts);
    std::shuffle(pts.begin(),pts.end(),rng);
    sets.push_back(pts);
  }
  for (auto &pts : sets) {
    test_case(pts,1+count%7,count);
    test_case(pts,7,count);
    ++count;
  }
  for (auto v : {std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}) {
    try { DataSet3 bad(std::vector<Point>{{0,0,v}},7); }
    catch (const std::invalid_argument &) { continue; }
    throw std::runtime_error("Accepted non-finite row");
  }
#ifdef SKYCELL_NATIVE
  std::srand(3);
  DataSet3 generated(1000,2);
  std::vector<Point> by_id(generated.data_points->size());
  for (const auto &p : *generated.data_points) {
    by_id[p.id] = {float(p[0]), float(p[1]), float(p[2])};
  }
  double time_extract = 0;
  auto native_ids = query(generated,time_extract);
  std::sort(native_ids.begin(),native_ids.end());
  if (native_ids != reference3d::skyline(by_id)) throw std::runtime_error("Native generator mismatch");
  std::cout << "PASS: native 1000-row generator plus three author endpoints.\n";
#endif
  std::cout << "PASS: " << count*4 << " complete ID comparisons; layers 1 through 7; strict duplicates, endpoints and finite checks.\n";
}
#endif

}

int skycell_csv(int argc, char **argv);

int main(int argc, char **argv) {
  try {
#ifdef SKYRAY_TIMING
    return skycell_csv(argc, argv);
#else
    if (argc==2 && std::string(argv[1])=="--gates") skycell_bench::gates();
    else if (argc==5 && std::string(argv[1])=="--oracle") {
      bench::Options o{argv[2],argv[4],"oracle",std::stoull(argv[3]),3,1,25};
      auto ids = reference3d::skyline(bench::load<skycell_bench::Point>(o));
      bench::save_ids(o.output,ids);
    }
    else if (argc==4 && std::string(argv[1])=="--audit-grid") skycell_bench::audit_grid(argv[2],std::stoull(argv[3]));
    else if ((argc == 5 || (argc == 6 && (std::string(argv[5]) == "--once" ||
                                          std::string(argv[5]) == "--profile-cells"))) &&
             std::string(argv[1]).find("--") != 0 && std::string(argv[2]).find("--") != 0) {
      auto n = std::stoull(argv[2]);
      if (n>static_cast<size_t>(std::numeric_limits<int>::max())) throw std::length_error("Row count exceeds native int range");
      skycell_bench::run(argv[1],n,std::stoi(argv[3]),argv[4],argc==6,argc==6 && std::string(argv[5])=="--profile-cells");
    } else return skycell_csv(argc, argv);
#endif
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
