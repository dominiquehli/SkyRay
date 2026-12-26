#include <memory>
#include "bench.h"
#include "DataSet3.h"
#include "runtime.h"

namespace {
class SkyCell {
public:
  void build(const Dataset<double> &data, const skyline_bench::Arguments &args) {
    if (data.size() && data.width() != 3) throw skyline_bench::Unsupported("SkyCell requires 3D");
    std::vector<skycell_bench::Point> points(data.size());
    for (size_t i = 0; i < points.size(); ++i) std::copy_n(data.data() + 3 * i, 3, points[i].begin());
#ifdef SKYCELL_NATIVE
    for (double v : data.values()) {
      if (v < 0 || v >= DataSet3::kWidth || v != std::trunc(v))
        throw skyline_bench::Unsupported("Native coordinates require integer values in [0,32767]");
    }
#endif
#ifndef SKYRAY_TIMING
    skycell_bench::stages = {};
#endif
    index_ = std::make_unique<DataSet3>(points, args.rho);
  }

  Indices<> query() {
    time_extract_ = 0;
    return skycell_bench::query(*index_, time_extract_);
  }

  void report(bool retained) const {
#ifndef SKYRAY_TIMING
    const auto &s = skycell_bench::stages;
    if (!retained) {
      std::cout << "rho=" << index_->layer << "\ntime_adapt=" << s.time_adapt << "\ntime_sort=" << s.time_sort
                << "\ntime_grid=" << s.time_grid << "\noccupied_leaves=" << s.occupied << '\n';
    }
    const char *suffix = retained ? "_retained=" : "=";
    std::cout << "time_shrink" << suffix << s.time_shrink << "\ntime_refine" << suffix << s.time_refine
              << "\ntime_expand" << suffix << s.time_expand
              << "\ntime_gather_candidate" << suffix << s.time_gather_candidate
              << "\ntime_region_gpu" << suffix << s.time_region_gpu
              << "\nbytes_vector_peak" << suffix << s.bytes_vector_peak
              << "\ntime_host_device_query" << suffix << s.time_host_device
              << "\ntime_device_host_query" << suffix << s.time_device_host
              << "\nbytes_host_device_query" << suffix << s.bytes_host_device
              << "\nbytes_device_host_query" << suffix << s.bytes_device_host
              << "\ncandidate_n" << suffix << s.candidates
              << "\ntime_extract" << suffix << time_extract_ << '\n';
#else
    if (!retained) std::cout << "rho=" << index_->layer << '\n';
#endif
  }

private:
  skycell_bench::Runtime runtime_;
  std::unique_ptr<DataSet3> index_;
  double time_extract_ = 0;
};
} // namespace

int skycell_csv(int argc, char **argv) {
#ifdef SKYCELL_NATIVE
  return bench<SkyCell>(argc, argv, "skycell-native", "retained_grid", true, true);
#else
  return bench<SkyCell>(argc, argv, "skycell", "retained_grid", true);
#endif
}
