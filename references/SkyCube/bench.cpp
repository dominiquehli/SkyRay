#include <array>
#include <numeric>
#include <stdexcept>
#include <thrust/tuple.h>
#include "bench.h"
#include "sdsc/skyAlign.cuh"

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

class SkyAlign {
public:
  SkyAlign() {
    check(cudaSetDevice(0));
    check(cudaFree(nullptr));
  }

  SkyAlign(const SkyAlign &) = delete;
  SkyAlign &operator=(const SkyAlign &) = delete;

  ~SkyAlign() {
    for (int *p : {conf_.d_index_org, conf_.d_index_org_db, conf_.d_new_order}) {
      if (p) cudaFree(p);
    }
    for (Mask *p : {conf_.second_level, conf_.second_level_sorted}) {
      if (p) cudaFree(p);
    }
    for (float *p : {conf_.d_data, conf_.pivot, conf_.column_stored}) {
      if (p) cudaFree(p);
    }
    for (int *p : {conf_.h_index_org, conf_.h_index_org_db, conf_.h_new_order}) {
      if (p) cudaFreeHost(p);
    }
  }

  void build(Dataset<float> &data, const skyline_bench::Arguments &) {
#ifndef SKYRAY_TIMING
    marks_[0] = skyline_bench::Clock::now();
#endif
    const int width = data.width();
    if (data.size() && (width < 1 || width > 32))
      throw skyline_bench::Unsupported("SkyAlign requires 1 through 32 dimensions");
    dimensions_.resize(width);
    std::iota(dimensions_.begin(), dimensions_.end(), 0);
    n_ = data.size();
    if (n_ < 2) return;

    // Preserve the SDSC initializeGpu order on the common resident float rows.
    const size_t bytes = size_t(n_) * sizeof(int);
    const size_t stride = size_t(width) * sizeof(float);
    check(cudaSetDevice(conf_.device));
#ifndef SKYRAY_TIMING
    marks_[1] = skyline_bench::Clock::now();
#endif
    check(cudaMalloc(&conf_.d_index_org, bytes));
    check(cudaMallocHost(&conf_.h_index_org, bytes));
    check(cudaMalloc(&conf_.d_index_org_db, bytes));
#ifndef SKYRAY_TIMING
    marks_[2] = skyline_bench::Clock::now();
#endif
    float *rows = data.data();
    check(cudaHostRegister(rows, size_t(n_) * stride, 0));
    try {
#ifndef SKYRAY_TIMING
      marks_[3] = skyline_bench::Clock::now();
#endif
      conf_.data_pitch = 0;
      check(alignedMalloc2D(reinterpret_cast<void **>(&conf_.d_data), &conf_.data_pitch, stride, n_));
#ifndef SKYRAY_TIMING
      marks_[4] = skyline_bench::Clock::now();
#endif
      check(cudaMemcpy2D(conf_.d_data, conf_.data_pitch, rows, stride, stride, n_, cudaMemcpyHostToDevice));
#ifndef SKYRAY_TIMING
      marks_[5] = skyline_bench::Clock::now();
#endif
      check(cudaDeviceSynchronize());
#ifndef SKYRAY_TIMING
      marks_[6] = skyline_bench::Clock::now();
#endif
    } catch (...) {
      cudaHostUnregister(rows);
      throw;
    }
    check(cudaHostUnregister(rows));
#ifndef SKYRAY_TIMING
    marks_[7] = skyline_bench::Clock::now();
#endif
    check(cudaMallocHost(&conf_.h_index_org_db, bytes));
    check(cudaMalloc(&conf_.d_new_order, bytes));
    check(cudaMallocHost(&conf_.h_new_order, bytes));
    check(cudaMalloc(&conf_.pivot, 3 * size_t(width) * sizeof(float)));
    check(cudaMalloc(&conf_.column_stored, size_t(n_) * sizeof(float)));
    check(cudaMalloc(&conf_.second_level, bytes));
    check(cudaMalloc(&conf_.second_level_sorted, bytes));
#ifndef SKYRAY_TIMING
    marks_[8] = skyline_bench::Clock::now();
#endif
    check(cudaDeviceSynchronize());
#ifndef SKYRAY_TIMING
    marks_[9] = skyline_bench::Clock::now();
#endif
  }

  Indices<> query() {
    if (!n_) return {};
    switch (dimensions_.size()) {
    case 1: return query_<1>();
    case 2: return query_<2>();
    case 3: return query_<3>();
    case 4: return query_<4>();
    case 5: return query_<5>();
    case 6: return query_<6>();
    case 7: return query_<7>();
    case 8: return query_<8>();
    case 9: return query_<9>();
    case 10: return query_<10>();
    case 11: return query_<11>();
    case 12: return query_<12>();
    case 13: return query_<13>();
    case 14: return query_<14>();
    case 15: return query_<15>();
    case 16: return query_<16>();
    case 17: return query_<17>();
    case 18: return query_<18>();
    case 19: return query_<19>();
    case 20: return query_<20>();
    case 21: return query_<21>();
    case 22: return query_<22>();
    case 23: return query_<23>();
    case 24: return query_<24>();
    case 25: return query_<25>();
    case 26: return query_<26>();
    case 27: return query_<27>();
    case 28: return query_<28>();
    case 29: return query_<29>();
    case 30: return query_<30>();
    case 31: return query_<31>();
    case 32: return query_<32>();
    default: throw std::logic_error("Invalid SkyAlign dispatch");
    }
  }

  void report(bool retained) {
    if (!retained) std::cout << "compiled_d=" << compiled_d_ << '\n';
#ifndef SKYRAY_TIMING
    if (!retained) {
      const char *names[] = {"prepare", "allocate_index", "register_input", "allocate_rows",
                             "copy_rows", "wait_upload", "unregister_input", "allocate_workspace", "wait_build"};
      if (n_ > 1) {
        for (size_t i = 0; i < 9; ++i) {
          std::cout << "time_" << names[i] << '=' << skyline_bench::Milliseconds(marks_[i + 1] - marks_[i]).count() << '\n';
        }
      }
      std::cout << "pitch=" << conf_.data_pitch << '\n';
      std::cout << "time_host_device_build=" << skyline_bench::Milliseconds(marks_[6] - marks_[4]).count()
                << "\nbytes_host_device_build=" << (n_ > 1 ? size_t(n_) * dimensions_.size() * sizeof(float) : 0) << '\n';
    }
    const char *suffix = retained ? "_retained=" : "=";
    if (n_ > 1) {
      stages_.collect();
      std::cout << "time_kernel" << suffix << stages_.time_kernel
                << "\ntime_sort_query" << suffix << stages_.time_sort
                << "\ntime_host_device_query" << suffix << stages_.time_host_device
                << "\ntime_device_host_query" << suffix << stages_.time_device_host
                << "\nbytes_host_device_query" << suffix << stages_.bytes_host_device
                << "\nbytes_device_host_query" << suffix << stages_.bytes_device_host << '\n';
    }
    std::cout << "extended_n" << (retained ? "_retained=" : "=") << extended_ << '\n';
#endif
  }

private:
  template<int D> Indices<> query_() {
    compiled_d_ = D;
    if (n_ == 1) return {0};
#ifndef SKYRAY_TIMING
    stages_.reset();
#endif
    std::vector<unsigned> skyline, extended, working;
    skyalign<D>(D, n_, &dimensions_, &skyline, &extended, &working, conf_, stages_);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
#ifndef SKYRAY_TIMING
    extended_ = extended.size();
#endif
    return Indices<>(skyline.begin(), skyline.end());
  }

  SDSCGpu conf_{};
  SkyAlignStages stages_;
  std::vector<int> dimensions_;
  int n_ = 0, compiled_d_ = 0;
  size_t extended_ = 0;
#ifndef SKYRAY_TIMING
  std::array<skyline_bench::Clock::time_point, 10> marks_{};
#endif
};
} // namespace

int main(int argc, char **argv) {
  return bench<SkyAlign, float>(argc, argv, "skyalign", "retained_device_input");
}
