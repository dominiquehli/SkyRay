// Direct kernel checks bypass max pruning, including the all-ones 32D key.
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <cuda_runtime.h>
#include "utilities/kernels.cuh"
#include "utilities/gpu_utilities.h"

namespace {
void require(bool ok) {
  if (!ok) throw std::runtime_error("Kernel result mismatch");
}
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Device {
  T *ptr = nullptr;
  explicit Device(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
  ~Device() { cudaFree(ptr); }
  void upload(const T *p, size_t n) { check(cudaMemcpy(ptr, p, n * sizeof(T), cudaMemcpyHostToDevice)); }
  void download(T *p, size_t n) { check(cudaMemcpy(p, ptr, n * sizeof(T), cudaMemcpyDeviceToHost)); }
};

void masks(int d) {
  const uint64_t full = (uint64_t{1} << d) - 1;
  std::vector<Mask> patterns{0, Mask(full), Mask(uint64_t{1} << (d - 1)), Mask(0xaaaaaaaa & full),
                             Mask(0x55555555 & full)};
  for (int j = 0; j < d; ++j) patterns.push_back(Mask{1} << j);
  const int n = int(patterns.size() * patterns.size());
  std::vector<int> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  std::vector<float> rows(size_t(n) * d), cuts(3 * d);
  std::fill_n(cuts.begin() + d, d, -1.0f);
  std::fill_n(cuts.begin() + 2 * d, d, 1.0f);
  std::vector<Mask> first(n), second(n);
  int i = 0;
  for (auto a : patterns) {
    for (auto b : patterns) {
      for (int j = 0; j < d; ++j) {
        const auto bit = Mask{1} << j;
        rows[i * d + j] = a & bit ? (b & bit ? 2.0f : 1.0f) : (b & bit ? 0.0f : -1.0f);
      }
      ++i;
    }
  }
  Device<int> index(n);
  Device<Mask> median(n), quartile(n);
  Device<float> data(rows.size()), pivot(cuts.size());
  index.upload(ids.data(), n);
  data.upload(rows.data(), rows.size());
  pivot.upload(cuts.data(), cuts.size());
  distribute_pitch_two_level_median<<<n / 128 + 1, 128>>>(index.ptr, median.ptr, quartile.ptr, d, data.ptr, n,
                                                         size_t(d) * sizeof(float), pivot.ptr);
  check(cudaGetLastError());
  median.download(first.data(), n);
  quartile.download(second.data(), n);
  size_t truncated = 0;
  for (int k = 0; k < n; ++k) {
    unsigned short old_median = 0, old_quartile = 0;
    for (int j = 0; j < d; ++j) {
      float v = rows[k * d + j];
      old_median |= Mask(v > 0) << j;
      old_quartile |= Mask((v > 0) ^ ((v > -1) && !(v > 1))) << j;
    }
    require(first[k] == patterns[k / patterns.size()] && second[k] == patterns[k % patterns.size()]);
    require((first[k] & 65535u) == old_median && (second[k] & 65535u) == old_quartile);
    truncated += first[k] != old_median || second[k] != old_quartile;
  }
  require(bool(truncated) == (d > 16));
  std::cout << "MASK " << d << ' ' << n << ' ' << truncated << ' ' << full << '\n';
}

// Choose one target thread. Its potential witness is either in the same partition
// or in a lower level. Compare raw status and original row ID independently.
template<int D>
void compare_pairs() {
  Device<int> index(2), order(2), offsets(2), sizes(2);
  Device<Mask> words(2), second(2);
  Device<float> data(2 * D);
  for (int j = 0; j < D; ++j) {
    for (int cross = 0; cross <= 1; ++cross) {
      for (int block = 0; block <= 1; ++block) {
        std::array<float, 2 * D> points{};
        points[D + j] = 1;
        if (block) points[D + (j + 1) % D] = -1;
        const Mask key = Mask{1} << j;
        Mask first[2] = {cross ? ~key : UINT32_MAX, UINT32_MAX};
        const Mask active = UINT32_MAX >> (32 - D);
        first[0] &= active;
        first[1] &= active;
        Mask low[2] = {0, 0};
        int group[2] = {0, cross}, ids[2] = {0, 1}, size[2] = {2 - cross, 1}, begin[2] = {0, 1};
        words.upload(first, 2);
        second.upload(low, 2);
        index.upload(ids, 2);
        order.upload(group, 2);
        sizes.upload(size, 2);
        offsets.upload(begin, 2);
        data.upload(points.data(), points.size());
        total_pruning_moved_data_templated_pitch_two_level_full_warps<D><<<1, 1>>>(
            words.ptr, order.ptr, index.ptr, second.ptr, sizes.ptr, offsets.ptr, data.ptr, 2, D * sizeof(float), 1);
        check(cudaGetLastError());
        order.download(group, 2);
        index.download(ids, 2);
        require((group[1] == -1 || ids[1] == -1) == !block);
      }
    }
  }
  std::cout << "PAIRS " << D << ' ' << D * 4 << '\n';
  if constexpr (D > 2) compare_pairs<D - 1>();
}

void pitch() {
  cudaDeviceProp prop{};
  check(cudaGetDeviceProperties(&prop, 0));
  const size_t alignment = prop.texturePitchAlignment;
  for (int d = 1; d <= 32; ++d) {
    size_t stride = 0;
    float *probe = nullptr;
    check(alignedMalloc2D(reinterpret_cast<void **>(&probe), &stride, d * sizeof(float), 1));
    check(cudaFree(probe));
    require(stride == ((d * sizeof(float) + alignment - 1) / alignment) * alignment);
    std::cout << "PITCH " << d << ' ' << stride << ' ' << 7999999ULL * stride << ' ' << 10999999ULL * stride << '\n';
  }
  const size_t stride = ((32 * sizeof(float) + alignment - 1) / alignment) * alignment;
  const int after = INT_MAX / stride + 1;
  for (int i : {7999999, 10999999, after - 1, after}) {
    size_t actual = 0;
    float *rows = nullptr;
    check(alignedMalloc2D(reinterpret_cast<void **>(&rows), &actual, 32 * sizeof(float), size_t(i) + 1));
    require(actual == stride);
    const float value = 123;
    float *address = reinterpret_cast<float *>(reinterpret_cast<char *>(rows) + size_t(i) * actual) + 31;
    check(cudaMemcpy(address, &value, sizeof(value), cudaMemcpyHostToDevice));
    Device<int> index(1);
    Device<float> result(1);
    index.upload(&i, 1);
    copy_dimension_pitch<<<1, 1>>>(result.ptr, index.ptr, rows, 1, actual, 31);
    check(cudaGetLastError());
    float got = 0;
    result.download(&got, 1);
    require(got == value);
    compute_single_d<<<1, 1>>>(result.ptr, index.ptr, rows, 1, actual, 31);
    check(cudaGetLastError());
    int last;
    index.download(&last, 1);
    require(last == i);
    check(cudaFree(rows));
    std::cout << "OFFSET " << i << ' ' << actual * i << " PASS\n";
  }
}
} // namespace

int main(int argc, char **) {
  int axes[32];
  std::iota(axes, axes + 32, 0);
  check(cudaMemcpyToSymbol(const_dimensions, axes, sizeof(axes)));
  for (int d = 1; d <= 32; ++d) masks(d);
  compare_pairs<32>();
  if (argc == 1) pitch();
  check(cudaDeviceSynchronize());
}
