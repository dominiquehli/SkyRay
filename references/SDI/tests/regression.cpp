#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#if defined(BENCH_SUBSET) && defined(BENCH_OMP)
#include "sdi_subset_omp.h"
#elif defined(BENCH_SUBSET)
#include "sdi_subset.h"
#elif defined(BENCH_OMP)
#include <omp.h>
#include "sdix/query_omp.h"
#else
#include "sdix/query.h"
#endif

#ifdef BENCH_SUBSET
#include "subset_cases.h"
#endif

namespace {

using Row = std::array<double, 3>;
using Ids = std::vector<size_t>;

template<size_t D, class T>
Ids brute(const std::vector<std::array<T, D>> &points) {
  Ids ids;
  for (size_t i = 0; i < points.size(); ++i) {
    const auto &q = points[i];
    bool dominated = false;
    for (const auto &p : points) {
      bool weak = true;
      for (size_t d = 0; d < D; ++d) {
        if (p[d] > q[d]) {
          weak = false;
          break;
        }
      }
      if (weak && p != q) {
        dominated = true;
        break;
      }
    }
    if (!dominated) ids.push_back(i);
  }
  return ids;
}

void check(Ids actual, const Ids &expected, size_t case_id) {
  std::sort(actual.begin(), actual.end());
  if (actual != expected) {
    throw std::runtime_error("ID mismatch in reproducible regression case " + std::to_string(case_id));
  }
}

template<size_t D = 3, class T = double>
void validate(const std::vector<std::array<T, D>> &points, size_t case_id, bool expect_zero_tests = false) {
  auto expected = brute(points);
  std::vector<T> data;
  for (const auto &p : points) {
    data.insert(data.end(), p.begin(), p.end());
  }
#ifdef BENCH_SUBSET
  Index<D, T> index;
  SubsetQuery<D, T> query(index);
#else
  Index<D, T> index;
  Query<D, T> query(index);
#endif
  index(data.data(), points.size());
  for (int pass = 0; pass < 2; ++pass) {
    auto result = query.query();
    check(result, expected, case_id);
    if (expect_zero_tests && result.DT != 0) {
      throw std::runtime_error("Scanned past rank-zero stopline at D=" + std::to_string(D));
    }
  }
}

#if defined(BENCH_OMP) && !defined(BENCH_SUBSET)
template<size_t D, class T>
void check_stopline(size_t &count) {
  std::mt19937_64 rng(20261204 + D);
  for (int threads : {1, 2, 4}) {
    omp_set_num_threads(threads);
    // The unique minimum is already marked. No dimension needs to test the tail.
    std::vector<std::array<T, D>> rows(32);
    for (size_t i = 0; i < rows.size(); ++i) {
      rows[i].fill(T(rows.size() - i));
    }
    validate(rows, count++, true);
    // Every copy of the minimum must survive, even after the chosen stopline ID.
    std::fill_n(rows.begin(), 5, rows.back());
    validate(rows, count++);
    for (int trial = 0; trial < 24; ++trial) {
      for (auto &row : rows) {
        for (auto &x : row) {
          x = trial % 2 ? T(int(rng() % 5) - 2) : T(rng() >> 11) * T(0x1p-53);
        }
      }
      rows.back() = rows.front();
      validate(rows, count++);
    }
  }
}
#endif

template<int D, class T>
void check_rebuild() {
  // Cross two full compaction blocks and exercise both floating-point
  // radix keys. The first pair makes every distinct row incomparable.
  constexpr size_t n = 8211;
  std::vector<T> rows(n * D);
  for (size_t i = 0; i < n; ++i) {
    const T v = T(int((i * 73) % 8193) - 4096);
    rows[i * D] = v;
    rows[i * D + 1] = -v;
    rows[i * D + 2] = i % 2 ? T(0) : -T(0);
    rows[i * D + 3] = T((i * 73) % 8193 % 17);
  }
  Index<D, T> index;
#ifdef BENCH_SUBSET
  SubsetQuery<D, T> query(index);
#else
  Query<D, T> query(index);
#endif
  Ids expected(n);
  std::iota(expected.begin(), expected.end(), 0);
  index(rows.data(), n);
  for (int d = 0; d < D; ++d) {
    const auto *column = index[d];
    for (size_t i = 0; i < n; ++i) {
      const auto &entry = column[i];
      const T v = rows[entry.tuple->id * D + d];
      if (entry.value != v || std::signbit(entry.value) != std::signbit(v) ||
          (i && entry < column[i - 1])) throw std::runtime_error("Wrong sorted entry or tie order");
    }
  }
  check(query(), expected, n);
  check(query(), expected, n);

  // Reuse the same query, size and input address with new minimal IDs.
  for (size_t i : {size_t(0), size_t(4096), n - 1}) {
    std::fill_n(rows.begin() + i * D, D, std::numeric_limits<T>::lowest());
  }
  index(rows.data(), n);
  check(query(), {0, 4096, n - 1}, n + 1);
  index(nullptr, 0);
  check(query(), {}, n + 2);
  index(rows.data() + D, 1);
  check(query(), {0}, n + 3);
}

}

int main() {
  try {
#ifdef BENCH_OMP
    omp_set_dynamic(0);
    omp_set_num_threads(3);
#endif
#ifdef BENCH_SUBSET
    check_subset();
#endif
    check_rebuild<8, float>();
    check_rebuild<4, double>();
    std::cout << "PASS: column ordering, duplicate IDs and repeated queries across rebuilds.\n";
    size_t count = 0;
#if defined(BENCH_OMP) && !defined(BENCH_SUBSET)
    check_stopline<1, double>(count);
    check_stopline<2, float>(count);
    check_stopline<3, double>(count);
    check_stopline<4, double>(count);
    check_stopline<6, float>(count);
    check_stopline<8, float>(count);
    check_stopline<9, double>(count);
#endif
    validate({{3,3,3},{0,0,0},{2,2,2},{1,1,1}}, count++);
    validate({}, count++);
    validate({{0,0,0}}, count++);
    validate(std::vector<Row>(32, {0,0,0}), count++);
    validate({{-1,2,3},{-1,2,3},{-1,3,2},{2,-1,3},{2,3,-1}}, count++);
    validate({{1,1,std::nextafter(1.,2.)},{1,1,1},{1,1,1}}, count++);
    validate({{1e308,1e308,2},{1e308,1e308,1},{-1e308,-1e308,7}}, count++);
    for (int mask = 0; mask < 256; ++mask) {
      std::vector<Row> points;
      for (int i = 0; i < 8; ++i) {
        if (mask & (1 << i)) points.push_back({double(i&1), double((i>>1)&1), double(i>>2)});
      }
      validate(points, count++);
    }
    std::mt19937_64 rng(20261204);
    for (int trial = 0; trial < 1200; ++trial) {
#ifdef BENCH_OMP
      if (trial % 300 == 0) omp_set_num_threads(1 + trial / 300);
#endif
      std::vector<Row> points(rng()%64);
      for (auto &p : points) {
        for (auto &x : p) {
          x = trial%2 ? double(rng()%7)-3 : double(rng()>>11)*0x1p-53;
        }
      }
      validate(points, count++);
      std::shuffle(points.begin(), points.end(), rng);
      validate(points, count++);
    }
    std::cout << "PASS: " << count << " full-ID cases including ties, permutations and random data.\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
