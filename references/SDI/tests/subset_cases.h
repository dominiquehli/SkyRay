#pragma once

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_trie() {
  subset::Trie<6> trie;
  for (uint32_t i = 0; i < 128; ++i) {
    trie.add(std::bitset<6>(i % 64), i);
  }
  for (uint32_t mask = 0; mask < 64; ++mask) {
    std::vector<uint32_t> actual, expected;
    trie.any(std::bitset<6>(mask), [&](uint32_t id) {
      actual.push_back(id);
      return false;
    });
    for (uint32_t i = 0; i < 128; ++i) {
      if ((i & mask) == mask) expected.push_back(i);
    }
    std::sort(actual.begin(), actual.end());
    if (actual != expected) throw std::runtime_error("Incorrect subset candidates");
    size_t visited = 0;
    const bool found = trie.any(std::bitset<6>(mask), [&](uint32_t) {
      ++visited;
      return true;
    });
    if (!found || visited != 1) throw std::runtime_error("Missing early exit");
  }
  subset::Trie<65> wide;
  std::bitset<65> high;
  high.set(64);
  wide.add({}, 0);
  wide.add(high, 1);
  if (wide.any(high, [](uint32_t id) { return id == 0; }) ||
      !wide.any(high, [](uint32_t id) { return id == 1; }))
    throw std::runtime_error("Lost a high subspace bit");
}

template<int D, class T>
void check_subset_width() {
  SDISubset<D, T> method;
  auto validate = [&](const std::vector<T> &data) {
    const size_t n = data.size() / D;
    Indices<> expected;
    for (size_t i = 0; i < n; ++i) {
      bool dominated = false;
      for (size_t j = 0; j < n && !dominated; ++j) {
        bool weak = true, strict = false;
        for (int d = 0; d < D; ++d) {
          weak &= data[j * D + d] <= data[i * D + d];
          strict |= data[j * D + d] < data[i * D + d];
        }
        dominated = weak && strict;
      }
      if (!dominated) expected.push_back(i);
    }
    method.build(data.data(), static_cast<int>(n));
    for (int pass = 0; pass < 2; ++pass) {
      auto actual = method.query();
      std::sort(actual.begin(), actual.end());
      if (actual != expected) throw std::runtime_error("Subset ID mismatch at D=" + std::to_string(D));
    }
  };

  validate(std::vector<T>(D * 16, 0));
  std::vector<T> rows(D * 40, 1);
  for (int i = 0; i < 40; ++i) {
    rows[D * i] = T(i);
    if (D > 1) rows[D * i + D - 1] = T(39 - i);
  }
  validate(rows);
  for (int i = 0; i < 40; ++i) {
    std::fill_n(rows.begin() + i * D, D, T(39 - i));
  }
  validate(rows);
  rows.assign(D * 4, T(1));
  rows[D - 1] = std::nextafter(T(1), T(2));
  rows[D] = std::nextafter(T(1), T(2));
  validate(rows);

  std::mt19937_64 random(20260224 + D);
  for (int trial = 0; trial < 24; ++trial) {
#ifdef BENCH_OMP
    omp_set_num_threads(1 + trial % 4);
#endif
    rows.resize(D * (12 + random() % 72));
    for (auto &value : rows) {
      value = trial % 2 ? T(int(random() % 5) - 2) : T(double(random() >> 11) * 0x1p-53);
    }
    std::copy_n(rows.begin(), D, rows.end() - D);
    validate(rows);
  }
  validate({});
}

void check_subset() {
  check_trie();
  check_subset_width<1, float>();
  check_subset_width<2, double>();
  check_subset_width<6, float>();
  check_subset_width<6, double>();
  check_subset_width<12, float>();
  check_subset_width<24, double>();
  check_subset_width<32, float>();
  std::cout << "PASS: subset masks, short-circuit search, duplicate IDs and repeated builds.\n";
}

} // namespace
