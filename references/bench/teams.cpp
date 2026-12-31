// GNU OpenMP region observer for the benchmark executables. The calling
// thread records the actual team after the region's implicit join.
#include <algorithm>
#include <omp.h>
#include <string>
#include <vector>

namespace {
struct Region {
  void (*body)(void *);
  void *data;
  int actual = 0;
};

thread_local std::vector<unsigned> regions;
thread_local size_t offset = 0;
thread_local size_t stride = 0;

void enter(void *context) {
  auto &region = *static_cast<Region *>(context);
  if (!omp_get_thread_num()) region.actual = omp_get_num_threads();
  region.body(region.data);
}

void record(int size) {
  if (size > 0 && size_t(size) < stride) ++regions[offset + size];
}
} // namespace

extern "C" void __real_GOMP_parallel(void (*)(void *), void *, unsigned, unsigned);
extern "C" void __wrap_GOMP_parallel(void (*body)(void *), void *data, unsigned threads, unsigned flags) {
  Region region{body, data};
  __real_GOMP_parallel(enter, &region, threads, flags);
  record(region.actual);
}

extern "C" void __real_GOMP_parallel_loop_nonmonotonic_dynamic(
    void (*)(void *), void *, unsigned, long, long, long, long, unsigned);
extern "C" void __wrap_GOMP_parallel_loop_nonmonotonic_dynamic(
    void (*body)(void *), void *data, unsigned threads, long first, long last, long step, long chunk, unsigned flags) {
  Region region{body, data};
  __real_GOMP_parallel_loop_nonmonotonic_dynamic(enter, &region, threads, first, last, step, chunk, flags);
  record(region.actual);
}

namespace skyline_bench {
void prepare_teams(int requested) {
  stride = size_t(requested) + 1;
  offset = 0;
  regions.assign(3 * stride, 0);
}

void next_phase() {
  offset += stride;
}

std::string team_sizes(unsigned phase) {
  std::string result;
  for (size_t size = 1; size < stride; ++size) {
    const auto count = regions[phase * stride + size];
    if (!count) continue;
    if (!result.empty()) result += '/';
    result += std::to_string(size) + "x" + std::to_string(count);
  }
  return result.empty() ? "1" : result;
}
} // namespace skyline_bench
