#include <algorithm>
#include <memory>
#include <type_traits>
#include <omp.h>
#include "bench.h"
#include "hybrid/hybrid.h"
#include "pskyline/pskyline.h"
#include "qflow/qflow.h"
#include "bskytree/parallel_bskytree.h"

namespace {
// The native signed partition marker is NUM_DIMS << NUM_DIMS.
static_assert(NUM_DIMS > 0 && NUM_DIMS <= 26, "SkyBench partition marker exceeds signed int");

template<class Solver>
class SkyBench {
public:
  void build(Dataset<float> &data, const skyline_bench::Arguments &) {
    if (data.size() && data.width() != NUM_DIMS) throw skyline_bench::Unsupported("SkyBench input dimension mismatch");
    rows_.resize(data.size());
    for (size_t i = 0; i < rows_.size(); ++i) rows_[i] = data.data() + i * NUM_DIMS;
    // The native partitioner requires at least one row per block.
    threads_ = std::min(omp_get_max_threads(), data.size());
  }

  Indices<> query() {
    if (rows_.empty()) return {};
    if (rows_.size() == 1) return {0};
    const auto n = static_cast<unsigned>(rows_.size());
    const unsigned alpha = n < DEFAULT_ALPHA ? n / 2 : DEFAULT_ALPHA;
    // Init performs pruning or partitioning. Repeat it with a fresh solver on every query.
    std::unique_ptr<SkylineI> solver;
    if constexpr (std::is_same_v<Solver, Hybrid>) {
      const unsigned queue = n < DEFAULT_QP_SIZE ? 1 : DEFAULT_QP_SIZE;
      solver = std::make_unique<Solver>(threads_, n, NUM_DIMS, alpha, queue);
    } else if constexpr (std::is_same_v<Solver, QFlow>) {
      solver = std::make_unique<Solver>(threads_, n, NUM_DIMS, rows_.data(), alpha);
    } else {
      solver = std::make_unique<Solver>(threads_, n, NUM_DIMS, rows_.data());
    }
    solver->Init(rows_.data());
    const auto native = solver->Execute();
    Indices<> ids;
    ids.reserve(native.size());
    for (int id : native) {
      if (id < 0 || static_cast<unsigned>(id) >= n) throw std::runtime_error("Invalid SkyBench row ID");
      ids.push_back(static_cast<size_t>(id));
    }
    return ids;
  }

  void report(bool retained) const {
    if (!retained) std::cout << "compiled_d=" << NUM_DIMS << "\nthreads_solver=" << threads_ << '\n';
  }

private:
  std::vector<float *> rows_;
  int threads_ = 0;
};
} // namespace

int main(int argc, char **argv) {
  using Solver = SKYBENCH_SOLVER;
  const char *name = std::is_same_v<Solver, Hybrid> ? "hybrid" : std::is_same_v<Solver, QFlow> ? "q-flow" :
                     std::is_same_v<Solver, PSkyline> ? "pskyline" : "pbskytree";
  return bench<SkyBench<Solver>, float>(argc, argv, name, "repeated_computation");
}
