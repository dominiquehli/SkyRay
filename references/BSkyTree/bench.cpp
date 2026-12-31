#include <numeric>
#include "bench.h"
#include "BSkyTreeP.h"
#include "BSkyTreeS.h"

namespace {
class BSkyTree {
public:
  void build(Dataset<double> &data, const skyline_bench::Arguments &) {
    if (data.width() > BITSET) throw skyline_bench::Unsupported("BSkyTree exceeds its native bitset width");
    rows_ = data.data();
    attributes_.resize(data.width());
    std::iota(attributes_.begin(), attributes_.end(), 0);
    list_.resize(data.size());
    for (size_t i = 0; i < list_.size(); ++i) list_[i] = rows_ + i * data.width();
  }

  Indices<> query() {
    std::vector<Point> result;
#ifndef SKYRAY_TIMING
    nGMeasure = 0;
#endif
    if (!list_.empty()) {
#ifdef BSKYTREE_SERIAL_SCAN
      // The scan permutes its input. Give each invocation fresh row pointers.
      auto working = list_;
      ExecuteBSkyTreeS(attributes_, working, result, COS);
#else
      ExecuteBSkyTreeP(attributes_, list_, result, COS);
#endif
    }
    Indices<> ids;
    ids.reserve(result.size());
    for (auto *point : result) ids.push_back((point - rows_) / attributes_.size());
    return ids;
  }

  void report(bool retained) const {
#ifndef SKYRAY_TIMING
    std::cout << (retained ? "dt_retained=" : "dt_first=") << nGMeasure << '\n';
#endif
  }

private:
  double *rows_ = nullptr;
  std::vector<int> attributes_;
  std::vector<Point> list_;
};
} // namespace

int main(int argc, char **argv) {
#ifdef BSKYTREE_SERIAL_SCAN
  return bench<BSkyTree>(argc, argv, "bskytree-s", "repeated_computation");
#else
  return bench<BSkyTree>(argc, argv, "bskytree-p", "repeated_computation");
#endif
}
