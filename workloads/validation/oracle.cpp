// Independent range tree over original binary64 rows, used only for validation.
#include <numeric>
#include "trial.h"

namespace {
struct Node {
  size_t left = 0, right = 0, begin = 0, end = 0;
  double min_sum = 0;
};

class Oracle {
public:
  Oracle(const std::vector<double> &data, int d) : data_(data), d_(d), ids_(data.size() / d) {
    std::iota(ids_.begin(), ids_.end(), size_t{0});
    if (!ids_.empty()) {
      build_(0, ids_.size(), 0);
    }
  }

  bench::Ids query() const {
    std::vector<unsigned char> keep(ids_.size());
#pragma omp parallel for schedule(dynamic, 256)
    for (size_t i = 0; i < ids_.size(); ++i) {
      keep[i] = !witness_(0, &data_[i * d_]);
    }
    bench::Ids result;
    for (size_t i = 0; i < ids_.size(); ++i) {
      if (keep[i]) {
        result.push_back(i);
      }
    }
    return result;
  }

private:
  const std::vector<double> &data_;
  int d_;
  std::vector<size_t> ids_;
  std::vector<Node> nodes_;
  std::vector<double> bounds_;

  size_t build_(size_t begin, size_t end, int axis) {
    size_t index = nodes_.size();
    nodes_.push_back({});
    bounds_.resize(nodes_.size() * 2 * d_);
    Node node;
    node.begin = begin;
    node.end = end;
    if (end - begin > 24) {
      size_t mid = (begin + end) / 2;
      std::nth_element(ids_.begin() + begin, ids_.begin() + mid, ids_.begin() + end,
                       [&](size_t a, size_t b) { return data_[a * d_ + axis] < data_[b * d_ + axis]; });
      node.left = build_(begin, mid, (axis + 1) % d_);
      node.right = build_(mid, end, (axis + 1) % d_);
    }
    auto *box = bounds_.data() + index * 2 * d_;
    if (node.left) {
      auto *a = bounds_.data() + node.left * 2 * d_;
      auto *b = bounds_.data() + node.right * 2 * d_;
      for (int d = 0; d < d_; ++d) {
        box[d] = std::min(a[d], b[d]);
        box[d_ + d] = std::max(a[d_ + d], b[d_ + d]);
      }
      node.min_sum = std::min(nodes_[node.left].min_sum, nodes_[node.right].min_sum);
    } else {
      node.min_sum = std::numeric_limits<double>::infinity();
      for (size_t i = begin; i < end; ++i) {
        const double *row = &data_[ids_[i] * d_];
        double sum = 0;
        for (int d = 0; d < d_; ++d) {
          sum += row[d];
          box[d] = i == begin ? row[d] : std::min(box[d], row[d]);
          box[d_ + d] = i == begin ? row[d] : std::max(box[d_ + d], row[d]);
        }
        node.min_sum = std::min(node.min_sum, sum);
      }
    }
    nodes_[index] = node;
    return index;
  }

  bool witness_(size_t index, const double *q) const {
    const auto &node = nodes_[index];
    const auto *box = bounds_.data() + index * 2 * d_;
    double upper = 0;
    for (int d = 0; d < d_; ++d) {
      if (box[d] > q[d]) return false;
      upper += std::min(box[d_ + d], q[d]);
    }
    // Fixed-order IEEE addition is monotone. Even an overflowing bound is safe.
    if (upper < node.min_sum) return false;
    if (node.left) return witness_(node.left, q) || witness_(node.right, q);
    for (size_t i = node.begin; i < node.end; ++i) {
      const auto *row = &data_[ids_[i] * d_];
      bool strict = false;
      int d = 0;
      for (; d < d_; ++d) {
        if (row[d] > q[d]) {
          break;
        }
        strict |= row[d] < q[d];
      }
      if (d == d_ && strict) return true;
    }
    return false;
  }
};
}

int main(int argc, char **argv) {
  return bench::cli(argc, argv, [](const bench::Options &o) {
    auto data = bench::load<double>(o);
    auto ids = Oracle(data, o.d).query();
    bench::save_ids(o.output, ids);
  });
}
