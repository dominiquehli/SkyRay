/*-
 * Copyright (c) Dominique H. Li
 * All rights reserved.
 *
 * Redistribution and use in source and program forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in program form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 */
#pragma once

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace subset {

template<int D>
class Trie {
public:
  using Subspace = std::bitset<D>;

  [[nodiscard]] size_t size() const {
    return entries_.size();
  }

  void add(const Subspace &bits, uint32_t id) {
    uint32_t node = 0;
    for (int d = 0; d < D; ++d) {
      if (bits[d]) continue;
      auto child = nodes_[node].child;
      while (child && nodes_[child].bit != d) child = nodes_[child].sibling;
      if (!child) {
        if (nodes_.size() == std::numeric_limits<uint32_t>::max())
          throw std::length_error("Subset trie node capacity exceeded");
        child = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back({d, 0, nodes_[node].child, 0});
        nodes_[node].child = child;
      }
      node = child;
    }
    entries_.push_back({id, nodes_[node].head});
    nodes_[node].head = static_cast<uint32_t>(entries_.size());
  }

  // A dominator's zero bits must be a subset of the target's zero bits.
  // Stop on the first witness without materializing the candidate list.
  template<class Test>
  bool any(const Subspace &bits, Test test) const {
    return any_(0, bits, test);
  }

private:
  struct Node {
    int bit;
    uint32_t child, sibling, head;
  };

  struct Entry {
    uint32_t id, next;
  };

  // Node zero is the root. Entry links are one-based, with zero for empty.
  std::vector<Node> nodes_{{0, 0, 0, 0}};
  std::vector<Entry> entries_;

  template<class Test>
  bool any_(uint32_t node, const Subspace &bits, Test &test) const {
    const auto &current = nodes_[node];
    for (auto i = current.head; i; i = entries_[i - 1].next) {
      if (test(entries_[i - 1].id)) return true;
    }
    for (auto i = current.child; i; i = nodes_[i].sibling) {
      if (!bits[nodes_[i].bit] && any_(i, bits, test)) return true;
    }
    return false;
  }
};

} // namespace subset
