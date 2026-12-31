#include <thrust/host_vector.h>
#include <thrust/tuple.h>
#include <thrust/iterator/zip_iterator.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include <thrust/device_vector.h>
#include "sdsc/skyAlign.cuh"

using namespace skyalign_improved;

template<class T> T *ptr(thrust::device_vector<T> &data) {
  return thrust::raw_pointer_cast(data.data());
}

void require(bool ok) {
  if (!ok) throw std::runtime_error("Stage mismatch");
}

template<int D>
__global__ void visit(const Mask *keys, Mask *planes, int count, unsigned char *matrix) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= count) return;
  Partitions<D> iter(planes, count, (~keys[i]) & (UINT32_MAX >> (32 - D)));
  for (int j = iter.next(); j < count; j = iter.next()) {
    if ((keys[j] & keys[i]) == keys[j]) ++matrix[i * count + j];
  }
}

template<int D>
void check_planes() {
  std::mt19937 rng(20260224);
  for (int n : {63,64,65,257,1027}) {
    std::vector<Mask> keys(n);
    const Mask active = UINT32_MAX >> (32 - D);
    for (Mask &key : keys) key = rng() & active;
    keys.front() = active;
    keys.back() = 0;
    thrust::device_vector<Mask> bins(keys), planes(D * ((n + 31) / 32));
    thrust::device_vector<int> level(1,n);
    thrust::device_vector<unsigned char> matrix(n*n);
    transpose_partitions<D><<<(n+127)/128,128>>>(ptr(bins),ptr(level),ptr(planes));
    visit<D><<<(n+127)/128,128>>>(ptr(bins),ptr(planes),n,ptr(matrix));
    Stages::check(cudaDeviceSynchronize());
    thrust::host_vector<unsigned char> found = matrix;
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < n; ++j) require(found[i*n+j]==((keys[j]&keys[i])==keys[j]));
    }
  }
  std::cout << "PRIMARY " << D << " PASS\n";
}

void check_quantiles() {
  std::mt19937 rng(20260224);
  for (int n : {1,2,3,6,7,130,131,259}) {
    thrust::device_vector<float> col(n), sorted(n), pivots(96);
    size_t bytes = 0;
    Stages::check(cub::DeviceRadixSort::SortKeys(nullptr,bytes,ptr(col),ptr(sorted),n));
    Storage scratch(bytes);
    for (int d=0; d<32; ++d) {
      std::vector<float> data(n);
      for (auto &v : data) v = (int(rng()%67)-33) * .125f;
      col = data;
      Stages::check(cub::DeviceRadixSort::SortKeys(scratch.data,bytes,ptr(col),ptr(sorted),n));
      record_median_3<<<1,1>>>(ptr(sorted),ptr(pivots),n,d,32);
      std::sort(data.begin(),data.end());
      require(pivots[d]==data[n/2] && pivots[d+32]==data[n/4] && pivots[d+64]==data[n/4+n/2]);
    }
  }
  std::cout << "PIVOTS 768 PASS\n";
}

void check_levels() {
  constexpr int n = 259;
  std::vector<Word> words(n), rows(n);
  std::vector<int> input(n), expected(n);
  for (int i=0; i<n; ++i) {
    Mask b=i<65 ? 1 : i<140 ? 2 : i<238 ? 3 : 7;
    words[i]=(Word(__builtin_popcount(b))<<32) | b;
    rows[i]=(Word(i*3)<<32) | (n-1-i);
  }
  thrust::device_vector<Word> keys(words), values(rows), out(n), next(n);
  thrust::device_vector<int> ids(n), flags(n), starts(n), ends(n), level(1);
  thrust::device_vector<Mask> second(n), masks(n);
  thrust::device_vector<unsigned char> result(n);
  std::vector<unsigned char> history(n);
  int rounds=0;
  while (!words.empty()) {
    int m=words.size();
    boundaries<<<(m+127)/128,128>>>(ptr(keys),ptr(values),ptr(flags),ptr(ids),ptr(second),m);
    thrust::inclusive_scan(flags.begin(),flags.begin()+m,flags.begin());
    partitions<<<(m+127)/128,128>>>(ptr(keys),ptr(flags),ptr(masks),ptr(starts),ptr(ends),ptr(level),m);
    int g=0, prefix=0;
    for (int i=0; i<m;) {
      int j=i+1;
      while (j<m && words[j]==words[i]) ++j;
      if ((words[i]>>32)==(words[0]>>32)) ++prefix;
      require(starts[g]==i && ends[g]==j && masks[g]==Mask(words[i]));
      ++g;
      i=j;
    }
    require(level[0]==prefix);
    std::vector<Word> keep, keys_kept;
    for (int i=0; i<m; ++i) {
      int id=Mask(rows[i]);
      require(ids[i]==id && second[i]==(rows[i]>>32));
      int state= (i+rounds)%9==0 ? -2 : (i+rounds)%4==0 ? -1 : i;
      input[i]=state;
      bool current=(words[i]>>32)==(words[0]>>32);
      if (state==-2) history[id]=0;
      else if (state==-1 || history[id]==2) history[id]=2;
      else history[id]=current;
      if (!current && state!=-2) {
        keep.push_back(rows[i]);
        keys_kept.push_back(words[i]);
      }
    }
    flags=input;
    classify<<<(m+127)/128,128>>>(ptr(keys),ptr(ids),ptr(flags),ptr(result),m);
    auto from=thrust::make_zip_iterator(thrust::make_tuple(ptr(keys),ptr(values)));
    auto to=thrust::make_zip_iterator(thrust::make_tuple(ptr(out),ptr(next)));
    int count=thrust::copy_if(thrust::device,from,from+m,ptr(flags),to,Keep{})-to;
    require(count==int(keep.size()));
    for (int i=0; i<count; ++i) require(out[i]==keys_kept[i] && next[i]==keep[i]);
    thrust::host_vector<unsigned char> actual=result;
    require(std::equal(history.begin(),history.end(),actual.begin()));
    keys.swap(out);values.swap(next);words.swap(keys_kept);rows.swap(keep);++rounds;
  }
  require(rounds==3);
  std::cout << "ROUNDS " << rounds << " PASS\n";
}

int main() {
  check_planes<7>();check_planes<12>();check_planes<24>();check_planes<32>();
  check_quantiles();
  check_levels();
  Stages::check(cudaDeviceSynchronize());
}
