#include "sdi_subset_omp.h"
#include "bench.h"

int main(int argc, char **argv) {
  return bench<SDISubset>(argc, argv, "sdi-subset-omp", "retained_index");
}
