#include "sdi_subset.h"
#include "bench.h"

int main(int argc, char **argv) {
  return bench<SDISubset>(argc, argv, "sdi-subset", "retained_index");
}
