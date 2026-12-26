//
// Created by Dominique H. Li on 24/02/2025.
//
#include "sdi.h"
#include "bench.h"

int main(int argc, char **argv) {
  return bench<SDI>(argc, argv, "sdi", "retained_index");
}
