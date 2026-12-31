// Linux-only probe for taskset and the OpenMP worker places.
#include <iostream>
#include <omp.h>
#include <sched.h>

int main() {
#pragma omp parallel
  {
    cpu_set_t set;
    CPU_ZERO(&set);
    int status = sched_getaffinity(0, sizeof(set), &set);
    int cpu = sched_getcpu();
#pragma omp critical
    {
      std::cout << omp_get_thread_num() << ' ' << omp_get_num_threads() << ' '
                << cpu << ' ' << CPU_COUNT(&set) << ' ' << status << '\n';
    }
  }
}
