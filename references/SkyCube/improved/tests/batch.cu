// Acceptance only. Run the exact CLI entry repeatedly in one CUDA process.
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#define main skyalign_entry
#include "../bench.cpp"
#undef main

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  const std::string input = argv[1], output = argv[2];
  std::ifstream jobs(argv[3]);
  if (!jobs) return 2;
  std::string key;
  while (jobs >> key) {
    std::vector<std::string> command{"skyalign-improved", input + "/" + key + ".csv", "--input-type", "binary32",
                                     "--threads", "1", "--output", output + "/" + key + ".ids",
                                     "--warm-output", output + "/" + key + ".retained.ids"};
    std::vector<char *> args;
    for (auto &arg : command) args.push_back(arg.data());
    std::cout << "case=" << key << std::endl;
    if (skyalign_entry(static_cast<int>(args.size()), args.data())) return 1;
  }
  return jobs.eof() ? 0 : 1;
}
