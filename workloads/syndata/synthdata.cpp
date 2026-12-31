#include <charconv>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include "synthdata.h"

namespace {
struct Arguments {
  Distribution distribution;
  int dimensions;
  uint64_t size;
  std::string_view precision = "double";
  uint64_t seed = 20261203;
};

template<class T>
T number(std::string_view text) {
  T value{};
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end)
    throw std::invalid_argument("Invalid number: " + std::string(text));
  return value;
}

Distribution distribution(std::string_view text) {
  if (text == "AC" || text == "-a") return Distribution::AC;
  if (text == "CO" || text == "-c") return Distribution::CO;
  if (text == "UI" || text == "-i") return Distribution::UI;
  throw std::invalid_argument("Expected AC, CO or UI");
}

Arguments parse(int argc, char **argv) {
  if (argc < 4) throw std::invalid_argument("Expected DISTRIBUTION D N. See --help.");
  int i = 2;
  auto take = [&]() -> std::string_view {
    if (i == argc) throw std::invalid_argument("Missing argument");
    return argv[i++];
  };
  if (std::string_view(argv[i]) == "-d") ++i;
  const int dimensions = number<int>(take());
  if (i < argc && std::string_view(argv[i]) == "-n") ++i;
  Arguments args{distribution(argv[1]), dimensions, number<uint64_t>(take())};
  if (i < argc && argv[i][0] != '-') args.precision = take();
  if (i < argc) {
    const auto key = take();
    if (key != "--seed" && key != "-s") throw std::invalid_argument("Expected --seed");
    args.seed = number<uint64_t>(take());
  }
  if (i != argc) throw std::invalid_argument("Too many arguments");
  return args;
}

template<class T>
void generate(SynthData &data, uint64_t size) {
  std::string buffer;
  buffer.reserve(65536);
  auto flush = [&] {
    if (!std::cout.write(buffer.data(), buffer.size())) throw std::runtime_error("CSV write failed");
    buffer.clear();
  };
  data.generate<T>(size, [&](const std::vector<T> &row) {
    for (size_t d = 0; d < row.size(); ++d) {
      char field[64];
      const auto result = std::to_chars(field, field + sizeof(field), row[d]);
      if (result.ec != std::errc{}) throw std::runtime_error("Cannot format coordinate");
      buffer.append(field, result.ptr);
      buffer.push_back(d + 1 == row.size() ? '\n' : ',');
    }
    if (buffer.size() >= 65536) flush();
  });
  flush();
  if (!std::cout.flush()) throw std::runtime_error("CSV flush failed");
}
} // namespace

int main(int argc, char **argv) {
  try {
    std::ios::sync_with_stdio(false);
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
      std::cout << "synthdata AC|CO|UI D N [double|float|int64|int32|int16] [--seed SEED]\n"
                   "Write N rows of D coordinates as headerless CSV to stdout.\n"
                   "Defaults: double, seed 20261203. Integer output uses the whole file range.\n";
      return 0;
    }
    const auto args = parse(argc, argv);
    SynthData data(args.distribution, args.dimensions, args.seed);
    if (args.precision == "double") generate<double>(data, args.size);
    else if (args.precision == "float") generate<float>(data, args.size);
    else if (args.precision == "int64") generate<int64_t>(data, args.size);
    else if (args.precision == "int32") generate<int32_t>(data, args.size);
    else if (args.precision == "int16") generate<int16_t>(data, args.size);
    else throw std::invalid_argument("Expected double, float, int64, int32 or int16");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "synthdata: " << error.what() << '\n';
    return 1;
  }
}
