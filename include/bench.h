#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "dataset.h"
#include "skyline.h"

#if defined(SKYRAY_TIMING) && defined(SKYRAY_DIAGNOSTIC)
#error "Select one benchmark profile"
#endif

namespace skyline_bench {
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;

struct Unsupported : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

template<class T>
T unsigned_value(std::string_view text) {
  T value{};
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
    throw std::invalid_argument("Invalid unsigned integer: " + std::string(text));
  return value;
}

struct Arguments {
  std::string input, output, warm_output, input_type;
  std::string algorithm, variant, policy, coordinate_type;
  bool coordinates = false, retained = false, use_double = false;
  unsigned threads = 0, limit = 0, rho = 7;

  bool parse_common(const std::string &key, int &i, int argc, char **argv) {
    if (key == "--coordinates") coordinates = true;
    else if (key == "--retained") retained = true;
    else if (key == "--double") use_double = true;
    else if (key == "--output" || key == "--warm-output" || key == "--input-type" ||
             key == "--threads" || key == "--query-limit") {
      if (++i == argc) throw std::invalid_argument("Missing value for " + key);
      const std::string value = argv[i];
      if (key == "--output") output = value;
      else if (key == "--warm-output") warm_output = value;
      else if (key == "--input-type") input_type = value;
      else if (key == "--query-limit") limit = unsigned_value<unsigned>(value);
      else {
        threads = unsigned_value<unsigned>(value);
        if (!threads || threads > unsigned(std::numeric_limits<int>::max()))
          throw std::invalid_argument("Invalid thread count");
      }
    } else return false;
    return true;
  }

  void validate() {
    if (input.empty()) throw std::invalid_argument("Expected an input file");
    if (coordinates && output.empty() && warm_output.empty())
      throw std::invalid_argument("Coordinates require an output file");
    if (!warm_output.empty() && warm_output == output)
      throw std::invalid_argument("Use separate output files");
    if (!warm_output.empty()) retained = true;
    if (coordinate_type.empty()) coordinate_type = use_double ? "binary64" : "binary32";
    if (use_double && coordinate_type != "binary64") throw Unsupported("This operator does not support --double");
    if (input_type.empty()) input_type = coordinate_type == "int16" ? "binary64" : coordinate_type;
    if (input_type != "binary64" && input_type != "binary32" && input_type != "int16")
      throw Unsupported("Input type must be binary32, binary64 or int16");
    if (coordinate_type == "binary32" && input_type == "binary64") throw Unsupported("Binary64 input requires a double operator");
#ifndef _OPENMP
    if (threads > 1) throw Unsupported("This operator uses one host thread");
#endif
  }
};

inline void help(const char *program, bool binary64 = true, bool native_integer = false) {
  std::cout << program << " FILE [--input-type " << (binary64 ? "binary32|binary64|int16]" : "binary32|int16]")
            << (binary64 && !native_integer ? " [--double]" : "")
            << " [--threads N]\n"
               "  [--query-limit SECONDS] [--retained] [--output FILE] [--warm-output FILE] [--coordinates]\n"
               "  --warm-output also requests a fresh query. Zero disables the per-query limit.\n";
}

template<class Extra>
void parse(Arguments &args, int argc, char **argv, Extra extra) {
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key.compare(0, 2, "--") != 0) {
      if (!args.input.empty()) throw std::invalid_argument("Expected one input file");
      args.input = key;
    } else if (!args.parse_common(key, i, argc, argv) && !extra(key, i)) {
      throw std::invalid_argument("Unknown option: " + key);
    }
  }
  args.validate();
}

inline void parse(Arguments &args, int argc, char **argv, bool skycell = false) {
  parse(args, argc, argv, [&](const std::string &key, int &i) {
    if (!skycell || key != "--rho") return false;
    if (++i == argc) throw std::invalid_argument("Missing value for --rho");
    args.rho = unsigned_value<unsigned>(argv[i]);
    if (args.rho < 1 || args.rho > 7) throw Unsupported("SkyCell rho must be in [1,7]");
    return true;
  });
}

// Keep the source representation resident until the result has been serialized.
// Only exact widening and conversion from the common 15-bit integer domain are allowed.
template<class T>
class Input {
public:
  explicit Input(const Arguments &args) {
    if (args.input_type == "int16") {
      integers_.emplace(args.input.c_str());
      for (auto v : integers_->values()) {
        if (v < 0) throw Unsupported("Integer input must be in [0,32767]");
      }
      width_ = integers_->width();
    } else if (args.input_type == "binary32" && std::is_same_v<T, double>) {
      floats_.emplace(args.input.c_str());
      width_ = floats_->width();
    } else {
      native_.emplace(args.input.c_str());
      width_ = native_->width();
    }
  }

  int width() const { return width_; }

  Dataset<T> &prepare() {
    if (integers_) native_.emplace(*integers_);
    else if (floats_) native_.emplace(*floats_);
    return *native_;
  }

  bool converts() const { return integers_.has_value() || floats_.has_value(); }

private:
  std::optional<Dataset<T>> native_;
  std::optional<Dataset<float>> floats_;
  std::optional<Dataset<int16_t>> integers_;
  int width_ = 0;
};

#ifdef SKYLINE_GOMP
void prepare_teams(int requested);
void next_phase();
std::string team_sizes(unsigned phase);
#elif defined(_OPENMP)
inline void next_phase() {}
inline std::string team_sizes(unsigned) { return "unobserved"; }
#else
inline void next_phase() {}
inline std::string team_sizes(unsigned) { return "1"; }
#endif

inline void initialize(Arguments &args) {
#ifdef _OPENMP
  if (!args.threads) args.threads = omp_get_max_threads();
  omp_set_dynamic(0);
  omp_set_num_threads(static_cast<int>(args.threads));
  int actual = 0;
#pragma omp parallel
  {
#pragma omp single
    actual = omp_get_num_threads();
  }
  if (!actual) throw std::runtime_error("OpenMP initialization failed");
#ifdef SKYLINE_GOMP
  prepare_teams(args.threads);
#endif
#else
  args.threads = 1;
#endif
}

// A single monitor covers both query calls. Generation changes cancel old deadlines.
class Deadline {
public:
  explicit Deadline(unsigned seconds) : limit_(seconds) {
    if (!seconds) return;
    std::unique_lock<std::mutex> lock(mutex_);
    worker_ = std::thread([this] { watch_(); });
    changed_.wait(lock, [&] { return ready_; });
  }

  ~Deadline() {
    if (!worker_.joinable()) return;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    changed_.notify_one();
    worker_.join();
  }

  void start(Clock::time_point begin, bool retained) {
    if (!limit_.count()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    end_ = begin + limit_;
    retained_ = retained;
    active_ = true;
    ++generation_;
    changed_.notify_one();
  }

  void finish(Clock::time_point end) {
    if (!limit_.count()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (end > end_) expire_();
    active_ = false;
    ++generation_;
    changed_.notify_one();
  }

private:
  std::chrono::seconds limit_;
  std::mutex mutex_;
  std::condition_variable changed_;
  bool ready_ = false, closed_ = false, active_ = false, retained_ = false;
  unsigned generation_ = 0;
  Clock::time_point end_;
  std::thread worker_;

  [[noreturn]] void expire_() const {
    std::cerr << "status=TIMEOUT\nphase_timeout=" << (retained_ ? "retained" : "first") << std::endl;
    std::_Exit(124);
  }

  void watch_() {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_ = true;
    changed_.notify_one();
    while (!closed_) {
      changed_.wait(lock, [&] { return closed_ || active_; });
      if (closed_) return;
      const auto generation = generation_;
      const auto end = end_;
      if (!changed_.wait_until(lock, end, [&] { return closed_ || generation != generation_; })) expire_();
    }
  }
};

template<class T, class Algorithm, class Build, class Report>
void measure(const Arguments &args, Input<T> &input, Clock::time_point cold, Clock::time_point loaded,
             Algorithm &algorithm, Build build, Report report, bool sort_ids = false) {
  Deadline deadline(args.limit);
  auto query = [&] {
    try {
      return algorithm.query();
    } catch (...) {
      // The operator's cooperative deadline can fire before the monitor wakes.
      if (args.limit) deadline.finish(Clock::now());
      throw;
    }
  };
  const auto ready = Clock::now();
  auto &data = input.prepare();
#ifndef SKYRAY_TIMING
  const auto adapted = input.converts() ? Clock::now() : ready;
#endif
  build(data);
  const auto indexed = Clock::now();
  next_phase();
  deadline.start(indexed, false);
  auto ids = query();
  const auto returned = Clock::now();
  deadline.finish(returned);
  next_phase();
  std::cout << std::fixed << std::setprecision(6)
            << "algorithm=" << args.algorithm << "\nvariant=" << args.variant
            << "\nn=" << data.size() << "\nd=" << data.width() << "\ninput_type=" << args.input_type
            << "\ncoordinate_type=" << args.coordinate_type
            << "\nquery_policy=" << args.policy << "\nthreads_requested=" << args.threads
#ifndef SKYRAY_TIMING
            << "\nthreads_build=" << team_sizes(0) << "\nthreads_query_first=" << team_sizes(1)
            << "\ntime_input=" << Milliseconds(loaded - cold).count()
            << "\ntime_setup=" << Milliseconds(ready - loaded).count()
            << "\ntime_input_adapter=" << Milliseconds(adapted - ready).count()
            << "\nbytes_input_adapter=" << (input.converts() ? data.values().size() * sizeof(T) : 0)
#endif
            << "\ntime_build=" << Milliseconds(indexed - ready).count()
            << "\ntime_query_first=" << Milliseconds(returned - indexed).count()
            << "\ntime_total=" << Milliseconds(returned - ready).count()
#ifndef SKYRAY_TIMING
            << "\ntime_total_cold=" << Milliseconds(returned - cold).count()
#endif
            << "\nskyline_n=" << ids.size() << '\n';
#if defined(SKYRAY_TIMING)
  std::cout << "build_profile=timing\n";
#elif defined(SKYRAY_DIAGNOSTIC)
  std::cout << "build_profile=diagnostic\n";
#endif
  report(ids, false);
  auto write = [&](const std::string &path, Indices<> &result) {
    if (sort_ids) std::sort(result.begin(), result.end());
    skyline_io::write_ids(path, result, data.data(), data.width(), args.coordinates);
  };
  if (!args.output.empty()) write(args.output, ids);
  if (args.retained) {
    std::cout.flush();
#ifdef SKYRAY_TIMING
    if (args.limit) deadline.start(Clock::now(), true);
#else
    const auto start = Clock::now();
    deadline.start(start, true);
#endif
    auto warm = query();
#ifndef SKYRAY_TIMING
    const auto end = Clock::now();
    deadline.finish(end);
    std::cout << "time_query_retained=" << Milliseconds(end - start).count()
              << "\nthreads_query_retained=" << team_sizes(2) << "\nskyline_n_retained=" << warm.size() << '\n';
#else
    if (args.limit) deadline.finish(Clock::now());
    std::cout << "skyline_n_retained=" << warm.size() << '\n';
#endif
    report(warm, true);
    if (!args.warm_output.empty()) write(args.warm_output, warm);
  }
}

template<template<int, class> class Algorithm, int D = 1, class T>
void dispatch(const Arguments &args, Input<T> &input, Clock::time_point cold, Clock::time_point loaded) {
  if (input.width() == D || !input.width()) {
    Algorithm<D, T> algorithm;
    measure(args, input, cold, loaded, algorithm,
            [&](const Dataset<T> &data) { algorithm.build(data.data(), data.size()); },
            [](const auto &ids, bool retained) {
#ifndef SKYRAY_TIMING
              if (retained) std::cout << "dt_retained=" << ids.DT << '\n';
              else std::cout << "dt_first=" << ids.DT << "\nSkyline: " << ids.size() << '\n';
#endif
            }, true);
    return;
  }
  if constexpr (D < 32) return dispatch<Algorithm, D + 1>(args, input, cold, loaded);
  throw Unsupported("Supported fixed dimensions are 1 through 32");
}

template<template<class> class Algorithm>
struct Driver;

template<class Run>
int run(Run execute) {
  try {
    execute();
    return 0;
  } catch (const Unsupported &error) {
    std::cerr << "status=UNSUPPORTED\n" << error.what() << '\n';
    return 2;
  } catch (const std::bad_alloc &error) {
    std::cerr << "status=OOM\n" << error.what() << '\n';
    return 80;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

template<class T, template<int, class> class Algorithm>
void fixed(Arguments &args) {
  const auto cold = Clock::now();
  Input<T> input(args);
  const auto loaded = Clock::now();
  initialize(args);
  dispatch<Algorithm>(args, input, cold, loaded);
}
} // namespace skyline_bench

template<template<int, class> class Algorithm>
int bench(int argc, char **argv, const char *name = nullptr, const char *policy = "retained_index") {
  return skyline_bench::run([&] {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      skyline_bench::help(name ? name : argv[0]);
      std::cout << "  Default binary32, --double selects binary64. Dimensions 1 through 32.\n";
      return;
    }
    skyline_bench::Arguments args;
    args.algorithm = args.variant = name ? name : std::filesystem::path(argv[0]).stem().string();
    args.policy = policy;
    skyline_bench::parse(args, argc, argv);
    if (args.use_double) skyline_bench::fixed<double, Algorithm>(args);
    else skyline_bench::fixed<float, Algorithm>(args);
  });
}

template<template<class> class Algorithm>
int bench(int argc, char **argv) {
  return skyline_bench::run([&] { skyline_bench::Driver<Algorithm>::execute(argc, argv); });
}

template<class Algorithm, class T = double>
int bench(int argc, char **argv, const char *name = nullptr, const char *policy = "repeated_computation",
          bool skycell = false, bool native_integer = false) {
  return skyline_bench::run([&] {
    const char *precision = native_integer ? "int16" : std::is_same_v<T, float> ? "binary32" : "binary64";
    if (argc == 2 && std::string(argv[1]) == "--help") {
      skyline_bench::help(name ? name : argv[0], std::is_same_v<T, double>, native_integer);
      std::cout << "  Native coordinates: " << precision << '\n';
      if (native_integer) std::cout << "  Integer values in [0,32767]. Default CSV parser: binary64.\n";
      if (skycell) std::cout << "  --rho N selects depth 1 through 7 (default 7).\n";
      return;
    }
    skyline_bench::Arguments args;
    args.algorithm = args.variant = name ? name : std::filesystem::path(argv[0]).stem().string();
    args.policy = policy;
    args.coordinate_type = precision;
    skyline_bench::parse(args, argc, argv, skycell);
    const auto cold = skyline_bench::Clock::now();
    skyline_bench::Input<T> input(args);
    const auto loaded = skyline_bench::Clock::now();
    skyline_bench::initialize(args);
    Algorithm algorithm;
    skyline_bench::measure(args, input, cold, loaded, algorithm,
                           [&](Dataset<T> &data) { algorithm.build(data, args); },
                           [&](const Indices<> &, bool retained) { algorithm.report(retained); }, true);
  });
}
