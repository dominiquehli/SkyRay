#include <initializer_list>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include "skyray.h"
#include "bench.h"

namespace {
using skyline_bench::Clock;

struct Arguments : skyline_bench::Arguments {
  skyray::Options options;
  bool sample_specified = false;
  bool bundle_specified = false;
  bool refine_specified = false;
};

Arguments parse_skyray(int argc, char **argv) {
  Arguments args;
  bool high = false;
  args.algorithm = "skyray";
  args.options.cutoff = 64;
  skyline_bench::parse(args, argc, argv, [&](const std::string &key, int &i) {
    if (key == "--iqr") {
      args.options.iqr = true;
      return true;
    }
    if (key == "--check-tiles") {
#ifdef SKYRAY_TIMING
      throw skyline_bench::Unsupported("--check-tiles requires a diagnostic build");
#endif
      high = true;
      args.options.check_tiles = true;
      return true;
    }
    if (key == "--nested" || key == "--ordered") {
      high = true;
      if (key == "--nested") args.options.nested = true;
      else args.options.ordered = true;
      return true;
    }
    if (key == "--refine" || key == "--no-refine") {
      args.refine_specified = true;
      args.options.refine = key == "--refine";
      high = true;
      return true;
    }
    if (key == "--rank") {
      args.options.rank = true;
      return true;
    }
    if (++i == argc) throw std::invalid_argument("Missing value for " + key);
    const std::string value = argv[i];
    if (key == "--method") {
      args.variant = value;
      args.options.method = skyray::parse_method(value);
    } else if (key == "--sample-size") {
      args.sample_specified = true;
      args.options.sample_size = skyline_bench::unsigned_value<unsigned>(value);
    } else if (key == "--bundle") {
      args.bundle_specified = true;
      high = true;
      args.options.bundle = skyline_bench::unsigned_value<unsigned>(value);
    } else if (key == "--projections") {
      high = true;
      args.options.projections = skyline_bench::unsigned_value<unsigned>(value);
    } else if (key == "--prune") {
      high = true;
      using skyray::Prune;
      const std::map<std::string, Prune> modes{{"single", Prune::Single}, {"union", Prune::Union},
          {"fused", Prune::Fused}, {"split", Prune::Split}, {"reduced", Prune::Reduced}};
      if (!modes.count(value)) throw std::invalid_argument("Invalid prune mode");
      args.options.prune = modes.at(value);
    } else if (key == "--sample-size-first") {
      high = true;
      args.options.sample_size_first = skyline_bench::unsigned_value<unsigned>(value);
    } else if (key == "--seed") {
      args.options.seed = skyline_bench::unsigned_value<uint64_t>(value);
    } else if (key == "--cutoff") {
      args.options.cutoff = skyline_bench::unsigned_value<unsigned>(value);
    } else return false;
    return true;
  });
  if (high && args.variant.empty()) {
    args.variant = "sample-selective";
    args.options.method = skyray::Method::SampleSelective;
  }
  if (high && args.variant != "sample-selective") throw std::invalid_argument("Expected sample-selective");
  return args;
}

void configure(Arguments &args, int width) {
  if (args.variant.empty()) {
    args.variant = width == 3 ? "adaptive" : "sample-selective";
    args.options.method = skyray::parse_method(args.variant);
  }
  if (args.options.method == skyray::Method::SampleSelective) {
    if (args.use_double || args.options.rank || args.options.iqr) {
      throw skyline_bench::Unsupported("sample-selective requires float Direct Encoding. "
                                       "For high-dimensional rank, double or IQR use --method selective");
    }
    // Zero explicitly disables sampling or grouping. Resolve only omitted options.
    if (!args.sample_specified) args.options.sample_size = 256;
    if (!args.bundle_specified) args.options.bundle = 16;
    if (!args.refine_specified) args.options.refine = args.options.prune == skyray::Prune::Single;
  }
  const bool sampled = args.variant == "sample" || args.variant == "sample-gpu" ||
                       args.variant == "adaptive" || args.variant == "direct-cuda";
  const bool high_sample = args.variant == "sample-selective" &&
      (args.options.sample_size || (args.options.prune != skyray::Prune::Single && args.options.sample_size_first));
  args.policy = high_sample || (sampled && args.options.sample_size) ? "retained_residual" : "retained_geometry";
  if (uses_projection(args.options.method)) args.options.limit_query = args.limit;
}

bool retained_stage(const std::string &name, skyray::Method method, bool direct) {
  static const std::set<std::string> traversal{
      "time_traversal", "time_verify", "time_clear", "time_param", "time_compact", "time_device_host_count", "time_device_host_ids",
      "time_device_host_flags", "time_extract", "time_widen", "bytes_host_device_query", "bytes_device_host_query",
      "rays_done", "batches"};
  static const std::set<std::string> strict{
      "time_kernel", "time_extract", "time_compact_final", "time_device_host_count_final",
      "time_device_host_ids_final", "bytes_device_host_final", "bytes_device_host_count_final"};
  if (direct || uses_projection(method)) return traversal.count(name);
  if (method == skyray::Method::Basic && (name == "time_device_host" || name == "bytes_device_host_query")) return true;
  return strict.count(name) || name == "bytes_device_host_query";
}

// Keep the native stage fields and expose comparable per-phase totals.
// Only explicitly timed transfers contribute. Nested wall intervals overlap.
void summarize_gpu(const std::map<std::string, double> &stages, bool retained) {
  const char *suffix = retained ? "_retained" : "";
  auto sum = [&](const char *name, std::initializer_list<const char *> keys, bool query) {
    if (retained && !query) return;
    if (stages.count(name)) return;
    double total = 0;
    bool present = false;
    for (const auto *key : keys) {
      auto it = stages.find(key);
      if (it != stages.end()) {
        total += it->second;
        present = true;
      }
    }
    if (present) std::cout << name << suffix << '=' << total << '\n';
  };
  sum("time_host_device_build", {"time_host_device", "time_host_device_raw", "time_host_device_tables",
      "time_host_device_geometry_first", "time_host_device_geometry_residual", "time_host_device_group",
      "time_host_device_params_residual"}, false);
  sum("bytes_host_device_build", {"bytes_host_device_raw", "bytes_host_device_tables", "bytes_host_device_geometry_first",
      "bytes_host_device_geometry_residual", "bytes_host_device_group", "bytes_host_device_params_residual"}, false);
  sum("time_device_host_build", {"time_device_host_count_survivor", "time_device_host_ids_survivor",
      "time_device_host_status_rank"}, false);
  sum("bytes_device_host_build", {"bytes_device_host_survivor", "bytes_device_host_status_rank"}, false);
  sum("time_bvh_total", {"time_bvh_first", "time_bvh"}, false);
  sum("time_geometry_total", {"time_geometry_sample", "time_geometry"}, false);
  sum("time_sort", {"time_rank_sort_x", "time_rank_sort_y", "time_rank_sort_z"}, false);
  sum("time_kernel", {"time_traversal"}, true);
  sum("time_compact", {"time_compact_final"}, true);
  sum("time_host_device_query", {"time_param"}, true);
  sum("time_device_host_query", {"time_device_host", "time_device_host_flags", "time_device_host_count",
      "time_device_host_ids", "time_device_host_count_final", "time_device_host_ids_final"}, true);
  sum("bytes_device_host_query", {"bytes_device_host_final"}, true);
  sum("time_extract", {"time_widen"}, true);
}

template<class T>
void run_skyray(Arguments &args) {
  const auto cold = Clock::now();
  skyline_bench::Input<T> input(args);
  const int width = input.width() ? input.width() : uses_projection(args.options.method) ? 4 : 3;
  configure(args, width);
  if (width > 1024 && (args.variant == "aggregate" || args.variant == "aggregate-bounded"))
    throw skyline_bench::Unsupported("Aggregate supports at most 1024 dimensions");
  if (width < 3 || ((width == 3) == uses_projection(args.options.method))) {
    throw skyline_bench::Unsupported(
        "For 3D choose a 3D method. For D>=4 use --method fixed, selective, sample-selective, aggregate or aggregate-bounded");
  }
  const auto loaded = Clock::now();
  skyline_bench::initialize(args);
  skyray::SkyRay<T> algorithm(args.options);
  auto report = [&](const Indices<> &, bool retained) {
#ifndef SKYRAY_TIMING
    summarize_gpu(algorithm.metrics(), retained);
    if (retained) {
      for (const auto &stage : algorithm.metrics()) {
        if (retained_stage(stage.first, args.options.method, !args.use_double && !args.options.rank))
          std::cout << stage.first << "_retained=" << stage.second << '\n';
      }
      return;
    }
#else
    if (retained) return;
#endif
    const bool aggregate = args.options.method == skyray::Method::Aggregate || args.options.method == skyray::Method::AggregateBounded;
    std::cout << "encoding=" << (aggregate ? "integer-aggregate" : (args.use_double || args.options.rank) ? "rank" : "direct") << '\n';
    if (args.options.iqr) std::cout << "iqr=1\n";
    if (args.variant == "sample-selective") {
      std::cout << "projection_cap=" << args.options.projections << '\n';
      if (!algorithm.metrics().count("bundle")) std::cout << "bundle=" << args.options.bundle << '\n';
      if (args.options.refine) std::cout << "refine=1\n";
      const char *names[] = {"single", "union", "fused", "split", "reduced"};
      std::cout << "prune=" << names[static_cast<int>(args.options.prune)] << "\nnested=" << args.options.nested
                << "\nordered=" << args.options.ordered << "\nsample_seed_nested=" << args.options.seed_nested << '\n';
    }
    if (args.options.iqr || args.variant == "sample-selective" || args.variant == "sample" || args.variant == "sample-gpu" || args.variant == "adaptive" || args.variant == "direct-cuda") {
      std::cout << "sample_size=" << args.options.sample_size << "\nsample_seed=" << args.options.seed << '\n';
      if (args.variant == "adaptive") std::cout << "cutoff=" << args.options.cutoff << '\n';
    }
#ifndef SKYRAY_TIMING
    const auto &input = algorithm.input_metrics();
    std::cout << "time_input_prepare=" << input.time_prepare << "\ntime_input_conversion=" << input.time_conversion
              << "\nbytes_input_conversion=" << input.bytes_conversion << '\n';
#endif
    for (const auto &stage : algorithm.metrics()) {
      if (stage.first == "tiles_checked")
        std::cout << stage.first << '=' << static_cast<int>(stage.second) << '\n';
      else
        std::cout << stage.first << '=' << stage.second << '\n';
    }
  };
  skyline_bench::measure(args, input, cold, loaded, algorithm,
                         [&](const Dataset<T> &data) { algorithm.build(data.values(), width); }, report);
}
} // namespace

template<>
struct skyline_bench::Driver<skyray::SkyRay> {
  static void execute(int argc, char **argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      skyline_bench::help("skyray");
      std::cout << "  [--rank | --iqr] [--method NAME] [--sample-size N] [--seed N] [--cutoff N]\n"
                   "  --iqr uses sampled quartile bounds for float Direct Encoding.\n"
                   "  [--check-tiles] [--bundle N] [--projections K]\n"
                   "  [--prune single|union|fused|split|reduced] [--nested] [--ordered] [--refine | --no-refine] [--sample-size-first N]\n"
                   "Coordinates: float/direct (default), --rank for float/rank, --double for double/rank; aggregate uses integer keys.\n"
                   "3D: adaptive (default), basic, basic-compact, sample, basic-gpu, sample-gpu, direct-cuda\n"
                   "D>=4: sample-selective (default), fixed, selective, aggregate, aggregate-bounded\n"
                   "Defaults for adaptive: --sample-size 4096 --cutoff 64\n"
                   "Defaults for sample-selective: --sample-size 256 --prune single --bundle 16 --projections 8 --refine\n"
                   "Sample seed: 15485863. Use --bundle 0 for points or --no-refine to disable refinement.\n";
      return;
    }
    auto args = parse_skyray(argc, argv);
    if (args.use_double) run_skyray<double>(args);
    else run_skyray<float>(args);
  }
};

int main(int argc, char **argv) {
  return bench<skyray::SkyRay>(argc, argv);
}
