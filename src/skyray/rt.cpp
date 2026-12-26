#include <string_view>
#include "strict_ptx.h"
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stack_size.h>
#include <optix_stubs.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include "encoding.h"
#include "launch.h"
#include "rt.h"
#include "observation.h"

#if OPTIX_VERSION < 80000
#error TriangleIndex requires OptiX SDK 8 or later
#endif

namespace skyray {
namespace {

void check(cudaError_t result, const char *call) {
  if (result != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(result));
}

void check(OptixResult result, const char *call) {
  if (result != OPTIX_SUCCESS) throw std::runtime_error(std::string(call) + ": " + optixGetErrorName(result));
}

#define SKYRAY_CHECK(call) check((call), #call)

class Buffer {
public:
  Buffer(size_t &live, DeviceMetrics &metrics) : live_(live), metrics_(metrics) {}
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { clear(); }

  void allocate(size_t bytes) {
    clear();
    if (!bytes) return;
    SKYRAY_CHECK(cudaMalloc(&ptr_, bytes));
    bytes_ = bytes;
#ifndef SKYRAY_TIMING
    live_ += bytes;
    metrics_.bytes_peak_explicit = std::max(metrics_.bytes_peak_explicit, live_);
#endif
  }

  void clear() {
    if (ptr_) cudaFree(ptr_);
    ptr_ = nullptr;
#ifndef SKYRAY_TIMING
    live_ -= bytes_;
#endif
    bytes_ = 0;
  }

  CUdeviceptr address() const { return reinterpret_cast<CUdeviceptr>(ptr_); }
  void *data() const { return ptr_; }

private:
  size_t &live_;
  DeviceMetrics &metrics_;
  void *ptr_ = nullptr;
  size_t bytes_ = 0;
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

void log_message(unsigned int level, const char *tag, const char *message, void *) {
  std::cerr << "OptiX[" << level << "][" << tag << "] " << message << '\n';
}

} // namespace

struct TriangleIndex::State {
  DeviceMetrics metrics;
  size_t live = 0;
  Buffer sbt{live, metrics}, gas{live, metrics}, compacted{live, metrics};
  Buffer rays{live, metrics}, flags{live, metrics}, params{live, metrics};
  cudaStream_t stream = nullptr;
  cudaEvent_t start = nullptr, stop = nullptr;
  OptixDeviceContext context = nullptr;
  OptixModule module = nullptr;
  std::array<OptixProgramGroup, 4> groups{};
  OptixPipeline pipeline = nullptr;
  OptixShaderBindingTable table{};
  OptixTraversableHandle handle = 0;
  unsigned int count = 0;

  ~State() {
    if (stream) cudaStreamSynchronize(stream);
    if (pipeline) optixPipelineDestroy(pipeline);
    for (auto group : groups) {
      if (group) optixProgramGroupDestroy(group);
    }
    if (module) optixModuleDestroy(module);
    if (context) optixDeviceContextDestroy(context);
    if (stop) cudaEventDestroy(stop);
    if (start) cudaEventDestroy(start);
    if (stream) cudaStreamDestroy(stream);
  }

  void sample_memory() {
#ifndef SKYRAY_TIMING
    size_t available, total;
    SKYRAY_CHECK(cudaMemGetInfo(&available, &total));
    metrics.bytes_used_sampled = std::max(metrics.bytes_used_sampled, total - available);
#endif
  }

#ifndef SKYRAY_TIMING
  template<class Operation> double measure(Operation operation) {
    SKYRAY_CHECK(cudaEventRecord(start, stream));
    operation();
    SKYRAY_CHECK(cudaEventRecord(stop, stream));
    SKYRAY_CHECK(cudaEventSynchronize(stop));
    float time_elapsed = 0;
    SKYRAY_CHECK(cudaEventElapsedTime(&time_elapsed, start, stop));
    return time_elapsed;
#else
  template<class Operation> void measure(Operation operation) {
    operation();
#endif
  }

  void init() {
    SKYRAY_CHECK(cudaFree(nullptr));
    SKYRAY_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
#ifndef SKYRAY_TIMING
    SKYRAY_CHECK(cudaEventCreate(&start));
    SKYRAY_CHECK(cudaEventCreate(&stop));
#endif
    SKYRAY_CHECK(optixInit());
    OptixDeviceContextOptions options{};
    options.logCallbackFunction = log_message;
    options.logCallbackLevel = 2;
    SKYRAY_CHECK(optixDeviceContextCreate(nullptr, &options, &context));
    const std::string_view ptx(strict_ptx);
    OptixModuleCompileOptions module_options{};
    OptixPipelineCompileOptions compile{};
    compile.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    compile.numPayloadValues = 1;
    compile.numAttributeValues = 2;
    compile.pipelineLaunchParamsVariableName = "params";
    compile.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    SKYRAY_CHECK(
        optixModuleCreate(context, &module_options, &compile, ptx.data(), ptx.size(), nullptr, nullptr, &module));
    std::array<OptixProgramGroupDesc, 4> desc{};
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen.module = module;
    desc[0].raygen.entryFunctionName = "__raygen__skyline";
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[1].miss.module = module;
    desc[1].miss.entryFunctionName = "__miss__skyline";
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[3].raygen.module = module;
    desc[3].raygen.entryFunctionName = "__raygen__sample";
    OptixProgramGroupOptions group_options{};
    SKYRAY_CHECK(
        optixProgramGroupCreate(context, desc.data(), desc.size(), &group_options, nullptr, nullptr, groups.data()));
    OptixPipelineLinkOptions link{};
    link.maxTraceDepth = 1;
    SKYRAY_CHECK(
        optixPipelineCreate(context, &compile, &link, groups.data(), groups.size(), nullptr, nullptr, &pipeline));
    OptixStackSizes stack{};
    for (auto group : groups) {
      SKYRAY_CHECK(optixUtilAccumulateStackSizes(group, &stack, pipeline));
    }
    unsigned int traversal, state, continuation;
    SKYRAY_CHECK(optixUtilComputeStackSizes(&stack, 1, 0, 0, &traversal, &state, &continuation));
    SKYRAY_CHECK(optixPipelineSetStackSize(pipeline, traversal, state, continuation, 1));
    std::array<Record, 4> records{};
    for (size_t i = 0; i < records.size(); ++i) {
      SKYRAY_CHECK(optixSbtRecordPackHeader(groups[i], &records[i]));
    }
    sbt.allocate(sizeof(records));
    SKYRAY_CHECK(cudaMemcpyAsync(sbt.data(), records.data(), sizeof(records), cudaMemcpyHostToDevice, stream));
    SKYRAY_CHECK(cudaStreamSynchronize(stream));
    table.raygenRecord = sbt.address();
    table.missRecordBase = sbt.address() + sizeof(Record);
    table.hitgroupRecordBase = sbt.address() + 2 * sizeof(Record);
    table.missRecordStrideInBytes = table.hitgroupRecordStrideInBytes = sizeof(Record);
    table.missRecordCount = table.hitgroupRecordCount = 1;
    sample_memory();
  }
};

TriangleIndex::TriangleIndex() : state_(std::make_unique<State>()) {
  state_->init();
}

TriangleIndex::~TriangleIndex() = default;

void TriangleIndex::build(const std::vector<Vertex> &vertices, bool compact) {
  build_(vertices.data(), nullptr, vertices.size(), compact);
}

void TriangleIndex::build_device(const Vertex *vertices, size_t count) {
  if (count && !vertices) throw std::invalid_argument("Missing device vertices");
  build_(nullptr, vertices, count, false);
}

void TriangleIndex::build_(const Vertex *host, const Vertex *device, size_t count, bool compact) {
  auto &s = *state_;
  s.handle = 0;
  s.count = 0;
  s.gas.clear();
  s.compacted.clear();
  s.params.clear();
  s.rays.clear();
  s.flags.clear();
  s.metrics = {};
#ifndef SKYRAY_TIMING
  s.metrics.bytes_peak_explicit = s.live;
#endif
  if (!count) return;
  if (count % 3 || count > 6ul * max_distinct) {
    throw std::invalid_argument("Invalid triangle buffer size");
  }

  Buffer device_vertices(s.live, s.metrics), scratch(s.live, s.metrics), property(s.live, s.metrics);
  CUdeviceptr address = reinterpret_cast<CUdeviceptr>(device);
  if (!device) {
    device_vertices.allocate(count * sizeof(Vertex));
    SKYRAY_RECORD(s.metrics.time_host_device =) s.measure([&] {
      SKYRAY_CHECK(
          cudaMemcpyAsync(device_vertices.data(), host, count * sizeof(Vertex), cudaMemcpyHostToDevice, s.stream));
    });
    address = device_vertices.address();
  }
  const unsigned int flags = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
  OptixBuildInput input{};
  input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
  auto &triangles = input.triangleArray;
  triangles.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
  triangles.vertexStrideInBytes = sizeof(Vertex);
  triangles.numVertices = static_cast<unsigned int>(count);
  triangles.vertexBuffers = &address;
  triangles.flags = &flags;
  triangles.numSbtRecords = 1;
  OptixAccelBuildOptions build{};
  build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
  if (compact) build.buildFlags |= OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
  build.operation = OPTIX_BUILD_OPERATION_BUILD;
  OptixAccelBufferSizes sizes{};
  SKYRAY_CHECK(optixAccelComputeMemoryUsage(s.context, &build, &input, 1, &sizes));
  scratch.allocate(sizes.tempSizeInBytes);
  s.gas.allocate(sizes.outputSizeInBytes);
  OptixAccelEmitDesc emit{};
  if (compact) {
    property.allocate(sizeof(uint64_t));
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = property.address();
  }
  OptixTraversableHandle handle = 0;
  SKYRAY_RECORD(s.metrics.time_bvh =) s.measure([&] {
    SKYRAY_CHECK(optixAccelBuild(s.context, s.stream, &build, &input, 1, scratch.address(), sizes.tempSizeInBytes,
                                 s.gas.address(), sizes.outputSizeInBytes, &handle, compact ? &emit : nullptr,
                                 compact ? 1 : 0));
  });
  s.sample_memory();
  scratch.clear();
  device_vertices.clear();
#ifndef SKYRAY_TIMING
  s.metrics.bytes_build = s.metrics.bytes_gas = sizes.outputSizeInBytes;
#endif
  if (compact) {
    uint64_t bytes = 0;
    // The size readback is a dependency of compaction and belongs to that stage.
    SKYRAY_RECORD(s.metrics.time_compact =) s.measure([&] {
      SKYRAY_CHECK(cudaMemcpyAsync(&bytes, property.data(), sizeof(bytes), cudaMemcpyDeviceToHost, s.stream));
    });
#ifdef SKYRAY_TIMING
    SKYRAY_CHECK(cudaStreamSynchronize(s.stream));
#endif
    if (bytes < sizes.outputSizeInBytes) {
      s.compacted.allocate(bytes);
      OptixTraversableHandle compact_handle = 0;
      SKYRAY_RECORD(s.metrics.time_compact +=) s.measure([&] {
        SKYRAY_CHECK(optixAccelCompact(s.context, s.stream, handle, s.compacted.address(), bytes, &compact_handle));
      });
      s.sample_memory();
      handle = compact_handle;
#ifndef SKYRAY_TIMING
      s.metrics.bytes_gas = bytes;
#endif
      s.gas.clear();
    }
  }
  s.handle = handle;
}

void TriangleIndex::prepare(const std::vector<Ray> &rays) {
  auto &s = *state_;
  s.count = 0;
  s.table.raygenRecord = s.sbt.address();
  if (rays.empty()) return;
  if (!s.handle || rays.size() > max_distinct) throw std::invalid_argument("Invalid query or missing GAS");
  s.rays.allocate(rays.size() * sizeof(Ray));
  s.flags.allocate(rays.size());
  s.params.allocate(sizeof(Launch));
  Launch launch{s.handle, static_cast<const Ray *>(s.rays.data()), static_cast<unsigned char *>(s.flags.data())};
  SKYRAY_RECORD(s.metrics.time_host_device +=) s.measure([&] {
    SKYRAY_CHECK(
        cudaMemcpyAsync(s.rays.data(), rays.data(), rays.size() * sizeof(Ray), cudaMemcpyHostToDevice, s.stream));
    SKYRAY_CHECK(cudaMemcpyAsync(s.params.data(), &launch, sizeof(launch), cudaMemcpyHostToDevice, s.stream));
  });
#ifdef SKYRAY_TIMING
  SKYRAY_CHECK(cudaStreamSynchronize(s.stream));
#endif
  s.sample_memory();
  s.count = static_cast<unsigned int>(rays.size());
}

void TriangleIndex::prepare_resident(const Ray *rays, unsigned int count) {
  auto &s = *state_;
  s.count = 0;
  if (!count) return;
  if (!s.handle || !rays || count > max_distinct) throw std::invalid_argument("Invalid resident ray buffer");
  s.flags.allocate(count);
  s.params.allocate(sizeof(Launch));
  Launch launch{s.handle, rays, static_cast<unsigned char *>(s.flags.data())};
  SKYRAY_RECORD(s.metrics.time_host_device =) s.measure([&] {
    SKYRAY_CHECK(cudaMemcpyAsync(s.params.data(), &launch, sizeof(launch), cudaMemcpyHostToDevice, s.stream));
  });
#ifdef SKYRAY_TIMING
  SKYRAY_CHECK(cudaStreamSynchronize(s.stream));
#endif
  s.table.raygenRecord = s.sbt.address();
  s.count = count;
}

void TriangleIndex::prepare_sample(unsigned int count) {
  auto &s = *state_;
  s.count = 0;
  if (!count) return;
  if (!s.handle) throw std::invalid_argument("Sample GAS required");
  s.rays.allocate(size_t(count) * sizeof(Ray));
  s.flags.allocate(count);
  s.params.allocate(sizeof(Launch));
  Launch launch{s.handle, static_cast<const Ray *>(s.rays.data()), static_cast<unsigned char *>(s.flags.data())};
  SKYRAY_RECORD(s.metrics.time_host_device +=) s.measure([&] {
    SKYRAY_CHECK(cudaMemcpyAsync(s.params.data(), &launch, sizeof(launch), cudaMemcpyHostToDevice, s.stream));
  });
#ifdef SKYRAY_TIMING
  SKYRAY_CHECK(cudaStreamSynchronize(s.stream));
#endif
  s.table.raygenRecord = s.sbt.address() + 3 * sizeof(Record);
  s.count = count;
}

Ray *TriangleIndex::device_rays() const {
  return static_cast<Ray *>(state_->rays.data());
}
const unsigned char *TriangleIndex::device_flags() const {
  return static_cast<const unsigned char *>(state_->flags.data());
}
cudaStream_t TriangleIndex::stream() const {
  return state_->stream;
}
size_t TriangleIndex::bytes_live() const {
  return state_->live;
}

#ifdef SKYRAY_TIMING
void TriangleIndex::query() {
  auto &s = *state_;
  if (!s.count) return;
#else
double TriangleIndex::query() {
  auto &s = *state_;
  if (!s.count) return 0;
#endif
  return s.measure([&] {
    SKYRAY_CHECK(optixLaunch(s.pipeline, s.stream, s.params.address(), sizeof(Launch), &s.table, s.count, 1, 1));
  });
}

std::vector<unsigned char> TriangleIndex::download() {
  auto &s = *state_;
  std::vector<unsigned char> flags(s.count);
  if (!s.count) return flags;
  SKYRAY_RECORD(s.metrics.time_device_host =) s.measure([&] {
    SKYRAY_CHECK(cudaMemcpyAsync(flags.data(), s.flags.data(), flags.size(), cudaMemcpyDeviceToHost, s.stream));
  });
#ifdef SKYRAY_TIMING
  SKYRAY_CHECK(cudaStreamSynchronize(s.stream));
#endif
  s.sample_memory();
  return flags;
}

const DeviceMetrics &TriangleIndex::metrics() const {
  return state_->metrics;
}
int TriangleIndex::sdk_version() {
  return OPTIX_VERSION;
}

} // namespace skyray
