#include <cuda.h>
#include <cuda_runtime.h>
#include "fusion_ptx.h"
#include "fusion_iqr_ptx.h"
#include "aggregate_ptx.h"
#include <string_view>
#include <optix_stack_size.h>
#include <optix_stubs.h>
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include "runtime.h"

namespace fusion {
namespace {
void checked(OptixResult result, const char *name) {
  if (result != OPTIX_SUCCESS) throw std::runtime_error(std::string(name) + ": " + optixGetErrorName(result));
}
#define FUSION_OPTIX(call) checked((call), #call)
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record {
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};
void log_message(unsigned level, const char *tag, const char *message, void *) {
  std::cerr << "OptiX[" << level << "][" << tag << "] " << message << '\n';
}

// Overlapping indices on this thread can use one OptiX context. Keep pipelines,
// streams and launch parameters private, and release the context with the last index.
std::shared_ptr<OptixDeviceContext_t> device_context() {
  static thread_local CUcontext owner{};
  static thread_local std::weak_ptr<OptixDeviceContext_t> previous;
  CUcontext current{};
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
    throw std::runtime_error("No current CUDA context for OptiX");
  if (current == owner) {
    if (auto context = previous.lock()) return context;
  }
  FUSION_OPTIX(optixInit());
  OptixDeviceContextOptions options{};
  options.logCallbackFunction = log_message;
  options.logCallbackLevel = 2;
  OptixDeviceContext handle{};
  FUSION_OPTIX(optixDeviceContextCreate(current, &options, &handle));
  std::shared_ptr<OptixDeviceContext_t> context(handle, optixDeviceContextDestroy);
  owner = current;
  previous = context;
  return context;
}
} // namespace
void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
void Buffer::resize(size_t bytes) {
  if (bytes == bytes_) return;
  clear();
  if (!bytes) return;
  check(cudaMalloc(&data_, bytes));
  bytes_ = bytes;
#ifndef SKYRAY_TIMING
  ledger_.live += bytes;
  ledger_.peak = std::max(ledger_.peak, ledger_.live);
#endif
}
void Buffer::clear() {
  if (data_ && !borrowed_) cudaFree(data_);
#ifndef SKYRAY_TIMING
  if (!borrowed_) ledger_.live -= bytes_;
#endif
  borrowed_ = false;
  data_ = nullptr;
  bytes_ = 0;
}

Runtime::~Runtime() {
  if (stream) cudaStreamSynchronize(stream);
  if (pipeline_) optixPipelineDestroy(pipeline_);
  for (auto group : groups_) {
    if (group) optixProgramGroupDestroy(group);
  }
  if (module_) optixModuleDestroy(module_);
  if (stop_) cudaEventDestroy(stop_);
  if (start_) cudaEventDestroy(start_);
  if (stream) cudaStreamDestroy(stream);
}

void Runtime::init(Program program) {
  check(cudaFree(nullptr));
  check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
#ifndef SKYRAY_TIMING
  check(cudaEventCreate(&start_));
  check(cudaEventCreate(&stop_));
#endif
  context_ = device_context();
  // Load exactly one module. The default pipeline has no IQR program groups.
  std::string_view ptx = fusion_ptx;
  if (program == Program::FusionIQR) ptx = fusion_iqr_ptx;
  if (program == Program::Aggregate) ptx = aggregate_ptx;
  OptixModuleCompileOptions mo{};
  OptixPipelineCompileOptions po{};
  po.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
  po.numPayloadValues = 1;
  po.numAttributeValues = 2;
  po.pipelineLaunchParamsVariableName = "params";
  po.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
  FUSION_OPTIX(optixModuleCreate(context_.get(), &mo, &po, ptx.data(), ptx.size(), nullptr, nullptr, &module_));
  std::array<OptixProgramGroupDesc, 5> desc{};
  desc[0].kind = desc[4].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  desc[0].raygen.module = desc[4].raygen.module = module_;
  desc[0].raygen.entryFunctionName = "__raygen__fusion";
  desc[4].raygen.entryFunctionName = "__raygen__counts";
  desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  desc[1].miss.module = module_;
  desc[1].miss.entryFunctionName = "__miss__fusion";
  desc[2].kind = desc[3].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  desc[2].hitgroup.moduleAH = desc[3].hitgroup.moduleAH = module_;
  desc[2].hitgroup.entryFunctionNameAH = "__anyhit__verify";
  desc[3].hitgroup.entryFunctionNameAH = "__anyhit__counts";
  OptixProgramGroupOptions go{};
  FUSION_OPTIX(optixProgramGroupCreate(context_.get(), desc.data(), desc.size(), &go, nullptr, nullptr, groups_));
  OptixPipelineLinkOptions link{};
  link.maxTraceDepth = 1;
  FUSION_OPTIX(optixPipelineCreate(context_.get(), &po, &link, groups_, 5, nullptr, nullptr, &pipeline_));
  OptixStackSizes stack{};
  for (auto g : groups_) {
    FUSION_OPTIX(optixUtilAccumulateStackSizes(g, &stack, pipeline_));
  }
  unsigned traversal, state, continuation;
  FUSION_OPTIX(optixUtilComputeStackSizes(&stack, 1, 0, 0, &traversal, &state, &continuation));
  FUSION_OPTIX(optixPipelineSetStackSize(pipeline_, traversal, state, continuation, 1));
  Record records[5]{};
  for (int i = 0; i < 5; ++i)
    FUSION_OPTIX(optixSbtRecordPackHeader(groups_[i], &records[i]));
  sbt_.resize(sizeof(records));
  params_.resize(sizeof(Launch));
  check(cudaMemcpyAsync(sbt_.as<void>(), records, sizeof(records), cudaMemcpyHostToDevice, stream));
  check(cudaStreamSynchronize(stream));
  table_.missRecordBase = sbt_.address() + sizeof(Record);
  table_.missRecordCount = table_.hitgroupRecordCount = 1;
  table_.missRecordStrideInBytes = table_.hitgroupRecordStrideInBytes = sizeof(Record);
}

Runtime::StageResult Runtime::build(const Buffer &vertices, Buffer &gas, OptixTraversableHandle &handle,
                                    Buffer *workspace, bool fast_build) {
  OptixBuildInput input{};
  input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
  auto &triangles = input.triangleArray;
  const CUdeviceptr address = vertices.address();
  const unsigned flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
  triangles.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
  triangles.vertexStrideInBytes = sizeof(skyray::Vertex);
  triangles.numVertices = static_cast<unsigned>(vertices.size() / sizeof(skyray::Vertex));
  triangles.vertexBuffers = &address;
  triangles.flags = &flags;
  triangles.numSbtRecords = 1;
  OptixAccelBuildOptions build{};
  build.buildFlags = fast_build ? OPTIX_BUILD_FLAG_PREFER_FAST_BUILD : OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
  build.operation = OPTIX_BUILD_OPERATION_BUILD;
  OptixAccelBufferSizes sizes{};
  FUSION_OPTIX(optixAccelComputeMemoryUsage(context_.get(), &build, &input, 1, &sizes));
  // Build and selection share one ordered stream. Never shrink the query workspace.
  Buffer local(memory);
  auto &scratch = workspace ? *workspace : local;
  scratch.reserve(sizes.tempSizeInBytes);
  gas.resize(sizes.outputSizeInBytes);
  return measure([&] {
    FUSION_OPTIX(optixAccelBuild(context_.get(), stream, &build, &input, 1, scratch.address(), scratch.size(), gas.address(),
                                 gas.size(), &handle, nullptr, 0));
  });
}

#ifdef SKYRAY_TIMING
void Runtime::trace(const Launch &p, Id count, double *feedback) {
  // The caller owns p through readback or the next feedback boundary.
  table_.raygenRecord = sbt_.address();
  table_.hitgroupRecordBase = sbt_.address() + 2 * sizeof(Record);
  check(cudaMemcpyAsync(params_.as<void>(), &p, sizeof(p), cudaMemcpyHostToDevice, stream));
  auto launch = [&] {
    FUSION_OPTIX(optixLaunch(pipeline_, stream, params_.address(), sizeof(p), &table_, count, 1, 1));
  };
  if (!feedback) {
    launch();
    return;
  }
  // Only a non-final point batch needs the measured traversal to size its successor.
  if (!start_) check(cudaEventCreate(&start_));
  if (!stop_) check(cudaEventCreate(&stop_));
  *feedback = timed_(launch);
}
#else
double Runtime::trace(const Launch &p, Id count, double &time_param) {
  table_.raygenRecord = sbt_.address() + (p.counts ? 4 : 0) * sizeof(Record);
  table_.hitgroupRecordBase = sbt_.address() + (p.counts ? 3 : 2) * sizeof(Record);
  time_param +=
      measure([&] { check(cudaMemcpyAsync(params_.as<void>(), &p, sizeof(p), cudaMemcpyHostToDevice, stream)); });
  return measure(
      [&] { FUSION_OPTIX(optixLaunch(pipeline_, stream, params_.address(), sizeof(p), &table_, count, 1, 1)); });
}
#endif
} // namespace fusion
