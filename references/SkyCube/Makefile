CXX ?= c++
include ../../src/outputs.mk
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDAHOSTCXX ?= $(CXX)
CUDA_ARCH ?= 89
NVCCFLAGS ?= -O3 -DNDEBUG
.PHONY: all skyalign
all: skyalign
align := src/utilities
skyalign: $(BIN)/skyalign
$(BIN)/skyalign: bench.cpp $(align)/kernels.cu $(align)/gpu_utilities.cpp \
  src/sdsc/skyAlign.cuh stages.h $(wildcard $(align)/*.h $(align)/*.cuh ../../include/*.h)
	@mkdir -p "$(@D)"
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -std=c++17 -ccbin=$(CUDAHOSTCXX) -arch=sm_$(CUDA_ARCH) -rdc=true \
	  -I../../include -Isrc -x cu $< $(align)/kernels.cu $(align)/gpu_utilities.cpp $(LDFLAGS) -o "$@"
