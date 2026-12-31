CXX ?= c++
include ../../src/outputs.mk
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDAHOSTCXX ?= $(CXX)
CUDA_ARCH ?= 89
NVCCFLAGS ?= -O3 -DNDEBUG
SKYALIGN_ASSERTIONS ?= 0
ifeq ($(SKYALIGN_ASSERTIONS),1)
  override CPPFLAGS += -D_GLIBCXX_ASSERTIONS
endif
.PHONY: all skyalign skyalign-improved
all: skyalign skyalign-improved
align := src/utilities
skyalign: $(BIN)/skyalign
$(BIN)/skyalign: bench.cpp $(align)/kernels.cu $(align)/gpu_utilities.cpp \
  src/sdsc/skyAlign.cuh stages.h $(wildcard $(align)/*.h $(align)/*.cuh ../../include/*.h)
	@mkdir -p "$(@D)"
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -std=c++17 -ccbin=$(CUDAHOSTCXX) -arch=sm_$(CUDA_ARCH) -rdc=true \
	  -I../../include -Isrc -x cu $< $(align)/kernels.cu $(align)/gpu_utilities.cpp $(LDFLAGS) -o "$@"

improved := improved/src/utilities
skyalign-improved: $(BIN)/skyalign-improved
$(BIN)/skyalign-improved: improved/bench.cpp $(improved)/kernels.cu $(improved)/gpu_utilities.cpp \
  improved/src/sdsc/skyAlign.cuh stages.h $(wildcard $(improved)/*.h $(improved)/*.cuh ../../include/*.h)
	@mkdir -p "$(@D)"
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -std=c++17 -ccbin=$(CUDAHOSTCXX) -arch=sm_$(CUDA_ARCH) -rdc=true \
	  -I../../include -Iimproved/src -x cu $< $(improved)/kernels.cu $(improved)/gpu_utilities.cpp $(LDFLAGS) -o "$@"
