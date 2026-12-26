CXX ?= c++
CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDAHOSTCXX ?= $(CXX)
CUDA_ARCH ?= 89
NVCCFLAGS ?= -O3 -DNDEBUG
HOST_FLAGS ?= -Xcompiler=-march=native -Xcompiler=-ffp-contract=off
include ../../src/outputs.mk
targets := skycell
sources := main.cpp bench.cpp DataSet3.cpp ParallelShrink.cu Timer.cpp
.PHONY: all $(targets) clean
all: $(targets)
$(targets): %: $(BIN)/%
$(addprefix $(BIN)/,$(targets)): $(sources) $(wildcard *.h *.cuh ../../include/*.h) ../../workloads/experiments/validation/reference3d.h
	@mkdir -p "$(@D)"
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -ccbin=$(CUDAHOSTCXX) -arch=sm_$(CUDA_ARCH) -std=c++17 \
	  --extended-lambda $(HOST_FLAGS) -I. -I../../include -x cu $(sources) $(LDFLAGS) -o "$@"
clean:
	$(RM) $(addprefix $(BIN)/,$(targets))
