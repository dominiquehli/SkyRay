CXX ?= c++
CUDA_HOME ?= /usr/local/cuda
CUDAHOSTCXX ?= $(CXX)
NVCC ?= $(CUDA_HOME)/bin/nvcc
CUDA_LIBDIR ?= $(CUDA_HOME)/lib64
OPTIX_INCLUDE ?= $(OPTIX_ROOT)/include
CUDA_ARCH ?= 89
SKYRAY_COMPUTE ?= 75
BUILD ?= $(skyline_root)/build/SkyRay
include outputs.mk
CXXFLAGS ?= -O3 -DNDEBUG
HOST_FLAGS ?= -march=native -ffp-contract=off
NVCCFLAGS ?= -O3 -DNDEBUG
LDLIBS ?= -lcudart -lcuda -ldl
inc := -I. -Iskyray -I../include -I$(BUILD) -I$(CUDA_HOME)/include -I$(OPTIX_INCLUDE)
cpp := index skyray/encoding skyray/rt skyray/sample skyray/resident skyray/runtime skyray/fusion skyray/aggregate skyray/prune skyray/blocks_check
cu := skyray/device skyray/rank skyray/fusion_device skyray/aggregate_device skyray/prune_device skyray/blocks
# Keep object paths separate from the skyray executable when BIN equals BUILD.
object_dir := $(BUILD)/obj
objects := $(addprefix $(object_dir)/,$(addsuffix .o,$(cpp) $(cu)))
headers := $(wildcard skyray/*.h)
.PHONY: all skyray skyray-lib clean
all: skyray
skyray: $(BIN)/skyray
skyray-lib: $(BUILD)/libskyray-lib.a
$(BUILD)/libskyray-lib.a: $(objects)
	$(AR) rcs $@ $^
$(BIN)/skyray: $(object_dir)/skyray.o $(BUILD)/libskyray-lib.a
	@mkdir -p $(@D)
	$(CXX) $(LDFLAGS) $^ -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) $(LDLIBS) -o $@
$(object_dir)/%.o: %.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(HOST_FLAGS) -std=c++17 $(inc) -MMD -MP -c $< -o $@
$(object_dir)/%.o: %.cu
	@mkdir -p $(@D)
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -std=c++17 -ccbin=$(CUDAHOSTCXX) -arch=sm_$(CUDA_ARCH) $(inc) -MMD -MP -c $< -o $@
$(BIN)/skyray-embed: tools/embed_ptx.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -std=c++17 $< -o $@
$(BUILD)/strict.ptx: skyray/sample_trace.cu skyray/occlusion.cu
$(BUILD)/fusion.ptx $(BUILD)/fusion_iqr.ptx: skyray/fusion_trace.cu
$(BUILD)/fusion_iqr.ptx: private shader_flags := -DSKYRAY_IQR
$(BUILD)/aggregate.ptx: skyray/aggregate_trace.cu
$(BUILD)/%.ptx: $(headers)
	@mkdir -p $(@D)
	$(NVCC) --ptx --std=c++17 --ftz=false -ccbin=$(CUDAHOSTCXX) -arch=compute_$(SKYRAY_COMPUTE) -I$(OPTIX_INCLUDE) $(shader_flags) $(firstword $(filter %.cu,$^)) -o $@
$(BUILD)/%_ptx.h: $(BUILD)/%.ptx $(BIN)/skyray-embed
	$(BIN)/skyray-embed $< $@ $*_ptx
$(object_dir)/skyray/rt.o: $(BUILD)/strict_ptx.h
$(object_dir)/skyray/runtime.o: $(BUILD)/fusion_ptx.h $(BUILD)/fusion_iqr_ptx.h $(BUILD)/aggregate_ptx.h
-include $(objects:.o=.d) $(object_dir)/skyray.d
clean:
	$(RM) $(objects) $(objects:.o=.d) $(object_dir)/skyray.o $(object_dir)/skyray.d $(BIN)/skyray $(BIN)/skyray-embed $(BUILD)/libskyray-lib.a $(BUILD)/*.ptx $(BUILD)/*_ptx.h
