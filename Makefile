BUILD ?= $(skyline_root)/build/SkyRay
include src/outputs.mk
.DEFAULT_GOAL := all

.PHONY: all skyray skyray-lib synthdata clean
all: skyray synthdata
skyray skyray-lib:
	$(MAKE) -C src BIN="$(abspath $(BIN))" BUILD="$(abspath $(BUILD))" $@
synthdata:
	$(MAKE) -C workloads/syndata BIN="$(abspath $(BIN))" synthdata
clean:
	$(MAKE) -C src BIN="$(abspath $(BIN))" BUILD="$(abspath $(BUILD))" clean
	$(MAKE) -C workloads/syndata BIN="$(abspath $(BIN))" clean

.PHONY: references SDI BSkyTree SkyBench SkyCube SkyCell reproduce-quick reproduce-full figures
references: SDI BSkyTree SkyBench SkyCube SkyCell
SDI BSkyTree SkyBench SkyCube SkyCell:
	$(MAKE) -C references/$@ BIN="$(abspath $(BIN))" BUILD="$(abspath $(BUILD))/references" $(if $(filter SkyBench,$@),skybench-matrix,all)

reproduce-quick reproduce-full:
	$(MAKE) SKYRAY_PROFILE=timing all references oracle
	$(if $(filter reproduce-full,$@),$(MAKE) SKYRAY_PROFILE=diagnostic skyray)
	python3 -B workloads/experiments/benchmark.py --$(patsubst reproduce-%,%,$@)
figures:
	python3 workloads/experiments/redraw.py "$(or $(OUT),results)"

export CUDA_ARCH ?= 89
export CUDA_HOME ?= /usr/local/cuda

.PHONY: oracle
oracle: $(BIN)/skyline-oracle
$(BIN)/skyline-oracle: workloads/experiments/validation/oracle.cpp workloads/experiments/validation/trial.h include/dataset.h
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -O3 -DNDEBUG -std=c++17 -fno-fast-math -ffp-contract=off -fopenmp -Iinclude $< $(LDFLAGS) -o $@
