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

.PHONY: references SDI BSkyTree SkyBench SkyCube SkyCell reproduce-quick reproduce-full reproduce-external figures
references: SDI BSkyTree SkyBench SkyCube SkyCell
SDI BSkyTree SkyBench SkyCube SkyCell:
	$(MAKE) -C references/$@ BIN="$(abspath $(BIN))" BUILD="$(abspath $(BUILD))/references" $(if $(filter SkyBench,$@),skybench-matrix,all)

reproduce-quick reproduce-full reproduce-external:
	$(MAKE) SKYRAY_PROFILE=timing all references oracle
	$(if $(filter reproduce-full reproduce-external,$@),$(MAKE) SKYRAY_PROFILE=diagnostic skyray)
	python3 -B workloads/experiments/benchmark.py --$(patsubst reproduce-%,%,$@) $(if $(DATA_DIR),--data-dir "$(DATA_DIR)") $(if $(REFERENCE_DIR),--reference-dir "$(REFERENCE_DIR)") $(if $(OUT),--out "$(OUT)")
MEASUREMENTS ?= workloads/measurements
PROFILE_ROOT ?= build/profiles-make
RESULT_ROOT ?= $(or $(OUT),results)
FINAL_CSV ?= $(RESULT_ROOT)/SkyRay_RUNS_FINAL.csv

.PHONY: replay reproduce-final
replay:
	python3 -B workloads/experiments/reproduce.py --replay "$(MEASUREMENTS)" "$(FINAL_CSV)"
reproduce-final:
	@test -n "$(DATA_ROOT)" || { echo 'Set DATA_ROOT to the prepared input root'; exit 2; }
	python3 -B workloads/experiments/reproduce.py --collect "$(DATA_ROOT)" "$(PROFILE_ROOT)" "$(RESULT_ROOT)"
figures:
	@if test -f "$(FINAL_CSV)"; then \
	  python3 -B workloads/experiments/redraw.py --final "$(FINAL_CSV)" "$(RESULT_ROOT)/combined"; \
	else \
	  python3 -B workloads/experiments/redraw.py "$(RESULT_ROOT)"; \
	fi

export CUDA_ARCH ?= 89
export CUDA_HOME ?= /usr/local/cuda

.PHONY: oracle
oracle: $(BIN)/skyline-oracle
$(BIN)/skyline-oracle: workloads/validation/oracle.cpp workloads/validation/trial.h include/dataset.h
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -O3 -DNDEBUG -std=c++17 -fno-fast-math -ffp-contract=off -fopenmp -Iinclude $< $(LDFLAGS) -o $@
