CXX ?= c++
CXXFLAGS ?= -O3 -DNDEBUG
OMPFLAGS ?= -fopenmp
SKYBENCH_DIMS ?= 3
SKYBENCH_WIDTHS ?= 3 4 6 8 12 16 24
SKYBENCH_ARCH_FLAGS ?= -march=native
skybench_targets := hybrid q-flow pskyline pbskytree
.PHONY: $(skybench_targets) skybench-matrix
ifeq ($(words $(MAKEFILE_LIST)),1)
.PHONY: all
all: $(skybench_targets)
endif

sb_dir := $(dir $(lastword $(MAKEFILE_LIST)))
include $(sb_dir)../../src/outputs.mk
include $(sb_dir)../bench/teams.mk
sb := $(sb_dir)src
sb_sources := hybrid/hybrid.cpp qflow/qflow.cpp pskyline/pskyline.cpp bskytree/parallel_bskytree.cpp \
  bskytree/node.cpp common/common.cpp common/skyline_i.cpp util/timing.cpp
sb_flags := -std=c++17 $(SKYBENCH_ARCH_FLAGS) -ffp-contract=off $(OMPFLAGS) -I$(sb_dir)../../include -I$(sb) \
  -DCOUNT_DT=0 -DPROFILER=0

$(skybench_targets): %: $(BIN)/%-$(SKYBENCH_DIMS)
	@cp "$<" "$(BIN)/$@"

define skybench_width
sb_objects_$(1) := $(addprefix $(BUILD)/SkyBench/$(1)/,$(sb_sources:.cpp=.o))
$(BUILD)/SkyBench/$(1)/%.o: $(sb)/%.cpp
	@mkdir -p "$$(@D)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(sb_flags) -DNUM_DIMS=$(1) -MMD -MP -c $$< -o $$@
-include $$(sb_objects_$(1):.o=.d)
$(BIN)/hybrid-$(1): solver := Hybrid
$(BIN)/q-flow-$(1): solver := QFlow
$(BIN)/pskyline-$(1): solver := PSkyline
$(BIN)/pbskytree-$(1): solver := ParallelBSkyTree
.PHONY: $(addsuffix -$(1),$(skybench_targets))
$(addsuffix -$(1),$(skybench_targets)): %: $(BIN)/%
skybench-matrix: $(addsuffix -$(1),$(skybench_targets))
$(addprefix $(BIN)/,$(addsuffix -$(1),$(skybench_targets))): $(sb_dir)bench.cpp $$(sb_objects_$(1)) $(teams_source) $(wildcard $(sb_dir)../../include/*.h $(sb)/*/*.h)
	@mkdir -p "$$(@D)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(sb_flags) -DNUM_DIMS=$(1) -DSKYBENCH_SOLVER=$$(solver) $(teams_flags) $$< $(teams_source) $$(sb_objects_$(1)) $(LDFLAGS) -o "$$@"
endef
$(foreach width,$(sort $(SKYBENCH_WIDTHS) $(SKYBENCH_DIMS)),$(eval $(call skybench_width,$(width))))
