CXX ?= c++
include ../../src/outputs.mk
CXXFLAGS ?= -O3 -DNDEBUG
SDI_ARCH_FLAGS ?= -march=native
OMPFLAGS ?= -fopenmp
include ../bench/teams.mk
names := sdi sdi-omp sdi-subset sdi-subset-omp
.PHONY: all $(names) clean
all: $(names)
$(names): %: $(BIN)/%
$(BIN)/%: $(wildcard *.h sdix/*.h ../../include/*.h)
	@mkdir -p "$(BIN)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(SDI_ARCH_FLAGS) -ffp-contract=off $(if $(findstring -omp,$*),$(OMPFLAGS) $(teams_flags) $(teams_source)) -I. -I../../include $(subst -,_,$*).cpp $(LDFLAGS) -o "$@"
$(BIN)/sdi-omp $(BIN)/sdi-subset-omp: $(teams_source)
$(foreach name,$(names),$(eval $(BIN)/$(name): $(subst -,_,$(name)).cpp))
clean:
	$(RM) $(addprefix $(BIN)/,$(names) $(addsuffix -regression,$(names)))

.PHONY: test
test: $(addprefix $(BIN)/,$(addsuffix -regression,$(names)))
	@set -e; for t in $^; do "$$t"; done
$(BIN)/%-regression: tests/regression.cpp $(wildcard tests/*.h *.h sdix/*.h ../../include/*.h)
	@mkdir -p "$(@D)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(SDI_ARCH_FLAGS) -ffp-contract=off $(if $(findstring -omp,$*),$(OMPFLAGS) -DBENCH_OMP) $(if $(findstring subset,$*),-DBENCH_SUBSET) -I. -I../../include $< $(LDFLAGS) -o "$@"
