CXX ?= c++
CXXFLAGS ?= -O3 -DNDEBUG
include ../../src/outputs.mk
sources := bench.cpp BSkyTreeS.cpp SkyTreeUtil.cpp Common.cpp BSkyTreeP.cpp PivotSelection.cpp
targets := bskytree-s bskytree-p
.PHONY: all $(targets) clean
all: $(targets)
$(targets): %: $(BIN)/%
$(BIN)/bskytree-s: CPPFLAGS += -DBSKYTREE_SERIAL_SCAN
$(addprefix $(BIN)/,$(targets)): $(sources) $(wildcard *.h ../../include/*.h)
	@mkdir -p "$(@D)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -I../../include -I. $(sources) $(LDFLAGS) -o "$@"
clean:
	$(RM) $(addprefix $(BIN)/,$(targets))
