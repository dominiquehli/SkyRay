CXX ?= c++
CXXFLAGS ?= -O3 -DNDEBUG
include ../../src/outputs.mk
.PHONY: all synthdata clean
all: synthdata
synthdata: $(BIN)/synthdata
$(BIN)/synthdata: synthdata.cpp synthdata.h
	@mkdir -p "$(@D)"
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -fno-fast-math -ffp-contract=off $< $(LDFLAGS) -o "$@"
clean:
	$(RM) "$(BIN)/synthdata"
