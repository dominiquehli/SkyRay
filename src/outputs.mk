# Resolve defaults from this file for both root and standalone builds.
skyline_root := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
BIN ?= $(skyline_root)/bin
BUILD ?= $(skyline_root)/build
source_paths := $(skyline_root)/src $(skyline_root)/src/% $(skyline_root)/include $(skyline_root)/include/%
ifneq ($(filter $(source_paths),$(abspath $(BUILD) $(BIN))),)
$(error Place BUILD and BIN outside the Skyline source directories)
endif

SKYRAY_PROFILE ?= default
ifeq ($(SKYRAY_PROFILE),timing)
  override CPPFLAGS += -DSKYRAY_TIMING
  override SKYLINE_GOMP := 0
else ifeq ($(SKYRAY_PROFILE),diagnostic)
  override CPPFLAGS += -DSKYRAY_DIAGNOSTIC
else ifneq ($(SKYRAY_PROFILE),default)
  $(error Unknown SKYRAY_PROFILE)
endif
ifneq ($(SKYRAY_PROFILE),default)
  ifneq ($(origin BIN),command line)
    BIN := $(skyline_root)/bin/$(SKYRAY_PROFILE)
  endif
  ifneq ($(origin BUILD),command line)
    BUILD := $(skyline_root)/build/$(SKYRAY_PROFILE)
  endif
endif
