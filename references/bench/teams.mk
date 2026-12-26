# Use the GNU observer only with the GNU OpenMP ABI and GNU linker.
teams_dir := $(dir $(lastword $(MAKEFILE_LIST)))
SKYLINE_GOMP ?= $(shell $(CXX) -dM -E -x c++ /dev/null | awk '/__GNUC__ / { gcc=1 } /__clang__ / { clang=1 } /__linux__ / { linux_os=1 } END { if (gcc && !clang && linux_os) print 1 }')
ifeq ($(SKYLINE_GOMP),1)
teams_source := $(teams_dir)teams.cpp
teams_flags := -DSKYLINE_GOMP -Wl,--wrap=GOMP_parallel -Wl,--wrap=GOMP_parallel_loop_nonmonotonic_dynamic
endif
