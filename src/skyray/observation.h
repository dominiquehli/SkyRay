#pragma once

// Keep the operation outside this macro. Timing discards only its destination
// (including string construction), never a kernel, a copy or a validation.
#ifdef SKYRAY_TIMING
#define SKYRAY_RECORD(...)
#else
#define SKYRAY_RECORD(...) __VA_ARGS__
#endif
