#ifndef CANN_LM_ENGINE_UTILS_DEBUG_CONFIG_H
#define CANN_LM_ENGINE_UTILS_DEBUG_CONFIG_H

// Explicit build option, independent of NDEBUG/CMAKE_BUILD_TYPE.
#ifndef CANN_LM_DEBUG
#define CANN_LM_DEBUG 0
#endif
#if CANN_LM_DEBUG != 0 && CANN_LM_DEBUG != 1
#error "CANN_LM_DEBUG must be 0 or 1"
#endif

// Deliberately no extra scope: RAII spans must live in their caller's scope.
// Disabled arguments are removed by the preprocessor, never evaluated.
#if CANN_LM_DEBUG
#define CANN_LM_DEBUG_ONLY(...) __VA_ARGS__
#else
#define CANN_LM_DEBUG_ONLY(...)
#endif

#endif
