include_guard(GLOBAL)
option(CANN_LM_DEBUG "Compile local X90 diagnostic logs and perf/memory tracing" OFF)
add_library(cann_lm_debug_options INTERFACE)
target_compile_definitions(cann_lm_debug_options INTERFACE
    CANN_LM_DEBUG=$<BOOL:${CANN_LM_DEBUG}>)
