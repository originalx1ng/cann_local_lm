#include "utils/memory_trace.h"

// Also run with trace env vars set: OFF must not create files or evaluate args.
int main()
{
    int evaluated = 0;
    CANN_LM_DEBUG_ONLY(cann_local_lm::engine::PerfContext context("gate_test", 7, 0);)
    CANN_LM_DEBUG_ONLY(cann_local_lm::engine::PerfSpan span("gate.scope", ++evaluated);)
    CANN_LM_DEBUG_ONLY(cann_local_lm::engine::MemoryScope memory("gate.before", "gate.after");)
    CANN_LM_DEBUG_ONLY(cann_local_lm::engine::MemoryTrace::Get().Record("alloc", "test.buffer", &evaluated, 4);)
    CANN_LM_DEBUG_ONLY(cann_local_lm::engine::MemoryTrace::Get().Record("free", "test.buffer", &evaluated, 0);)
    return evaluated == CANN_LM_DEBUG ? 0 : 1;
}
