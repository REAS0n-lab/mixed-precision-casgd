#pragma once
// NVTX range markers, enabled at compile time.
//
// By default NVTX_PUSH and NVTX_POP expand to ((void)0). Configure with
// cmake -DNVTX_ENABLED=ON to emit ranges; NVTX3 is header-only, so no library
// is linked.
//
//   NVTX_PUSH("sgd/margin_gemv"); ... NVTX_POP();
//
// The markers are host calls. Inside a body recorded by CapturedGraph they
// run once, when the graph is captured, and not at each launch.

#ifdef NVTX_ENABLED
#  include <nvtx3/nvToolsExt.h>   // NVTX3, header-only
#  define NVTX_PUSH(name) nvtxRangePushA(name)
#  define NVTX_POP()      nvtxRangePop()
#else
#  define NVTX_PUSH(name) ((void)0)
#  define NVTX_POP()      ((void)0)
#endif
