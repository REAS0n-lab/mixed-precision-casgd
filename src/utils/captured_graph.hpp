#pragma once
// CapturedGraph: RAII owner of a CUDA graph recorded by stream capture.
//
// Each solver records two graphs in its constructor, one for the local work
// before the AllReduce and one for the local work after it (Section 6):
//
//     graph_pre.capture(ctx.stream,  [this]{ step_pre_body(); });
//     graph_post.capture(ctx.stream, [this]{ step_post_body(); });
//
// The NCCL collectives are not captured; step() issues them on the same
// stream between the two launches.
//
// capture() synchronizes the device and calls MPI_Barrier, so that all ranks
// begin recording together, then runs record() once between
// cudaStreamBeginCapture and cudaStreamEndCapture and instantiates the graph.
// launch() replays the recorded operations.
//
// Constraints on the recorded body:
//   - Device buffers and DeviceScalars must be allocated before capture();
//     the graph stores their addresses.
//   - Kernel arguments passed by value are fixed at capture. A quantity that
//     changes between launches, such as the iteration counter, must be read
//     from device memory.
//   - The body only enqueues asynchronous work on the captured stream. The
//     capture uses cudaStreamCaptureModeGlobal; a synchronizing call while
//     it is open is an error.
//
// A CapturedGraph must be destroyed before the CommContext that owns its
// stream: declare the CommContext first.

#include <mpi.h>
#include <cuda_runtime.h>
#include "checks.hpp"

struct CapturedGraph {
    cudaGraph_t     graph      = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    bool            valid      = false;

    CapturedGraph() = default;

    template <typename F>
    void capture(cudaStream_t stream, F&& record) {
        CHECK_CUDA(cudaDeviceSynchronize());
        MPI_Barrier(MPI_COMM_WORLD);
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        record();
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
        valid = true;
    }

    void launch(cudaStream_t stream) {
        CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
    }

    ~CapturedGraph() {
        if (valid) {
            cudaGraphExecDestroy(graph_exec);
            cudaGraphDestroy(graph);
        }
    }

    CapturedGraph(const CapturedGraph&)            = delete;
    CapturedGraph& operator=(const CapturedGraph&) = delete;
};
