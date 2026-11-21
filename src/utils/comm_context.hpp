#pragma once
// CommContext: RAII owner of the NCCL communicator, the CUDA stream, and the
// cuBLAS handle of one MPI rank. Each rank selects one GPU. The captured
// graphs, the cuBLAS handle, and the NCCL collectives all use this stream.
//
// Teardown order: NCCL communicator, then stream, then cuBLAS handle.
// Declare the CommContext before any solver object, so that the solver's
// CUDA graphs and device buffers are destroyed first (objects are destroyed
// in reverse order of declaration).
//
// Not copyable or movable: each handle is destroyed once.

#include <cstdlib>
#include <mpi.h>
#include <nccl.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "checks.hpp"

struct CommContext {
    int world_rank, world_size, local_rank;
    ncclComm_t     comm;
    cudaStream_t   stream;
    cublasHandle_t cublas;

    CommContext() {
        MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &world_size);
        g_rank = world_rank;

        int device_count = 1;
        CHECK_CUDA(cudaGetDeviceCount(&device_count));

        const char* lid = getenv("SLURM_LOCALID");
        local_rank = lid ? atoi(lid) : (world_rank % device_count);
        // Device selection: SLURM_LOCALID when set, otherwise world_rank,
        // taken modulo the number of visible devices. The modulo covers a
        // launcher that exposes fewer devices to a task than there are tasks
        // on the node, for example one GPU per task.
        int device_id = local_rank % device_count;
        CHECK_CUDA(cudaSetDevice(device_id));
        fprintf(stderr, "[rank %d] device_count=%d SLURM_LOCALID=%s device_id=%d\n",
                world_rank, device_count, lid ? lid : "(unset)", device_id);
        fflush(stderr);

        // Rank 0 creates the NCCL unique id and broadcasts it over MPI; every
        // rank then joins the same communicator. ncclCommInitRank is
        // collective over all world_size ranks.
        ncclUniqueId id;
        if (world_rank == 0) CHECK_NCCL(ncclGetUniqueId(&id));
        MPI_Bcast(&id, sizeof(ncclUniqueId), MPI_BYTE, 0, MPI_COMM_WORLD);
        CHECK_NCCL(ncclCommInitRank(&comm, world_size, id, world_rank));

        CHECK_CUDA(cudaStreamCreate(&stream));
        CHECK_CUBLAS(cublasCreate(&cublas));
        CHECK_CUBLAS(cublasSetStream(cublas, stream));
    }

    ~CommContext() {
        // The communicator is destroyed while the stream it issued work on
        // still exists; ncclCommDestroy can block if the stream is destroyed
        // first.
        ncclCommDestroy(comm);
        cudaStreamDestroy(stream);
        cublasDestroy(cublas);
    }

    CommContext(const CommContext&)            = delete;
    CommContext& operator=(const CommContext&) = delete;
    CommContext(CommContext&&)                 = delete;
    CommContext& operator=(CommContext&&)      = delete;
};
