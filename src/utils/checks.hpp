#pragma once
// Error-checking macros for CUDA, cuBLAS, and NCCL calls. On
// failure each prints the rank, file, line, and status to stderr and calls
// MPI_Abort on MPI_COMM_WORLD, which terminates every rank.
//
// g_rank is the rank printed in these messages. It is a C++17 inline
// variable, so all translation units share one instance; CommContext sets it,
// and it is -1 until then.

#include <cstdio>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nccl.h>
#include <mpi.h>

inline int g_rank = -1;

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t e = (call);                                                    \
    if (e != cudaSuccess) {                                                    \
      fprintf(stderr, "[rank %d] CUDA %s:%d  %s\n",                           \
              g_rank, __FILE__, __LINE__, cudaGetErrorString(e));              \
      MPI_Abort(MPI_COMM_WORLD, 1);                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUBLAS(call)                                                     \
  do {                                                                         \
    cublasStatus_t s = (call);                                                 \
    if (s != CUBLAS_STATUS_SUCCESS) {                                          \
      fprintf(stderr, "[rank %d] cuBLAS %s:%d  status=%d\n",                  \
              g_rank, __FILE__, __LINE__, (int)s);                             \
      MPI_Abort(MPI_COMM_WORLD, 1);                                            \
    }                                                                          \
  } while (0)

#define CHECK_NCCL(call)                                                       \
  do {                                                                         \
    ncclResult_t r = (call);                                                   \
    if (r != ncclSuccess) {                                                    \
      fprintf(stderr, "[rank %d] NCCL %s:%d  %s\n",                           \
              g_rank, __FILE__, __LINE__, ncclGetErrorString(r));              \
      MPI_Abort(MPI_COMM_WORLD, 1);                                            \
    }                                                                          \
  } while (0)
