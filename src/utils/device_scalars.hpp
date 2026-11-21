#pragma once
// DeviceScalars: RAII owner of the device-resident scalars and the cuBLAS
// workspace that the captured graphs of every solver refer to.
//
//   d_one, d_zero  FP32 constants 1 and 0.
//   d_scale        FP32 effective step size alpha = eta / b (Algorithm 1),
//                  formed once on the host in FP32.
//   d_iter         int iteration counter. increment_counter advances it at
//                  the start of each launch of the first graph and
//                  sample_rows_kernel reads it, so a recorded graph draws new
//                  rows at every launch. All ranks hold the same value.
//   d_workspace    16 MB cuBLAS workspace.
//
// The constructor puts the cuBLAS handle in CUBLAS_POINTER_MODE_DEVICE: the
// captured cuBLAS calls take alpha and beta as device pointers, so these
// scalars must outlive every graph that refers to them. Code that passes host
// scalars or expects a host result must switch the pointer mode and restore
// it afterwards (metrics::PointerModeHost).
//
// cublasSetWorkspace gives cuBLAS a user-owned workspace, so that the
// captured cuBLAS calls do not need to allocate one during stream capture.
//
// Not copyable: each buffer is freed once.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "checks.hpp"
struct DeviceScalars {
    static constexpr size_t WORKSPACE_BYTES = 16 * 1024 * 1024;

    int*                d_iter;
    float*              d_one;
    float*              d_zero;
    float*              d_scale;
    void*               d_workspace;

    DeviceScalars(cublasHandle_t cublas, float eta, int b) {
        CHECK_CUDA(cudaMalloc(&d_iter,           sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_one,            sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_zero,           sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_scale,          sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_workspace,      WORKSPACE_BYTES));

        CHECK_CUDA(cudaMemset(d_iter,           0, sizeof(int)));
        float h_one = 1.f, h_zero = 0.f, h_scale = eta / (float)b;
        CHECK_CUDA(cudaMemcpy(d_one,   &h_one,   sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_zero,  &h_zero,  sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_scale, &h_scale, sizeof(float), cudaMemcpyHostToDevice));

        CHECK_CUBLAS(cublasSetWorkspace(cublas, d_workspace, WORKSPACE_BYTES));
        CHECK_CUBLAS(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_DEVICE));
    }

    ~DeviceScalars() {
        cudaFree(d_workspace);
        cudaFree(d_scale);
        cudaFree(d_zero);
        cudaFree(d_one);
        cudaFree(d_iter);
    }

    DeviceScalars(const DeviceScalars&)            = delete;
    DeviceScalars& operator=(const DeviceScalars&) = delete;
};
