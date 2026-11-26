#pragma once
// Device kernels shared by the solvers: the row and label gathers of
// Algorithm 1, line 2; format conversions between the stages of an outer
// iteration; the residual evaluation of line 13; the element-wise weight
// updates of line 17; and the per-sample loss behind compute_loss().
//
// Recipes are those of Table 5. Recipe G runs Recipe A's code path with the
// cuBLAS TF32 math mode (Section 6), so a kernel listed for A also serves G.
// Recipe J is Recipe I with the Gram matrix AllReduce in FP32. The mini-batch
// SGD baselines (sgd, sgd_bf16, sgd_fp16) call the same kernels with b rows
// per step in place of s*b.
//
// Widening a BF16 or FP16 value to FP32 is exact; narrowing an FP32 value to
// either format rounds once. The templated kernels are instantiated per loss
// by the solver headers.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

// Row gathers (Algorithm 1, line 2)
//
// Y[k, j] = A[rows[k], j] for k < b and j < n_local, both column-major, where
// b is the number of gathered rows (s*b for CA-SGD) and A is the rank-local
// m x n_local column block.
//
// Launch grid for every variant: gridDim.x = n_local (one column per block
// index x) and gridDim.y = ceil(b / blockDim.x). The column count goes in x
// because CUDA limits gridDim.y to 65535. The index into Y is formed in int,
// so n_local * b must fit in int.

// u_A = FP32: FP32 A to FP32 Y. Recipe A and sgd.
__global__ inline void gather_rows_kernel(
    const float* __restrict__ A,
    float*       __restrict__ Y,
    const int*   __restrict__ rows,
    int m, int b, int n_local)
{
    int j = blockIdx.x;
    int k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k < b) Y[j * b + k] = A[(ptrdiff_t)j * m + rows[k]];
}

// u_A = BF16: BF16 A to BF16 Y. Recipes C, D, I, J and sgd_bf16.
__global__ inline void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ A,
    __nv_bfloat16*       __restrict__ Y,
    const int*           __restrict__ rows,
    int m, int b, int n_local)
{
    int j = blockIdx.x;
    int k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k < b) Y[j * b + k] = A[(ptrdiff_t)j * m + rows[k]];
}

// u_A = BF16 with FP32 kernels: BF16 A to FP32 Y, widened exactly. Recipe B,
// whose GEMV and GEMM kernels then take FP32 operands that hold BF16 values.
__global__ inline void gather_rows_bf16_to_fp32_kernel(
    const __nv_bfloat16* __restrict__ A,
    float*               __restrict__ Y,
    const int*           __restrict__ rows,
    int m, int b, int n_local)
{
    int j = blockIdx.x;
    int k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k < b) Y[j * b + k] = __bfloat162float(A[(ptrdiff_t)j * m + rows[k]]);
}

// u_A = FP16: FP16 A to FP16 Y. Recipes E, F, H and sgd_fp16.
__global__ inline void gather_rows_fp16_kernel(
    const __half* __restrict__ A,
    __half*       __restrict__ Y,
    const int*    __restrict__ rows,
    int m, int b, int n_local)
{
    int j = blockIdx.x;
    int k = blockIdx.y * blockDim.x + threadIdx.x;
    if (k < b) Y[j * b + k] = A[(ptrdiff_t)j * m + rows[k]];
}

// Sampled labels y_I: y_sampled[i] = y_full[rows[i]] for i < b. Labels are
// FP32 in every recipe.
__global__ inline void gather_y_kernel(
    const float* __restrict__ y_full,
    float*       __restrict__ y_sampled,
    const int*   __restrict__ rows, int b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b) y_sampled[i] = y_full[rows[i]];
}

// Format conversions
//
// The element count n and the element index are size_t, so a Gram matrix of
// (s*b)^2 elements can be converted in one launch.

// FP32 to BF16, one rounding per element.
//   Recipes C, D: the FP32 weights before the base margin GEMV and the FP32
//     residual history before the descent-direction GEMV. These are the
//     operand conversions counted by c_r and c_g in Eq. (3).
//   sgd_bf16: the FP32 weights before the margin GEMV.
//   Recipe D: the FP32 Gram matrix before its BF16 AllReduce (u_AR,G).
//   Recipe J: the reduced FP32 Gram matrix, returned to BF16 storage.
__global__ inline void fp32_to_bf16_kernel(
    const float*     __restrict__ src,
    __nv_bfloat16*   __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// BF16 to FP32, exact.
//   Recipes C, D: the reduced BF16 base margin, widened for the FP32 inner
//     recurrence (Algorithm 1, lines 9-13).
//   Recipe D: the reduced BF16 Gram matrix, widened for the FP32 correction.
//   Recipe J: the rank-local BF16 Gram matrix before its FP32 AllReduce.
__global__ inline void bf16_to_fp32_kernel(
    const __nv_bfloat16* __restrict__ src,
    float*               __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

// FP32 to FP16, one rounding per element.
//   Recipes E, F: the FP32 weights before the base margin GEMV and the FP32
//     residual history before the descent-direction GEMV.
//   sgd_fp16: the FP32 weights before the margin GEMV.
__global__ inline void fp32_to_fp16_kernel(
    const float* __restrict__ src,
    __half*      __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// FP16 to FP32, exact.
//   Recipes E, F: the reduced FP16 base margin, widened for the FP32 inner
//     recurrence (Algorithm 1, lines 9-13).
//   Recipe F: the rank-local FP16 Gram matrix before its FP32 AllReduce.
__global__ inline void fp16_to_fp32_kernel(
    const __half* __restrict__ src,
    float*        __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Weight updates (Algorithm 1, line 17)
//
// Recipes whose descent-direction kernel stores its output in a 16-bit format
// apply x <- x + alpha * g_loc element-wise, with scale = alpha = eta / b
// passed by value in FP32. The other recipes update the weights in the
// epilogue of the descent-direction kernel and use none of these.

// Recipe F, u_x = FP32: FP16 descent direction src, FP32 weights dst. The
// product and the sum are formed in FP32.
__global__ inline void fp16_axpy_to_fp32_kernel(
    const __half* __restrict__ src,
    float*        __restrict__ dst,
    float scale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * __half2float(src[i]);
}

// Recipe H, u_x = FP16: FP16 descent direction src, FP16 weights dst. Both
// are widened to FP32, the product and the sum are formed in FP32, and the
// result is rounded once to FP16.
__global__ inline void fp16_axpy_to_fp16_kernel(
    const __half* __restrict__ src,
    __half*       __restrict__ dst,
    float scale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float dst_f = __half2float(dst[i]);
        float src_f = __half2float(src[i]);
        dst[i] = __float2half(dst_f + scale * src_f);
    }
}

// Recipes I and J, u_x = BF16: the BF16 counterpart of
// fp16_axpy_to_fp16_kernel. The store rounds to BF16, so an update smaller
// than half a unit in the last place of a weight leaves that weight
// unchanged.
__global__ inline void bf16_axpy_to_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16*       __restrict__ dst,
    float scale, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float dst_f = __bfloat162float(dst[i]);
        float src_f = __bfloat162float(src[i]);
        dst[i] = __float2bfloat16(dst_f + scale * src_f);
    }
}

// Residual kernels (Algorithm 1, line 13)
//
// Each evaluates delta(z, y) = Loss::residual(z, y) in FP32 with FP32 labels;
// the variants differ in the storage format of the margin and of the
// residual, which is the precision choice u_sigma. Lemma A.3 gives the
// rounding-error bounds for the linear and logistic kernels, including the
// case of an FP32 evaluation followed by a narrower store.
//
// The first three serve the mini-batch SGD baselines, which evaluate the
// residual of the reduced margin with no correction and write it to a
// separate buffer.

// sgd: FP32 margin, FP32 residual.
template<typename Loss>
__global__ void residual_kernel_fp32(
    const float* __restrict__ mu,
    const float* __restrict__ y_sampled,
    float*       __restrict__ delta, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) delta[i] = Loss::residual(mu[i], y_sampled[i]);
}

// sgd_fp16: FP16 margin widened to FP32, residual rounded to FP16.
template<typename Loss>
__global__ void residual_kernel_fp16(
    const __half*        __restrict__ mu_fp16,
    const float*         __restrict__ y_sampled,
    __half*              __restrict__ delta_fp16, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float mu = __half2float(mu_fp16[i]);
        delta_fp16[i] = __float2half(Loss::residual(mu, y_sampled[i]));
    }
}

// sgd_bf16: BF16 margin widened to FP32, residual rounded to BF16.
template<typename Loss>
__global__ void residual_kernel_bf16(
    const __nv_bfloat16* __restrict__ mu_bf16,
    const float*         __restrict__ y_sampled,
    __nv_bfloat16*       __restrict__ delta_bf16, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float mu = __bfloat162float(mu_bf16[i]);
        delta_bf16[i] = __float2bfloat16(Loss::residual(mu, y_sampled[i]));
    }
}

// The remaining three serve the CA-SGD inner recurrence. Each overwrites the
// corrected margin z_j of inner step j (n = b entries) with the residual
// d_j = delta(z_j, y_{I_j}), which is thereby appended to the residual
// history (line 14).

// Recipes A-G, u_sigma = FP32: FP32 corrected margin, FP32 residual.
template<typename Loss>
__global__ void residual_inner_kernel(
    float*       __restrict__ mu_inout,
    const float* __restrict__ y_sampled, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) mu_inout[i] = Loss::residual(mu_inout[i], y_sampled[i]);
}

// Recipe H, u_sigma = FP16: FP16 corrected margin widened to FP32, residual
// evaluated in FP32 and rounded to FP16.
template<typename Loss>
__global__ void residual_inner_kernel_fp16(
    __half*      __restrict__ mu_inout_fp16,
    const float* __restrict__ y_sampled, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float mu = __half2float(mu_inout_fp16[i]);
        mu_inout_fp16[i] = __float2half(Loss::residual(mu, y_sampled[i]));
    }
}

// Recipes I and J, u_sigma = BF16: BF16 corrected margin widened to FP32,
// residual evaluated in FP32 and rounded to BF16.
template<typename Loss>
__global__ void residual_inner_kernel_bf16(
    __nv_bfloat16* __restrict__ mu_inout_bf16,
    const float*   __restrict__ y_sampled, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float mu = __bfloat162float(mu_inout_bf16[i]);
        mu_inout_bf16[i] = __float2bfloat16(Loss::residual(mu, y_sampled[i]));
    }
}

// Per-sample loss for compute_loss(): loss_out[i] = Loss::loss(mu[i], y[i])
// in FP32 over all m rows. Not part of Algorithm 1. loss_out may alias mu,
// since each thread reads and writes only its own index.
template<typename Loss>
__global__ void loss_per_sample_kernel(
    const float*              mu,
    const float* __restrict__ y,
    float*                    loss_out, int m)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        loss_out[i] = isfinite(mu[i]) && isfinite(y[i]) ? Loss::loss(mu[i], y[i]) : CUDART_NAN_F;
}
