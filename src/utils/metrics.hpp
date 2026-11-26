#pragma once
// Diagnostics that the solvers print as [metric] records when run with
// --metrics: norms of the iteration quantities, two Gram matrix block
// statistics, and the common FP64 objective LossRefFP64.
//
// The helpers are called outside the captured graphs. The norm helpers switch
// cuBLAS to host pointer mode for the duration of a call (PointerModeHost)
// and reduce scalars across ranks with MPI_Allreduce.
//
// Records, one line each, printed by rank 0 with a fixed key order:
//   [metric] kind=startup binary=<name> loss=<name> P=<int> m=<int> n=<int>
//            n_local=<int> b=<int> s=<int|-> A_F=<float> A_local_F=<float>
//   [metric] kind=iter binary=<name> seed=<uint> it=<int> x_2=<float>
//            [r_2=<float> G_F=<float>] delta_2=<float> loss=<float>
//            [loss_ref=<float>] [mu_G=<float> G_L_F=<float>]
//
// Quantities:
//   A_F        Frobenius norm of the feature matrix over all ranks, as the
//              solver stores it.
//   A_local_F  Frobenius norm of the column block of rank 0.
//   x_2        ||x||_2 of the weights over all ranks.
//   r_2        2-norm of the base margin after the margin AllReduce.
//   G_F        Frobenius norm of the Gram matrix after its AllReduce.
//   delta_2    2-norm of the residual history of the last outer iteration;
//              for the SGD baselines, of the residual of the last step.
//   loss       Objective from the solver's compute_loss(), evaluated on the
//              operands the solver stores, in its own arithmetic.
//   loss_ref   Objective from LossRefFP64, the common FP64 evaluation used to
//              compare recipes.
//   mu_G       max over block pairs i < j of ||G_{j,i}||_F / b.
//   G_L_F      ||G_L||_F, with G_L the strict block lower triangle of the
//              Gram matrix (Assumption 5.1, Eq. (6)).
//
// The SGD baselines print s=- and omit r_2, G_F, mu_G, and G_L_F.

#include <cstdio>
#include <cmath>
#include <utility>
#include <vector>
#include <memory>
#include <mpi.h>
#include <nccl.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>
#include "checks.hpp"
#include "kernels_common.cuh"

namespace metrics {

// Any rank can terminate the run if objective evaluation detects divergence.
template<typename T>
inline T checked_loss(T value, const char* name) {
    if (!std::isfinite(value)) {
        std::fprintf(stderr, "[rank %d] nonfinite %s (%g). Aborting.\n",
                     g_rank, name, (double)value);
        MPI_Abort(MPI_COMM_WORLD, 7);
    }
    return value;
}

// Sets the cuBLAS handle to host pointer mode for the lifetime of the object
// and restores the previous mode on destruction. The solvers keep the handle
// in device pointer mode (see DeviceScalars); cuBLAS calls that return a
// scalar to the host or take host coefficients are made under this guard.
struct PointerModeHost {
    cublasHandle_t h;
    cublasPointerMode_t prev;
    explicit PointerModeHost(cublasHandle_t h_) : h(h_) {
        CHECK_CUBLAS(cublasGetPointerMode(h, &prev));
        CHECK_CUBLAS(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST));
    }
    ~PointerModeHost() { cublasSetPointerMode(h, prev); }
};

namespace detail {
// Exact widening of a BF16 or FP16 chunk to FP32, for the norm helpers.
__global__ inline void bf16_cast_chunk(const __nv_bfloat16* __restrict__ src,
                                        float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}
__global__ inline void fp16_cast_chunk(const __half* __restrict__ src,
                                        float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
}  // namespace detail

// Common FP64 objective
//
// LossRefFP64 evaluates F(x) = (1/m) sum_i L(a_i x, y_i) in FP64 for the
// weights of any solver. It is the common objective used to compare recipes:
// a solver's own compute_loss() runs on that solver's stored operands (for
// example BF16 features) in its own arithmetic, so two recipes' values of it
// refer to different matrices and different rounding.
//
// Evaluation path, the same for every solver:
//   1. The FP32 features as supplied to the solver, and the FP32 labels, are
//      widened to FP64 once. The widening is exact.
//   2. The weights are widened to FP64 from the solver's storage format
//      (FP32, BF16, or FP16), also exactly.
//   3. Each rank forms its part of the margin with cublasDgemv, and an
//      ncclDouble AllReduce sums the parts.
//   4. Loss::loss_f64 gives the per-sample losses in FP64.
//   5. The host forms their mean with a Kahan-compensated sum.
//
// Buffers are allocated at the first eval(), so a run without --metrics
// allocates none. An instance then holds one FP64 copy of the rank-local
// matrix, 8 * m * n_local bytes.

namespace detail {
__global__ inline void widen_f32_chunk(const float* __restrict__ src,
                                       double* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (double)src[i];
}
__global__ inline void widen_bf16_chunk(const __nv_bfloat16* __restrict__ src,
                                        double* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (double)__bfloat162float(src[i]);
}
__global__ inline void widen_fp16_chunk(const __half* __restrict__ src,
                                        double* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (double)__half2float(src[i]);
}

// One overload per storage format, so that eval() accepts the weights in the
// solver's own format. Each widening to FP64 is exact.
inline void widen_to_f64(const float* src, double* dst, size_t n, cudaStream_t st) {
    widen_f32_chunk<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, dst, n);
}
inline void widen_to_f64(const __nv_bfloat16* src, double* dst, size_t n, cudaStream_t st) {
    widen_bf16_chunk<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, dst, n);
}
inline void widen_to_f64(const __half* src, double* dst, size_t n, cudaStream_t st) {
    widen_fp16_chunk<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(src, dst, n);
}

// out[i] = Loss::loss_f64(mu[i], y[i]); out may alias mu. Defined here and
// not in kernels.cuh because the solvers include metrics.hpp before
// losses.hpp; Loss is a template parameter, so Loss::loss_f64 is resolved at
// instantiation.
template<typename Loss>
__global__ void loss_per_sample_f64(const double*              mu,
                                    const double* __restrict__ y,
                                    double*                    out, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m)
        out[i] = isfinite(mu[i]) && isfinite(y[i]) ? Loss::loss_f64(mu[i], y[i]) : CUDART_NAN;
}
}  // namespace detail

struct LossRefFP64 {
    cublasHandle_t cublas;
    ncclComm_t     comm;
    cudaStream_t   stream;
    const float*   d_A_ref;   // m x n_local, FP32 features as supplied; a
                              // host pointer when a_on_host is set
    const float*   d_y_ref;   // m, FP32 labels (device)
    int            m;
    int            n_local;

    double* d_A64  = nullptr;  // m x n_local, FP64 copy of d_A_ref
    double* d_y64  = nullptr;  // m, FP64 copy of d_y_ref
    double* d_x64  = nullptr;  // n_local, FP64 copy of the weights
    double* d_mu64 = nullptr;  // m, margins, then per-sample losses
    std::vector<double> h_loss;  // m, per-sample losses on the host
    bool ready = false;

    // Set by Recipe B, which keeps its FP32 copy of the features on the host
    // and not on the device. The flag selects only how d_A64 is filled.
    bool a_on_host;

    LossRefFP64(cublasHandle_t cublas_, ncclComm_t comm_, cudaStream_t stream_,
                const float* d_A_ref_, const float* d_y_ref_,
                int m_, int n_local_, bool a_on_host_ = false)
        : cublas(cublas_), comm(comm_), stream(stream_),
          d_A_ref(d_A_ref_), d_y_ref(d_y_ref_), m(m_), n_local(n_local_),
          a_on_host(a_on_host_) {}

    ~LossRefFP64() {
        cudaFree(d_mu64); cudaFree(d_x64); cudaFree(d_y64); cudaFree(d_A64);
    }
    LossRefFP64(const LossRefFP64&)            = delete;
    LossRefFP64& operator=(const LossRefFP64&) = delete;

    // Allocates the FP64 buffers and widens the features and labels, on
    // first use only.
    void ensure() {
        if (ready) return;
        size_t na = (size_t)m * (size_t)n_local;
        CHECK_CUDA(cudaMalloc(&d_A64,  na * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_y64,  (size_t)m * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_x64,  (size_t)n_local * sizeof(double)));
        CHECK_CUDA(cudaMalloc(&d_mu64, (size_t)m * sizeof(double)));
        if (!a_on_host) {
            detail::widen_to_f64(d_A_ref, d_A64, na, stream);
        } else {
            // The host array is the contiguous column-major m x n_local
            // block, so copying it in flat chunks preserves the layout. Each
            // chunk passes through a 16 MB FP32 staging buffer, so the device
            // never holds an FP32 copy of the whole matrix.
            const size_t chunk = (size_t)1 << 22;  // 2^22 floats, 16 MB
            float* d_stage = nullptr;
            CHECK_CUDA(cudaMalloc(&d_stage, chunk * sizeof(float)));
            for (size_t off = 0; off < na; off += chunk) {
                size_t nthis = (na - off < chunk) ? (na - off) : chunk;
                CHECK_CUDA(cudaMemcpyAsync(d_stage, d_A_ref + off,
                                           nthis * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
                detail::widen_to_f64(d_stage, d_A64 + off, nthis, stream);
                CHECK_CUDA(cudaStreamSynchronize(stream));
            }
            CHECK_CUDA(cudaFree(d_stage));
        }
        detail::widen_to_f64(d_y_ref, d_y64, (size_t)m, stream);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        h_loss.resize((size_t)m);
        ready = true;
    }

    // F(x) at the weights d_x_state, this rank's n_local entries in the
    // solver's storage format. Collective: every rank must call it, since it
    // issues an NCCL AllReduce. Synchronizes the stream.
    template<typename Loss, typename StateT>
    double eval(const StateT* d_x_state) {
        ensure();
        detail::widen_to_f64(d_x_state, d_x64, (size_t)n_local, stream);
        {
            PointerModeHost pm(cublas);
            const double one = 1.0, zero = 0.0;
            CHECK_CUBLAS(cublasDgemv(cublas, CUBLAS_OP_N, m, n_local,
                                     &one, d_A64, m, d_x64, 1,
                                     &zero, d_mu64, 1));
        }
        CHECK_NCCL(ncclAllReduce(d_mu64, d_mu64, (size_t)m, ncclDouble,
                                 ncclSum, comm, stream));
        detail::loss_per_sample_f64<Loss><<<(m + 127) / 128, 128, 0, stream>>>(
            d_mu64, d_y64, d_mu64, m);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaMemcpy(h_loss.data(), d_mu64,
                              (size_t)m * sizeof(double), cudaMemcpyDeviceToHost));
        // Kahan-compensated sum of the m per-sample losses.
        double sum = 0.0, comp = 0.0;
        for (int i = 0; i < m; ++i) {
            double t = h_loss[(size_t)i] - comp;
            double u = sum + t;
            comp = (u - sum) - t;
            sum = u;
        }
        return checked_loss(sum / (double)m, "loss_ref");
    }
};

// Norm helpers
//
// local_*  2-norm of a device vector held by this rank.
// global_* 2-norm of a vector distributed over the ranks by the block-column
//          partition (the weights, the feature matrix): sqrt of the MPI sum
//          of the squared local norms.
// The BF16 and FP16 variants widen the data to FP32 (exactly) and take the
// norm in FP32. The *_chunked variants take a size_t length, for arrays such
// as the feature matrix whose element count can exceed INT_MAX; they call
// cublasSnrm2 on chunks of 2^18 elements and accumulate the squared chunk
// norms in FP64.

// FP32, int length.
inline float local_l2(cublasHandle_t h, const float* d_v, int n) {
    if (n <= 0) return 0.f;
    PointerModeHost pm(h);
    float r = 0.f;
    CHECK_CUBLAS(cublasSnrm2(h, n, d_v, 1, &r));
    return r;
}

// FP32, size_t length.
inline float local_l2_chunked(cublasHandle_t h, const float* d_v, size_t n) {
    if (n == 0) return 0.f;
    constexpr size_t CHUNK = 256 * 1024;  // elements per cublasSnrm2 call
    PointerModeHost pm(h);
    double acc_sq = 0.0;
    for (size_t off = 0; off < n; off += CHUNK) {
        size_t take = (n - off < CHUNK) ? (n - off) : CHUNK;
        float chunk_norm = 0.f;
        CHECK_CUBLAS(cublasSnrm2(h, (int)take, d_v + off, 1, &chunk_norm));
        acc_sq += (double)chunk_norm * (double)chunk_norm;
    }
    return (float)std::sqrt(acc_sq);
}

inline float global_l2_chunked(cublasHandle_t h, const float* d_v_local,
                                size_t n_local) {
    float ln = local_l2_chunked(h, d_v_local, n_local);
    float lsq = ln * ln, gsq = 0.f;
    MPI_Allreduce(&lsq, &gsq, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(gsq);
}

// BF16, size_t length. Each chunk is widened into a 1 MB FP32 scratch buffer
// that is allocated and freed within the call.
inline float local_l2_bf16_chunked(cublasHandle_t h, cudaStream_t stream,
                                    const __nv_bfloat16* d_v, size_t n) {
    if (n == 0) return 0.f;
    constexpr size_t CHUNK = 256 * 1024;  // 2^18 floats, 1 MB
    float* d_scratch = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scratch, CHUNK * sizeof(float)));
    double acc_sq = 0.0;
    PointerModeHost pm(h);
    for (size_t off = 0; off < n; off += CHUNK) {
        size_t take = (n - off < CHUNK) ? (n - off) : CHUNK;
        int t = 256;
        int grd = (int)((take + t - 1) / t);
        detail::bf16_cast_chunk<<<grd, t, 0, stream>>>(d_v + off, d_scratch, take);
        float chunk_norm = 0.f;
        CHECK_CUBLAS(cublasSnrm2(h, (int)take, d_scratch, 1, &chunk_norm));
        acc_sq += (double)chunk_norm * (double)chunk_norm;
    }
    CHECK_CUDA(cudaFree(d_scratch));
    return (float)std::sqrt(acc_sq);
}

inline float local_l2_bf16(cublasHandle_t h, cudaStream_t stream,
                            const __nv_bfloat16* d_v, int n) {
    if (n <= 0) return 0.f;
    return local_l2_bf16_chunked(h, stream, d_v, (size_t)n);
}

// FP32, int length, over all ranks. The squared local norms are host scalars
// and are summed with MPI_Allreduce in FP32.
inline float global_l2(cublasHandle_t h, const float* d_v_local, int n_local) {
    float ln = local_l2(h, d_v_local, n_local);
    float lsq = ln * ln, gsq = 0.f;
    MPI_Allreduce(&lsq, &gsq, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(gsq);
}

inline float global_l2_bf16(cublasHandle_t h, cudaStream_t stream,
                             const __nv_bfloat16* d_v_local, size_t n_local) {
    float ln = local_l2_bf16_chunked(h, stream, d_v_local, n_local);
    float lsq = ln * ln, gsq = 0.f;
    MPI_Allreduce(&lsq, &gsq, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(gsq);
}

// FP16 counterparts of the BF16 helpers, for the recipes that store features
// or iteration quantities in FP16.
inline float local_l2_fp16_chunked(cublasHandle_t h, cudaStream_t stream,
                                    const __half* d_v, size_t n) {
    if (n == 0) return 0.f;
    constexpr size_t CHUNK = 256 * 1024;
    float* d_scratch = nullptr;
    CHECK_CUDA(cudaMalloc(&d_scratch, CHUNK * sizeof(float)));
    double acc_sq = 0.0;
    PointerModeHost pm(h);
    for (size_t off = 0; off < n; off += CHUNK) {
        size_t take = (n - off < CHUNK) ? (n - off) : CHUNK;
        int t = 256;
        int grd = (int)((take + t - 1) / t);
        detail::fp16_cast_chunk<<<grd, t, 0, stream>>>(d_v + off, d_scratch, take);
        float chunk_norm = 0.f;
        CHECK_CUBLAS(cublasSnrm2(h, (int)take, d_scratch, 1, &chunk_norm));
        acc_sq += (double)chunk_norm * (double)chunk_norm;
    }
    CHECK_CUDA(cudaFree(d_scratch));
    return (float)std::sqrt(acc_sq);
}

inline float local_l2_fp16(cublasHandle_t h, cudaStream_t stream,
                            const __half* d_v, int n) {
    if (n <= 0) return 0.f;
    return local_l2_fp16_chunked(h, stream, d_v, (size_t)n);
}

inline float global_l2_fp16(cublasHandle_t h, cudaStream_t stream,
                              const __half* d_v_local, size_t n_local) {
    float ln = local_l2_fp16_chunked(h, stream, d_v_local, n_local);
    float lsq = ln * ln, gsq = 0.f;
    MPI_Allreduce(&lsq, &gsq, 1, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    return std::sqrt(gsq);
}

// Norm of a quantity that every rank holds in full after the AllReduce (the
// base margin, the Gram matrix, the residual history): the local norm, with
// no reduction across ranks. total is the element count as an int.
inline float frobenius_replicated(cublasHandle_t h, const float* d_M, int total) {
    return local_l2(h, d_M, total);
}

// Record printers. Each prints one [metric] line on rank 0 and returns at
// once on the other ranks. The header of this file lists the keys.

inline void emit_startup_sgd(int rank, const char* binary, const char* loss,
                              int P, int m, int n, int n_local, int b,
                              float A_F, float A_local_F) {
    if (rank != 0) return;
    std::printf("[metric] kind=startup binary=%s loss=%s P=%d m=%d n=%d "
                "n_local=%d b=%d s=- A_F=%.6e A_local_F=%.6e\n",
                binary, loss, P, m, n, n_local, b, A_F, A_local_F);
    std::fflush(stdout);
}

inline void emit_startup_ca(int rank, const char* binary, const char* loss,
                             int P, int m, int n, int n_local, int b, int s,
                             float A_F, float A_local_F) {
    if (rank != 0) return;
    std::printf("[metric] kind=startup binary=%s loss=%s P=%d m=%d n=%d "
                "n_local=%d b=%d s=%d A_F=%.6e A_local_F=%.6e\n",
                binary, loss, P, m, n, n_local, b, s, A_F, A_local_F);
    std::fflush(stdout);
}

inline void emit_iter_sgd(int rank, const char* binary, unsigned seed, int it,
                           float x_2, float delta_2, float loss_val,
                           double loss_ref = std::nan("")) {
    if (rank != 0) return;
    // loss_ref is the LossRefFP64 objective; the key is omitted when the
    // caller passes NaN. See emit_iter_ca_coherence.
    if (std::isnan(loss_ref)) {
        std::printf("[metric] kind=iter binary=%s seed=%u it=%d x_2=%.6e delta_2=%.6e "
                    "loss=%.6e\n",
                    binary, seed, it, x_2, delta_2, loss_val);
    } else {
        std::printf("[metric] kind=iter binary=%s seed=%u it=%d x_2=%.6e delta_2=%.6e "
                    "loss=%.6e loss_ref=%.12e\n",
                    binary, seed, it, x_2, delta_2, loss_val, loss_ref);
    }
    std::fflush(stdout);
}

inline void emit_iter_ca_coherence(int rank, const char* binary, unsigned seed, int it,
                                    float x_2, float r_2, float G_F,
                                    float delta_2, float loss_val,
                                    float mu_G, float G_L_F,
                                    double loss_ref = std::nan("")) {
    if (rank != 0) return;
    // loss_val is the solver's own compute_loss(); loss_ref is the
    // LossRefFP64 objective, and its key is omitted when the caller passes
    // NaN. Differences between recipes should be formed from loss_ref:
    // loss_val of a recipe with BF16 or FP16 features is evaluated on the
    // rounded matrix.
    if (std::isnan(loss_ref)) {
        std::printf("[metric] kind=iter binary=%s seed=%u it=%d x_2=%.6e r_2=%.6e "
                    "G_F=%.6e delta_2=%.6e loss=%.6e mu_G=%.6e G_L_F=%.6e\n",
                    binary, seed, it, x_2, r_2, G_F, delta_2, loss_val, mu_G, G_L_F);
    } else {
        std::printf("[metric] kind=iter binary=%s seed=%u it=%d x_2=%.6e r_2=%.6e "
                    "G_F=%.6e delta_2=%.6e loss=%.6e loss_ref=%.12e mu_G=%.6e G_L_F=%.6e\n",
                    binary, seed, it, x_2, r_2, G_F, delta_2, loss_val, loss_ref,
                    mu_G, G_L_F);
    }
    std::fflush(stdout);
}

// Returns (mu_G, G_L_F) for the FP32 Gram matrix d_G (sb x sb, column-major)
// with s = sb / b blocks of size b:
//   mu_G  = max over i < j of ||G_{j,i}||_F / b,
//   G_L_F = sqrt(sum over i < j of ||G_{j,i}||_F^2) = ||G_L||_F,
// where G_L is the strict block lower triangle of G (Assumption 5.1), the
// matrix that enters K_s in Eq. (6). The result is (0, 0) for s < 2.
//
// The block norms come from gram_block_frob_sq_kernel, which reads the
// transposed blocks G_{i,j}. The two formulas above therefore hold for a
// symmetric d_G; otherwise the values are those of the strict block upper
// triangle.
//
// Allocates a scratch buffer and synchronizes the stream, so it cannot be
// called inside a captured graph.
inline std::pair<float, float>
gram_coherence(cudaStream_t stream, const float* d_G, int sb, int b)
{
    int s = sb / b;
    if (s < 2) return {0.f, 0.f};
    int n_pairs = s * (s - 1) / 2;

    float* d_block_norms = nullptr;
    CHECK_CUDA(cudaMalloc(&d_block_norms, (size_t)n_pairs * sizeof(float)));

    gram_block_frob_sq_kernel<<<dim3(s, s), 256, 0, stream>>>(
        d_G, d_block_norms, sb, b);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    thrust::device_ptr<float> ptr(d_block_norms);
    float max_sq = *thrust::max_element(ptr, ptr + n_pairs);
    float sum_sq = thrust::reduce(ptr, ptr + n_pairs, 0.f, thrust::plus<float>());

    CHECK_CUDA(cudaFree(d_block_norms));

    return {sqrtf(max_sq) / (float)b, sqrtf(sum_sq)};
}

}  // namespace metrics
