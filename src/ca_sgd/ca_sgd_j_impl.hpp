#pragma once
// CASGD_J<Loss>: mixed-precision CA-SGD, Recipe J of the paper (Appendix B.5,
// Table 15): Recipe I of Table 5 with the Gram matrix AllReduce in FP32.
// One call to step() is one outer iteration of Algorithm 1.
//
// --gram-fp32-scope selects one of two variants at run time:
//   collective  (default, metrics label "ca_sgd_j") Recipe J of the paper.
//               The Gram matrix GEMM stores its output in BF16; that block is
//               widened to FP32, which is exact, reduced in FP32, and rounded
//               to BF16 before the correction.
//   compute     (metrics label "ca_sgd_j2") Not reported in the paper. The
//               Gram matrix GEMM stores its output in FP32; that block is
//               reduced in FP32 and rounded to BF16 before the correction.
//
// Precision choices (Section 3.3, Table 3) and the kernels that realize them:
//   u_A      feature storage         BF16  (d_A, d_Y)
//   u_r      base margin GEMV        BF16 operands, FP32 accumulation, BF16 output
//   u_G      Gram matrix GEMM        BF16 operands, FP32 accumulation;
//                                    BF16 output (collective), FP32 output (compute)
//   u_AR,r   margin AllReduce        BF16  (ncclBfloat16)
//   u_AR,G   Gram matrix AllReduce   FP32  (ncclFloat32)
//   u_c      correction              BF16 operands, FP32 accumulation, BF16 output
//                                    (cublasGemmEx)
//   u_sigma  residual                FP32 evaluation, BF16 store
//                                    (residual_inner_kernel_bf16)
//   u_g      descent-direction GEMV  BF16 operands, FP32 accumulation, BF16 output
//   u_x      weights and update      FP32 update arithmetic, BF16 store
//                                    (bf16_axpy_to_bf16_kernel)
//
// The weights and the residual history are held in BF16 only, as in Recipe I,
// and the margin, residual, descent-direction, and weight-update kernels are
// those of Recipe I. The Gram matrix is reduced in an FP32 buffer and read by
// the correction from a BF16 buffer.
//
// Correction (Algorithm 1, line 11): the reduced FP32 Gram matrix is rounded
// to BF16 before the kernel reads it, an operand conversion in the sense of
// Remark A.2; the kernel uses FP32 scalars and FP32 accumulation and stores
// its output in BF16, the narrower-output case of the same remark.
//
// Residual (line 13) and weight update (line 17): FP32 arithmetic followed by
// a BF16 store, as in Recipe I (Lemma A.3(i) and (iii); Appendix B.9 models
// the update as u_x = (1 + u_32)(1 + u_BF16) - 1).
//
// The BF16-operand kernels request CUBLAS_COMPUTE_32F. FP32 accumulation
// inside them is an assumption of the analysis (Section 6), so
// CUBLAS_COMPUTE_32F_FAST_TF32 is not used. Labels are stored in FP32.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cmath>
#include <vector>
#include <string>
#include <mpi.h>
#include <nccl.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <thrust/device_ptr.h>
#include <thrust/reduce.h>
#include "../utils/checks.hpp"
#include "../utils/comm_context.hpp"
#include "../utils/kernels_common.cuh"
#include "../utils/device_scalars.hpp"
#include "../utils/captured_graph.hpp"
#include "../utils/metrics.hpp"
#include "../utils/nvtx.hpp"
#include "losses.hpp"
#include "kernels.cuh"
#include "driver_common.hpp"

// Value of --gram-fp32-scope: Collective keeps the BF16 output of the Gram
// matrix GEMM and reduces it in FP32; Compute also stores that output in FP32.
enum class GramFP32Scope { Collective, Compute };

inline const char* gram_scope_label(GramFP32Scope sc) {
    return sc == GramFP32Scope::Collective ? "ca_sgd_j" : "ca_sgd_j2";
}

inline const char* gram_scope_desc(GramFP32Scope sc) {
    return sc == GramFP32Scope::Collective
        ? "FP32 Gram AllReduce, BF16 Gram GEMM output (u_{AR,G}=FP32, u_G=BF16)"
        : "FP32 Gram AllReduce and FP32 Gram GEMM output (u_{AR,G}=u_G=FP32)";
}

template<typename Loss>
struct CASGD_J {
    CommContext& ctx;
    int   m, n, n_local, b, s;
    unsigned long long rng_seed;
    float eta_over_b;             // FP32, eta / b: alpha of the weight update
    GramFP32Scope scope;

    __nv_bfloat16* d_A;           // m x n_local, BF16 features
    __nv_bfloat16* d_x_bf16;      // n_local, BF16 weights
    float*         d_y;           // m, FP32 labels
    __nv_bfloat16* d_Y;           // sb x n_local, BF16 sampled rows
    __nv_bfloat16* d_r_bf16;      // sb, BF16 base margin, reduced in place
    __nv_bfloat16* d_G_bf16;      // sb x sb, BF16 Gram matrix: output of the
                                  // GEMM (collective scope only), then the
                                  // rounded reduced matrix read by the
                                  // correction
    float*         d_G_fp32;      // sb x sb, FP32 Gram matrix, reduced in place
    __nv_bfloat16* d_delta_bf16;  // sb, BF16 corrected margins, then residuals
    __nv_bfloat16* d_grad_bf16;   // n_local, BF16 descent direction Y^T d
    float*         d_y_sampled;   // sb, FP32 sampled labels
    float*         d_full_margin; // m, FP32 workspace of compute_loss
    int*           d_rows;        // sb, row indices
    float*         d_A_fp32_ref;  // m x n_local, FP32 features as supplied,
                                  // read only by compute_loss_ref
    float*         d_x_for_loss;  // n_local, FP32; allocated but not used
                                  // (compute_loss_ref reads d_x_bf16 directly)

    DeviceScalars scalars;
    CapturedGraph graph_pre, graph_post;

    CASGD_J(CommContext& ctx_, int m_, int n_, int b_, int s_,
            float eta, unsigned long long rng_seed_, GramFP32Scope scope_)
        : ctx(ctx_),
          m(m_), n(n_), n_local(n_ / ctx_.world_size), b(b_), s(s_),
          rng_seed(rng_seed_),
          eta_over_b(eta / (float)b_),
          scope(scope_),
          scalars(ctx_.cublas, eta, b_)
    {
        int sb = s * b;
        CHECK_CUDA(cudaMalloc(&d_A,           (size_t)m * n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_x_bf16,      (size_t)n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y,           (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Y,           (size_t)sb * n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_r_bf16,      (size_t)sb * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_G_bf16,      (size_t)sb * sb * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_G_fp32,      (size_t)sb * sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_delta_bf16,  (size_t)sb * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_grad_bf16,   (size_t)n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_sampled,   (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_full_margin, (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_rows,        (size_t)sb * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_A_fp32_ref,  (size_t)m * n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_x_for_loss,  (size_t)n_local * sizeof(float)));

        // scope is set before capture: the branch on it in step_pre_body is
        // taken once, when the graph is recorded.
        graph_pre.capture(ctx.stream,  [this]{ step_pre_body(); });
        graph_post.capture(ctx.stream, [this]{ step_post_body(); });
    }

    ~CASGD_J() {
        cudaFree(d_x_for_loss); cudaFree(d_A_fp32_ref);
        cudaFree(d_rows); cudaFree(d_full_margin);
        cudaFree(d_y_sampled);
        cudaFree(d_grad_bf16); cudaFree(d_delta_bf16);
        cudaFree(d_G_fp32); cudaFree(d_G_bf16); cudaFree(d_r_bf16);
        cudaFree(d_Y); cudaFree(d_y);
        cudaFree(d_x_bf16); cudaFree(d_A);
    }

    CASGD_J(const CASGD_J&)            = delete;
    CASGD_J& operator=(const CASGD_J&) = delete;

    void set_data(const float* h_A_local, const float* h_y) {
        size_t N = (size_t)m * n_local;
        std::vector<__nv_bfloat16> h_bf16(N);
        for (size_t i = 0; i < N; ++i)
            h_bf16[i] = __float2bfloat16(h_A_local[i]);
        CHECK_CUDA(cudaMemcpy(d_A, h_bf16.data(),
                              N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y, h_y,
                              (size_t)m * sizeof(float), cudaMemcpyHostToDevice));
        // compute_loss_ref evaluates the objective on the FP32 features as
        // supplied, not on the BF16-rounded d_A, so that objective values of
        // different recipes refer to the same matrix.
        CHECK_CUDA(cudaMemcpy(d_A_fp32_ref, h_A_local,
                              N * sizeof(float), cudaMemcpyHostToDevice));
    }

    void init_weights_zero() {
        CHECK_CUDA(cudaMemset(d_x_bf16, 0, n_local * sizeof(__nv_bfloat16)));
    }

    // Returns the BF16 weights widened to FP32, which is exact.
    void get_weights(float* h_x) {
        std::vector<__nv_bfloat16> h_bf16(n_local);
        CHECK_CUDA(cudaMemcpy(h_bf16.data(), d_x_bf16,
                              n_local * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n_local; ++i)
            h_x[i] = __bfloat162float(h_bf16[i]);
    }

    // Algorithm 1, lines 1-4: sample, gather, base margin GEMV, and Gram
    // matrix GEMM. Recorded once as a CUDA graph by the constructor.
    void step_pre_body() {
        int sb  = s * b;
        int Tsb = min(128, ((sb + 31) / 32) * 32);
        increment_counter<<<1, 1, 0, ctx.stream>>>(scalars.d_iter);
        sample_rows_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_rows, sb, m, rng_seed, scalars.d_iter);
        dim3 blk(Tsb), grd(n_local, (sb + Tsb - 1) / Tsb);
        gather_rows_bf16_kernel<<<grd, blk, 0, ctx.stream>>>(
            d_A, d_Y, d_rows, m, sb, n_local);
        gather_y_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_y, d_y_sampled, d_rows, sb);
        // Line 3: r_loc = Y x, with x read from its BF16 storage.
        NVTX_PUSH("casgd_j/margin_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  sb, 1, n_local,
                                  scalars.d_one,
                                  d_Y,       CUDA_R_16BF, sb,
                                  d_x_bf16,  CUDA_R_16BF, n_local,
                                  scalars.d_zero,
                                  d_r_bf16,  CUDA_R_16BF, sb,
                                  CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
        // Line 4: G_loc = Y Y^T, stored in BF16 (d_G_bf16) under the
        // collective scope and in FP32 (d_G_fp32) under the compute scope.
        NVTX_PUSH("casgd_j/gram_gemm");
        if (scope == GramFP32Scope::Collective) {
            CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                      CUBLAS_OP_N, CUBLAS_OP_T,
                                      sb, sb, n_local,
                                      scalars.d_one,
                                      d_Y, CUDA_R_16BF, sb,
                                      d_Y, CUDA_R_16BF, sb,
                                      scalars.d_zero,
                                      d_G_bf16, CUDA_R_16BF, sb,
                                      CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                      CUBLAS_OP_N, CUBLAS_OP_T,
                                      sb, sb, n_local,
                                      scalars.d_one,
                                      d_Y, CUDA_R_16BF, sb,
                                      d_Y, CUDA_R_16BF, sb,
                                      scalars.d_zero,
                                      d_G_fp32, CUDA_R_32F, sb,
                                      CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        NVTX_POP();
    }

    // Algorithm 1, line 5: one grouped NCCL call reduces the margin in BF16
    // and the Gram matrix in FP32 (Assumption 5.3 models each reduction).
    // step() calls this between the two CUDA graphs, so the cast kernels
    // here are ordinary stream launches, not graph nodes.
    void do_allreduce() {
        int sb   = s * b;
        size_t G = (size_t)sb * sb;
        int T    = 256;
        int grid = (int)((G + T - 1) / T);
        NVTX_PUSH("casgd_j/allreduce_r_G");
        if (scope == GramFP32Scope::Collective) {
            // Exact widening of the BF16 G_loc into the FP32 buffer of the
            // collective. Under the compute scope the GEMM wrote d_G_fp32.
            bf16_to_fp32_kernel<<<grid, T, 0, ctx.stream>>>(d_G_bf16, d_G_fp32, G);
        }
        CHECK_NCCL(ncclGroupStart());
        CHECK_NCCL(ncclAllReduce(d_r_bf16, d_r_bf16, sb,
                                 ncclBfloat16, ncclSum, ctx.comm, ctx.stream));
        CHECK_NCCL(ncclAllReduce(d_G_fp32, d_G_fp32, G,
                                 ncclFloat32, ncclSum, ctx.comm, ctx.stream));
        CHECK_NCCL(ncclGroupEnd());
        // Round the reduced Gram matrix to BF16 for the correction (an operand
        // conversion in the sense of Remark A.2). d_G_fp32 keeps the reduced
        // FP32 values for report_iter_metrics.
        fp32_to_bf16_kernel<<<grid, T, 0, ctx.stream>>>(d_G_fp32, d_G_bf16, G);
        NVTX_POP();
    }

    // Algorithm 1, lines 6-17: inner recurrence, descent direction, and
    // weight update. Recorded once as a CUDA graph by the constructor.
    void step_post_body() {
        int sb  = s * b;
        int Tn  = min(128, ((n_local + 31) / 32) * 32);
        int bt  = min(128, ((b  + 31) / 32) * 32);
        // d_delta_bf16 <- r: block 0 is z_0 (line 9), and block j supplies
        // r_j to line 11.
        CHECK_CUDA(cudaMemcpyAsync(d_delta_bf16, d_r_bf16,
                                    (size_t)sb * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, ctx.stream));
        NVTX_PUSH("casgd_j/inner_loop");
        for (int j = 0; j < s; ++j) {
            if (j > 0) {
                // Line 11: z_j = r_j + alpha * G_{j,<j} d_{<j}, as a GEMM
                // with a b x (j b) block of G and one right-hand side. The
                // kernel scales by alpha and adds r_j in its epilogue
                // (Section 3.2) and stores z_j in BF16, the narrower output
                // store of Remark A.2.
                CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                          CUBLAS_OP_N, CUBLAS_OP_N,
                                          b, 1, j * b,
                                          scalars.d_scale,
                                          d_G_bf16 + j * b, CUDA_R_16BF, sb,
                                          d_delta_bf16,     CUDA_R_16BF, j * b,
                                          scalars.d_one,
                                          d_delta_bf16 + j * b, CUDA_R_16BF, b,
                                          CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            // Line 13: d_j = delta(z_j, y_j), evaluated in FP32 and rounded
            // to BF16, overwriting z_j.
            residual_inner_kernel_bf16<Loss><<<(b + bt - 1) / bt, bt, 0, ctx.stream>>>(
                d_delta_bf16 + j * b, d_y_sampled + j * b, b);
        }
        NVTX_POP();
        // Line 16: g_loc = Y^T d, stored in BF16.
        NVTX_PUSH("casgd_j/grad_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  n_local, 1, sb,
                                  scalars.d_one,
                                  d_Y,          CUDA_R_16BF, sb,
                                  d_delta_bf16, CUDA_R_16BF, sb,
                                  scalars.d_zero,
                                  d_grad_bf16,  CUDA_R_16BF, n_local,
                                  CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
        // Line 17: x <- fl_BF16(x + alpha * g_loc), with the sum formed in
        // FP32 from the widened BF16 operands.
        bf16_axpy_to_bf16_kernel<<<(n_local + Tn - 1) / Tn, Tn, 0, ctx.stream>>>(
            d_grad_bf16, d_x_bf16, eta_over_b, n_local);
    }

    void step() {
        graph_pre.launch(ctx.stream);
        do_allreduce();
        graph_post.launch(ctx.stream);
    }

    void warmup() {
        init_weights_zero();
        CHECK_CUDA(cudaMemset(scalars.d_iter, 0, sizeof(int)));
        for (int i = 0; i < kWarmupIters; ++i) step();
        (void)compute_loss();
        init_weights_zero();
        CHECK_CUDA(cudaMemset(scalars.d_iter, 0, sizeof(int)));
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
    }

    // Reports ||A||_F of the stored BF16 matrix, the operand the kernels
    // read, not of the FP32 input.
    void report_startup_metrics() {
        size_t N = (size_t)m * n_local;
        float A_local_F = metrics::local_l2_bf16_chunked(ctx.cublas, ctx.stream, d_A, N);
        float A_F       = metrics::global_l2_bf16(ctx.cublas, ctx.stream, d_A, N);
        metrics::emit_startup_ca(ctx.world_rank, gram_scope_label(scope), Loss::name,
                                 ctx.world_size, m, n, n_local, b, s,
                                 A_F, A_local_F);
    }

    void report_iter_metrics(unsigned seed, int it, float loss_val,
                              double loss_ref = std::nan("")) {
        int sb = s * b;
        float x_2     = metrics::global_l2_bf16(ctx.cublas, ctx.stream, d_x_bf16, n_local);
        float r_2     = metrics::local_l2_bf16(ctx.cublas, ctx.stream, d_r_bf16, sb);
        // G_F and the coherence metrics are computed from the reduced FP32
        // Gram matrix d_G_fp32, not from its BF16 rounding d_G_bf16.
        float G_F    = metrics::frobenius_replicated(ctx.cublas, d_G_fp32, sb * sb);
        float delta_2 = metrics::local_l2_bf16(ctx.cublas, ctx.stream, d_delta_bf16, sb);
        auto coh      = metrics::gram_coherence(ctx.stream, d_G_fp32, sb, b);
        metrics::emit_iter_ca_coherence(ctx.world_rank, gram_scope_label(scope),
                                        seed, it, x_2, r_2, G_F, delta_2, loss_val,
                                        coh.first, coh.second, loss_ref);
    }

    // Objective on the recipe's stored operands (d_A and the BF16 weights),
    // with CUBLAS_COMPUTE_32F and an FP32 output. Its value does not enter
    // the iteration.
    float compute_loss() {
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  m, 1, n_local,
                                  scalars.d_one,
                                  d_A,      CUDA_R_16BF, m,
                                  d_x_bf16, CUDA_R_16BF, n_local,
                                  scalars.d_zero,
                                  d_full_margin, CUDA_R_32F, m,
                                  CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CHECK_NCCL(ncclAllReduce(d_full_margin, d_full_margin, m,
                                 ncclFloat32, ncclSum, ctx.comm, ctx.stream));
        loss_per_sample_kernel<Loss><<<(m + 127) / 128, 128, 0, ctx.stream>>>(
            d_full_margin, d_y, d_full_margin, m);
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        thrust::device_ptr<float> ptr(d_full_margin);
        float sum = thrust::reduce(ptr, ptr + m, 0.f, thrust::plus<float>());
        return metrics::checked_loss(sum / (float)m, "loss");
    }

    // Objective in FP64 on the FP32 features as supplied
    // (metrics::LossRefFP64): the common reference for comparing recipes.
    // The BF16 weights are widened to FP64, which is exact. Allocated on
    // first use, so a run without --metrics does not pay for it.
    std::unique_ptr<metrics::LossRefFP64> loss_ref64;

    double compute_loss_ref() {
        if (!loss_ref64) {
            loss_ref64.reset(new metrics::LossRefFP64(
                ctx.cublas, ctx.comm, ctx.stream,
                d_A_fp32_ref, d_y, m, n_local));
        }
        return loss_ref64->eval<Loss>(d_x_bf16);
    }
};

// Training driver

#include "../utils/libsvm_loader.hpp"
#include <sstream>

template<typename Loss>
int run_ca_sgd_j(int argc, char** argv) {
    int      m         = 4096;
    int      n         = 256;
    int      b         = 32;
    int      s         = 4;
    int      H         = 100;
    float    eta       = 0.1f;
    int      log_every = 10;
    bool     metrics_on    = false;
    bool     normalize_rows = false;
    float    data_pow      = 0.0f;
    float    data_tail     = 0.0f;
    float    data_cluster_eps = 0.0f;
    int      data_cluster_k   = 0;
    unsigned data_cluster_seed = 0u;
    GramFP32Scope scope = GramFP32Scope::Collective;
    std::string data_path;
    std::vector<unsigned> seeds = {42};

    int my_rank; MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if      (a == "--m"              && i+1 < argc) m              = atoi(argv[++i]);
        else if (a == "--n"              && i+1 < argc) n              = atoi(argv[++i]);
        else if (a == "--b"              && i+1 < argc) b              = atoi(argv[++i]);
        else if (a == "--s"              && i+1 < argc) s              = atoi(argv[++i]);
        else if (a == "--H"              && i+1 < argc) H              = atoi(argv[++i]);
        else if (a == "--eta"            && i+1 < argc) eta            = atof(argv[++i]);
        else if (a == "--seed"           && i+1 < argc) seeds          = {(unsigned)atoi(argv[++i])};
        else if (a == "--seeds"          && i+1 < argc) {
            seeds.clear();
            std::istringstream ss(argv[++i]);
            std::string tok;
            while (std::getline(ss, tok, ',')) seeds.push_back((unsigned)atoi(tok.c_str()));
        }
        else if (a == "--log-every"      && i+1 < argc) log_every      = atoi(argv[++i]);
        else if (a == "--data"           && i+1 < argc) data_path      = argv[++i];
        else if (a == "--metrics")                       metrics_on     = true;
        else if (a == "--normalize-rows")                normalize_rows = true;
        else if (a == "--data-pow"       && i+1 < argc) data_pow       = atof(argv[++i]);
        else if (a == "--data-tail"      && i+1 < argc) data_tail      = atof(argv[++i]);
        else if (a == "--data-cluster-eps" && i+1 < argc) data_cluster_eps = atof(argv[++i]);
        else if (a == "--data-cluster-k"   && i+1 < argc) data_cluster_k   = atoi(argv[++i]);
        else if (a == "--data-cluster-seed" && i+1 < argc) data_cluster_seed = (unsigned)atoi(argv[++i]);
        else if (a == "--gram-fp32-scope" && i+1 < argc) {
            std::string v(argv[++i]);
            if      (v == "collective") scope = GramFP32Scope::Collective;
            else if (v == "compute")    scope = GramFP32Scope::Compute;
            else {
                if (my_rank == 0)
                    fprintf(stderr,
                            "--gram-fp32-scope must be 'collective' or 'compute', got '%s'\n",
                            v.c_str());
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
        else if (a == "--loss"           && i+1 < argc) ++i;
    }

    validate_cli_args(m, n, b, s, H, log_every, my_rank);
    validate_eta(eta, my_rank);

    const char* label = gram_scope_label(scope);

    {
        CommContext ctx;

        std::vector<float> h_A_base, h_y_base;
        if (!data_path.empty()) {
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[%s] loading %s ...\n", label, data_path.c_str());
            auto d = load_libsvm(data_path.c_str(), ctx.world_rank, ctx.world_size,
                                 normalize_rows, Loss::label_mode, Loss::name);
            m = d.m; n = d.n;
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[%s] loaded: m=%d n=%d n_local=%d\n",
                             label, m, n, n / ctx.world_size);
            h_A_base = std::move(d.A);
            h_y_base = std::move(d.y);
        }
        if (n % ctx.world_size != 0) {
            if (ctx.world_rank == 0)
                fprintf(stderr, "n=%d must be divisible by P=%d\n", n, ctx.world_size);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        int n_local = n / ctx.world_size;
        int sb = s * b;

        cudaProfilerStart();

        for (unsigned seed : seeds) {
            std::vector<float> h_A_local_buf, h_y_buf;
            const float* A_ptr;
            const float* y_ptr;
            if (!data_path.empty()) {
                A_ptr = h_A_base.data();
                y_ptr = h_y_base.data();
            } else {
                h_A_local_buf.resize((size_t)m * n_local);
                h_y_buf.resize(m);
                generate_synthetic<Loss>(h_A_local_buf.data(), h_y_buf.data(),
                                         m, n_local, ctx.world_rank * n_local, n, seed,
                                         data_pow, data_tail,
                                         data_cluster_eps, data_cluster_k,
                                         data_cluster_seed);
                A_ptr = h_A_local_buf.data();
                y_ptr = h_y_buf.data();
            }

            CASGD_J<Loss> casgd(ctx, m, n, b, s, eta,
                                (unsigned long long)(seed + 1000), scope);
            casgd.set_data(A_ptr, y_ptr);
            casgd.warmup();

            if (ctx.world_rank == 0) {
                printf("CA-SGD Config J (end-to-end BF16, %s) [%s]: m=%d  n=%d  P=%d  "
                       "n_local=%d  b=%d  s=%d  sb=%d  H=%d  eta=%.4f  seed=%u\n",
                       gram_scope_desc(scope),
                       Loss::name, m, n, ctx.world_size, n_local, b, s, sb, H, eta, seed);
                printf("Gram AllReduce (FP32): %.1f MB  |  Margin AllReduce (BF16): %.1f KB\n",
                       (float)sb * sb * 4 / 1e6f,
                       (float)sb * 2 / 1e3f);
                fflush(stdout);
            }
            // Row-norm diagnostic for Assumption 5.1; see audit_row_norms.
            {
                bool expect_unit = data_path.empty()
                    ? (data_tail == 0.0f)
                    : normalize_rows;
                audit_row_norms(A_ptr, m, n_local, expect_unit, ctx.world_rank);
            }
            if (metrics_on) casgd.report_startup_metrics();

            cudaEvent_t ev_batch_start, ev_batch_stop;
            CHECK_CUDA(cudaEventCreate(&ev_batch_start));
            CHECK_CUDA(cudaEventCreate(&ev_batch_stop));
            double total_step_ms = 0.0;
            bool batch_active = false;
            float last_loss = 0.f;

            for (int iter = 0; iter < H; ++iter) {
                if (!batch_active) {
                    CHECK_CUDA(cudaEventRecord(ev_batch_start, ctx.stream));
                    batch_active = true;
                }
                casgd.step();
                if (iter % log_every == 0 || iter == H - 1) {
                    CHECK_CUDA(cudaEventRecord(ev_batch_stop, ctx.stream));
                    last_loss = casgd.compute_loss();
                    CHECK_CUDA(cudaEventSynchronize(ev_batch_stop));
                    float batch_ms = 0.f;
                    CHECK_CUDA(cudaEventElapsedTime(&batch_ms,
                                                    ev_batch_start, ev_batch_stop));
                    total_step_ms += batch_ms;
                    if (ctx.world_rank == 0) {
                        printf("  outer %4d  loss=%.6f\n", iter, last_loss);
                        fflush(stdout);
                    }
                    if (metrics_on) {
                        double loss_ref = casgd.compute_loss_ref();
                        casgd.report_iter_metrics(seed, iter, last_loss, loss_ref);
                    }
                    batch_active = false;
                }
            }
            if (batch_active) {
                CHECK_CUDA(cudaEventRecord(ev_batch_stop, ctx.stream));
                CHECK_CUDA(cudaEventSynchronize(ev_batch_stop));
                float batch_ms = 0.f;
                CHECK_CUDA(cudaEventElapsedTime(&batch_ms, ev_batch_start, ev_batch_stop));
                total_step_ms += batch_ms;
            }
            CHECK_CUDA(cudaEventDestroy(ev_batch_start));
            CHECK_CUDA(cudaEventDestroy(ev_batch_stop));
            CHECK_CUDA(cudaStreamSynchronize(ctx.stream));

            if (ctx.world_rank == 0) {
                double sgd_equiv = (double)H * s;
                printf("Done. %d outer iters (%d equiv SGD iters).\n", H, (int)sgd_equiv);
                printf("Total outer step time: %.3f ms  (%.4f ms/outer = %.4f ms/equiv-SGD-iter)\n",
                       total_step_ms, total_step_ms / H, total_step_ms / sgd_equiv);
                printf("[metric] kind=seed_final seed=%u loss=%.6e\n", seed, last_loss);
                fflush(stdout);
            }
        } // end seeds loop

        cudaProfilerStop();
    }
    return 0;
}
