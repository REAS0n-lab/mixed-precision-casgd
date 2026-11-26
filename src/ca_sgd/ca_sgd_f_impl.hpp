#pragma once
// CASGD_F<Loss>: mixed-precision CA-SGD, Recipe F of the paper (Table 5).
// One call to step() is one outer iteration of Algorithm 1.
//
// Precision choices (Section 3.3, Table 3) and the kernels that realize them:
//   u_A      feature storage         FP16  (d_A, d_Y)
//   u_r      base margin GEMV        FP16 operands and output, CUBLAS_COMPUTE_16F
//   u_G      Gram matrix GEMM        FP16 operands and output, CUBLAS_COMPUTE_16F
//   u_AR,r   margin AllReduce        FP16  (ncclFloat16)
//   u_AR,G   Gram matrix AllReduce   FP32  (ncclFloat32)
//   u_c      correction              FP32  (cublasSgemv)
//   u_sigma  residual                FP32  (residual_inner_kernel)
//   u_g      descent-direction GEMV  FP16 operands and output, CUBLAS_COMPUTE_16F
//   u_x      weights and update      FP32  (fp16_axpy_to_fp32_kernel)
//
// The three FP16 kernels are cublasGemmEx calls that request
// CUBLAS_COMPUTE_16F, a compute and intermediate storage precision of at
// least FP16 (Section 6). FP16 accumulation inside them, with the factor
// gamma_q^(u_FP16) of Eq. (1), is an assumption of the analysis; this code
// does not check it.
//
// The margin GEMV reads an FP16 copy of the FP32 weights, and the
// descent-direction GEMV an FP16 copy of the FP32 residual history: one
// operand conversion each. The FP16 output of the Gram matrix GEMM is widened
// to FP32, which is exact, before the Gram matrix AllReduce. The descent
// direction is stored in FP16 and added to the FP32 weights by a separate
// kernel, so lines 16 and 17 of Algorithm 1 are two kernels here.
//
// --gemm-scale-in <c> (default 1) is an overflow mitigation for the FP16
// kernels; it is not one of the precision choices of Table 5. set_data stores
// fl_FP16(c * A) in d_A, so every operand gathered from d_A carries the
// factor c. The GEMM scalars remove it from the outputs: alpha = 1/c in the
// margin and descent-direction GEMVs and in compute_loss, alpha = 1/c^2 in
// the Gram matrix GEMM. These scalars are rounded to FP16, except the FP32
// scalar of compute_loss. With c = 1, d_A holds the FP16-rounded features and
// every one of these scalars equals 1.
//
// Labels are stored in FP32.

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
#include <cuda_fp16.h>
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

template<typename Loss>
struct CASGD_F {
    CommContext& ctx;
    int   m, n, n_local, b, s;
    float gemm_scale_in;
    unsigned long long rng_seed;

    __half* d_A;            // m x n_local, FP16 features times gemm_scale_in
    float*  d_x;            // n_local, FP32 weights
    float*  d_y;            // m, FP32 labels
    __half* d_Y;            // sb x n_local, FP16 sampled rows
    __half* d_x_fp16;       // n_local, FP16 copy of d_x for the margin GEMV
    __half* d_r_fp16;       // sb, FP16 base margin, reduced in place
    __half* d_G_fp16;       // sb x sb, FP16 output of the Gram matrix GEMM
    float*  d_G;            // sb x sb, FP32 copy of d_G_fp16, reduced in place
    float*  d_delta;        // sb, FP32 corrected margins, then residuals
    __half* d_delta_fp16;   // sb, FP16 copy of the residual history
    __half* d_grad_fp16;    // n_local, FP16 descent direction Y^T d
    float*  d_y_sampled;    // sb, FP32 sampled labels
    float*  d_full_margin;  // m, FP32 workspace of compute_loss
    int*    d_rows;         // sb, row indices
    float*  d_A_fp32_ref;   // m x n_local, FP32 features as supplied (no
                            // factor gemm_scale_in), read only by
                            // compute_loss_ref; null if constructed
                            // with keep_fp32_ref = false

    // Device scalars of the cublasGemmEx calls. The cuBLAS handle is in
    // device pointer mode (set by DeviceScalars), so alpha and beta must
    // point to device memory.
    __half* d_one_h_inv1;   // FP16, 1 / gemm_scale_in: alpha of the margin
                            // and descent-direction GEMVs
    __half* d_one_h_inv2;   // FP16, 1 / gemm_scale_in^2: alpha of the Gram
                            // matrix GEMM
    __half* d_zero_h;       // FP16, 0: beta of the FP16 kernels
    float*  d_alpha_loss;   // FP32, 1 / gemm_scale_in: alpha of compute_loss
    // Effective step size alpha = eta / b of the weight update. The
    // descent-direction GEMV has already removed the factor gemm_scale_in,
    // so this scalar carries no compensation.
    float   eta_over_b;

    DeviceScalars scalars;
    CapturedGraph graph_pre, graph_post;

    CASGD_F(CommContext& ctx_, int m_, int n_, int b_, int s_,
            float eta, unsigned long long rng_seed_,
            float gemm_scale_in_,
            bool keep_fp32_ref = true)
        : ctx(ctx_),
          m(m_), n(n_), n_local(n_ / ctx_.world_size), b(b_), s(s_),
          gemm_scale_in(gemm_scale_in_),
          rng_seed(rng_seed_),
          eta_over_b(eta / (float)b_),
          scalars(ctx_.cublas, eta, b_)
    {
        int sb = s * b;
        CHECK_CUDA(cudaMalloc(&d_A,           (size_t)m * n_local * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_x,           (size_t)n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y,           (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Y,           (size_t)sb * n_local * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_x_fp16,      (size_t)n_local * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_r_fp16,      (size_t)sb * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_G_fp16,      (size_t)sb * sb * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_G,           (size_t)sb * sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_delta,       (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_delta_fp16,  (size_t)sb * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_grad_fp16,   (size_t)n_local * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_y_sampled,   (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_full_margin, (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_rows,        (size_t)sb * sizeof(int)));
        // The FP32 reference copy is as large as an FP32 feature matrix. A
        // caller that never evaluates compute_loss_ref can omit it.
        d_A_fp32_ref = nullptr;
        if (keep_fp32_ref)
            CHECK_CUDA(cudaMalloc(&d_A_fp32_ref, (size_t)m * n_local * sizeof(float)));

        CHECK_CUDA(cudaMalloc(&d_one_h_inv1,  sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_one_h_inv2,  sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_zero_h,      sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_alpha_loss,  sizeof(float)));
        float h_alpha_loss = 1.0f / gemm_scale_in;
        CHECK_CUDA(cudaMemcpy(d_alpha_loss, &h_alpha_loss, sizeof(float),
                              cudaMemcpyHostToDevice));
        __half h_inv1 = __float2half(1.0f / gemm_scale_in);
        __half h_inv2 = __float2half(1.0f / (gemm_scale_in * gemm_scale_in));
        __half h_zero = __float2half(0.0f);
        CHECK_CUDA(cudaMemcpy(d_one_h_inv1, &h_inv1, sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_one_h_inv2, &h_inv2, sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_zero_h,     &h_zero, sizeof(__half), cudaMemcpyHostToDevice));

        graph_pre.capture(ctx.stream,  [this]{ step_pre_body(); });
        graph_post.capture(ctx.stream, [this]{ step_post_body(); });
    }

    ~CASGD_F() {
        cudaFree(d_alpha_loss);
        cudaFree(d_zero_h); cudaFree(d_one_h_inv2); cudaFree(d_one_h_inv1);
        cudaFree(d_A_fp32_ref);
        cudaFree(d_rows); cudaFree(d_full_margin);
        cudaFree(d_y_sampled);
        cudaFree(d_grad_fp16); cudaFree(d_delta_fp16); cudaFree(d_delta);
        cudaFree(d_G); cudaFree(d_G_fp16); cudaFree(d_r_fp16);
        cudaFree(d_x_fp16); cudaFree(d_Y); cudaFree(d_y);
        cudaFree(d_x); cudaFree(d_A);
    }

    CASGD_F(const CASGD_F&)            = delete;
    CASGD_F& operator=(const CASGD_F&) = delete;

    void set_data(const float* h_A_local, const float* h_y) {
        // d_A = fl_FP16(gemm_scale_in * A), with the product formed in FP32 on
        // the host. d_one_h_inv1 and d_one_h_inv2 remove the factor from the
        // kernel outputs.
        size_t N = (size_t)m * n_local;
        std::vector<__half> h_fp16(N);
        for (size_t i = 0; i < N; ++i)
            h_fp16[i] = __float2half(h_A_local[i] * gemm_scale_in);
        CHECK_CUDA(cudaMemcpy(d_A, h_fp16.data(),
                              N * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y, h_y,
                              (size_t)m * sizeof(float), cudaMemcpyHostToDevice));
        // compute_loss_ref evaluates the objective on the FP32 features as
        // supplied, not on the scaled and FP16-rounded d_A, so that objective
        // values of different recipes refer to the same matrix.
        if (d_A_fp32_ref)
            CHECK_CUDA(cudaMemcpy(d_A_fp32_ref, h_A_local,
                                  N * sizeof(float), cudaMemcpyHostToDevice));
    }

    void init_weights_zero() {
        CHECK_CUDA(cudaMemset(d_x, 0, n_local * sizeof(float)));
    }

    void get_weights(float* h_x) {
        CHECK_CUDA(cudaMemcpy(h_x, d_x, n_local * sizeof(float),
                              cudaMemcpyDeviceToHost));
    }

    // Algorithm 1, lines 1-4: sample, gather, base margin GEMV, and Gram
    // matrix GEMM. Recorded once as a CUDA graph by the constructor.
    void step_pre_body() {
        int sb  = s * b;
        int Tsb = min(128, ((sb      + 31) / 32) * 32);
        int Tn  = min(128, ((n_local + 31) / 32) * 32);
        int Tg  = min(128, ((sb*sb   + 31) / 32) * 32);
        increment_counter<<<1, 1, 0, ctx.stream>>>(scalars.d_iter);
        sample_rows_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_rows, sb, m, rng_seed, scalars.d_iter);
        dim3 blk(Tsb), grd(n_local, (sb + Tsb - 1) / Tsb);
        gather_rows_fp16_kernel<<<grd, blk, 0, ctx.stream>>>(
            d_A, d_Y, d_rows, m, sb, n_local);
        gather_y_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_y, d_y_sampled, d_rows, sb);
        fp32_to_fp16_kernel<<<(n_local + Tn - 1) / Tn, Tn, 0, ctx.stream>>>(
            d_x, d_x_fp16, n_local);
        // Line 3: r_loc = (1/c) * (c Y) x with c = gemm_scale_in; d_Y holds
        // c Y.
        NVTX_PUSH("casgd_f/margin_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  sb, 1, n_local,
                                  d_one_h_inv1,
                                  d_Y,      CUDA_R_16F, sb,
                                  d_x_fp16, CUDA_R_16F, n_local,
                                  d_zero_h,
                                  d_r_fp16, CUDA_R_16F, sb,
                                  CUBLAS_COMPUTE_16F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
        // Line 4: G_loc = (1/c^2) * (c Y) (c Y)^T, stored in FP16.
        NVTX_PUSH("casgd_f/gram_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_T,
                                  sb, sb, n_local,
                                  d_one_h_inv2,
                                  d_Y, CUDA_R_16F, sb,
                                  d_Y, CUDA_R_16F, sb,
                                  d_zero_h,
                                  d_G_fp16, CUDA_R_16F, sb,
                                  CUBLAS_COMPUTE_16F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
        // Exact widening of G_loc to the FP32 buffer that the Gram matrix
        // AllReduce and the correction read.
        size_t G_elems = (size_t)sb * sb;
        fp16_to_fp32_kernel<<<(G_elems + Tg - 1) / Tg, Tg, 0, ctx.stream>>>(
            d_G_fp16, d_G, G_elems);
    }

    // Algorithm 1, line 5: one grouped NCCL call reduces the margin in FP16
    // and the Gram matrix in FP32 (Assumption 5.3 models each reduction).
    void do_allreduce() {
        int sb = s * b;
        NVTX_PUSH("casgd_f/allreduce_r_G");
        CHECK_NCCL(ncclGroupStart());
        CHECK_NCCL(ncclAllReduce(d_r_fp16, d_r_fp16, sb,
                                 ncclFloat16, ncclSum, ctx.comm, ctx.stream));
        CHECK_NCCL(ncclAllReduce(d_G, d_G, (size_t)sb * sb,
                                 ncclFloat32, ncclSum, ctx.comm, ctx.stream));
        CHECK_NCCL(ncclGroupEnd());
        NVTX_POP();
    }

    // Algorithm 1, lines 6-17: inner recurrence, descent direction, and
    // weight update. Recorded once as a CUDA graph by the constructor.
    void step_post_body() {
        int sb  = s * b;
        int Tsb = min(128, ((sb + 31) / 32) * 32);
        int Tn  = min(128, ((n_local + 31) / 32) * 32);
        int bt  = min(128, ((b  + 31) / 32) * 32);
        fp16_to_fp32_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_r_fp16, d_delta, sb);
        NVTX_PUSH("casgd_f/inner_loop");
        for (int j = 0; j < s; ++j) {
            if (j > 0) {
                // Line 11: z_j = r_j + alpha * G_{j,<j} d_{<j}. The GEMV
                // scales by alpha and adds r_j in its epilogue, which the
                // model of Section 3.2 charges as at most two roundings.
                CHECK_CUBLAS(cublasSgemv(ctx.cublas, CUBLAS_OP_N,
                                         b, j * b,
                                         scalars.d_scale,
                                         d_G + j * b, sb,
                                         d_delta, 1,
                                         scalars.d_one, d_delta + j * b, 1));
            }
            // Line 13: d_j = delta(z_j, y_j), overwriting z_j.
            residual_inner_kernel<Loss><<<(b + bt - 1) / bt, bt, 0, ctx.stream>>>(
                d_delta + j * b, d_y_sampled + j * b, b);
        }
        NVTX_POP();
        // Line 16: g_loc = (1/c) * (c Y)^T d with c = gemm_scale_in, from an
        // FP16 copy of the residual history, stored in FP16.
        fp32_to_fp16_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_delta, d_delta_fp16, sb);
        NVTX_PUSH("casgd_f/grad_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  n_local, 1, sb,
                                  d_one_h_inv1,
                                  d_Y,          CUDA_R_16F, sb,
                                  d_delta_fp16, CUDA_R_16F, sb,
                                  d_zero_h,
                                  d_grad_fp16,  CUDA_R_16F, n_local,
                                  CUBLAS_COMPUTE_16F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
        // Line 17: x <- x + alpha * g_loc in FP32, with g_loc widened from
        // FP16.
        fp16_axpy_to_fp32_kernel<<<(n_local + Tn - 1) / Tn, Tn, 0, ctx.stream>>>(
            d_grad_fp16, d_x, eta_over_b, n_local);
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

    // Reports ||A||_F of the stored FP16 matrix, the operand the kernels
    // read (it includes the factor gemm_scale_in), not of the FP32 input.
    void report_startup_metrics() {
        size_t N = (size_t)m * n_local;
        float A_local_F = metrics::local_l2_fp16_chunked(ctx.cublas, ctx.stream, d_A, N);
        float A_F       = metrics::global_l2_fp16(ctx.cublas, ctx.stream, d_A, N);
        metrics::emit_startup_ca(ctx.world_rank, "ca_sgd_f", Loss::name,
                                 ctx.world_size, m, n, n_local, b, s,
                                 A_F, A_local_F);
    }

    void report_iter_metrics(unsigned seed, int it, float loss_val,
                              double loss_ref = std::nan("")) {
        int sb = s * b;
        float x_2     = metrics::global_l2(ctx.cublas, d_x, n_local);
        float r_2     = metrics::local_l2_fp16(ctx.cublas, ctx.stream, d_r_fp16, sb);
        float G_F     = metrics::frobenius_replicated(ctx.cublas, d_G, sb * sb);
        float delta_2 = metrics::frobenius_replicated(ctx.cublas, d_delta, sb);
        auto coh      = metrics::gram_coherence(ctx.stream, d_G, sb, b);
        metrics::emit_iter_ca_coherence(ctx.world_rank, "ca_sgd_f", seed, it,
                                        x_2, r_2, G_F, delta_2, loss_val,
                                        coh.first, coh.second, loss_ref);
    }

    // Objective on the recipe's stored operands (d_A and an FP16 copy of the
    // weights), with CUBLAS_COMPUTE_32F and an FP32 output. Its value does
    // not enter the iteration. alpha = 1 / gemm_scale_in removes the factor
    // carried by d_A.
    float compute_loss() {
        int Tn = min(128, ((n_local + 31) / 32) * 32);
        fp32_to_fp16_kernel<<<(n_local + Tn - 1) / Tn, Tn, 0, ctx.stream>>>(
            d_x, d_x_fp16, n_local);
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  m, 1, n_local,
                                  d_alpha_loss,
                                  d_A,      CUDA_R_16F, m,
                                  d_x_fp16, CUDA_R_16F, n_local,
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
    // Its FP64 workspace is allocated on first use. It reads d_A_fp32_ref, which
    // the drivers allocate only for runs with --metrics.
    std::unique_ptr<metrics::LossRefFP64> loss_ref64;

    double compute_loss_ref() {
        if (!d_A_fp32_ref) {
            fprintf(stderr, "[rank %d] compute_loss_ref: no FP32 reference copy "
                            "(constructed with keep_fp32_ref = false)\n", g_rank);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (!loss_ref64) {
            loss_ref64.reset(new metrics::LossRefFP64(
                ctx.cublas, ctx.comm, ctx.stream,
                d_A_fp32_ref, d_y, m, n_local));
        }
        return loss_ref64->eval<Loss>(d_x);
    }
};

// Training driver

#include "../utils/libsvm_loader.hpp"
#include <sstream>

template<typename Loss>
int run_ca_sgd_f(int argc, char** argv) {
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
    float    gemm_scale_in = 1.0f;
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
        else if (a == "--gemm-scale-in"  && i+1 < argc) gemm_scale_in  = atof(argv[++i]);
        else if (a == "--loss"           && i+1 < argc) ++i;
    }

    validate_cli_args(m, n, b, s, H, log_every, my_rank);
    validate_eta(eta, my_rank);
    if (!std::isfinite(gemm_scale_in) || gemm_scale_in <= 1e-6f) {
        if (my_rank == 0) {
            std::fprintf(stderr,
                "[FATAL] invalid CLI argument: --gemm-scale-in must be finite "
                "and > 1e-6 (got %.6g). Zero or tiny values cause divide-by-zero "
                "/ overflow in the FP16 GEMM rescale. Aborting.\n",
                gemm_scale_in);
        }
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    {
        CommContext ctx;

        std::vector<float> h_A_base, h_y_base;
        if (!data_path.empty()) {
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[ca_sgd_f] loading %s ...\n", data_path.c_str());
            auto d = load_libsvm(data_path.c_str(), ctx.world_rank, ctx.world_size,
                                 normalize_rows, Loss::label_mode, Loss::name);
            m = d.m; n = d.n;
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[ca_sgd_f] loaded: m=%d n=%d n_local=%d\n",
                             m, n, n / ctx.world_size);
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

            CASGD_F<Loss> casgd(ctx, m, n, b, s, eta,
                                (unsigned long long)(seed + 1000), gemm_scale_in,
                                metrics_on);
            casgd.set_data(A_ptr, y_ptr);
            casgd.warmup();

            if (ctx.world_rank == 0) {
                printf("CA-SGD Config F (FP16 storage + FP16-accum GEMMs) [%s]: m=%d  n=%d  P=%d  "
                       "n_local=%d  b=%d  s=%d  sb=%d  H=%d  eta=%.4f  seed=%u  scale_in=%.3g\n",
                       Loss::name, m, n, ctx.world_size, n_local, b, s, sb, H, eta, seed,
                       gemm_scale_in);
                printf("Gram AllReduce (FP32): %.1f MB  |  Margin AllReduce (FP16): %.1f KB\n",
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
        }

        cudaProfilerStop();
    }
    return 0;
}
