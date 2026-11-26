#pragma once
// SGDBf16<Loss>: mini-batch SGD baseline with BF16 feature storage, on the
// 1D block-column partition of Section 4.2. One call to step() is one SGD
// iteration
//   x <- x + alpha * Y_j^T delta(Y_j x, y_{I_j}),   alpha = eta / b,
// with one margin AllReduce of b words. This is not Algorithm 1: there is no
// Gram matrix and no correction.
//
// Kernels and their precisions, labelled as in Table 3 where a precision
// choice has a counterpart in SGD:
//   u_A      feature storage         BF16  (d_A, d_Y)
//   u_r      margin GEMV             BF16 operands, FP32 accumulation
//   u_AR,r   margin AllReduce        BF16  (ncclBfloat16)
//   u_sigma  residual                FP32, stored in BF16  (residual_kernel_bf16)
//   u_g      descent-direction GEMV  BF16 operands, FP32 accumulation
//   u_x      weights and update      FP32
//
// These are the BF16 choices of Recipe C (ca_sgd_bf16_impl.hpp) applied to
// SGD. The FP32 weights are converted to BF16 for the margin GEMV, which
// stores its output in BF16, the format of the margin AllReduce. The residual
// kernel widens the reduced margin to FP32, evaluates delta in FP32, and
// rounds the result to BF16, the operand format of the descent-direction
// GEMV; Recipe C instead keeps the residual history in FP32 and converts a
// copy.
//
// The BF16-operand kernels request CUBLAS_COMPUTE_32F. FP32 accumulation
// inside them is assumed, as for Recipe C (Section 6), and is not checked by
// this code. Labels are stored in FP32.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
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
#include "../utils/libsvm_loader.hpp"

template<typename Loss>
struct SGDBf16 {
    CommContext& ctx;
    int m, n, n_local, b;
    unsigned long long rng_seed;

    __nv_bfloat16* d_A;           // m x n_local, BF16 features
    float*         d_x;           // n_local, FP32 weights
    float*         d_y;           // m, FP32 labels
    __nv_bfloat16* d_Y;           // b x n_local, BF16 sampled rows
    __nv_bfloat16* d_x_bf16;      // n_local, BF16 copy of d_x for the margin GEMV
    __nv_bfloat16* d_margin_bf16; // b, BF16 margin, reduced in place
    __nv_bfloat16* d_delta_bf16;  // b, BF16 residual
    float*         d_y_sampled;   // b, FP32 sampled labels
    float*         d_full_margin; // m, FP32 workspace of compute_loss
    float*         d_A_fp32_ref;  // m x n_local, FP32 features as supplied,
                                  // read only by compute_loss_ref; null if
                                  // constructed with keep_fp32_ref = false
    int*           d_rows;        // b, row indices

    DeviceScalars scalars;
    CapturedGraph graph_pre, graph_post;

    SGDBf16(CommContext& ctx_, int m_, int n_, int b_,
            float eta, unsigned long long rng_seed_,
            bool keep_fp32_ref = true)
        : ctx(ctx_),
          m(m_), n(n_), n_local(n_ / ctx_.world_size), b(b_),
          rng_seed(rng_seed_),
          scalars(ctx_.cublas, eta, b_)
    {
        CHECK_CUDA(cudaMalloc(&d_A,           (size_t)m * n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_x,           (size_t)n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y,           (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Y,           (size_t)b * n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_x_bf16,      (size_t)n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_margin_bf16, (size_t)b * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_delta_bf16,  (size_t)b * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_y_sampled,   (size_t)b * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_full_margin, (size_t)m * sizeof(float)));
        // The FP32 reference copy is as large as an FP32 feature matrix. A
        // caller that never evaluates compute_loss_ref can omit it.
        d_A_fp32_ref = nullptr;
        if (keep_fp32_ref)
            CHECK_CUDA(cudaMalloc(&d_A_fp32_ref, (size_t)m * n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_rows,        (size_t)b * sizeof(int)));

        graph_pre.capture(ctx.stream,  [this]{ step_pre_body(); });
        graph_post.capture(ctx.stream, [this]{ step_post_body(); });
    }

    ~SGDBf16() {
        cudaFree(d_A_fp32_ref);
        cudaFree(d_rows); cudaFree(d_full_margin);
        cudaFree(d_y_sampled);
        cudaFree(d_delta_bf16); cudaFree(d_margin_bf16);
        cudaFree(d_x_bf16); cudaFree(d_Y); cudaFree(d_y);
        cudaFree(d_x); cudaFree(d_A);
    }

    SGDBf16(const SGDBf16&)            = delete;
    SGDBf16& operator=(const SGDBf16&) = delete;

    void set_data(const float* h_A_local, const float* h_y) {
        size_t N = (size_t)m * n_local;
        std::vector<__nv_bfloat16> h_bf16(N);
        for (size_t i = 0; i < N; ++i) h_bf16[i] = __float2bfloat16(h_A_local[i]);
        CHECK_CUDA(cudaMemcpy(d_A, h_bf16.data(),
                              N * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y, h_y,
                              (size_t)m * sizeof(float), cudaMemcpyHostToDevice));
        // compute_loss_ref evaluates the objective on the FP32 features as
        // supplied, not on the BF16-rounded d_A, so that objective values of
        // different recipes refer to the same matrix.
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

    // Sample b rows, gather them and their labels, and form the local margin
    // Y_j x. Recorded once as a CUDA graph by the constructor.
    void step_pre_body() {
        int Tb = min(128, ((b      + 31) / 32) * 32);
        int Tn = min(128, ((n_local + 31) / 32) * 32);
        increment_counter<<<1, 1, 0, ctx.stream>>>(scalars.d_iter);
        sample_rows_kernel<<<(b + Tb - 1) / Tb, Tb, 0, ctx.stream>>>(
            d_rows, b, m, rng_seed, scalars.d_iter);
        dim3 blk(Tb), grd(n_local, (b + Tb - 1) / Tb);
        gather_rows_bf16_kernel<<<grd, blk, 0, ctx.stream>>>(
            d_A, d_Y, d_rows, m, b, n_local);
        gather_y_kernel<<<(b + Tb - 1) / Tb, Tb, 0, ctx.stream>>>(
            d_y, d_y_sampled, d_rows, b);
        fp32_to_bf16_kernel<<<(n_local + Tn - 1) / Tn, Tn, 0, ctx.stream>>>(
            d_x, d_x_bf16, n_local);
        NVTX_PUSH("sgd_bf16/margin_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  b, 1, n_local,
                                  scalars.d_one,
                                  d_Y,           CUDA_R_16BF, b,
                                  d_x_bf16,      CUDA_R_16BF, n_local,
                                  scalars.d_zero,
                                  d_margin_bf16, CUDA_R_16BF, b,
                                  CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
    }

    // Margin AllReduce in BF16 (Assumption 5.3 models the reduction).
    void do_allreduce() {
        NVTX_PUSH("sgd_bf16/allreduce_margin");
        CHECK_NCCL(ncclAllReduce(d_margin_bf16, d_margin_bf16, b,
                                 ncclBfloat16, ncclSum, ctx.comm, ctx.stream));
        NVTX_POP();
    }

    // Residual d_j = delta(Y_j x, y_{I_j}), then x <- x + alpha * Y_j^T d_j
    // in one GEMM whose epilogue scales and adds into the FP32 weights.
    // Recorded once as a CUDA graph by the constructor.
    void step_post_body() {
        int Tb = min(128, ((b + 31) / 32) * 32);
        NVTX_PUSH("sgd_bf16/residual");
        residual_kernel_bf16<Loss><<<(b + Tb - 1) / Tb, Tb, 0, ctx.stream>>>(
            d_margin_bf16, d_y_sampled, d_delta_bf16, b);
        NVTX_POP();
        NVTX_PUSH("sgd_bf16/grad_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  n_local, 1, b,
                                  scalars.d_scale,
                                  d_Y,          CUDA_R_16BF, b,
                                  d_delta_bf16, CUDA_R_16BF, b,
                                  scalars.d_one,
                                  d_x,          CUDA_R_32F,  n_local,
                                  CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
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
        metrics::emit_startup_sgd(ctx.world_rank, "sgd_bf16", Loss::name,
                                  ctx.world_size, m, n, n_local, b,
                                  A_F, A_local_F);
    }

    void report_iter_metrics(unsigned seed, int it, float loss_val,
                              double loss_ref = std::nan("")) {
        float x_2     = metrics::global_l2(ctx.cublas, d_x, n_local);
        float delta_2 = metrics::local_l2_bf16(ctx.cublas, ctx.stream, d_delta_bf16, b);
        metrics::emit_iter_sgd(ctx.world_rank, "sgd_bf16", seed, it, x_2, delta_2, loss_val, loss_ref);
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

    float compute_loss() {
        int Tn = min(128, ((n_local + 31) / 32) * 32);
        fp32_to_bf16_kernel<<<(n_local + Tn - 1) / Tn, Tn, 0, ctx.stream>>>(
            d_x, d_x_bf16, n_local);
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
};

// Training driver

template<typename Loss>
int run_sgd_bf16(int argc, char** argv) {
    int         m             = 4096;
    int         n             = 256;
    int         b             = 32;
    int         H             = 200;
    float       eta           = 0.1f;
    unsigned    seed          = 42;
    int         log_every     = 20;
    bool        metrics_on    = false;
    bool        normalize_rows = false;
    float       data_pow         = 0.0f;
    float       data_tail        = 0.0f;
    float       data_cluster_eps = 0.0f;
    int         data_cluster_k   = 0;
    unsigned    data_cluster_seed = 0u;
    std::string data_path;

    int my_rank; MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if      (a == "--m"              && i+1 < argc) m              = atoi(argv[++i]);
        else if (a == "--n"              && i+1 < argc) n              = atoi(argv[++i]);
        else if (a == "--b"              && i+1 < argc) b              = atoi(argv[++i]);
        else if (a == "--H"              && i+1 < argc) H              = atoi(argv[++i]);
        else if (a == "--eta"            && i+1 < argc) eta            = atof(argv[++i]);
        else if (a == "--seed"           && i+1 < argc) seed           = atoi(argv[++i]);
        else if (a == "--log-every"      && i+1 < argc) log_every      = atoi(argv[++i]);
        else if (a == "--data"           && i+1 < argc) data_path      = argv[++i];
        else if (a == "--metrics")                       metrics_on     = true;
        else if (a == "--normalize-rows")                normalize_rows = true;
        else if (a == "--data-pow"       && i+1 < argc) data_pow       = atof(argv[++i]);
        else if (a == "--data-tail"      && i+1 < argc) data_tail      = atof(argv[++i]);
        else if (a == "--data-cluster-eps" && i+1 < argc) data_cluster_eps = atof(argv[++i]);
        else if (a == "--data-cluster-k"   && i+1 < argc) data_cluster_k   = atoi(argv[++i]);
        else if (a == "--data-cluster-seed" && i+1 < argc) data_cluster_seed = (unsigned)atoi(argv[++i]);
        else if (a == "--loss"           && i+1 < argc) ++i;
    }

    validate_cli_args(m, n, b, /*s=*/1, H, log_every, my_rank);
    validate_eta(eta, my_rank);

    {
        CommContext ctx;
        std::vector<float> h_A_local, h_y;
        int n_local;

        if (!data_path.empty()) {
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[sgd_bf16] loading %s ...\n", data_path.c_str());
            auto d = load_libsvm(data_path.c_str(), ctx.world_rank, ctx.world_size,
                                 normalize_rows, Loss::label_mode, Loss::name);
            m = d.m; n = d.n; n_local = n / ctx.world_size;
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[sgd_bf16] loaded: m=%d n=%d n_local=%d\n",
                             m, n, n_local);
            h_A_local = std::move(d.A);
            h_y       = std::move(d.y);
        } else {
        if (n % ctx.world_size != 0) {
            if (ctx.world_rank == 0)
                fprintf(stderr, "n=%d must be divisible by P=%d\n", n, ctx.world_size);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        n_local = n / ctx.world_size;
        h_A_local.resize((size_t)m * n_local);
        h_y.resize(m);
        generate_synthetic<Loss>(h_A_local.data(), h_y.data(),
                                 m, n_local, ctx.world_rank * n_local, n, seed,
                                 data_pow, data_tail,
                                 data_cluster_eps, data_cluster_k,
                                 data_cluster_seed);
        }

        SGDBf16<Loss> sgd(ctx, m, n, b, eta, (unsigned long long)(seed + 1000),
                          metrics_on);
        sgd.set_data(h_A_local.data(), h_y.data());
        sgd.warmup();

        if (ctx.world_rank == 0) {
            printf("SGD BF16 [%s]: m=%d  n=%d  P=%d  n_local=%d  b=%d  H=%d  eta=%.4f\n",
                   Loss::name, m, n, ctx.world_size, n_local, b, H, eta);
            fflush(stdout);
        }
        // Row-norm diagnostic for Assumption 5.1; see audit_row_norms.
        {
            bool expect_unit = data_path.empty()
                ? (data_tail == 0.0f)
                : normalize_rows;
            audit_row_norms(h_A_local.data(), m, n_local, expect_unit, ctx.world_rank);
        }
        if (metrics_on) sgd.report_startup_metrics();

        cudaProfilerStart();

        cudaEvent_t ev_batch_start, ev_batch_stop;
        CHECK_CUDA(cudaEventCreate(&ev_batch_start));
        CHECK_CUDA(cudaEventCreate(&ev_batch_stop));
        double total_step_ms = 0.0;
        bool batch_active = false;

        for (int iter = 0; iter < H; ++iter) {
            if (!batch_active) {
                CHECK_CUDA(cudaEventRecord(ev_batch_start, ctx.stream));
                batch_active = true;
            }
            sgd.step();
            if (iter % log_every == 0 || iter == H - 1) {
                CHECK_CUDA(cudaEventRecord(ev_batch_stop, ctx.stream));
                float loss = sgd.compute_loss();
                float batch_ms = 0.f;
                CHECK_CUDA(cudaEventElapsedTime(&batch_ms, ev_batch_start, ev_batch_stop));
                total_step_ms += batch_ms;
                batch_active = false;
                if (ctx.world_rank == 0) {
                    printf("  iter %4d  loss=%.6f\n", iter, loss);
                    fflush(stdout);
                }
                if (metrics_on) {
                    double loss_ref = sgd.compute_loss_ref();
                    sgd.report_iter_metrics(seed, iter, loss, loss_ref);
                }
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

        if (ctx.world_rank == 0) {
            printf("Done. Total step time: %.3f ms  (%.4f ms/iter)\n",
                   total_step_ms, total_step_ms / H);
            fflush(stdout);
        }
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));
        cudaProfilerStop();
    }
    return 0;
}
