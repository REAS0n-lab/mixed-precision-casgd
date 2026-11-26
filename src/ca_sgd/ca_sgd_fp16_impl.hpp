#pragma once
// CASGD_FP16<Loss>: mixed-precision CA-SGD, Recipe E of the paper (Table 5).
// One call to step() is one outer iteration of Algorithm 1.
//
// Precision choices (Section 3.3, Table 3) and the kernels that realize them:
//   u_A      feature storage         FP16  (d_A, d_Y)
//   u_r      base margin GEMV        FP16 operands, FP32 accumulation
//   u_G      Gram matrix GEMM        FP16 operands, FP32 accumulation, FP32 output
//   u_AR,r   margin AllReduce        FP16  (ncclFloat16)
//   u_AR,G   Gram matrix AllReduce   FP32  (ncclFloat32)
//   u_c      correction              FP32  (cublasSgemv)
//   u_sigma  residual                FP32  (residual_inner_kernel)
//   u_g      descent-direction GEMV  FP16 operands, FP32 accumulation
//   u_x      weights and update      FP32
//
// Recipe E is Recipe C (ca_sgd_bf16_impl.hpp) with FP16 in place of BF16
// (Section 6). The conversions at kernel entry are those of Recipe C: the
// FP32 weights are converted to FP16 for the margin GEMV, the FP32 residual
// history is converted to FP16 for the descent-direction GEMV, and the Gram
// matrix GEMM reads the stored FP16 block twice with no conversion. The
// margin GEMV stores its output in FP16; Section 3.2 charges that conversion
// to the margin AllReduce.
//
// The FP16-operand kernels are cublasGemmEx calls with CUDA_R_16F operands
// that request CUBLAS_COMPUTE_32F. FP32 accumulation is what Table 5 records
// for them; the code requests it and does not check it. Eq. (3) gives the
// kernel factor for BF16 operands only, and no closed form for phi_r, phi_G,
// phi_g is stated here for FP16 operands.
//
// FP16 has a narrower exponent range than BF16 and FP32 (largest finite
// value 65504). The rounding model of Section 3.2 excludes overflow, and
// this code does not test for it. Labels are stored in FP32.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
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
struct CASGD_FP16 {
    CommContext& ctx;
    int m, n, n_local, b, s;
    unsigned long long rng_seed;

    __half* d_A;            // m x n_local, FP16 features
    float*  d_x;            // n_local, FP32 weights
    float*  d_y;            // m, FP32 labels
    __half* d_Y;            // sb x n_local, FP16 sampled rows
    __half* d_x_fp16;       // n_local, FP16 copy of d_x for the margin GEMV
    __half* d_r_fp16;       // sb, FP16 base margin, reduced in place
    float*  d_G;            // sb x sb, FP32 Gram matrix, reduced in place
    float*  d_delta;        // sb, FP32 corrected margins, then residuals
    __half* d_delta_fp16;   // sb, FP16 copy of the residual history
    float*  d_y_sampled;    // sb, FP32 sampled labels
    float*  d_full_margin;  // m, FP32 workspace of compute_loss
    int*    d_rows;         // sb, row indices
    float*  d_A_fp32_ref;   // m x n_local, FP32 features as supplied,
                            // read only by compute_loss_ref

    DeviceScalars scalars;
    CapturedGraph graph_pre, graph_post;

    CASGD_FP16(CommContext& ctx_, int m_, int n_, int b_, int s_,
               float eta, unsigned long long rng_seed_)
        : ctx(ctx_),
          m(m_), n(n_), n_local(n_ / ctx_.world_size), b(b_), s(s_),
          rng_seed(rng_seed_),
          scalars(ctx_.cublas, eta, b_)
    {
        int sb = s * b;
        CHECK_CUDA(cudaMalloc(&d_A,           (size_t)m * n_local * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_x,           (size_t)n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y,           (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Y,           (size_t)sb * n_local * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_x_fp16,      (size_t)n_local * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_r_fp16,      (size_t)sb * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_G,           (size_t)sb * sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_delta,       (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_delta_fp16,  (size_t)sb * sizeof(__half)));
        CHECK_CUDA(cudaMalloc(&d_y_sampled,   (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_full_margin, (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_rows,        (size_t)sb * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_A_fp32_ref,  (size_t)m * n_local * sizeof(float)));

        graph_pre.capture(ctx.stream,  [this]{ step_pre_body(); });
        graph_post.capture(ctx.stream, [this]{ step_post_body(); });
    }

    ~CASGD_FP16() {
        cudaFree(d_A_fp32_ref);
        cudaFree(d_rows); cudaFree(d_full_margin);
        cudaFree(d_y_sampled);
        cudaFree(d_delta_fp16); cudaFree(d_delta);
        cudaFree(d_G); cudaFree(d_r_fp16);
        cudaFree(d_x_fp16); cudaFree(d_Y); cudaFree(d_y);
        cudaFree(d_x); cudaFree(d_A);
    }

    CASGD_FP16(const CASGD_FP16&)            = delete;
    CASGD_FP16& operator=(const CASGD_FP16&) = delete;

    void set_data(const float* h_A_local, const float* h_y) {
        size_t N = (size_t)m * n_local;
        std::vector<__half> h_fp16(N);
        for (size_t i = 0; i < N; ++i)
            h_fp16[i] = __float2half(h_A_local[i]);
        CHECK_CUDA(cudaMemcpy(d_A, h_fp16.data(),
                              N * sizeof(__half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_y, h_y,
                              (size_t)m * sizeof(float), cudaMemcpyHostToDevice));
        // compute_loss_ref evaluates the objective on the FP32 features as
        // supplied, not on the FP16-rounded d_A, so that objective values of
        // different recipes refer to the same matrix.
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
        NVTX_PUSH("casgd_fp16/margin_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  sb, 1, n_local,
                                  scalars.d_one,
                                  d_Y,      CUDA_R_16F, sb,
                                  d_x_fp16, CUDA_R_16F, n_local,
                                  scalars.d_zero,
                                  d_r_fp16, CUDA_R_16F, sb,
                                  CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
        NVTX_PUSH("casgd_fp16/gram_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_T,
                                  sb, sb, n_local,
                                  scalars.d_one,
                                  d_Y, CUDA_R_16F, sb,
                                  d_Y, CUDA_R_16F, sb,
                                  scalars.d_zero,
                                  d_G, CUDA_R_32F, sb,
                                  CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        NVTX_POP();
    }

    // Algorithm 1, line 5: one grouped NCCL call reduces the margin in FP16
    // and the Gram matrix in FP32 (Assumption 5.3 models each reduction).
    void do_allreduce() {
        int sb = s * b;
        NVTX_PUSH("casgd_fp16/allreduce_r_G");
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
        int bt  = min(128, ((b  + 31) / 32) * 32);
        fp16_to_fp32_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_r_fp16, d_delta, sb);
        NVTX_PUSH("casgd_fp16/inner_loop");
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
        // Lines 16-17, fused as in Recipe C: x <- x + alpha * Y^T d in one
        // GEMM whose epilogue scales and adds into the FP32 weights.
        fp32_to_fp16_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_delta, d_delta_fp16, sb);
        NVTX_PUSH("casgd_fp16/grad_gemm");
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  n_local, 1, sb,
                                  scalars.d_scale,
                                  d_Y,          CUDA_R_16F, sb,
                                  d_delta_fp16, CUDA_R_16F, sb,
                                  scalars.d_one,
                                  d_x,          CUDA_R_32F, n_local,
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

    // Reports ||A||_F of the stored FP16 matrix, the operand the kernels
    // read, not of the FP32 input.
    void report_startup_metrics() {
        size_t N = (size_t)m * n_local;
        float A_local_F = metrics::local_l2_fp16_chunked(ctx.cublas, ctx.stream, d_A, N);
        float A_F       = metrics::global_l2_fp16(ctx.cublas, ctx.stream, d_A, N);
        metrics::emit_startup_ca(ctx.world_rank, "ca_sgd_fp16", Loss::name,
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
        metrics::emit_iter_ca_coherence(ctx.world_rank, "ca_sgd_fp16", seed, it,
                                        x_2, r_2, G_F, delta_2, loss_val,
                                        coh.first, coh.second, loss_ref);
    }

    float compute_loss() {
        int Tn = min(128, ((n_local + 31) / 32) * 32);
        fp32_to_fp16_kernel<<<(n_local + Tn - 1) / Tn, Tn, 0, ctx.stream>>>(
            d_x, d_x_fp16, n_local);
        CHECK_CUBLAS(cublasGemmEx(ctx.cublas,
                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                  m, 1, n_local,
                                  scalars.d_one,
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
    // Allocated on first use, so a run without --metrics does not pay for it.
    std::unique_ptr<metrics::LossRefFP64> loss_ref64;

    double compute_loss_ref() {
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
int run_ca_sgd_fp16(int argc, char** argv) {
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
        else if (a == "--loss"           && i+1 < argc) ++i;
    }

    validate_cli_args(m, n, b, s, H, log_every, my_rank);
    validate_eta(eta, my_rank);

    {
        CommContext ctx;

        std::vector<float> h_A_base, h_y_base;
        if (!data_path.empty()) {
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[ca_sgd_fp16] loading %s ...\n", data_path.c_str());
            auto d = load_libsvm(data_path.c_str(), ctx.world_rank, ctx.world_size,
                                 normalize_rows, Loss::label_mode, Loss::name);
            m = d.m; n = d.n;
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[ca_sgd_fp16] loaded: m=%d n=%d n_local=%d\n",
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

            CASGD_FP16<Loss> casgd(ctx, m, n, b, s, eta, (unsigned long long)(seed + 1000));
            casgd.set_data(A_ptr, y_ptr);
            casgd.warmup();

            if (ctx.world_rank == 0) {
                printf("CA-SGD Config E (FP16 storage + tensor cores) [%s]: m=%d  n=%d  P=%d  "
                       "n_local=%d  b=%d  s=%d  sb=%d  H=%d  eta=%.4f  seed=%u\n",
                       Loss::name, m, n, ctx.world_size, n_local, b, s, sb, H, eta, seed);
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
                    float loss = casgd.compute_loss();
                    last_loss = loss;
                    float batch_ms = 0.f;
                    CHECK_CUDA(cudaEventElapsedTime(&batch_ms, ev_batch_start, ev_batch_stop));
                    total_step_ms += batch_ms;
                    batch_active = false;
                    if (ctx.world_rank == 0) {
                        printf("  outer %4d  loss=%.6f\n", iter, loss);
                        fflush(stdout);
                    }
                    if (metrics_on) {
                        double loss_ref = casgd.compute_loss_ref();
                        casgd.report_iter_metrics(seed, iter, loss, loss_ref);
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
