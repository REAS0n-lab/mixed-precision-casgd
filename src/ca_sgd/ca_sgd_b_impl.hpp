#pragma once
// CASGD_B<Loss>: mixed-precision CA-SGD, Recipe B of the paper (Table 5).
// One call to step() is one outer iteration of Algorithm 1.
//
// Precision choices (Section 3.3, Table 3) and the kernels that realize them:
//   u_A      feature storage         BF16  (d_A); d_Y is its FP32 widening
//   u_r      base margin GEMV        FP32  (cublasSgemv)
//   u_G      Gram matrix GEMM        FP32  (cublasSgemm)
//   u_AR,r   margin AllReduce        FP32  (ncclFloat32)
//   u_AR,G   Gram matrix AllReduce   FP32  (ncclFloat32)
//   u_c      correction              FP32  (cublasSgemv)
//   u_sigma  residual                FP32  (residual_inner_kernel)
//   u_g      descent-direction GEMV  FP32  (cublasSgemv)
//   u_x      weights and update      FP32
//
// Recipe B changes only the feature storage of Recipe A to BF16 (Section 6).
// The FP32-to-BF16 rounding in set_data is the u_A error. The gather widens
// the sampled rows from BF16 to FP32, which is exact, so every kernel is a
// single-format FP32 kernel on the stored values, and the kernel factors
// phi_r = phi_G = gamma_{n_local}^{(u_32)} and phi_g = gamma_{sb}^{(u_32)}
// (Eq. (1)) are those of Recipe A. Labels are stored in FP32.
//
// No FP32 copy of the whole matrix is kept on the device. compute_loss widens
// d_A in chunks of M_CHUNK_LOSS rows, and the FP32 features as supplied stay
// on the host for compute_loss_ref.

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

// Widens rows [m_start, m_start + m_this) of the BF16 matrix d_A
// (column-major, leading dimension m_full_lda) to FP32 in d_scratch
// (column-major, leading dimension m_chunk_lda). Used only by
// CASGD_B::compute_loss. The column index is blockIdx.y, so a launch needs
// n_local <= 65535, the CUDA limit on gridDim.y.
namespace casgd_b_detail {
__global__ inline void bf16_to_fp32_rowchunk_kernel(
    const __nv_bfloat16* __restrict__ d_A, int m_full_lda, int m_start,
    float* __restrict__ d_scratch, int m_chunk_lda,
    int m_this, int n_local)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y;
    if (row >= m_this || col >= n_local) return;
    size_t src = (size_t)col * (size_t)m_full_lda + (size_t)m_start + (size_t)row;
    size_t dst = (size_t)col * (size_t)m_chunk_lda + (size_t)row;
    d_scratch[dst] = __bfloat162float(d_A[src]);
}
}  // namespace casgd_b_detail

template<typename Loss>
struct CASGD_B {
    CommContext& ctx;
    int m, n, n_local, b, s;
    unsigned long long rng_seed;

    __nv_bfloat16* d_A;           // m x n_local, BF16 features
    float*         d_x;           // n_local, FP32 weights
    float*         d_y;           // m, FP32 labels
    float*         d_Y;           // sb x n_local, FP32 sampled rows, widened
                                  // from the BF16 rows of d_A
    float*         d_a_fp32_scratch;  // M_CHUNK_LOSS x n_local, FP32 row chunk
                                      // of d_A, workspace of compute_loss
    std::vector<float> h_A_fp32_ref;  // m x n_local, FP32 features as supplied,
                                      // host copy read only by compute_loss_ref
    static constexpr int M_CHUNK_LOSS = 16384;  // rows per compute_loss chunk
    float*         d_r;           // sb, FP32 base margin, reduced in place
    float*         d_G;           // sb x sb, FP32 Gram matrix, reduced in place
    float*         d_delta;       // sb, FP32 corrected margins, then residuals
    float*         d_y_sampled;   // sb, FP32 sampled labels
    float*         d_full_margin; // m, FP32 workspace of compute_loss
    int*           d_rows;        // sb, row indices

    DeviceScalars scalars;
    CapturedGraph graph_pre, graph_post;

    CASGD_B(CommContext& ctx_, int m_, int n_, int b_, int s_,
            float eta, unsigned long long rng_seed_)
        : ctx(ctx_),
          m(m_), n(n_), n_local(n_ / ctx_.world_size), b(b_), s(s_),
          rng_seed(rng_seed_),
          scalars(ctx_.cublas, eta, b_)
    {
        int sb = s * b;
        CHECK_CUDA(cudaMalloc(&d_A,            (size_t)m * n_local * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_x,            (size_t)n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y,            (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_Y,            (size_t)sb * n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_a_fp32_scratch,
            (size_t)M_CHUNK_LOSS * (size_t)n_local * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_r,            (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_G,            (size_t)sb * sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_delta,        (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y_sampled,    (size_t)sb * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_full_margin,  (size_t)m * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_rows,         (size_t)sb * sizeof(int)));

        graph_pre.capture(ctx.stream,  [this]{ step_pre_body(); });
        graph_post.capture(ctx.stream, [this]{ step_post_body(); });
    }

    ~CASGD_B() {
        cudaFree(d_rows); cudaFree(d_full_margin);
        cudaFree(d_y_sampled); cudaFree(d_delta);
        cudaFree(d_G); cudaFree(d_r);
        cudaFree(d_a_fp32_scratch); cudaFree(d_Y); cudaFree(d_y);
        cudaFree(d_x); cudaFree(d_A);
    }

    CASGD_B(const CASGD_B&)            = delete;
    CASGD_B& operator=(const CASGD_B&) = delete;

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
        // different recipes refer to the same matrix. The copy stays on the
        // host; metrics::LossRefFP64 stages it to the device in chunks.
        h_A_fp32_ref.assign(h_A_local, h_A_local + N);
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
        int Tsb = min(128, ((sb + 31) / 32) * 32);
        increment_counter<<<1, 1, 0, ctx.stream>>>(scalars.d_iter);
        sample_rows_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_rows, sb, m, rng_seed, scalars.d_iter);
        // Line 2: the gather widens the sampled BF16 rows to FP32 (exact).
        dim3 blk(Tsb), grd(n_local, (sb + Tsb - 1) / Tsb);
        gather_rows_bf16_to_fp32_kernel<<<grd, blk, 0, ctx.stream>>>(
            d_A, d_Y, d_rows, m, sb, n_local);
        gather_y_kernel<<<(sb + Tsb - 1) / Tsb, Tsb, 0, ctx.stream>>>(
            d_y, d_y_sampled, d_rows, sb);
        NVTX_PUSH("casgd_b/margin_gemv");
        CHECK_CUBLAS(cublasSgemv(ctx.cublas, CUBLAS_OP_N,
                                 sb, n_local,
                                 scalars.d_one, d_Y, sb, d_x, 1,
                                 scalars.d_zero, d_r, 1));
        NVTX_POP();
        NVTX_PUSH("casgd_b/gram_gemm");
        CHECK_CUBLAS(cublasSgemm(ctx.cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                                 sb, sb, n_local,
                                 scalars.d_one, d_Y, sb, d_Y, sb,
                                 scalars.d_zero, d_G, sb));
        NVTX_POP();
    }

    // Algorithm 1, line 5: one grouped NCCL call reduces the margin and the
    // Gram matrix, both in FP32 (Assumption 5.3 models each reduction).
    void do_allreduce() {
        int sb = s * b;
        NVTX_PUSH("casgd_b/allreduce_r_G");
        CHECK_NCCL(ncclGroupStart());
        CHECK_NCCL(ncclAllReduce(d_r, d_r, sb,
                                 ncclFloat32, ncclSum, ctx.comm, ctx.stream));
        CHECK_NCCL(ncclAllReduce(d_G, d_G, (size_t)sb * sb,
                                 ncclFloat32, ncclSum, ctx.comm, ctx.stream));
        CHECK_NCCL(ncclGroupEnd());
        NVTX_POP();
    }

    // Algorithm 1, lines 6-17: inner recurrence, descent direction, and
    // weight update. Recorded once as a CUDA graph by the constructor.
    void step_post_body() {
        int sb = s * b;
        int bt = min(128, ((b + 31) / 32) * 32);
        // d_delta starts as a copy of the reduced base margin, so block 0
        // holds z_0 = r_0 (line 9) and d_r is kept for report_iter_metrics.
        CHECK_CUDA(cudaMemcpyAsync(d_delta, d_r,
                                   (size_t)sb * sizeof(float),
                                   cudaMemcpyDeviceToDevice, ctx.stream));
        NVTX_PUSH("casgd_b/inner_loop");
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
        // Lines 16-17, fused: x <- x + alpha * Y^T d in one GEMV whose
        // epilogue scales and adds into the FP32 weights.
        NVTX_PUSH("casgd_b/grad_gemv");
        CHECK_CUBLAS(cublasSgemv(ctx.cublas, CUBLAS_OP_T,
                                 sb, n_local,
                                 scalars.d_scale, d_Y, sb, d_delta, 1,
                                 scalars.d_one, d_x, 1));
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

    // Reports ||A||_F of the stored BF16 matrix, whose values the kernels
    // read, not of the FP32 input.
    void report_startup_metrics() {
        size_t N = (size_t)m * n_local;
        float A_local_F = metrics::local_l2_bf16_chunked(ctx.cublas, ctx.stream, d_A, N);
        float A_F       = metrics::global_l2_bf16(ctx.cublas, ctx.stream, d_A, N);
        metrics::emit_startup_ca(ctx.world_rank, "ca_sgd_b", Loss::name,
                                 ctx.world_size, m, n, n_local, b, s,
                                 A_F, A_local_F);
    }

    void report_iter_metrics(unsigned seed, int it, float loss_val,
                              double loss_ref = std::nan("")) {
        int sb = s * b;
        float x_2     = metrics::global_l2(ctx.cublas, d_x, n_local);
        float r_2     = metrics::frobenius_replicated(ctx.cublas, d_r, sb);
        float G_F     = metrics::frobenius_replicated(ctx.cublas, d_G, sb * sb);
        float delta_2 = metrics::frobenius_replicated(ctx.cublas, d_delta, sb);
        auto coh      = metrics::gram_coherence(ctx.stream, d_G, sb, b);
        metrics::emit_iter_ca_coherence(ctx.world_rank, "ca_sgd_b", seed, it,
                                        x_2, r_2, G_F, delta_2, loss_val,
                                        coh.first, coh.second, loss_ref);
    }

    // Objective in FP64 on the FP32 features as supplied
    // (metrics::LossRefFP64): the common reference for comparing recipes.
    // Allocated on first use, so a run without --metrics does not pay for it.
    std::unique_ptr<metrics::LossRefFP64> loss_ref64;

    double compute_loss_ref() {
        if (!loss_ref64) {
            loss_ref64.reset(new metrics::LossRefFP64(
                ctx.cublas, ctx.comm, ctx.stream,
                h_A_fp32_ref.data(), d_y, m, n_local,
                    /*a_on_host=*/true));
        }
        return loss_ref64->eval<Loss>(d_x);
    }

    // Logged objective, with the arithmetic of the training step: each chunk
    // of M_CHUNK_LOSS rows of d_A is widened to FP32 (exact) and multiplied
    // by d_x with cublasSgemv.
    float compute_loss() {
        constexpr int Tr = 128;
        for (int m_start = 0; m_start < m; m_start += M_CHUNK_LOSS) {
            int m_this = (m - m_start < M_CHUNK_LOSS)
                       ? (m - m_start) : M_CHUNK_LOSS;
            dim3 grid((m_this + Tr - 1) / Tr, n_local);
            casgd_b_detail::bf16_to_fp32_rowchunk_kernel
                <<<grid, Tr, 0, ctx.stream>>>(
                    d_A, m, m_start,
                    d_a_fp32_scratch, M_CHUNK_LOSS,
                    m_this, n_local);
            CHECK_CUBLAS(cublasSgemv(ctx.cublas, CUBLAS_OP_N,
                                     m_this, n_local,
                                     scalars.d_one,
                                     d_a_fp32_scratch, M_CHUNK_LOSS,
                                     d_x, 1,
                                     scalars.d_zero,
                                     d_full_margin + m_start, 1));
        }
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

#include "../utils/libsvm_loader.hpp"
#include <sstream>

template<typename Loss>
int run_ca_sgd_b(int argc, char** argv) {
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
                std::fprintf(stderr, "[ca_sgd_b] loading %s ...\n", data_path.c_str());
            auto d = load_libsvm(data_path.c_str(), ctx.world_rank, ctx.world_size,
                                 normalize_rows, Loss::label_mode, Loss::name);
            m = d.m; n = d.n;
            if (ctx.world_rank == 0)
                std::fprintf(stderr, "[ca_sgd_b] loaded: m=%d n=%d n_local=%d\n",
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

            CASGD_B<Loss> casgd(ctx, m, n, b, s, eta, (unsigned long long)(seed + 1000));
            casgd.set_data(A_ptr, y_ptr);
            casgd.warmup();

            if (ctx.world_rank == 0) {
                printf("CA-SGD Config B (BF16 storage, FP32 GEMMs) [%s]: m=%d  n=%d  P=%d  "
                       "n_local=%d  b=%d  s=%d  sb=%d  H=%d  eta=%.4f  seed=%u\n",
                       Loss::name, m, n, ctx.world_size, n_local, b, s, sb, H, eta, seed);
                printf("Both AllReduces (FP32): Gram=%.1f MB  Margin=%.1f KB\n",
                       (float)sb * sb * 4 / 1e6f,
                       (float)sb * 4 / 1e3f);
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
