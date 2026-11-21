// test_precision_configs.cu
//
// Two checks for each of Recipes A-E (CASGD, CASGD_B, CASGD_BF16, CASGD_D,
// CASGD_FP16), with the logistic loss on synthetic data and on one rank.
//
//   Section 1, agreement with FP64 mini-batch SGD at s = 1.
//     Each recipe runs H1 = 50 outer iterations, which at s = 1 are 50
//     mini-batch SGD steps. Its final weights x are compared with those of an
//     inline FP64 mini-batch SGD, x_fp64, run on the same data and the same
//     sampled rows. The check passes if ||x - x_fp64||_2 / ||x_fp64||_2 is
//     finite and below the tolerance: 1e-2 for Recipe A, 0.5 for Recipes B-E.
//
//   Section 2, decrease of the objective at s = 4.
//     Each recipe runs H4 = 100 outer iterations (400 mini-batch updates)
//     from x = 0, which exercises the correction of Algorithm 1, line 11.
//     The check passes if the recipe's compute_loss() is finite at the end
//     and strictly below its value at x = 0.
//
// The tolerances are acceptance thresholds chosen for this test. They are not
// derived from the error bounds of the paper, and the test does not check
// those bounds.
//
// Requires P = 1 (one MPI rank, one GPU).

#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <mpi.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "../src/utils/checks.hpp"
#include "../src/utils/comm_context.hpp"
#include "../src/utils/kernels_common.cuh"
#include "../src/ca_sgd/losses.hpp"
#include "../src/ca_sgd/driver_common.hpp"
#include "../src/ca_sgd/ca_sgd_impl.hpp"
#include "../src/ca_sgd/ca_sgd_b_impl.hpp"
#include "../src/ca_sgd/ca_sgd_bf16_impl.hpp"
#include "../src/ca_sgd/ca_sgd_d_impl.hpp"
#include "../src/ca_sgd/ca_sgd_fp16_impl.hpp"

// FP64 mini-batch SGD reference (logistic loss, one rank, no NCCL)

// dst[i] = (double)src[i], exact.
static __global__ void tpc_cast_f2d(const float* __restrict__ src,
                                     double* __restrict__      dst, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (double)src[i];
}

// Y[ri, c] = A[rows[ri], c], column-major. Unlike the gathers in kernels.cuh,
// the column index is blockIdx.y, so n_local is limited to 65535.
static __global__ void tpc_gather_fp64(const double* __restrict__ A,
                                        double* __restrict__       Y,
                                        const int* __restrict__    rows,
                                        int m, int b, int n_local)
{
    int ri = blockIdx.x * blockDim.x + threadIdx.x;
    int c  = blockIdx.y;
    if (ri >= b || c >= n_local) return;
    Y[(size_t)c * b + ri] = A[(size_t)c * m + rows[ri]];
}

static __global__ void tpc_gather_y_fp64(const double* __restrict__ y_full,
                                          double* __restrict__       y_s,
                                          const int* __restrict__    rows, int b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b) y_s[i] = y_full[rows[i]];
}

// Logistic residual in FP64, in place:
//   r[i] <- y * (1 - 1/(1 + exp(-y r[i]))),
// the expression of Logistic::residual with the library exp.
static __global__ void tpc_logistic_residual_fp64(double* __restrict__ r,
                                                   const double* __restrict__ y_s,
                                                   int b)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    double mu = r[i], y = y_s[i];
    r[i] = y * (1.0 - 1.0 / (1.0 + exp(-y * mu)));
}

// Runs H steps of FP64 mini-batch SGD from x = 0 on the FP32 data widened to
// FP64, and writes the weights to h_x_out (length n_local).
//
// The rows come from sample_rows_kernel with n = b, rng_seed = seed + 1000,
// and a counter that starts at 0 and is incremented before each draw. A
// solver constructed with the same seed and s = 1 draws the same rows after
// its warmup(), which resets its counter to 0.
static void run_fp64_ref(cudaStream_t stream,
                          int m, int n_local, int b, int H, float eta, unsigned seed,
                          const float* h_A, const float* h_y,
                          double* h_x_out)
{
    cublasHandle_t cb;
    CHECK_CUBLAS(cublasCreate(&cb));
    CHECK_CUBLAS(cublasSetStream(cb, stream));
    CHECK_CUBLAS(cublasSetPointerMode(cb, CUBLAS_POINTER_MODE_HOST));

    float  *d_Af, *d_yf;
    double *d_A, *d_x, *d_y, *d_Y, *d_r, *d_ys;
    int    *d_rows, *d_iter;

    CHECK_CUDA(cudaMalloc(&d_Af,   (size_t)m * n_local * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yf,   (size_t)m * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_A,    (size_t)m * n_local * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_x,    (size_t)n_local * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_y,    (size_t)m * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_Y,    (size_t)b * n_local * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_r,    (size_t)b * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_ys,   (size_t)b * sizeof(double)));
    CHECK_CUDA(cudaMalloc(&d_rows, (size_t)b * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_iter, sizeof(int)));

    // Copy A and y to the device in FP32 and widen them to FP64.
    CHECK_CUDA(cudaMemcpyAsync(d_Af, h_A, (size_t)m * n_local * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_yf, h_y, (size_t)m * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    {
        int thr = 256;
        int Am  = m * n_local;
        tpc_cast_f2d<<<(Am + thr-1)/thr, thr, 0, stream>>>(d_Af, d_A, Am);
        tpc_cast_f2d<<<(m  + thr-1)/thr, thr, 0, stream>>>(d_yf, d_y, m);
    }
    CHECK_CUDA(cudaMemsetAsync(d_x,    0, (size_t)n_local * sizeof(double), stream));
    CHECK_CUDA(cudaMemsetAsync(d_iter, 0, sizeof(int), stream));

    unsigned long long rng_seed = (unsigned long long)(seed + 1000);
    int bst = min(128, ((b + 31) / 32) * 32);

    const double alpha = 1.0, beta = 0.0, one = 1.0;
    // Effective step size alpha = eta / b, as in DeviceScalars, formed here
    // in FP64 from the FP32 eta.
    const double scale = (double)eta / (double)b;

    for (int h = 0; h < H; ++h) {
        increment_counter<<<1, 1, 0, stream>>>(d_iter);
        sample_rows_kernel<<<(b + bst-1)/bst, bst, 0, stream>>>(
            d_rows, b, m, rng_seed, d_iter);

        // Sampled rows Y (b x n_local, column-major) and sampled labels.
        dim3 gg((b + bst-1)/bst, n_local);
        tpc_gather_fp64<<<gg, bst, 0, stream>>>(d_A, d_Y, d_rows, m, b, n_local);
        tpc_gather_y_fp64<<<(b + bst-1)/bst, bst, 0, stream>>>(d_y, d_ys, d_rows, b);

        // Margin r = Y x.
        CHECK_CUBLAS(cublasDgemv(cb, CUBLAS_OP_N, b, n_local,
                                  &alpha, d_Y, b, d_x, 1, &beta, d_r, 1));
        // Residual d = delta(r, y), overwriting r.
        tpc_logistic_residual_fp64<<<(b + bst-1)/bst, bst, 0, stream>>>(d_r, d_ys, b);
        // Weight update x <- x + (eta / b) * Y^T d.
        CHECK_CUBLAS(cublasDgemv(cb, CUBLAS_OP_T, b, n_local,
                                  &scale, d_Y, b, d_r, 1, &one, d_x, 1));
    }

    CHECK_CUDA(cudaStreamSynchronize(stream));

    {
        std::vector<double> tmp(n_local);
        CHECK_CUDA(cudaMemcpy(tmp.data(), d_x, (size_t)n_local * sizeof(double),
                               cudaMemcpyDeviceToHost));
        for (int i = 0; i < n_local; ++i) h_x_out[i] = tmp[i];
    }

    cudaFree(d_Af); cudaFree(d_yf);
    cudaFree(d_A);  cudaFree(d_x);  cudaFree(d_y);
    cudaFree(d_Y);  cudaFree(d_r);  cudaFree(d_ys);
    cudaFree(d_rows); cudaFree(d_iter);
    cublasDestroy(cb);
}

// Returns ||x_hat - x_fp64||_2 / max(||x_fp64||_2, 1e-10), formed in FP64.
static float rel_err_vs_fp64(const float* x_hat, const double* x_fp64, int n)
{
    double diff2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = (double)x_hat[i] - x_fp64[i];
        diff2 += d * d;
        ref2  += x_fp64[i] * x_fp64[i];
    }
    return (float)(std::sqrt(diff2) / std::fmax(std::sqrt(ref2), 1e-10));
}

// Section 1: agreement with the FP64 reference at s = 1. Passes if the
// relative 2-norm error of the final weights is finite and below tol.
template<typename Solver>
static bool test_vs_fp64(const char* name, CommContext& ctx,
                          int m, int n, int b, int H, float eta, unsigned seed,
                          const float* h_A, const float* h_y,
                          const double* x_fp64, float tol)
{
    float rel;
    {
        Solver solver(ctx, m, n, b, /*s=*/1, eta,
                      (unsigned long long)(seed + 1000));
        solver.set_data(h_A, h_y);
        // warmup() ends with x = 0 and the iteration counter at 0, so the H
        // steps below use counter values 1, ..., H, as the FP64 reference
        // does.
        solver.warmup();
        for (int h = 0; h < H; ++h) solver.step();
        CHECK_CUDA(cudaStreamSynchronize(ctx.stream));

        std::vector<float> x_hat(n);
        solver.get_weights(x_hat.data());
        rel = rel_err_vs_fp64(x_hat.data(), x_fp64, n);
    }
    bool pass = (rel < tol) && std::isfinite(rel);
    printf("  %-18s  rel_err=%.3e  tol=%.1e  %s\n",
           name, rel, tol, pass ? "PASS" : "FAIL");
    fflush(stdout);
    return pass;
}

// Section 2: decrease of the objective. Passes if compute_loss() after H
// outer iterations is finite and strictly below its value at x = 0. Both
// values come from the solver's own compute_loss(), not from an FP64
// reference.
template<typename Solver>
static bool test_convergence(const char* name, CommContext& ctx,
                              int m, int n, int b, int s, int H,
                              float eta, unsigned seed,
                              const float* h_A, const float* h_y)
{
    float loss0, lossH;
    {
        Solver solver(ctx, m, n, b, s, eta, (unsigned long long)(seed + 1000));
        solver.set_data(h_A, h_y);
        solver.warmup();             // ends with x = 0 and the counter at 0
        loss0 = solver.compute_loss();
        for (int h = 0; h < H; ++h) solver.step();
        lossH = solver.compute_loss();
    }
    bool pass = std::isfinite(lossH) && (lossH < loss0);
    printf("  %-18s  loss %.6f -> %.6f  (Δ=%.2e)  %s\n",
           name, loss0, lossH, lossH - loss0, pass ? "PASS" : "FAIL");
    fflush(stdout);
    return pass;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    if (world_size != 1) {
        if (rank == 0)
            fprintf(stderr,
                    "test_precision_configs: requires P=1 (got P=%d).\n"
                    "Run as: srun -n 1 --gpus-per-node=1 ./test_precision_configs\n",
                    world_size);
        MPI_Finalize();
        return 1;
    }

    // Defaults; m, n, b, eta, and seed can be set on the command line.
    int      m    = 2048;
    int      n    = 128;
    int      b    = 32;
    int      H1   = 50;    // outer iterations of Section 1 (s = 1: 50 updates)
    int      H4   = 100;   // outer iterations of Section 2 (s = 4: 400 updates)
    float    eta  = 0.01f;
    unsigned seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if      (a == "--m"    && i+1 < argc) m    = atoi(argv[++i]);
        else if (a == "--n"    && i+1 < argc) n    = atoi(argv[++i]);
        else if (a == "--b"    && i+1 < argc) b    = atoi(argv[++i]);
        else if (a == "--eta"  && i+1 < argc) eta  = atof(argv[++i]);
        else if (a == "--seed" && i+1 < argc) seed = atoi(argv[++i]);
    }

    printf("test_precision_configs: m=%d n=%d b=%d eta=%.3f seed=%u\n",
           m, n, b, eta, seed);
    printf("Section 1: s=1 H=%d vs FP64 reference\n", H1);
    printf("Section 2: s=4 H=%d outer iters (%d equiv SGD steps) convergence sanity\n\n",
           H4, H4 * 4);
    fflush(stdout);

    // Synthetic data with rows normalized to unit 2-norm, generated on the
    // host. At P = 1, n_local = n.
    std::vector<float> h_A((size_t)m * n), h_y((size_t)m);
    generate_synthetic<Logistic>(h_A.data(), h_y.data(), m, n, 0, n, seed);

    // One CommContext for all checks; each solver is constructed and
    // destroyed inside its check, before ctx.
    CommContext ctx;

    // Section 1
    printf("=== Section 1: Precision vs FP64 SGD (s=1, H=%d) ===\n", H1);
    fflush(stdout);

    // FP64 reference weights, computed once and shared by the five recipes.
    std::vector<double> x_fp64(n, 0.0);
    run_fp64_ref(ctx.stream, m, n, b, H1, eta, seed,
                 h_A.data(), h_y.data(), x_fp64.data());

    bool all_pass = true;

    // Recipe A (FP32 throughout): tolerance 1e-2.
    all_pass &= test_vs_fp64<CASGD<Logistic>>(
        "config_a (fp32)", ctx, m, n, b, H1, eta, seed,
        h_A.data(), h_y.data(), x_fp64.data(), 1e-2f);

    // Recipe B (BF16 feature storage, FP32 otherwise): tolerance 0.5.
    all_pass &= test_vs_fp64<CASGD_B<Logistic>>(
        "config_b (bf16-A)", ctx, m, n, b, H1, eta, seed,
        h_A.data(), h_y.data(), x_fp64.data(), 0.5f);

    // Recipe C (BF16 storage, kernel operands, and margin AllReduce):
    // tolerance 0.5.
    all_pass &= test_vs_fp64<CASGD_BF16<Logistic>>(
        "config_c (bf16-C)", ctx, m, n, b, H1, eta, seed,
        h_A.data(), h_y.data(), x_fp64.data(), 0.5f);

    // Recipe D (Recipe C with a BF16 Gram matrix AllReduce): tolerance 0.5.
    // At s = 1 Algorithm 1 applies no correction, so the Gram matrix does
    // not enter the weights.
    all_pass &= test_vs_fp64<CASGD_D<Logistic>>(
        "config_d (bf16-D)", ctx, m, n, b, H1, eta, seed,
        h_A.data(), h_y.data(), x_fp64.data(), 0.5f);

    // Recipe E (FP16 in place of Recipe C's BF16): tolerance 0.5.
    all_pass &= test_vs_fp64<CASGD_FP16<Logistic>>(
        "config_e (fp16)", ctx, m, n, b, H1, eta, seed,
        h_A.data(), h_y.data(), x_fp64.data(), 0.5f);

    // Section 2
    printf("\n=== Section 2: Convergence sanity (s=4, H=%d outer iters) ===\n", H4);
    fflush(stdout);

    all_pass &= test_convergence<CASGD<Logistic>>(
        "config_a (fp32)", ctx, m, n, b, 4, H4, eta, seed,
        h_A.data(), h_y.data());

    all_pass &= test_convergence<CASGD_B<Logistic>>(
        "config_b (bf16-A)", ctx, m, n, b, 4, H4, eta, seed,
        h_A.data(), h_y.data());

    all_pass &= test_convergence<CASGD_BF16<Logistic>>(
        "config_c (bf16-C)", ctx, m, n, b, 4, H4, eta, seed,
        h_A.data(), h_y.data());

    all_pass &= test_convergence<CASGD_D<Logistic>>(
        "config_d (bf16-D)", ctx, m, n, b, 4, H4, eta, seed,
        h_A.data(), h_y.data());

    all_pass &= test_convergence<CASGD_FP16<Logistic>>(
        "config_e (fp16)", ctx, m, n, b, 4, H4, eta, seed,
        h_A.data(), h_y.data());

    printf("\nOverall: %s\n", all_pass ? "PASS" : "FAIL");
    fflush(stdout);

    MPI_Finalize();
    return all_pass ? 0 : 1;
}
