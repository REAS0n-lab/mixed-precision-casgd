// test_correctness_glm.cu
//
// For each of the three losses, compares FP32 mini-batch SGD (SGDBaseline)
// with FP32 CA-SGD at s = 1 (CASGD, Recipe A) over H iterations on synthetic
// data.
//
// At s = 1 Algorithm 1 applies no correction and one outer iteration is one
// mini-batch SGD step, so the two solvers perform the same update in exact
// arithmetic. They share one CommContext and the same sampler seed, and both
// draw b rows per step, so they sample the same rows.
//
// After every iteration the test forms, over all ranks,
//   max_i |x_ca[i] - x_sgd[i]| / max_i |x_sgd[i]|
// (the numerator alone if the denominator is at most 1e-30). A loss passes if
// this ratio stays below its tolerance at every iteration: 1e-4 for logistic
// and linear regression, 1e-3 for Poisson regression. The tolerances are
// acceptance thresholds chosen for this test; they are not derived from the
// error bounds of the paper.

#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>
#include "../src/utils/checks.hpp"
#include "../src/ca_sgd/losses.hpp"
#include "../src/ca_sgd/sgd_impl.hpp"
#include "../src/ca_sgd/ca_sgd_impl.hpp"

template<typename Loss>
bool run_loss_test(int m, int n, int b, int H, float eta, unsigned seed, float tol)
{
    // The solvers are declared after ctx in the inner scope, so they are
    // destroyed before it (see CommContext).
    bool any_fail = false;
    float max_err = 0.f;

    {
        CommContext ctx;
        if (n % ctx.world_size != 0) {
            if (ctx.world_rank == 0)
                fprintf(stderr, "n=%d not divisible by P=%d, skipping %s\n",
                        n, ctx.world_size, Loss::name);
            return false;
        }
        int n_local = n / ctx.world_size;

        std::vector<float> h_A_local((size_t)m * n_local);
        std::vector<float> h_y(m);
        generate_synthetic<Loss>(h_A_local.data(), h_y.data(),
                                 m, n_local, ctx.world_rank * n_local, n, seed);

        unsigned long long rng_seed = (unsigned long long)(seed + 1000);

        SGDBaseline<Loss> sgd(ctx, m, n, b, eta, rng_seed);
        sgd.set_data(h_A_local.data(), h_y.data());
        sgd.warmup();

        CASGD<Loss> casgd(ctx, m, n, b, /*s=*/1, eta, rng_seed);
        casgd.set_data(h_A_local.data(), h_y.data());
        casgd.warmup();

        std::vector<float> x_sgd(n_local), x_ca(n_local);

        for (int iter = 0; iter < H; ++iter) {
            sgd.step();
            casgd.step();
            CHECK_CUDA(cudaStreamSynchronize(ctx.stream));

            sgd.get_weights(x_sgd.data());
            casgd.get_weights(x_ca.data());

            // Max-norms over this rank's weights, then over all ranks.
            float ldiff = 0.f, lref = 0.f;
            for (int i = 0; i < n_local; ++i) {
                ldiff = fmaxf(ldiff, fabsf(x_ca[i] - x_sgd[i]));
                lref  = fmaxf(lref,  fabsf(x_sgd[i]));
            }
            float gdiff, gref;
            MPI_Allreduce(&ldiff, &gdiff, 1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
            MPI_Allreduce(&lref,  &gref,  1, MPI_FLOAT, MPI_MAX, MPI_COMM_WORLD);
            float rel = (gref > 1e-30f) ? gdiff / gref : gdiff;
            max_err = fmaxf(max_err, rel);
            if (rel >= tol) any_fail = true;
        }

        if (ctx.world_rank == 0) {
            printf("  %-10s  max_rel_err=%.3e  tol=%.1e  %s\n",
                   Loss::name, max_err, tol, any_fail ? "FAIL" : "PASS");
            fflush(stdout);
        }
    }
    return !any_fail;
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int      m    = 1024;
    int      n    = 128;
    int      b    = 32;
    int      H    = 50;
    float    eta  = 0.01f;
    unsigned seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if      (a == "--m"    && i+1 < argc) m    = atoi(argv[++i]);
        else if (a == "--n"    && i+1 < argc) n    = atoi(argv[++i]);
        else if (a == "--b"    && i+1 < argc) b    = atoi(argv[++i]);
        else if (a == "--H"    && i+1 < argc) H    = atoi(argv[++i]);
        else if (a == "--eta"  && i+1 < argc) eta  = atof(argv[++i]);
        else if (a == "--seed" && i+1 < argc) seed = atoi(argv[++i]);
    }

    int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        printf("test_correctness_glm: m=%d n=%d b=%d H=%d eta=%.3f\n",
               m, n, b, H, eta);
        printf("Testing SGDBaseline<Loss> == CASGD<Loss> at s=1 for each loss:\n");
        fflush(stdout);
    }

    bool ok = true;
    ok &= run_loss_test<Logistic>(        m, n, b, H, eta, seed, 1e-4f);
    ok &= run_loss_test<LinearRegression>(m, n, b, H, eta, seed, 1e-4f);
    ok &= run_loss_test<Poisson>(         m, n, b, H, eta, seed, 1e-3f);

    if (rank == 0) {
        printf("\nOverall: %s\n", ok ? "PASS" : "FAIL");
        fflush(stdout);
    }
    MPI_Finalize();
    return ok ? 0 : 1;
}
