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
// both weight vectors are finite and this ratio stays below its tolerance
// at every iteration: 1e-4 for logistic and linear regression, 1e-3 for
// Poisson regression. These are empirical acceptance thresholds for the test.

#include <array>
#include <cstdio>
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <mpi.h>
#include <cuda_runtime.h>
#include "../src/utils/checks.hpp"
#include "../src/ca_sgd/losses.hpp"
#include "../src/ca_sgd/sgd_impl.hpp"
#include "../src/ca_sgd/ca_sgd_impl.hpp"

static std::array<double, 2> weight_error_norms(const std::vector<float>& x_ca,
                                                const std::vector<float>& x_sgd)
{
    std::array<double, 2> norms{};
    for (size_t i = 0; i < x_sgd.size(); ++i) {
        const double ca = x_ca[i], sgd = x_sgd[i];
        // An infinite difference propagates through MPI_MAX to every rank.
        if (!std::isfinite(ca) || !std::isfinite(sgd))
            return {std::numeric_limits<double>::infinity(), 0.0};
        norms[0] = std::fmax(norms[0], std::fabs(ca - sgd));
        norms[1] = std::fmax(norms[1], std::fabs(sgd));
    }
    return norms;
}

static bool rejects_nonfinite_weights()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    return std::isinf(weight_error_norms({nan}, {1.f})[0])
        && std::isinf(weight_error_norms({1.f}, {nan})[0])
        && std::isinf(weight_error_norms({inf}, {inf})[0]);
}

template<typename Loss>
bool run_loss_test(int m, int n, int b, int H, float eta, unsigned seed, float tol)
{
    // The solvers are declared after ctx in the inner scope, so they are
    // destroyed before it (see CommContext).
    bool any_fail = false;
    double max_err = 0.0;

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

            const auto local = weight_error_norms(x_ca, x_sgd);
            std::array<double, 2> global;
            MPI_Allreduce(local.data(), global.data(), static_cast<int>(global.size()),
                          MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
            if (!std::isfinite(global[0])) {
                if (ctx.world_rank == 0)
                    fprintf(stderr, "%s: nonfinite weight at iteration %d\n",
                            Loss::name, iter + 1);
                max_err = global[0];
                any_fail = true;
                break;
            }
            const double rel = (global[1] > 1e-30f) ? global[0] / global[1] : global[0];
            max_err = std::fmax(max_err, rel);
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
    validate_cli_args(m, n, b, 1, H, 1, rank);
    validate_eta(eta, rank);
    if (rank == 0) {
        printf("test_correctness_glm: m=%d n=%d b=%d H=%d eta=%.3f\n",
               m, n, b, H, eta);
        printf("Testing SGDBaseline<Loss> == CASGD<Loss> at s=1 for each loss:\n");
        fflush(stdout);
    }

    bool ok = rejects_nonfinite_weights();
    if (!ok && rank == 0)
        fprintf(stderr, "weight comparison accepted a NaN or infinity\n");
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
