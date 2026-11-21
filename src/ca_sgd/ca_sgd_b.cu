// ca_sgd_b: CA-SGD, Recipe B of the paper (Table 5): BF16 feature storage,
// FP32 kernels and collectives. Selects the loss from --loss and calls
// run_ca_sgd_b<Loss> (ca_sgd_b_impl.hpp).
#include <cstdio>
#include <string>
#include <mpi.h>
#include "losses.hpp"
#include "ca_sgd_b_impl.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    std::string loss = "logistic";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--loss" && i + 1 < argc) loss = argv[++i];
    int r;
    if      (loss == "logistic") r = run_ca_sgd_b<Logistic>(argc, argv);
    else if (loss == "linear")   r = run_ca_sgd_b<LinearRegression>(argc, argv);
    else if (loss == "poisson")  r = run_ca_sgd_b<Poisson>(argc, argv);
    else {
        int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) fprintf(stderr, "unknown --loss %s\n", loss.c_str());
        r = 2;
    }
    MPI_Finalize();
    return r;
}
