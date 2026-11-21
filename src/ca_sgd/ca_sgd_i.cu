// ca_sgd_i: CA-SGD, Recipe I of the paper (Table 5), the end-to-end BF16
// baseline. Dispatches on --loss to run_ca_sgd_i<Loss>; ca_sgd_i_impl.hpp
// describes the precision choices.

#include <cstdio>
#include <string>
#include <mpi.h>
#include "losses.hpp"
#include "ca_sgd_i_impl.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    std::string loss = "logistic";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--loss" && i + 1 < argc) loss = argv[++i];
    int r;
    if      (loss == "logistic") r = run_ca_sgd_i<Logistic>(argc, argv);
    else if (loss == "linear")   r = run_ca_sgd_i<LinearRegression>(argc, argv);
    else if (loss == "poisson")  r = run_ca_sgd_i<Poisson>(argc, argv);
    else {
        int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) fprintf(stderr, "unknown --loss %s\n", loss.c_str());
        r = 2;
    }
    MPI_Finalize();
    return r;
}
