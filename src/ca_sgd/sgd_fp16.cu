// sgd_fp16: mini-batch SGD baseline with FP16 feature storage. Selects the
// loss from --loss and calls run_sgd_fp16<Loss> (sgd_fp16_impl.hpp).
#include <cstdio>
#include <string>
#include <mpi.h>
#include "losses.hpp"
#include "sgd_fp16_impl.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    std::string loss = "logistic";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--loss" && i + 1 < argc) loss = argv[++i];
    int r;
    if      (loss == "logistic") r = run_sgd_fp16<Logistic>(argc, argv);
    else if (loss == "linear")   r = run_sgd_fp16<LinearRegression>(argc, argv);
    else if (loss == "poisson")  r = run_sgd_fp16<Poisson>(argc, argv);
    else {
        int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) fprintf(stderr, "unknown --loss %s\n", loss.c_str());
        r = 2;
    }
    MPI_Finalize();
    return r;
}
