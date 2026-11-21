// ca_sgd_g: CA-SGD, Recipe G of the paper (Table 5): the code path of
// Recipe A with the cuBLAS TF32 math mode. Selects the loss from --loss and
// calls run_ca_sgd<Loss> (ca_sgd_impl.hpp) with default_use_tf32 = true,
// which sets CUBLAS_TF32_TENSOR_OP_MATH on the handle; --no-tf32 leaves the
// mode off. The paper models only the Gram matrix GEMM as TF32 operands with
// FP32 accumulation (Section 6, Table 13).

#include <cstdio>
#include <string>
#include <mpi.h>
#include "losses.hpp"
#include "ca_sgd_impl.hpp"

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    std::string loss = "logistic";
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--loss" && i + 1 < argc) loss = argv[++i];
    int r;
    if      (loss == "logistic") r = run_ca_sgd<Logistic>(argc, argv, /*default_use_tf32=*/true, "ca_sgd_g");
    else if (loss == "linear")   r = run_ca_sgd<LinearRegression>(argc, argv, true, "ca_sgd_g");
    else if (loss == "poisson")  r = run_ca_sgd<Poisson>(argc, argv, true, "ca_sgd_g");
    else {
        int rank; MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        if (rank == 0) fprintf(stderr, "unknown --loss %s\n", loss.c_str());
        r = 2;
    }
    MPI_Finalize();
    return r;
}
