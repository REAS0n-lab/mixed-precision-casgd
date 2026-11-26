# Mixed-precision communication-avoiding SGD

Software for the paper

> Aditya Devarakonda, Irene Simó Muñoz, and Giulia Guidi.
> *Mixed-Precision Communication-Avoiding SGD for Generalized Linear Models
> on GPUs.* ACM Transactions on Mathematical Software, 2026.

The repository contains distributed-memory GPU implementations of mini-batch
SGD and of s-step (communication-avoiding) SGD for generalized linear models,
in the precision assignments that the paper calls Recipes A to J, together
with a Lean 4 formalization of the paper's error analysis. Section,
equation, table, and theorem numbers in the source comments refer to the
paper.

## Contents

| Path | Content |
|---|---|
| `src/ca_sgd/` | Solvers: one `<name>.cu` entry point and one `<name>_impl.hpp` per binary, the losses, and the shared kernels and driver code |
| `src/utils/` | MPI and NCCL context, CUDA-graph capture, data loader, metrics |
| `tests/` | Two single-GPU tests |
| `experiments/` | The commands behind the paper's figures and tables, and a Slurm template |
| `lean/` | Lean 4 formalization; see `lean/README.md` |

## Solvers

Each solver distributes the feature matrix by a 1D block-column partition
with one MPI rank per GPU, and supports the logistic, linear-regression, and
Poisson losses (`--loss`). The CA-SGD binaries implement Algorithm 1; they
differ only in the nine precision choices of Table 3.

| Binary | Method | Summary of the precision assignment |
|---|---|---|
| `sgd` | mini-batch SGD | FP32 |
| `sgd_bf16` | mini-batch SGD | BF16 feature storage |
| `sgd_fp16` | mini-batch SGD | FP16 feature storage |
| `ca_sgd` | Recipe A | FP32 throughout |
| `ca_sgd_b` | Recipe B | BF16 feature storage, FP32 kernels |
| `ca_sgd_bf16` | Recipe C | BF16 features, kernel operands, and margin AllReduce; FP32 Gram matrix AllReduce |
| `ca_sgd_d` | Recipe D | Recipe C with the Gram matrix AllReduce in BF16 |
| `ca_sgd_fp16` | Recipe E | Recipe C with FP16 in place of BF16 |
| `ca_sgd_f` | Recipe F | Recipe E with FP16 accumulation in the kernels |
| `ca_sgd_g` | Recipe G | Recipe A with the cuBLAS TF32 math mode |
| `ca_sgd_h` | Recipe H | FP16 throughout |
| `ca_sgd_i` | Recipe I | BF16 storage, cuBLAS operands and outputs, and AllReduce. FP32 cuBLAS accumulation. |
| `ca_sgd_j` | Recipe J | Recipe I with the Gram matrix AllReduce in FP32 |

Table 5 of the paper gives the full assignment for Recipes A to I, and the
header of each `*_impl.hpp` lists the nine choices next to the kernels that
realize them. Recipe J is defined in Appendix B.5. Program output and
identifiers use "config" where the paper says "Recipe".

## Build

Requirements: a CUDA toolkit with cuBLAS, NCCL, an MPI library, CMake 3.22 or
later, and a C++17 compiler. If NCCL is not on the default search path, set
`NCCL_HOME` to its installation prefix.

    cmake -S . -B build
    cmake --build build -j

The default GPU architecture is `sm_80` (NVIDIA A100). Pass
`-DCMAKE_CUDA_ARCHITECTURES=<list>` for other devices, and
`-DNVTX_ENABLED=ON` to compile in NVTX ranges for profiling.

## Running

A solver without `--data` generates a synthetic problem:

    mpirun -n 1 build/ca_sgd_bf16 --loss logistic --m 65536 --n 4096 \
        --b 32 --s 16 --H 200 --eta 0.5 --seed 42 --metrics

Use one MPI rank per GPU. The number of features `n` must be a multiple of
the number of ranks for synthetic data.

| Flag | Default | Meaning |
|---|---|---|
| `--loss` | `logistic` | `logistic`, `linear`, or `poisson` |
| `--m`, `--n` | 4096, 256 | rows and features of the synthetic problem |
| `--b` | 32 | mini-batch size |
| `--s` | 4 | inner steps per outer iteration (CA-SGD only) |
| `--H` | 200 (SGD), 100 (CA-SGD) | SGD iterations, or CA-SGD outer iterations |
| `--eta` | 0.1 | step size; the update uses eta / b |
| `--seed` | 42 | data and sampling seed |
| `--seeds a,b,c` | | several seeds in one process (CA-SGD only) |
| `--log-every` | 20 (SGD), 10 (CA-SGD) | interval between objective evaluations |
| `--metrics` | off | print `[metric]` lines, including the FP64 objective `loss_ref` |
| `--data <file>` | | read a LIBSVM-format file instead of generating data |
| `--normalize-rows` | off | scale each row of a loaded file to unit Euclidean norm |
| `--data-pow`, `--data-tail`, `--data-cluster-eps`, `--data-cluster-k`, `--data-cluster-seed` | 0 | options of the synthetic generator (`src/ca_sgd/driver_common.hpp`) |
| `--use-tf32`, `--no-tf32` | | `ca_sgd` and `ca_sgd_g`: cuBLAS TF32 math mode on or off |
| `--gemm-scale-in <c>` | 1 | `ca_sgd_f` and `ca_sgd_h`: scale the stored features by c; not used in the paper |
| `--gram-fp32-scope` | `collective` | `ca_sgd_j`: `collective` is Recipe J; `compute` is a variant not reported in the paper |

Unrecognized flags are ignored. `experiments/README.md` describes the output
lines and gives the commands for the paper's figures and tables.

## Tests

    ctest --test-dir build --output-on-failure

Both tests need one GPU and run on one MPI rank.

- `test_precision_configs` compares Recipes A to E at s = 1 with an FP64 SGD
  reference that reads the same rows, and checks that the objective decreases
  at s = 4.
- `test_correctness_glm` checks that SGD and Recipe A at s = 1 produce the
  same iterates, within a tolerance, for the three losses.

Recipes F to J and runs on more than one rank are not covered by the tests.

## Formalization

`lean/` contains Lean 4 proofs of the analysis in Section 5 and Appendix A:
the local error bound of Theorem 5.6 with Lemma A.1, Corollary 5.7,
Lemma A.3, and the convergence bound of Theorem 5.8 for the GLM objective.
The formal statements are conditional in the same way as the paper's.
`lean/README.md` lists each formal statement next to the statement of the
paper that it corresponds to, and states what remains a hypothesis.

    cd lean
    bash prepare.sh
    lake exe cache get
    lake build

Run `lake build SStepMean` to check the formal statements with Mean.

## Notes

- The sources correspond to commit `af1ea12` of the authors' development
  repository, reduced to the solvers used in the paper. The paper's runs were
  made from more than one state of that repository; see
  `experiments/README.md`.
- The solvers do not check the assumptions of the analysis. In particular,
  the row-norm line printed at startup is an FP32 diagnostic with a tolerance
  of 1e-3, not a verification of Assumption 5.1, and the accumulation
  precision inside cuBLAS kernels is assumed, not tested.
- `ca_sgd_b` evaluates its logged objective with a kernel whose grid has one
  block per local column, which limits it to 65,535 features per rank.
- Poisson uses a clipped margin, and Recipe H stores its residual in FP16.
  A residual beyond the finite FP16 range can overflow even with clipping.
  The solvers abort when a warm-up or logged objective evaluation produces a
  nonfinite result, including the FP64 reference evaluation with `--metrics`.
- The FP64 reference objective `loss_ref` is evaluated from an FP32 copy of
  the local feature matrix, 4 bytes per entry. `sgd_bf16`, `ca_sgd_bf16`,
  `ca_sgd_d`, and `ca_sgd_f` allocate that copy only when run with
  `--metrics`; the other 16-bit solvers always allocate it.

## License

BSD 3-Clause; see `LICENSE`.
