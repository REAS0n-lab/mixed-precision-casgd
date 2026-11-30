# Experiments

This file maps the figures and tables of the paper to the solver commands
that produced them. Section, figure, and table numbers refer to the paper.

Each entry carries one of three labels.

- **Solver run.** The item was produced by running the binaries in this
  repository with the flags shown. The flags are taken from the run records
  or job scripts of the paper.
- **Instrumented run.** The item was produced from the solver classes in this
  repository, built into a program or with extra headers that are not part of
  this release. The nearest command for the released binaries is given. It has
  not been checked that this command reproduces the reported values.
- **Not included.** The program that produced the item is not in this
  repository.

The sources correspond to one development commit (see the top-level README).
The paper's runs were made over several weeks from more than one state of the
development tree, so a rebuilt binary is not guaranteed to be bit-identical
to the one behind a given table.

## Launching

All multi-GPU runs use one MPI rank per GPU and four ranks per node:

    srun -N <P/4> -n <P> --ntasks-per-node=4 --gpus-per-node=4 \
         --cpus-per-task=16 --cpu-bind=cores <binary> <flags>

Each rank selects the GPU with index `SLURM_LOCALID` modulo the number of
visible devices, or its MPI rank if `SLURM_LOCALID` is not set, so every rank
must see all GPUs of its node. `job.sbatch.template` in this directory is a
Slurm script with placeholders for the account, QOS, and paths.

Software used for the A100 results on NERSC Perlmutter: CUDA 12.9 (cuBLAS
12.9.0), NCCL 2.24.3, Cray MPICH 9.0.1, `-arch=sm_80`, optimization `-O2`.
NCCL used the libfabric transport with the following settings.

    NCCL_NET="AWS Libfabric"   NCCL_CROSS_NIC=2      NCCL_SOCKET_IFNAME=hsn
    NCCL_NET_GDR_LEVEL=0       NCCL_GRAPH_REGISTER=0
    FI_CXI_DISABLE_HOST_REGISTER=1                   OMP_NUM_THREADS=1

`MPICH_GPU_SUPPORT_ENABLED`, `NCCL_PROTO`, and `NCCL_ALGO` were unset. The
scaling runs at P = 4 and all weak-scaling runs also set
`FI_CXI_RDZV_THRESHOLD=0`.

The `SUSY` and `HIGGS` runs of Table 9, the runs of Table 10, and the runs of
Figure 4 predate these settings. Their job scripts set only
`NCCL_GRAPH_REGISTER=0`, `NCCL_NET_GDR_LEVEL=0`, and
`FI_CXI_RX_MATCH_MODE=software`, with `MPICH_GPU_SUPPORT_ENABLED` unset.

## Data

Without `--data`, a solver generates a synthetic problem from `--m`, `--n`,
and the seed. The generator normalizes each row to unit Euclidean norm
(Assumption 5.1). The data seed is the run seed, and the row sampler uses
the run seed plus 1000.

`--data <file>` reads a dense problem from a LIBSVM-format text file; `m` and
`n` are then taken from the file, and `n` is padded with zero columns to a
multiple of P. Labels are mapped to {-1, +1} for the logistic loss and used
as given for the linear and Poisson losses. `--normalize-rows` scales each
row to unit Euclidean norm after loading.

| Dataset | m | n | File | Flags |
|---|---|---|---|---|
| `epsilon` | 400,000 | 2,000 | `epsilon_normalized` (LIBSVM) | none; the file is already row-normalized |
| `SUSY` | 5,000,000 | 18 | `SUSY` (LIBSVM) | `--normalize-rows` |
| `HIGGS` | 11,000,000 | 28 | `HIGGS` (LIBSVM) | `--normalize-rows` |

## Output

Every run prints a banner with the problem dimensions and a
`[metric] kind=row_norm_audit_diagnostic` line.

- Progress, every `--log-every` iterations and at the last one:
  `iter <k>  loss=<v>` (SGD) or `outer <k>  loss=<v>` (CA-SGD). This is the
  objective evaluated in the precision of the recipe.
- With `--metrics`: `[metric] kind=iter ... loss=<v> loss_ref=<v> ...` at the
  same iterations. `loss_ref` is the objective evaluated in FP64 on the FP32
  features. The accuracy tables of the paper compare `loss_ref`.
- Timing: `Done. Total step time: <t> ms  (<t> ms/iter)` for SGD, and
  `Total outer step time: <t> ms  (<t> ms/outer = <t> ms/equiv-SGD-iter)` for
  CA-SGD. The timed region is the iteration loop. Loading, ten warmup
  iterations, and loss evaluation are excluded. For timing runs, set
  `--log-every` to H + 1 so that only the final loss is evaluated.

`--H` counts SGD iterations for the baselines and outer iterations for
CA-SGD, so a CA-SGD run performs s * H updates. `--seeds a,b,c` (CA-SGD only)
runs the seeds in sequence in one process.

## Solver runs

### Table 16: speedup over b and s (P = 64)

    <BIN> --m 1000000 --n 9984 --b <b> --s <s> --H 200 --eta 1.0 \
          --seed <seed> --loss logistic --log-every 201

`ca_sgd_bf16` with b in {1, 8, 32}, s in {1, 4, 16, 64, 256}, and seeds
42, 43, 44; `sgd` with `--b 32` and the same seeds (`sgd` has no `--s`).

### Figure 3a: strong scaling (P = 4 to 256)

    <BIN> --m 65536 --n 524288 --b 32 --s <s> --H <H> --eta 0.5 \
          --seed 42 --loss logistic --log-every <H+1>

- `sgd`, `sgd_bf16`: `--H 100`.
- `ca_sgd`, `ca_sgd_g`, `ca_sgd_bf16`, `ca_sgd_d`, `ca_sgd_f`: `--H 20`, with
  s in {4, 8, 16, 32} for P <= 16 and s in {16, 32, 64, 128} for P >= 32.

These runs do not pass `--metrics`. Without it, `sgd_bf16`, `ca_sgd_bf16`,
`ca_sgd_d`, and `ca_sgd_f` do not allocate the FP32 copy of the feature
matrix that the `loss_ref` diagnostic reads. At P = 4 that copy would take
about 34 GB per rank next to the 17 GB 16-bit matrix, more than a 40 GB
device holds (Appendix B.8).

### Figure 3b: weak scaling (P = 4 to 256)

    <BIN> --m 65536 --n <65536*P> --b 32 --s <s> --H <H> --eta 0.5 \
          --seed 42 --loss logistic --log-every <H+1>

- `sgd`, `sgd_bf16`: `--H 100`.
- `ca_sgd`, `ca_sgd_g`, `ca_sgd_bf16`, `ca_sgd_d`, `ca_sgd_f`: `--H 20`,
  s in {4, 8, 16, 32, 64, 128}.

The problem sizes and solver parameters are from the run records. The
launcher line was not retained for these runs and is assumed to be the one
used for strong scaling.

### Table 10: end-to-end speedup

The `b = 8` comparison holds the dataset, mini-batch size, update count,
and number of sampled rows fixed. At the same seed, the released SGD and
CA-SGD solvers start at different offsets in the Philox stream.

    sgd         [DATA] --m <m> --n <n> --b <32|8> --H 2048 --eta <eta> \
                --seed <seed> --loss <loss> --log-every 2049
    ca_sgd      [DATA] --m <m> --n <n> --b 8 --s 64 --H 32 --eta <eta> \
                --seeds 42,43,44,45,46 --loss <loss> --log-every 33
    ca_sgd_bf16 (same flags as ca_sgd)

Seeds 42 to 46. `[DATA]` and the remaining parameters:

| Problem | `[DATA]` | m | n | P | eta | loss |
|---|---|---|---|---|---|---|
| `epsilon` | `--data epsilon_normalized` | 400000 | 2000 | 16 | 0.1 | logistic |
| `SUSY` | `--data SUSY --normalize-rows` | 5000000 | 18 | 4 | 0.001 | logistic |
| `HIGGS` | `--data HIGGS --normalize-rows` | 11000000 | 28 | 4 | 0.3 | logistic |
| `synth` | none | 1000000 | 9984 | 64 | 1.0 | logistic |
| `Poisson-synth` | none | 1000000 | 9984 | 64 | 0.001 | poisson |

### Table 9 and Figure 5: recipe comparison on real data

    sgd   --data <file> [--normalize-rows] --m <m> --n <n> --b 32 --H 320000 \
          --eta <eta> --seed <42|43|44> --loss logistic --metrics --log-every 3200
    <BIN> --data <file> [--normalize-rows] --m <m> --n <n> --b 32 --s 16 \
          --H 20000 --eta <eta> --seeds 42,43,44 --loss logistic --metrics \
          --log-every 200

`<BIN>` is each of `ca_sgd`, `ca_sgd_b`, `ca_sgd_bf16`, `ca_sgd_d`,
`ca_sgd_fp16`, `ca_sgd_f`, `ca_sgd_g`, `ca_sgd_h`, `ca_sgd_i`. Data flags,
P, and eta are those of the Table 10 list above. The reported values are
`loss_ref` at the last logged iteration.

`SUSY` and `HIGGS` are solver runs. The `epsilon` values are an instrumented
run: they come from a build that adds checkpoint output and three
single-component variants of Recipe C, with the same P, b, s, H, eta, and
seeds as above.

### Tables 18 and 19: V100 and H200 (P = 1)

Built with `-DCMAKE_CUDA_ARCHITECTURES="70;80;90"`, CUDA 12.8.1, NCCL 2.21.5,
and Open MPI 4.1.6. The binary is run directly on one GPU.

    <CA>  --m 65536 --n 4096 --b 32 --s <16|64> --H 200 --eta 0.5 \
          --seed <42|43|44> --loss <logistic|linear|poisson> --log-every 20 --metrics
    <SGD> --m 65536 --n 4096 --b 32 --H <3200|12800> --eta 0.5 \
          --seed <42|43|44> --loss <logistic|linear|poisson> --log-every 200 --metrics

`<CA>` is each of `ca_sgd`, `ca_sgd_bf16`, `ca_sgd_d`, `ca_sgd_fp16`,
`ca_sgd_f`, `ca_sgd_g`; `<SGD>` is each of `sgd`, `sgd_bf16`, `sgd_fp16`.
Timing runs use seed 42, the logistic loss, and no `--metrics`: the CA-SGD
command above with `--log-every 200`, and SGD with `--H 2000 --log-every 500`.

These commands are from the job scripts. The job logs were not available
when this file was written, so the correspondence to the tables was not
rechecked.

### Figure 4: roofline (P = 1)

Configure with `-DNVTX_ENABLED=ON`, then profile each solver with NVIDIA
Nsight Systems:

    nsys profile --trace=cuda,cublas,nvtx --cuda-graph-trace=node \
         --capture-range=cudaProfilerApi --capture-range-end=stop \
         --output=<out> \
         <BIN> --m 8192 --n 16384 --b 32 --H 20 --eta 0.5 --seed 42 \
               --log-every 21 --s <s>

`<BIN>` is each of `ca_sgd`, `ca_sgd_g`, `ca_sgd_bf16`, `ca_sgd_f`, with s in
{4, 16, 32, 64, 128}. The solvers bracket the timed loop with
`cudaProfilerStart` and `cudaProfilerStop`. The scripts that convert the
profiler's per-kernel times into the roofline points are not included.

## Instrumented runs

### Table 14: accuracy across losses and training lengths (P = 16)

Produced from the solver sources built with two additional headers that
write the weights and `loss_ref` at fixed checkpoints. Nearest commands:

    <CA>  --m 65536 --n 4096 --b 32 --s <16|64> --H <200|10000> --eta 0.5 \
          --seed <42|43|44> --loss <logistic|linear|poisson> --metrics \
          --log-every <H+1>
    <SGD> --m 65536 --n 4096 --b 32 --H <3200|12800> --eta 0.5 \
          --seed <42|43|44> --loss <logistic|linear|poisson> --metrics \
          --log-every <H+1>

`<CA>` is `ca_sgd` or `ca_sgd_bf16`; `<SGD>` is `sgd`, `sgd_bf16`, or
`sgd_fp16`. The paper's runs used one run of H = 10000 (CA-SGD) or H = 12800
(SGD) per case and read both checkpoints from it.

### Figure 6 and Table 15: long-run synthetic objective (P = 4)

Produced by a harness that drives the recipe classes of this repository,
including Recipe J, on a stored dataset with a stored sequence of sampled
rows (m = 400000, n = 1000, b = 32, s = 16, 5,120,000 updates, eta = 0.1,
seeds 42 to 44). Nearest commands:

    <BIN> --m 400000 --n 1000 --data-cluster-eps 0.1 --data-cluster-k 32 \
          --data-cluster-seed 10042 --b 32 --s 16 --H 320000 --eta 0.1 \
          --seeds 42,43,44 --loss logistic --metrics --log-every 3200

for the ten CA-SGD binaries. The released binaries draw their own rows, so
they do not follow the stored row sequence.

## Not included

| Item | Produced by |
|---|---|
| Table 8, Table 17 (evaluated bound and measured error) | A replay program that runs one outer iteration of each recipe from prescribed rows and weights, an FP64 reference, and a script that evaluates the bound of Theorem 5.6 |
| Figure 2 (local error) | A harness that measures the one-iteration error of Recipes A, C, H, and I against an FP64 reference |
| Table 11 (training runtime at 32 and 256 GPUs) | A separate timing program with its own sampler and FP64 objective evaluation |
| Table 12 (Recipe C local discrepancy) | A variant of Recipe C that writes the quantities of one outer iteration to disk, and an offline FP64 replay |
| Table 13 (TF32 math mode) | A standalone cuBLAS test program |
