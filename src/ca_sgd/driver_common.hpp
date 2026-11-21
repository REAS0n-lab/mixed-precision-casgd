#pragma once
// Driver helpers shared by all solver binaries: command-line validation, row
// normalization, the row-norm diagnostic, and the synthetic data generator.
//
// Data layout used throughout. Under the 1D block-column partition
// (Section 4.2) each rank holds h_A_local, its m x n_local column block of
// the feature matrix A, column-major, with n_local = n / P. The features are
// stored as given, not scaled by the labels. The label vector h_y has length
// m and is the same on every rank.
//
// The functions that call MPI_Allreduce are collective over MPI_COMM_WORLD
// and must be called on every rank.

// Number of untimed calls to step() that each solver's warmup() makes before
// it resets the weights and the iteration counter.
inline constexpr int kWarmupIters = 10;

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <mpi.h>

// Rejects command-line values that would lead to a division by zero, a
// modulo by zero, or an invalid kernel launch. On failure rank 0 prints the
// reason and every rank calls MPI_Abort. Called by each driver directly after
// argument parsing; the SGD drivers pass s = 1.
inline void validate_cli_args(int m, int n, int b, int s, int H,
                               int log_every, int rank) {
    const char* err = nullptr;
    if (m <= 0)         err = "m must be > 0";
    else if (n <= 0)    err = "n must be > 0";
    else if (b <= 0)    err = "b must be > 0";
    else if (s <= 0)    err = "s must be > 0";
    else if (H <= 0)    err = "H must be > 0";
    else if (log_every <= 0) err = "log-every must be > 0";
    // Integer-overflow guard. The solvers hold sb = s*b in int and form
    // sb*sb in int in places, for example the element count passed to
    // metrics::frobenius_replicated. floor(sqrt(INT_MAX)) = 46340, so
    // sb <= 46340 keeps sb*sb within int.
    else if ((int64_t)s * b > 46340) err = "s*b must be <= 46340 (sb*sb int overflow guard)";
    if (err) {
        if (rank == 0) {
            std::fprintf(stderr,
                "[FATAL] invalid CLI argument: %s "
                "(got m=%d n=%d b=%d s=%d H=%d log_every=%d). Aborting.\n",
                err, m, n, b, s, H, log_every);
        }
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
}

// Rejects a step size eta that is NaN, infinite, or not positive. Called by
// each driver directly after validate_cli_args.
inline void validate_eta(float eta, int rank) {
    if (!std::isfinite(eta) || eta <= 0.0f) {
        if (rank == 0) {
            std::fprintf(stderr,
                "[FATAL] invalid eta=%g (must be finite and > 0). Aborting.\n",
                (double)eta);
        }
        MPI_Abort(MPI_COMM_WORLD, 4);
    }
}

// Scales every row of A to unit 2-norm in place, across the block-column
// partition: each rank sums the squares of its part of row i, an
// MPI_Allreduce forms the squared norm of the full row, and each rank
// multiplies its part by the reciprocal of the norm. A zero row is left
// unchanged.
//
// Relation to Assumption 5.1 (||a_i||_2 <= 1 for every row): the result
// satisfies the assumption only up to rounding. The squared norms are
// accumulated in FP64; the scale factor and each scaled entry are rounded
// once to FP32, so a normalized row can have a norm slightly above 1.
// Section 7.1 of the paper bounds the excess for this procedure.
//
// The function aborts the run if the input contains a nonfinite value, if a
// squared row norm or a scale factor is nonfinite, or if a scaled entry is
// nonfinite.
inline void row_normalize_inplace(float* h_A_local, int m, int n_local) {
    int local_bad = 0;
    for (int j = 0; j < n_local && !local_bad; ++j)
        for (int i = 0; i < m; ++i)
            if (!std::isfinite(h_A_local[(size_t)j * m + i])) { local_bad = 1; break; }
    int any_bad = 0;
    MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_bad) {
        std::fprintf(stderr,
            "[FATAL] row normalization: nonfinite feature value in the input. "
            "Aborting before normalization.\n");
        MPI_Abort(MPI_COMM_WORLD, 6);
    }

    // Squared row norms in FP64. The square of an FP32 value is exact in
    // FP64 and cannot overflow.
    std::vector<double> row_sq_local(m, 0.0), row_sq_global(m, 0.0);
    for (int j = 0; j < n_local; ++j) {
        for (int i = 0; i < m; ++i) {
            const double a = (double)h_A_local[(size_t)j * m + i];
            row_sq_local[i] += a * a;
        }
    }
    MPI_Allreduce(row_sq_local.data(), row_sq_global.data(), m,
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    std::vector<float> inv(m, 1.0f);
    for (int i = 0; i < m; ++i) {
        const double s = row_sq_global[i];
        if (!std::isfinite(s) || s < 0.0) {
            std::fprintf(stderr,
                "[FATAL] row normalization: row %d has a nonfinite squared "
                "sum. Aborting.\n", i);
            MPI_Abort(MPI_COMM_WORLD, 6);
        }
        if (s == 0.0) continue;                 // zero row stays a zero row
        const float f = (float)(1.0 / std::sqrt(s));
        if (!std::isfinite(f) || f <= 0.0f) {
            std::fprintf(stderr,
                "[FATAL] row normalization: row %d has a nonfinite or "
                "nonpositive scale factor. Aborting.\n", i);
            MPI_Abort(MPI_COMM_WORLD, 6);
        }
        inv[i] = f;
    }

    local_bad = 0;
    for (int j = 0; j < n_local; ++j) {
        for (int i = 0; i < m; ++i) {
            float& v = h_A_local[(size_t)j * m + i];
            v *= inv[i];
            if (!std::isfinite(v)) local_bad = 1;
        }
    }
    MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_bad) {
        std::fprintf(stderr,
            "[FATAL] row normalization produced a nonfinite value. Aborting.\n");
        MPI_Abort(MPI_COMM_WORLD, 6);
    }
}

// Row-norm diagnostic. Computes max_i ||a_i||_2 over the full matrix in FP32,
// prints it on rank 0 as
//   [metric] kind=row_norm_audit_diagnostic row_norm_max=... expect_unit=...
// and returns it. If expect_unit is set and the maximum exceeds 1 + tol
// (default tol = 1e-3), the run aborts.
//
// This is a diagnostic for Assumption 5.1, not a verification of it:
//   - The sums of squares and their reduction are FP32 and round, so the
//     reported value is not the exact row norm.
//   - The check passes rows with norm up to 1 + tol.
//   - A NaN squared norm compares false against the running maximum, so a
//     row containing NaN does not raise the reported value.
inline float audit_row_norms(const float* h_A_local, int m, int n_local,
                              bool expect_unit, int rank,
                              float tol = 1e-3f) {
    std::vector<float> row_sq_local(m, 0.0f), row_sq_global(m, 0.0f);
    for (int j = 0; j < n_local; ++j) {
        for (int i = 0; i < m; ++i) {
            float a = h_A_local[(size_t)j * m + i];
            row_sq_local[i] += a * a;
        }
    }
    MPI_Allreduce(row_sq_local.data(), row_sq_global.data(), m,
                  MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);
    float max_sq = 0.0f;
    for (int i = 0; i < m; ++i)
        if (row_sq_global[i] > max_sq) max_sq = row_sq_global[i];
    float row_norm_max = std::sqrt(max_sq);
    if (rank == 0) {
        std::printf("[metric] kind=row_norm_audit_diagnostic "
                    "row_norm_max=%.6e expect_unit=%d\n",
                    row_norm_max, expect_unit ? 1 : 0);
        std::fflush(stdout);
    }
    if (expect_unit && row_norm_max > 1.0f + tol) {
        if (rank == 0) {
            std::fprintf(stderr,
                "[FATAL] row-norm diagnostic: max ||a_i||_2 = %.6e > 1 + %.0e. "
                "Synthetic path should row-normalize; LIBSVM path must be loaded "
                "with --normalize-rows. Aborting.\n",
                row_norm_max, (double)tol);
        }
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    return row_norm_max;
}

// Synthetic problem generator. Fills this rank's column block h_A_local
// (columns global_col_start, ..., global_col_start + n_local - 1 of the
// m x n matrix A) and the label vector h_y. Collective over MPI_COMM_WORLD.
//
// Every random stream is seeded from data_seed (or data_cluster_seed) and a
// global column or cluster index, never from the rank, so the random draws
// do not depend on the number of ranks. The row norms and the true margins
// are summed across ranks, and their rounding can depend on it.
//
// Features, default path: entry (i, j) is drawn from N(0, 1/n), and the rows
// are then normalized to unit 2-norm with row_normalize_inplace.
//
// Options, named by the command-line flags of the drivers:
//   --data-pow p (p > 0)
//       Before the normalization, global column j is scaled by (j+1)^(-p),
//       which gives the columns power-law decaying scales. Default path only.
//       The true weights are scaled by (j+1)^(+p) whenever p > 0; see step 2.
//   --data-cluster-eps e, --data-cluster-k k (both > 0)
//       Replaces the default path. Each row is assigned uniformly at random
//       to one of k clusters and set to the center of its cluster plus e
//       times independent noise; centers and noise have N(0, 1/n) entries.
//       The rows are then normalized. For small e, rows of one cluster are
//       nearly parallel, so the Gram matrix entries between them are close
//       to 1. This enlarges entries of the strict block lower triangle G_L,
//       which enters K_s in Eq. (6).
//   --data-cluster-seed c
//       Seed of the cluster assignment, centers, and noise; data_seed is
//       used when c = 0.
//   --data-tail a (a > 0)
//       After the normalization, row i is multiplied by r_i = U^(-1/a) with
//       U uniform on (0, 1], a Pareto variable with shape a and minimum 1.
//       Rows then have ||a_i||_2 = r_i >= 1, so the data do not satisfy
//       Assumption 5.1. The drivers call audit_row_norms with
//       expect_unit = false in this case.
//
// Labels: y_i = Loss::generate_label(a_i x_true, rng), with one generator
// seeded by data_seed on every rank, so all ranks hold the same h_y.
template<typename Loss>
void generate_synthetic(
    float* h_A_local, float* h_y,
    int m, int n_local, int global_col_start, int n,
    unsigned data_seed,
    float data_pow  = 0.0f,
    float data_tail = 0.0f,
    float data_cluster_eps = 0.0f,
    int data_cluster_k = 0,
    unsigned data_cluster_seed = 0u)
{
    // 1. Features.
    const bool use_cluster = (data_cluster_eps > 0.0f && data_cluster_k > 0);
    float std_dev = 1.0f / sqrtf((float)n);
    if (!use_cluster) {
        // One generator per global column gj; standard deviation
        // (gj+1)^(-data_pow) / sqrt(n).
        for (int j = 0; j < n_local; ++j) {
            int gj = global_col_start + j;
            float col_scale = (data_pow > 0.0f)
                ? std::pow((float)(gj + 1), -data_pow) : 1.0f;
            std::mt19937 rng(data_seed * 65537u + (unsigned)gj);
            std::normal_distribution<float> dist(0.f, std_dev * col_scale);
            for (int i = 0; i < m; ++i)
                h_A_local[(size_t)j * m + i] = dist(rng);
        }
        row_normalize_inplace(h_A_local, m, n_local);
    } else {
        const unsigned cseed = data_cluster_seed ? data_cluster_seed : data_seed;

        // Cluster of each row; the same assignment on every rank.
        std::vector<int> row_cluster(m);
        {
            std::mt19937 rng_assign(cseed * 524287u + 23u);
            std::uniform_int_distribution<int> pick(0, data_cluster_k - 1);
            for (int i = 0; i < m; ++i)
                row_cluster[i] = pick(rng_assign);
        }

        // Cluster centers restricted to this rank's columns, one generator
        // per (cluster, global column).
        std::vector<float> centers((size_t)data_cluster_k * n_local);
        for (int c = 0; c < data_cluster_k; ++c) {
            for (int j = 0; j < n_local; ++j) {
                int gj = global_col_start + j;
                std::mt19937 rng_c(cseed * 104729u + (unsigned)c * 8191u + (unsigned)gj);
                std::normal_distribution<float> center_dist(0.f, std_dev);
                centers[(size_t)c * n_local + j] = center_dist(rng_c);
            }
        }

        for (int j = 0; j < n_local; ++j) {
            int gj = global_col_start + j;
            std::mt19937 rng_noise(cseed * 65537u + (unsigned)gj);
            std::normal_distribution<float> noise_dist(0.f, std_dev);
            for (int i = 0; i < m; ++i) {
                int c = row_cluster[i];
                float center = centers[(size_t)c * n_local + j];
                float noise = noise_dist(rng_noise);
                h_A_local[(size_t)j * m + i] =
                    center + data_cluster_eps * noise;
            }
        }

        row_normalize_inplace(h_A_local, m, n_local);
    }

    // 1b. Optional heavy-tailed row scaling (--data-tail). The row scales are
    //     drawn from one generator seeded by data_seed, so every rank applies
    //     the same r_i to its part of row i. The scaled rows have norm
    //     r_i >= 1, so the data do not satisfy Assumption 5.1.
    if (data_tail > 0.0f) {
        std::mt19937 rng_row(data_seed * 524287u + 19u);
        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
        std::vector<float> row_scale(m);
        const float inv_alpha = 1.0f / data_tail;
        for (int i = 0; i < m; ++i) {
            // r_i = u^(-1/a) with a = data_tail.
            float u = 1.0f - uni(rng_row);   // in (0, 1], so u != 0
            row_scale[i] = std::pow(u, -inv_alpha);
        }
        for (int j = 0; j < n_local; ++j) {
            for (int i = 0; i < m; ++i)
                h_A_local[(size_t)j * m + i] *= row_scale[i];
        }
    }

    // 2. True weights x_true, all n entries, identical on every rank.
    //    Entry k is N(0, 1) times (k+1)^(+data_pow) when data_pow > 0.
    //    With unit-norm rows and data_pow = 0 the true margin a_i x_true has
    //    unit variance. On the default path the factor (k+1)^(+data_pow)
    //    offsets the column scaling of step 1, so that all columns contribute
    //    equal variance to the true margin; ||x_true||_2 grows accordingly.
    std::vector<float> x_true(n);
    {
        std::mt19937 rng_x(data_seed * 131071u);
        std::normal_distribution<float> dist(0.f, 1.0f);
        for (int k = 0; k < n; ++k) {
            float xs = (data_pow > 0.0f)
                ? std::pow((float)(k + 1), data_pow) : 1.0f;
            x_true[k] = dist(rng_x) * xs;
        }
    }

    // 3. True margins mu_true = A x_true: each rank forms the contribution
    //    of its columns in FP32, and an MPI_Allreduce sums them.
    std::vector<float> mu_partial(m, 0.f);
    for (int j = 0; j < n_local; ++j) {
        float xj = x_true[global_col_start + j];
        for (int i = 0; i < m; ++i)
            mu_partial[i] += h_A_local[(size_t)j * m + i] * xj;
    }
    std::vector<float> mu_full(m);
    MPI_Allreduce(mu_partial.data(), mu_full.data(), m,
                  MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

    // 4. Labels. Every rank seeds rng_y identically and holds the same
    //    mu_full, so every rank generates the same h_y.
    std::mt19937 rng_y(data_seed);
    for (int i = 0; i < m; ++i)
        h_y[i] = Loss::generate_label(mu_full[i], rng_y);
}
