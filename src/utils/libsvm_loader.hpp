#pragma once
// Loader for LIBSVM-format files into dense storage under the 1D block-column
// partition (Section 4.2).
//
// Rank 0 scans the file for the number of rows m and the largest feature
// index n and broadcasts both. Every rank then reads the file itself and
// keeps its own column block, columns [col_start, col_start + n_local) with
// n_local = n / P, as a dense column-major m x n_local FP32 array; entries
// absent from the file are zero. The dense matrix is never communicated.
//
// LIBSVM feature indices are 1-based; column idx - 1 is used here. If P does
// not divide n, n is rounded up to the next multiple of P and the added
// columns are zero. Labels are treated according to LabelMode
// (label_mode.hpp).
//
// With normalize_rows = true each row is scaled to unit 2-norm after loading,
// by the same procedure as row_normalize_inplace in driver_common.hpp: the
// squared norms are accumulated in FP64 and summed across ranks with one
// MPI_Allreduce, and the scale factor and each scaled entry are rounded once
// to FP32. The result satisfies Assumption 5.1 only up to that rounding
// (Section 7.1). The experiments of the paper use SUSY and HIGGS with
// normalized rows and epsilon as distributed, which is already
// row-normalized.
//
// All MPI calls are on MPI_COMM_WORLD, and every failure path ends in
// MPI_Abort, so that no rank is left waiting in a collective.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <mpi.h>
#include "label_mode.hpp"

struct LibsvmResult {
    int m;                  // number of rows (samples)
    int n;                  // number of features: the largest 1-based index
                            // in the file, rounded up to a multiple of P
    std::vector<float> A;   // m x n_local, column-major, this rank's columns
    std::vector<float> y;   // m, labels after LabelMode handling
};

namespace libsvm_detail {

// First pass, rank 0 only: counts the data lines (m) and finds the largest
// feature index (n). Blank lines and lines starting with '#' are skipped.
inline void scan(const char* path, int& m_out, int& n_out) {
    FILE* fp = std::fopen(path, "r");
    if (!fp) throw std::runtime_error(std::string("libsvm: cannot open ") + path);
    char* line = nullptr;
    std::size_t len = 0;
    int m = 0, n = 0;
    while (::getline(&line, &len, fp) > 0) {
        const char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '\n' || *p == '#') continue;
        ++m;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n') ++p;  // skip label
        while (*p == ' ' || *p == '\t') ++p;
        while (*p && *p != '\n') {
            char* end;
            int idx = (int)std::strtol(p, &end, 10);
            if (end == p) break;
            if (idx > n) n = idx;
            if (*end == ':') { p = end + 1; std::strtof(p, &end); }
            p = end;
            while (*p == ' ' || *p == '\t') ++p;
        }
    }
    std::free(line);
    std::fclose(fp);
    m_out = m;
    n_out = n;
}

// Second pass, every rank: stores the labels and the entries whose column
// lies in [col_start, col_start + n_local).
inline void fill(const char* path,
                  float* A, float* y,
                  int m, int n_local, int col_start,
                  LabelMode label_mode)
{
    std::memset(A, 0, (std::size_t)m * n_local * sizeof(float));
    FILE* fp = std::fopen(path, "r");
    if (!fp) throw std::runtime_error(std::string("libsvm: cannot open ") + path);
    char* line = nullptr;
    std::size_t len = 0;
    int row = 0;
    while (::getline(&line, &len, fp) > 0) {
        const char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '\n' || *p == '#') continue;
        char* end;
        float label = std::strtof(p, &end);
        y[row] = (label_mode == LabelMode::binarize)
                     ? ((label > 0.f) ? 1.f : -1.f)
                     : label;
        p = end;
        while (*p == ' ' || *p == '\t') ++p;
        while (*p && *p != '\n') {
            int idx = (int)std::strtol(p, &end, 10);
            if (end == p || *end != ':') break;
            p = end + 1;
            float val = std::strtof(p, &end);
            p = end;
            while (*p == ' ' || *p == '\t') ++p;
            int col = idx - 1;  // 0-based column
            if (col >= col_start && col < col_start + n_local)
                A[(std::size_t)(col - col_start) * m + row] = val;
        }
        ++row;
    }
    std::free(line);
    std::fclose(fp);
}

// For the raw label modes, rank 0 prints the minimum, maximum, mean, and
// nonzero count of the labels; for raw_nonneg it aborts the run if a label
// is negative. Other ranks and the binarize mode return at once.
inline void validate_labels(const float* y, int m, LabelMode label_mode,
                              const char* loss_name, int rank) {
    if (rank != 0 || label_mode == LabelMode::binarize) return;
    float ymin = y[0], ymax = y[0], ysum = 0.f;
    int nz = 0;
    for (int i = 0; i < m; ++i) {
        float v = y[i];
        if (v < ymin) ymin = v;
        if (v > ymax) ymax = v;
        ysum += v;
        if (v != 0.f) ++nz;
    }
    std::fprintf(stderr,
        "[libsvm] %s labels: min=%.4g  max=%.4g  mean=%.4g  "
        "nonzero=%d/%d (%.1f%%)\n",
        loss_name, (double)ymin, (double)ymax, (double)(ysum / m),
        nz, m, 100.0 * nz / m);
    if (label_mode == LabelMode::raw_nonneg && ymin < 0.f) {
        std::fprintf(stderr,
            "[libsvm] FATAL: %s requires non-negative labels "
            "(Poisson count data) but found min=%.4g. "
            "Wrong dataset or missing --loss flag?\n",
            loss_name, (double)ymin);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}

} // namespace libsvm_detail

inline LibsvmResult load_libsvm(const char* path, int rank, int world_size,
                                bool normalize_rows = false,
                                LabelMode label_mode = LabelMode::binarize,
                                const char* loss_name = "logistic") {
    // mn = {m, n, status}. The status (0 = ok, 1 = scan failed) is broadcast
    // with the dimensions, so that a failed scan on rank 0 aborts every rank
    // and leaves none blocked in the MPI_Bcast.
    int mn[3] = {0, 0, 0};
    if (rank == 0) {
        try {
            libsvm_detail::scan(path, mn[0], mn[1]);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "libsvm: scan failed: %s\n", e.what());
            mn[2] = 1;
        }
    }
    MPI_Bcast(mn, 3, MPI_INT, 0, MPI_COMM_WORLD);
    if (mn[2] != 0) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int m = mn[0], n = mn[1];
    if (m <= 0 || n <= 0) {
        if (rank == 0)
            std::fprintf(stderr,
                "libsvm: scan produced empty data (m=%d n=%d) for %s. "
                "Empty file, comments-only file, or zero features?\n",
                m, n, path);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (n % world_size != 0) {
        int n_pad = ((n / world_size) + 1) * world_size;
        if (rank == 0)
            std::fprintf(stderr, "libsvm: n=%d not divisible by P=%d; padding to %d\n",
                         n, world_size, n_pad);
        n = n_pad;
    }

    int n_local   = n / world_size;
    int col_start = rank * n_local;

    LibsvmResult r;
    r.m = m; r.n = n;
    r.A.resize((std::size_t)m * n_local, 0.f);
    r.y.resize(m);

    // Each rank reads the file independently. A failure on any rank is
    // caught and reduced with MPI_MAX, so that all ranks abort together
    // and none is left blocked in a later MPI call.
    int fill_status = 0;
    try {
        libsvm_detail::fill(path, r.A.data(), r.y.data(), m, n_local, col_start,
                            label_mode);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "libsvm: rank %d fill failed: %s\n", rank, e.what());
        fill_status = 1;
    }
    int any_failed = 0;
    MPI_Allreduce(&fill_status, &any_failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_failed) {
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Every rank read the same labels, so only rank 0 checks them; its
    // MPI_Abort terminates the other ranks.
    libsvm_detail::validate_labels(r.y.data(), m, label_mode, loss_name, rank);

    if (normalize_rows && m > 0 && n_local > 0) {
        // A file can contain inf or nan. Nonfinite features are rejected
        // before any sum is formed.
        int local_bad = 0;
        for (int j = 0; j < n_local && !local_bad; ++j)
            for (int i = 0; i < m; ++i)
                if (!std::isfinite(r.A[(std::size_t)j * m + i])) {
                    local_bad = 1;
                    break;
                }
        int any_bad = 0;
        MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (any_bad) {
            if (rank == 0)
                std::fprintf(stderr,
                    "libsvm: FATAL: %s contains a nonfinite feature value. "
                    "Aborting before normalization.\n", path);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Squared row norms in FP64: each rank sums the squares of its part
        // of row i, and the MPI_Allreduce adds the parts of all ranks.
        std::vector<double> row_sq(m, 0.0);
        for (int j = 0; j < n_local; ++j)
            for (int i = 0; i < m; ++i) {
                const double v = (double)r.A[(std::size_t)j * m + i];
                row_sq[i] += v * v;
            }
        MPI_Allreduce(MPI_IN_PLACE, row_sq.data(), m, MPI_DOUBLE, MPI_SUM,
                      MPI_COMM_WORLD);

        std::vector<float> inv(m, 1.f);
        for (int i = 0; i < m; ++i) {
            const double s = row_sq[i];
            if (!std::isfinite(s) || s < 0.0) {
                if (rank == 0)
                    std::fprintf(stderr,
                        "libsvm: FATAL: row %d has a nonfinite squared sum. "
                        "Aborting.\n", i);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            if (s == 0.0) continue;             // zero row stays a zero row
            const float f = (float)(1.0 / std::sqrt(s));
            if (!std::isfinite(f) || f <= 0.f) {
                if (rank == 0)
                    std::fprintf(stderr,
                        "libsvm: FATAL: row %d has a nonfinite or nonpositive "
                        "scale factor. Aborting.\n", i);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            inv[i] = f;
        }

        local_bad = 0;
        for (int j = 0; j < n_local; ++j)
            for (int i = 0; i < m; ++i) {
                float& v = r.A[(std::size_t)j * m + i];
                v *= inv[i];
                if (!std::isfinite(v)) local_bad = 1;
            }
        MPI_Allreduce(&local_bad, &any_bad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (any_bad) {
            if (rank == 0)
                std::fprintf(stderr,
                    "libsvm: FATAL: normalization produced a nonfinite value. "
                    "Aborting.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    return r;
}
