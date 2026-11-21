#pragma once
// How load_libsvm treats the label column. Each loss in losses.hpp names its
// mode as Loss::label_mode. This header depends on neither CUDA nor MPI.
enum class LabelMode {
    binarize,    // logistic: label > 0 becomes +1, any other value -1
    raw,         // linear:   label kept as read; rank 0 prints statistics
    raw_nonneg   // poisson:  as raw, and the run aborts if any label < 0
};
