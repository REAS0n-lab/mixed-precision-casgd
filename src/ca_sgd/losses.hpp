#pragma once
// Loss traits for the templated SGD and CA-SGD solvers. A loss L(mu, y) of the
// margin mu = a_i x and the label y is a struct with these static members:
//
//   name             const char*. Selects the loss on the command line and
//                    appears in the output.
//   label_mode       How load_libsvm treats the label column (label_mode.hpp).
//   residual(mu, y)  Device, FP32. The residual delta(mu, y) = -dL/dmu of
//                    Algorithm 1, line 13, for one sampled row. The weight
//                    update is x <- x + alpha * Y^T d with alpha = eta / b,
//                    so the residual carries neither a sign change nor a 1/b
//                    factor.
//   loss(mu, y)      Device, FP32. Per-sample loss, used by each solver's
//                    compute_loss().
//   loss_f64(mu, y)  Device, FP64. The same function in double, used by
//                    metrics::LossRefFP64.
//   generate_label(mu_true, rng)
//                    Host. Draws one synthetic label given the true margin.
//                    Deterministic in the state of rng, so ranks that seed
//                    rng identically generate the same label vector.
//   L_sigma          Lipschitz constant of the residual in the margin
//                    (Assumption 5.2). Documentation only: no solver reads it.
//   binarize_labels  Not read by the solvers; label_mode carries the same
//                    information.
//
// Every residual kernel in kernels.cuh evaluates residual() in FP32. A recipe
// whose u_sigma is narrower than FP32 widens the corrected margin to FP32
// first and rounds the result to its residual format afterwards; the second
// case of Lemma A.3(i) and Lemma A.3(iii) account for that store.
//
// Assumption 5.2 requires delta to be separable, L_sigma-Lipschitz in the
// margin, and bounded by D_delta on the margin range of the analysis.
// Logistic and linear regression satisfy it; Poisson regression does not.
// Lemma A.3 bounds the rounding error of the logistic and linear kernels.

#include <cuda_runtime.h>
#include <math.h>
#include <random>
#include <algorithm>
#include "../utils/label_mode.hpp"

// Logistic regression with labels y in {-1, +1}:
//   L(mu, y) = log(1 + exp(-y mu)),  delta(mu, y) = y / (1 + exp(y mu)).
// Assumption 5.2 holds with (L_sigma, D_delta) = (1/4, 1).
struct Logistic {
    static constexpr const char* name = "logistic";
    static constexpr bool binarize_labels = true;  // not read by the solvers
    static constexpr LabelMode label_mode = LabelMode::binarize;
    // Assumption 5.2: |d delta / d mu| <= 1/4.
    static constexpr float L_sigma = 0.25f;

    // Evaluates y * (1 - 1/(1 + exp(-y mu))), the kernel form analyzed in
    // Lemma A.3(ii), with the exponential computed by the __expf device
    // intrinsic. The bound of the lemma, Eq. (23), is stated in terms of a
    // relative error bound phi_exp on that exponential, which the paper
    // leaves symbolic. For y in {-1, +1} both products with y are exact.
    __device__ static float residual(float mu, float y) {
        float z = y * mu;
        return y * (1.0f - 1.0f / (1.0f + __expf(-z)));
    }

    // log(1 + exp(-z)) with z = y mu, evaluated as
    // max(-z, 0) + log1p(exp(-|z|)), which does not overflow for large |z|.
    __device__ static float loss(float mu, float y) {
        float z = y * mu;
        return fmaxf(-z, 0.0f) + log1pf(__expf(-fabsf(z)));
    }

    // loss() in double, with the library exp in place of __expf.
    __device__ static double loss_f64(double mu, double y) {
        double z = y * mu;
        return fmax(-z, 0.0) + log1p(exp(-fabs(z)));
    }

    // y = +1 with probability 1 / (1 + exp(-mu_true)), otherwise -1.
    static float generate_label(float mu_true, std::mt19937& rng) {
        float p = 1.0f / (1.0f + std::exp(-(double)mu_true));
        return std::bernoulli_distribution(p)(rng) ? 1.0f : -1.0f;
    }
};

// Linear regression with the squared loss:
//   L(mu, y) = (mu - y)^2 / 2,  delta(mu, y) = y - mu.
// Assumption 5.2 holds with L_sigma = 1 and
// D_delta = max|y_i| + max{R, z_max}, which requires bounded margins.
struct LinearRegression {
    static constexpr const char* name = "linear";
    static constexpr bool binarize_labels = false;  // not read by the solvers
    static constexpr LabelMode label_mode = LabelMode::raw;
    // Assumption 5.2: |d delta / d mu| = 1.
    static constexpr float L_sigma = 1.0f;

    // One rounded subtraction, the case of Lemma A.3(i): C_delta = 1 when y
    // and mu are representable in the format of the subtraction, as they are
    // here in FP32.
    __device__ static float residual(float mu, float y) { return y - mu; }

    __device__ static float loss(float mu, float y) {
        float r = mu - y;
        return 0.5f * r * r;
    }

    // loss() in double.
    __device__ static double loss_f64(double mu, double y) {
        double r = mu - y;
        return 0.5 * r * r;
    }

    // y ~ N(mu_true, 0.1^2).
    static float generate_label(float mu_true, std::mt19937& rng) {
        std::normal_distribution<float> d(mu_true, 0.1f);
        return d(rng);
    }
};

// Poisson regression with the log link and labels y >= 0:
//   L(mu, y) = exp(mu) - y mu,  delta(mu, y) = y - exp(mu).
// This residual is not Lipschitz on R, so the loss is outside Assumption 5.2
// and the error analysis of the paper does not cover it.
//
// The code does not evaluate that residual at every margin. residual() clips
// the margin to [-20, 20] before the exponential, and loss() and loss_f64()
// continue the loss linearly outside that interval, so that the residual
// remains the negative derivative of the loss. The clip bounds the kernel
// that is executed; it does not bring the Poisson residual within
// Assumption 5.2. The Poisson results of the paper are for this clipped
// implementation (Appendix B.4).
//
// exp(20) is about 4.9e8. FP32 and BF16 represent it; it is above the largest
// finite FP16 value, 65504.
struct Poisson {
    static constexpr const char* name = "poisson";
    static constexpr bool binarize_labels = false;  // not read by the solvers
    static constexpr LabelMode label_mode = LabelMode::raw_nonneg;
    // Placeholder. The Poisson residual has no Lipschitz constant, and no
    // solver reads this member.
    static constexpr float L_sigma = 1.0f;

    // y - exp(m) with m = clip(mu, -20, 20). Equal to the Poisson residual
    // for |mu| <= 20 and constant in mu outside.
    __device__ static float residual(float mu, float y) {
        float m = fminf(fmaxf(mu, -20.0f), 20.0f);
        return y - __expf(m);
    }

    // With m = clip(mu, -20, 20):
    //   L = exp(m) - y*m + (exp(m) - y) * (mu - m).
    // For |mu| <= 20 the last term vanishes and L = exp(mu) - y*mu. For
    // |mu| > 20 the loss continues linearly with slope exp(m) - y, the
    // negative of the clipped residual.
    __device__ static float loss(float mu, float y) {
        float m = fminf(fmaxf(mu, -20.0f), 20.0f);
        float em = __expf(m);
        return em - y * m + (em - y) * (mu - m);
    }

    // loss() in double, with the library exp in place of __expf.
    __device__ static double loss_f64(double mu, double y) {
        double mc = fmin(fmax(mu, -20.0), 20.0);
        double em = exp(mc);
        return em - y * mc + (em - y) * (mu - mc);
    }

    // y ~ Poisson(exp(m)) with m = clip(mu_true, -10, 10).
    static float generate_label(float mu_true, std::mt19937& rng) {
        float lam = std::exp(
            std::min(std::max(mu_true, -10.0f), 10.0f));
        return static_cast<float>(std::poisson_distribution<int>(lam)(rng));
    }
};
