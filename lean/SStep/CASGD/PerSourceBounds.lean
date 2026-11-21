-- SStep/CASGD/PerSourceBounds.lean

import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
import LeanFpAnalysis.FP.Analysis.Rounding
import LeanFpAnalysis.FP.Analysis.MatrixAlgebra
import LeanFpAnalysis.FP.Algorithms.MatVec
import LeanFpAnalysis.FP.Algorithms.MatMul

/-!
# Kernel rounding bounds for GEMV and GEMM in the 2-norm

This file states, in the 2-norm, the forward-error bounds of a matrix-vector
product and of a matrix-matrix product applied to a vector. Each kernel
accumulates its inner products sequentially in one format. The bounds follow
from the componentwise results `matVec_error_bound` and `matMul_error_bound` of
the `LeanFpAnalysis` library and hold for every reduction length `n` with
`n * u < 1` (`gammaValid fp n`).

In the notation of Section 3.2, both theorems are consequences of the kernel
requirement Eq. (2) with the single-format factor `φ = γ_n^{(u)}` of Eq. (1).
They are the kernel terms in the proofs of Lemma A.1(i), (ii), and (v). The
majorants are related to the source quantities of Eq. (7),

  `T_r = ‖|Y| |x|‖₂`,  `T_g = ‖|Y|ᵀ |d|‖₂`,  `T_G = ‖H_L |d|‖₂`,

as described in the docstrings below.

The proof of Lemma A.1 combines each kernel bound with the feature-storage
error at `u_A` and, for the margin and the Gram matrix, with the AllReduce
bound of Assumption 5.3. These contributions are treated in
`CombinedSourceBounds.lean`.

The arithmetic model is `FPModel` of the `LeanFpAnalysis` library: each rounded
operation satisfies `fl(x op y) = (x op y)(1 + δ)` with `|δ| ≤ u`. Overflow and
underflow are not modeled.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- Dimension convention of the 1D block-column partition (Section 3.1): `P`
ranks, `nloc` features per rank, and `n = P * nloc` features in total. The
bounds of this package are stated for arbitrary dimensions and do not take this
structure as a hypothesis. -/
structure PaperDims (n nloc P : ℕ) : Prop where
  ranks_pos : 0 < P
  local_features_pos : 0 < nloc
  global_eq : n = P * nloc

/-- **Matrix-vector product, 2-norm forward error.**

For a GEMV accumulated in one format with `n * u < 1`,

  `‖fl(Ax) - Ax‖₂ ≤ γ_n ‖|A| |x|‖₂`.

This is the 2-norm consequence of Eq. (2) with `φ = γ_n` (Eq. (1)). With `A`
the stored block `Ỹ` it is the kernel term of the base margin GEMV in the proof
of Lemma A.1(i), with majorant `‖|Ỹ| |x|‖₂`. With `A = Ỹᵀ` and `x = d̂` it is the
kernel term of the descent-direction GEMV in the proof of Lemma A.1(v). Storage
and AllReduce errors are not included. -/
theorem matVec_error_bound_vecNorm2 (fp : FPModel) (m n : ℕ)
    (A : Fin m → Fin n → ℝ) (x : Fin n → ℝ) (hn : gammaValid fp n) :
    vecNorm2 (fun i : Fin m => fl_matVec fp m n A x i - ∑ j : Fin n, A i j * x j) ≤
      gamma fp n * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|) := by
  have hγ : 0 ≤ gamma fp n := gamma_nonneg fp hn
  have hentry : ∀ i : Fin m,
      |fl_matVec fp m n A x i - ∑ j : Fin n, A i j * x j| ≤
        (fun i : Fin m => gamma fp n * ∑ j : Fin n, |A i j| * |x j|) i :=
    fun i => matVec_error_bound fp m n A x hn i
  calc
    vecNorm2 (fun i : Fin m => fl_matVec fp m n A x i - ∑ j : Fin n, A i j * x j)
        ≤ vecNorm2 (fun i : Fin m => gamma fp n * ∑ j : Fin n, |A i j| * |x j|) :=
          vecNorm2_le_of_abs_le _ _ hentry
    _ = |gamma fp n| *
          vecNorm2 (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|) :=
          vecNorm2_smul (gamma fp n) (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|)
    _ = gamma fp n * vecNorm2 (fun i : Fin m => ∑ j : Fin n, |A i j| * |x j|) := by
          rw [abs_of_nonneg hγ]

/-- **Matrix-matrix product applied to a vector, 2-norm forward error.**

For a GEMM accumulated in one format with `n * u < 1`,

  `‖(fl(AB) - AB) w‖₂ ≤ γ_n ‖(|A| |B|) |w|‖₂`.

With `A = Ỹ`, `B = Ỹᵀ`, and `w = d` this is the kernel term of the Gram matrix
GEMM in the proof of Lemma A.1(ii), that is, Eq. (2) with `φ_G = γ_n`, applied
to `d`. The statement concerns the full product. The restriction to the strict
block lower triangular part, which turns `|Y| |Y|ᵀ` into `H_L`, and the factor
`α` of `q_G = α Δ_G d` are not included. -/
theorem matMul_apply_error_bound_vecNorm2 (fp : FPModel) (m n p : ℕ)
    (A : Fin m → Fin n → ℝ) (B : Fin n → Fin p → ℝ) (w : Fin p → ℝ)
    (hn : gammaValid fp n) :
    vecNorm2 (fun i : Fin m =>
        ∑ j : Fin p,
          (fl_matMul fp m n p A B i j - ∑ k : Fin n, A i k * B k j) * w j) ≤
      gamma fp n * vecNorm2 (fun i : Fin m =>
        ∑ j : Fin p, (∑ k : Fin n, |A i k| * |B k j|) * |w j|) := by
  have hγ : 0 ≤ gamma fp n := gamma_nonneg fp hn
  have hentry : ∀ i : Fin m,
      |∑ j : Fin p,
          (fl_matMul fp m n p A B i j - ∑ k : Fin n, A i k * B k j) * w j| ≤
        (fun i : Fin m =>
          gamma fp n * ∑ j : Fin p,
            (∑ k : Fin n, |A i k| * |B k j|) * |w j|) i := by
    intro i
    calc
      |∑ j : Fin p,
          (fl_matMul fp m n p A B i j - ∑ k : Fin n, A i k * B k j) * w j|
          ≤ ∑ j : Fin p,
              |(fl_matMul fp m n p A B i j - ∑ k : Fin n, A i k * B k j) * w j| :=
            Finset.abs_sum_le_sum_abs _ _
      _ = ∑ j : Fin p,
              |fl_matMul fp m n p A B i j - ∑ k : Fin n, A i k * B k j| * |w j| := by
            apply Finset.sum_congr rfl; intro j _; rw [abs_mul]
      _ ≤ ∑ j : Fin p,
              (gamma fp n * ∑ k : Fin n, |A i k| * |B k j|) * |w j| := by
            apply Finset.sum_le_sum; intro j _
            exact mul_le_mul_of_nonneg_right
              (matMul_error_bound fp m n p A B hn i j) (abs_nonneg _)
      _ = gamma fp n *
              ∑ j : Fin p, (∑ k : Fin n, |A i k| * |B k j|) * |w j| := by
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl; intro j _; ring
  calc
    vecNorm2 (fun i : Fin m =>
        ∑ j : Fin p,
          (fl_matMul fp m n p A B i j - ∑ k : Fin n, A i k * B k j) * w j)
        ≤ vecNorm2 (fun i : Fin m =>
            gamma fp n * ∑ j : Fin p,
              (∑ k : Fin n, |A i k| * |B k j|) * |w j|) :=
          vecNorm2_le_of_abs_le _ _ hentry
    _ = |gamma fp n| * vecNorm2 (fun i : Fin m =>
            ∑ j : Fin p, (∑ k : Fin n, |A i k| * |B k j|) * |w j|) :=
          vecNorm2_smul (gamma fp n)
            (fun i : Fin m =>
              ∑ j : Fin p, (∑ k : Fin n, |A i k| * |B k j|) * |w j|)
    _ = gamma fp n * vecNorm2 (fun i : Fin m =>
            ∑ j : Fin p, (∑ k : Fin n, |A i k| * |B k j|) * |w j|) := by
          rw [abs_of_nonneg hγ]

end SStep.CASGD
