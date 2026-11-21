-- SStep/CASGD/LocalError.lean

import SStep.CASGD.Nilpotent

/-!
# Amplification factor `K_s` and the decomposition of the outer-iteration error

Two steps of the proof of Theorem 5.6 (Appendix A.1), stated for abstract
vectors.

* `strictBlockLower_neumann_resolution_norm`: let `L` be nonnegative and strict
  block lower triangular, and let `Ks` bound the operator 2-norm of its finite
  Neumann sum `S_{s-1}`. If `(I - L) w = v`, then `‖w‖₂ ≤ Ks ‖v‖₂`. For
  `L = L_σ α |G_L|` the smallest such `Ks` is `K_s` of Eq. (6).
* `master_decomposition_bound`: the 2-norm of the decomposition Eq. (22),
  `x̂⁽ˢ⁾ - x⁽ˢ⁾ = α Yᵀε + α e_outer + e_AXPY`, by the triangle inequality.
* `master_decomposition_rect`: the same with `‖Yᵀ ε‖₂ ≤ β ‖ε‖₂` for a bound `β`
  on `‖Yᵀ‖₂`.

The linear system and the identity Eq. (22) are hypotheses of these theorems.
The other steps of the proof of Theorem 5.6 are not formalized in this package:
the correction bound of Lemma A.1(iii), the bounds on `e_outer` and `e_AXPY` of
Lemma A.1(v) and (vi), and the feedback coefficient `τ` of Eq. (10).
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

/-- **Amplification by `K_s`** (Eq. (6)).

Let `L = strictBlockLower b M` with `M ≥ 0` entrywise, let
`S_{s-1} = ∑_{k<s} L^k`, and let `Ks` satisfy `‖S_{s-1} x‖₂ ≤ Ks ‖x‖₂` for all
`x`. If `(I - L) w = v`, then

  `‖w‖₂ ≤ Ks ‖v‖₂`.

This is the passage to 2-norms after Eq. (20) in the proof of Theorem 5.6,
where `L = N`, `S_{s-1} = (I - N)⁻¹`, and `‖(I - N)⁻¹‖₂ = K_s`. -/
theorem strictBlockLower_neumann_resolution_norm (s b : ℕ) (hs : 0 < s)
    (M : Fin (s * b) → Fin (s * b) → ℝ) (hM : ∀ i j, 0 ≤ M i j)
    (v w : Fin (s * b) → ℝ) (Ks : ℝ)
    (hKs : opNorm2Le (neumannSum (s * b) (strictBlockLower b M) (s - 1)) Ks)
    (hsolve : ∀ i, w i - ∑ j : Fin (s * b), strictBlockLower b M i j * w j = v i) :
    vecNorm2 w ≤ Ks * vecNorm2 v := by
  have hres := strictBlockLower_neumann_resolution s b hs M hM v w hsolve
  have h1 : vecNorm2 w ≤
      vecNorm2 (matMulVec (s * b)
        (neumannSum (s * b) (strictBlockLower b M) (s - 1)) (fun j => |v j|)) := by
    apply vecNorm2_le_of_abs_le
    intro i
    simpa [matMulVec] using hres i
  calc
    vecNorm2 w
        ≤ vecNorm2 (matMulVec (s * b)
            (neumannSum (s * b) (strictBlockLower b M) (s - 1)) (fun j => |v j|)) := h1
    _ ≤ Ks * vecNorm2 (fun j => |v j|) :=
          hKs (fun j => |v j|)
    _ = Ks * vecNorm2 v := by rw [vecNorm2_abs]

/-- **2-norm of the error decomposition** (Eq. (22)).

If `errVec = α a + α b + c` componentwise with `α ≥ 0`, then

  `‖errVec‖₂ ≤ α ‖a‖₂ + α ‖b‖₂ + ‖c‖₂`.

In Eq. (22), `errVec = x̂⁽ˢ⁾ - x⁽ˢ⁾`, `a = Yᵀ ε`, `b = e_outer`, and
`c = e_AXPY`. The identity is the hypothesis `hid`. -/
theorem master_decomposition_bound {N : ℕ} (α : ℝ) (hα : 0 ≤ α)
    (a b c errVec : Fin N → ℝ)
    (hid : ∀ i, errVec i = α * a i + α * b i + c i) :
    vecNorm2 errVec ≤ α * vecNorm2 a + α * vecNorm2 b + vecNorm2 c := by
  have heq : errVec = fun i => α * a i + α * b i + c i := funext hid
  rw [heq]
  refine le_trans
    (vecNorm2_add3_le (fun i => α * a i) (fun i => α * b i) c) (le_of_eq ?_)
  simp only [vecNorm2_smul, abs_of_nonneg hα]

/-- **Error decomposition with the action of `Yᵀ` bounded** (Eq. (22)).

If `β` bounds the operator 2-norm of `Yᵀ` (`Yt`), then

  `‖x̂⁽ˢ⁾ - x⁽ˢ⁾‖₂ ≤ α β ‖ε‖₂ + α ‖e_outer‖₂ + ‖e_AXPY‖₂`.

This is the first inequality after Eq. (22) in the proof of Theorem 5.6, with
`β` in place of `‖Y‖₂`. Under Assumption 5.1, `β = √(sb)` is admissible
(`rectOpNorm2Le_transpose_sqrt_of_row_norm_le`). -/
theorem master_decomposition_rect {n p : ℕ} (α β : ℝ) (hα : 0 ≤ α)
    (Yt : Fin n → Fin p → ℝ) (eps : Fin p → ℝ)
    (e_outer e_AXPY errVec : Fin n → ℝ)
    (hβ : rectOpNorm2Le Yt β)
    (hid : ∀ i, errVec i = α * rectMatMulVec Yt eps i + α * e_outer i + e_AXPY i) :
    vecNorm2 errVec ≤
      α * β * vecNorm2 eps + α * vecNorm2 e_outer + vecNorm2 e_AXPY := by
  have h1 := master_decomposition_bound α hα (rectMatMulVec Yt eps) e_outer e_AXPY errVec hid
  calc
    vecNorm2 errVec
        ≤ α * vecNorm2 (rectMatMulVec Yt eps) + α * vecNorm2 e_outer
            + vecNorm2 e_AXPY := h1
    _ ≤ α * (β * vecNorm2 eps) + α * vecNorm2 e_outer + vecNorm2 e_AXPY := by
          have h3 : α * vecNorm2 (rectMatMulVec Yt eps) ≤ α * (β * vecNorm2 eps) :=
            mul_le_mul_of_nonneg_left (hβ eps) hα
          linarith
    _ = α * β * vecNorm2 eps + α * vecNorm2 e_outer + vecNorm2 e_AXPY := by ring

end SStep.CASGD
