-- SStep/CASGD/LocalError.lean

import SStep.CASGD.Nilpotent

/-!
# The decomposition of the outer-iteration error

The last step of the proof of Theorem 5.6 (Appendix A.1), stated for abstract
vectors.

* `master_decomposition_bound`: the 2-norm of the decomposition Eq. (22),
  `x̂⁽ˢ⁾ - x⁽ˢ⁾ = α Yᵀε + α e_outer + e_AXPY`, by the triangle inequality.
* `master_decomposition_rect`: the same with `‖Yᵀ ε‖₂ ≤ β ‖ε‖₂` for a bound `β`
  on `‖Yᵀ‖₂`.

The identity Eq. (22) is a hypothesis of these theorems. `LocalTheorem` proves
it for the model of `LocalModel`.
-/

open LeanFpAnalysis.FP
open scoped BigOperators

namespace SStep.CASGD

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
(`OuterIteration.rectOpNorm2_abs_Y_le_sqrt` in `Norms`). -/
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
