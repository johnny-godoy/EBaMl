import Mathlib
import EBaMlKernels.RobustScores
import EBaMlProofs.LocalExplanations.Model
import EBaMlProofs.GraphSimplification.FloatOrder

/-!
# Kernel K2 at `ℝ` and at `Float`

The robust score `robustScore` of kernel K2 is generic over the number type. This file proves:

* that at `ℝ` it is the guaranteed score `g` and the pessimistic score `p` of `Model` (`robustScore_real_g`,
  `robustScore_real_p`), when `sign` is the sign `eps` of the logit;
* that at `Float` it is the exact value with two roundings: the product `deviationWeight * deviation` is rounded, then
the sum or
  the difference is rounded (`robustScore_float_value`). The product `sign * score` is exact, because `sign` is `1` or
  `-1`;
* the error bound of the `Float` value: at most half a unit in the last place of each of the two rounded results
  (`robustScore_float_error`), so at most `u` times the size of each result plus the smallest subnormal
  (`robustScore_float_mixed_error`), with `u = 2^-53`.

The theorems at `Float` assume finite inputs, and results below the overflow threshold of binary64.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RobustScores

open EBaMlKernels.RobustScores
open EBaMlProofs.GraphSimplification.FloatOrder
open FP.Native

/-- The binary64 format of the bridge. -/
abbrev binary64 : FP.IEEE.Format := FP.IEEE.binary64

/-! ## The scores at `ℝ` -/

section Real

variable {ι : Type} [Fintype ι] {B : ι → Type} (m : Model ι B)

/-- At `ℝ`, the robust score towards the outcome is the guaranteed score `g`. -/
theorem robustScore_real_g (i : ι) (v : B i) :
    robustScore m.eps m.deviationWeight true (m.s i v) (m.sd i v) = m.g i v := by
  simp [robustScore, Model.g, Model.t]

/-- At `ℝ`, the robust score against the outcome is the pessimistic score `p`. -/
theorem robustScore_real_p (i : ι) (v : B i) :
    robustScore m.eps m.deviationWeight false (m.s i v) (m.sd i v) = m.p i v := by
  simp [robustScore, Model.p, Model.t]

/-- The sign of the logit is `1` or `-1`. -/
theorem eps_cases : m.eps = 1 ∨ m.eps = -1 := by
  unfold Model.eps
  split_ifs <;> simp

end Real

/-! ## The scores at `Float` -/

/-- The sum or the difference of the exact robust score at `ℝ`. -/
def combine (towardsOutcome : Bool) (signed moved : ℝ) : ℝ :=
  if towardsOutcome then signed - moved else signed + moved

/-- The robust score at `ℝ` is `combine` of the two products. -/
theorem robustScore_real_eq (sign deviationWeight : ℝ) (towardsOutcome : Bool) (score deviation : ℝ) :
    robustScore sign deviationWeight towardsOutcome score deviation = combine towardsOutcome (sign * score)
        (deviationWeight * deviation) := by
  cases towardsOutcome <;> rfl

/-- The product of a finite `Float` value and a sign `1` or `-1` is exact. -/
theorem sign_mul_value {sign score : Float} {signValue scoreValue : ℝ} (hsign : floatValue sign = some signValue)
    (hcases : signValue = 1 ∨ signValue = -1) (hscore : floatValue score = some scoreValue) :
    floatValue (sign * score) = some (signValue * scoreValue) := by
  have hrepresentable := representable_of_floatValue hscore
  have hexact : signValue * scoreValue = scoreValue ∨ signValue * scoreValue = -scoreValue := by
    rcases hcases with rfl | rfl <;> simp
  have hrepresentable' : binary64.Representable (signValue * scoreValue) := by
    rcases hexact with h | h <;> rw [h]
    · exact hrepresentable
    · obtain ⟨mantissa, exponent, hlow, hhigh, hsize, rfl⟩ := hrepresentable
      exact ⟨-mantissa, exponent, hlow, hhigh, by simpa using hsize, by push_cast; ring⟩
  rw [mul_value hsign hscore (abs_lt_overflow_of_representable hrepresentable'),
    FP.IEEE.Format.roundFinite_exact _ hrepresentable']

/-- The `Float` value of the robust score: the product `deviationWeight * deviation` is rounded, then the sum or the
difference
with the exact product `sign * score` is rounded. -/
theorem robustScore_float_value {sign deviationWeight score deviation : Float}
    {signValue deviationWeightValue scoreValue deviationValue : ℝ}
    (towardsOutcome : Bool)
    (hsign : floatValue sign = some signValue) (hcases : signValue = 1 ∨ signValue = -1)
    (hweight : floatValue deviationWeight = some deviationWeightValue) (hscore : floatValue score = some scoreValue)
    (hdeviation : floatValue deviation = some deviationValue)
    (hproduct : |deviationWeightValue * deviationValue| < binary64.overflowThreshold)
    (hresult : |combine towardsOutcome (signValue * scoreValue)
      (binary64.roundFinite (deviationWeightValue * deviationValue))| < binary64.overflowThreshold) :
    floatValue (robustScore sign deviationWeight towardsOutcome score deviation) =
      some (binary64.roundFinite (combine towardsOutcome (signValue * scoreValue)
        (binary64.roundFinite (deviationWeightValue * deviationValue)))) := by
  have hsigned := sign_mul_value hsign hcases hscore
  have hmoved := mul_value hweight hdeviation hproduct
  cases towardsOutcome
  · exact add_value hsigned hmoved hresult
  · exact sub_value hsigned hmoved hresult

/-- The `Float` robust score is within half a unit in the last place of each of its two rounded results of the robust
score at `ℝ`. -/
theorem robustScore_float_error {sign deviationWeight score deviation : Float}
    {signValue deviationWeightValue scoreValue deviationValue : ℝ}
    (towardsOutcome : Bool)
    (hsign : floatValue sign = some signValue) (hcases : signValue = 1 ∨ signValue = -1)
    (hweight : floatValue deviationWeight = some deviationWeightValue) (hscore : floatValue score = some scoreValue)
    (hdeviation : floatValue deviation = some deviationValue)
    (hproduct : |deviationWeightValue * deviationValue| < binary64.overflowThreshold)
    (hresult : |combine towardsOutcome (signValue * scoreValue)
      (binary64.roundFinite (deviationWeightValue * deviationValue))| < binary64.overflowThreshold) :
    ∃ result, floatValue (robustScore sign deviationWeight towardsOutcome score deviation) = some result ∧
      |result - robustScore signValue deviationWeightValue towardsOutcome scoreValue deviationValue| ≤
        binary64.quantum (deviationWeightValue * deviationValue) / 2 +
          binary64.quantum (combine towardsOutcome (signValue * scoreValue)
            (binary64.roundFinite (deviationWeightValue * deviationValue))) / 2 := by
  refine ⟨_, robustScore_float_value towardsOutcome hsign hcases hweight hscore hdeviation hproduct hresult, ?_⟩
  rw [robustScore_real_eq]
  have hproductError := binary64.roundFinite_abs_error (deviationWeightValue * deviationValue)
  have hresultError := binary64.roundFinite_abs_error (combine towardsOutcome (signValue * scoreValue)
    (binary64.roundFinite (deviationWeightValue * deviationValue)))
  rw [abs_le] at hproductError hresultError ⊢
  cases towardsOutcome <;> simp only [combine, Bool.false_eq_true, ite_true, ite_false] at hresultError ⊢ <;>
    constructor <;> linarith [hproductError.1, hproductError.2, hresultError.1, hresultError.2]

/-- The `Float` robust score is within `u` times the size of each of its two rounded results, plus the smallest
subnormal, of the robust score at `ℝ`. -/
theorem robustScore_float_mixed_error {sign deviationWeight score deviation : Float}
    {signValue deviationWeightValue scoreValue deviationValue : ℝ} (towardsOutcome : Bool)
    (hsign : floatValue sign = some signValue) (hcases : signValue = 1 ∨ signValue = -1)
    (hweight : floatValue deviationWeight = some deviationWeightValue) (hscore : floatValue score = some scoreValue)
    (hdeviation : floatValue deviation = some deviationValue)
    (hproduct : |deviationWeightValue * deviationValue| < binary64.overflowThreshold)
    (hresult : |combine towardsOutcome (signValue * scoreValue)
      (binary64.roundFinite (deviationWeightValue * deviationValue))| < binary64.overflowThreshold) :
    ∃ result, floatValue (robustScore sign deviationWeight towardsOutcome score deviation) = some result ∧
      |result - robustScore signValue deviationWeightValue towardsOutcome scoreValue deviationValue| ≤
        binary64.unitRoundoff * (|deviationWeightValue * deviationValue| +
          |combine towardsOutcome (signValue * scoreValue) (binary64.roundFinite
              (deviationWeightValue * deviationValue))|) +
          binary64.minSubnormal := by
  refine ⟨_, robustScore_float_value towardsOutcome hsign hcases hweight hscore hdeviation hproduct hresult, ?_⟩
  rw [robustScore_real_eq]
  have hproductError := binary64.roundFinite_mixed_error (deviationWeightValue * deviationValue)
  have hresultError := binary64.roundFinite_mixed_error (combine towardsOutcome (signValue * scoreValue)
    (binary64.roundFinite (deviationWeightValue * deviationValue)))
  rw [abs_le] at hproductError hresultError ⊢
  cases towardsOutcome <;> simp only [combine, Bool.false_eq_true, ite_true, ite_false] at hresultError ⊢ <;>
    constructor <;> nlinarith [hproductError.1, hproductError.2, hresultError.1, hresultError.2]

end EBaMlProofs.LocalExplanations.RobustScores
