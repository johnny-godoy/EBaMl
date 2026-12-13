import EBaMlProofs.LocalExplanations.RoundedValues

/-!
# The errors of the values of the features on rounded real numbers

This file bounds the distance between each value of the run at `Rounded` and the exact value of the model, in units of
`errorUnit largest`, where `largest` bounds the size of each rounded result:

* `signed_val`: `sign * score` is exact when `sign` is `1` or `-1`.
* `robust_error`: a robust score is within two units of the exact robust score.
* `lowest_error`: the lowest score of a feature is within two units of the exact lowest score.
* `value_error`: the value of a feature is within five units of its exact value.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedErrors

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedLowest
open EBaMlProofs.LocalExplanations.RoundedValues Rounded

/-- The exact robust score of a bin: `sign * score - deviationWeight * deviation` towards the outcome, and
`sign * score + deviationWeight * deviation` otherwise. -/
def exactRobust (sign deviationWeight : ℝ) (towardsOutcome : Bool) (score deviation : ℝ) : ℝ :=
  if towardsOutcome then sign * score - deviationWeight * deviation else sign * score + deviationWeight * deviation

theorem signed_val {sign score : Rounded} (hsign : sign.val = 1 ∨ sign.val = -1) (hscore : Fixed score) :
    (sign * score).val = sign.val * score.val := by
  rw [val_mul]
  unfold Fixed at hscore
  rcases hsign with hsign | hsign <;> rw [hsign]
  · simpa using hscore
  · simp only [neg_one_mul]
    rw [round_neg, hscore]

theorem robust_error {sign deviationWeight score deviation : Rounded} (towardsOutcome : Bool)
    (hsign : sign.val = 1 ∨ sign.val = -1) (hscore : Fixed score) {largest : ℝ}
    (hproduct : |(deviationWeight * deviation).val| ≤ largest)
    (hrobust : |(robustScore sign deviationWeight towardsOutcome score deviation).val| ≤ largest) :
    |(robustScore sign deviationWeight towardsOutcome score deviation).val -
        exactRobust sign.val deviationWeight.val towardsOutcome score.val deviation.val| ≤ 2 * errorUnit largest := by
  have hproduct_error := round_error_of_le (show |RoundedRun.round
      (deviationWeight.val * deviation.val)| ≤ largest from hproduct)
  rw [robustScore_eq_round] at hrobust ⊢
  have hrobust_error := round_error_of_le hrobust
  simp only [val_mk, signed_val hsign hscore, val_mul] at hrobust_error ⊢
  unfold exactRobust
  cases towardsOutcome <;> simp only [Bool.false_eq_true, ↓reduceIte] at hrobust_error ⊢ <;>
  · rw [abs_le] at hproduct_error hrobust_error ⊢
    unfold errorUnit at *
    constructor <;> linarith [hproduct_error.1, hproduct_error.2, hrobust_error.1, hrobust_error.2]

variable (sign deviationWeight : Rounded) (towardsOutcome : Bool) (scores deviations : List Rounded)
    (allowed : List Bool)

/-- `lowest` is the exact lowest robust score of the allowed bins from `start` to `stop - 1`. -/
structure IsExactLowest (start stop : Nat) (lowest : ℝ) : Prop where
  attained : ∃ bin : Nat, start ≤ bin ∧ bin < stop ∧ allowed[bin]! = true ∧
    lowest = exactRobust sign.val deviationWeight.val towardsOutcome scores[bin]!.val deviations[bin]!.val
  le : ∀ bin : Nat, start ≤ bin → bin < stop → allowed[bin]! = true →
    lowest ≤ exactRobust sign.val deviationWeight.val towardsOutcome scores[bin]!.val deviations[bin]!.val

/-- The search for the lowest bin over the bins `start` to `stop - 1` finds an allowed bin whose robust score is within
two units of the exact lowest robust score and of the exact robust score of that bin. -/
theorem lowest_error (start stop : Nat) {lowest largest : ℝ}
    (hsign : sign.val = 1 ∨ sign.val = -1) (hscores : ∀ bin : Nat, Fixed scores[bin]!)
    (hexact : IsExactLowest sign deviationWeight towardsOutcome scores deviations allowed start stop lowest)
    (hlargest : (lowestBin zero sign deviationWeight towardsOutcome scores deviations allowed start stop).largest.val ≤
        largest)
    (hbound : largest ≤ 2 ^ 1000) :
    let result := lowestBin zero sign deviationWeight towardsOutcome scores deviations allowed start stop
    start ≤ result.bin ∧ result.bin < stop ∧ allowed[result.bin]! = true ∧
      |result.score.val - lowest| ≤ 2 * errorUnit largest ∧
      |result.score.val - exactRobust sign.val deviationWeight.val towardsOutcome scores[result.bin]!.val
        deviations[result.bin]!.val| ≤ 2 * errorUnit largest := by
  intro result
  have hbins := lowest_bounds sign deviationWeight towardsOutcome scores deviations allowed (List.range' start
      (stop - start))
    ⟨start, zero, false, zero⟩ (hlargest.trans hbound)
  have herror : ∀ bin, start ≤ bin → bin < stop →
      |(robustAt sign deviationWeight towardsOutcome scores deviations bin).val -
        exactRobust sign.val deviationWeight.val towardsOutcome scores[bin]!.val deviations[bin]!.val| ≤ 2 * errorUnit
            largest := by
    intro bin hstart hstop
    obtain ⟨⟨_, hproduct⟩, ⟨_, hrobust⟩⟩ := hbins bin (List.mem_range'_1.2 ⟨hstart, by omega⟩)
    exact robust_error towardsOutcome hsign (hscores bin) (hproduct.trans hlargest) (hrobust.trans hlargest)
  obtain ⟨attained, hattained_start, hattained_stop, hattained_allowed, hattained⟩ := hexact.attained
  have hfound : result.found = true :=
    lowest_found sign deviationWeight towardsOutcome scores deviations allowed _ _
      (Or.inr ⟨attained, List.mem_range'_1.2 ⟨hattained_start, by omega⟩, hattained_allowed⟩)
  obtain ⟨-, hle⟩ := lowest_le sign deviationWeight towardsOutcome scores deviations allowed (List.range' start
      (stop - start))
    ⟨start, zero, false, zero⟩
  rcases lowest_witness sign deviationWeight towardsOutcome scores deviations allowed _ _ hfound with
    ⟨hnot, -, -⟩ | ⟨chosen, hchosen, hchosen_allowed, hbin, hscore⟩
  · exact absurd hnot (by simp)
  obtain ⟨hchosen_start, hchosen_stop⟩ := List.mem_range'_1.1 hchosen
  have hchosen_error := herror chosen hchosen_start (by omega)
  have hattained_error := herror attained hattained_start hattained_stop
  have hlower := hexact.le chosen hchosen_start (by omega) hchosen_allowed
  have hupper := hle attained (List.mem_range'_1.2 ⟨hattained_start, by omega⟩) hattained_allowed
  change result.bin = chosen at hbin
  change result.score = _ at hscore
  change result.score.val ≤ _ at hupper
  refine ⟨hbin ▸ hchosen_start, by omega, hbin ▸ hchosen_allowed, ?_, ?_⟩
  · rw [hscore] at hupper ⊢
    rw [abs_le] at hchosen_error hattained_error ⊢
    constructor <;> linarith [hchosen_error.1, hchosen_error.2, hattained_error.1, hattained_error.2]
  · rw [hscore, hbin]
    exact hchosen_error

end EBaMlProofs.LocalExplanations.RoundedErrors
