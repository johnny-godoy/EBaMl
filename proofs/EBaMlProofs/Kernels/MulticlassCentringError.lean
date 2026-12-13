import Mathlib
import EBaMlProofs.Kernels.MulticlassCentring
import EBaMlProofs.LocalExplanations.FloatLowest

/-!
# The meaning of the centred scores of kernel K13

This file says how far the centred scores of the Rust code are from the scores of the real model, for the claim that
matters to the explanations: the difference of the scores of two classes in one bin (Theorem 4 (b) of the paper of the
multiclass scores).

1. `centred_difference_error`: let `c = rd(x - m)` and `d = rd(y - m)`, with the same number `m`. Then
   `(c - d) - (x - y)` is the sum of two rounding errors, because `m` cancels. So it is at most
   `u (|x - m| + |y - m|) + η`, whatever the value of the mean. The proof needs no division and no sum of the Rust code.
2. `centreRows_value`, `rust_centre_rows_value`: each centred score of the Rust function `centre_rows` is `rd(x - m)`
   for the score `x` and the mean `m` of its bin, when the difference does not overflow.
3. `centreRows_difference`, `rust_centre_scores_difference`: the two together, for any two classes of one bin. The
   means are those of `row_means`, and the theorem takes their finiteness as a hypothesis.
-/

noncomputable section

namespace EBaMlProofs.Kernels.MulticlassCentringError

open Aeneas Aeneas.Std Result
open EBaMlKernels.MulticlassCentring EBaMlProofs.Kernels.MulticlassCentring
open EBaMlProofs.GraphSimplification.FloatOrder
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.FloatLowest Rounded
open FP.Native
open ebaml_kernels

/-! ## The difference of two centred scores -/

/-- The difference of two centred scores is within the two rounding errors of the difference of the scores, whatever
the mean. -/
theorem centred_difference_error (first second mean : ℝ) :
    |(LocalExplanations.RoundedRun.round (first - mean) - LocalExplanations.RoundedRun.round (second - mean)) -
        (first - second)| ≤
      binary64.unitRoundoff * (|first - mean| + |second - mean|) + binary64.minSubnormal := by
  have hfirst := round_error (first - mean)
  have hsecond := round_error (second - mean)
  have hsplit : (LocalExplanations.RoundedRun.round (first - mean) -
      LocalExplanations.RoundedRun.round (second - mean)) -
        (first - second) =
      (LocalExplanations.RoundedRun.round (first - mean) - (first - mean)) -
        (LocalExplanations.RoundedRun.round (second - mean) - (second - mean)) := by ring
  rw [hsplit]
  calc _ ≤ |LocalExplanations.RoundedRun.round (first - mean) - (first - mean)| +
        |LocalExplanations.RoundedRun.round (second - mean) - (second - mean)| := abs_sub _ _
    _ ≤ _ := by linarith

/-! ## The Rust function -/

theorem getElem!_map_range {β : Type} [Inhabited β] (count index : Nat) (entry : Nat → β) (hindex : index < count) :
    ((List.range count).map entry)[index]! = entry index := by
  rw [getElem!_pos _ _ (by simpa using hindex)]
  simp

/-- Each centred score of `centreRows` is the rounded difference of the score and the mean of its bin, when the
difference does not overflow. -/
theorem centreRows_value (scores means : List Float) (width : Nat) (scoreValues meanValues : List ℝ)
    (hwidth : 0 < width) (hdivides : scores.length % width = 0) (hmeans : scores.length / width ≤ means.length)
    (hscores : ∀ index < scores.length, floatValue scores[index]! = some scoreValues[index]!)
    (hmean_values : ∀ row < means.length, floatValue means[row]! = some meanValues[row]!)
    (hover : ∀ index < scores.length, |scoreValues[index]! - meanValues[index / width]!| < binary64.overflowThreshold) :
    (centreRows scores means width).length = scores.length ∧
      ∀ index < scores.length, floatValue (centreRows scores means width)[index]! =
        some (LocalExplanations.RoundedRun.round (scoreValues[index]! - meanValues[index / width]!)) := by
  refine ⟨by simp [centreRows], fun index hindex => ?_⟩
  have hmul : scores.length / width * width = scores.length := Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero hdivides)
  have hrow : index / width < means.length := by
    have : index / width < scores.length / width := by
      rw [Nat.div_lt_iff_lt_mul hwidth, hmul]
      exact hindex
    omega
  rw [centreRows, getElem!_map_range _ _ _ hindex]
  have hscore : Agrees scores[index]! (mk scoreValues[index]!) := hscores index hindex
  have hmean : Agrees means[index / width]! (mk meanValues[index / width]!) := hmean_values _ hrow
  exact agrees_sub hscore hmean (hover index hindex)

/-- The difference of the centred scores of two classes of one bin is within the two rounding errors of the difference
of their scores. -/
theorem centreRows_difference (scores means : List Float) (width : Nat) (scoreValues meanValues : List ℝ)
    (hwidth : 0 < width) (hdivides : scores.length % width = 0) (hmeans : scores.length / width ≤ means.length)
    (hscores : ∀ index < scores.length, floatValue scores[index]! = some scoreValues[index]!)
    (hmean_values : ∀ row < means.length, floatValue means[row]! = some meanValues[row]!)
    (hover : ∀ index < scores.length, |scoreValues[index]! - meanValues[index / width]!| < binary64.overflowThreshold)
    (first second : Nat) (hfirst : first < scores.length) (hsecond : second < scores.length)
    (hsame : first / width = second / width) :
    ∃ centredFirst centredSecond : ℝ, floatValue (centreRows scores means width)[first]! = some centredFirst ∧
      floatValue (centreRows scores means width)[second]! = some centredSecond ∧
      |(centredFirst - centredSecond) - (scoreValues[first]! - scoreValues[second]!)| ≤
        binary64.unitRoundoff * (|scoreValues[first]! - meanValues[first / width]!| +
          |scoreValues[second]! - meanValues[second / width]!|) + binary64.minSubnormal := by
  obtain ⟨_, hvalue⟩ := centreRows_value scores means width scoreValues meanValues hwidth hdivides hmeans hscores
    hmean_values hover
  refine ⟨_, _, hvalue first hfirst, hvalue second hsecond, ?_⟩
  rw [← hsame]
  exact centred_difference_error _ _ _

/-- Each centred score of the Rust function `centre_rows` is the rounded difference of the score and the mean of its
bin, when the difference does not overflow. -/
theorem rust_centre_rows_value (scores means : Slice Float) (width : Usize) (scoreValues meanValues : List ℝ)
    (hwidth : 0 < width.val) (hdivides : scores.length % width.val = 0)
    (hmeans : scores.length / width.val ≤ means.length)
    (hscores : ∀ index < scores.length, floatValue scores.val[index]! = some scoreValues[index]!)
    (hmean_values : ∀ row < means.length, floatValue means.val[row]! = some meanValues[row]!)
    (hover : ∀ index < scores.length,
      |scoreValues[index]! - meanValues[index / width.val]!| < binary64.overflowThreshold) :
    centre_rows scores means width ⦃ result => result.val.length = scores.length ∧
      ∀ index < scores.length, floatValue result.val[index]! =
        some (LocalExplanations.RoundedRun.round (scoreValues[index]! - meanValues[index / width.val]!)) ⦄ := by
  apply WP.spec_mono (centre_rows_spec scores means width hwidth hdivides hmeans)
  intro result hresult
  rw [hresult]
  exact centreRows_value scores.val means.val width.val scoreValues meanValues hwidth hdivides hmeans hscores
    hmean_values hover

/-- The Rust function `centre_scores`: the difference of the centred scores of two classes of one bin is within the
two rounding errors of the difference of their scores. The means are those of `row_means`, and the hypotheses say
that each is finite with the real value `meanValues[row]`. -/
theorem rust_centre_scores_difference (scores : Slice Float) (width : Usize) (count : Float)
    (scoreValues meanValues : List ℝ) (hwidth : 0 < width.val) (hdivides : scores.length % width.val = 0)
    (hscores : ∀ index < scores.length, floatValue scores.val[index]! = some scoreValues[index]!)
    (hmean_values : ∀ row < scores.length / width.val,
      floatValue (rowMeans FeatureValues.zero scores.val width.val count)[row]! = some meanValues[row]!)
    (hover : ∀ index < scores.length,
      |scoreValues[index]! - meanValues[index / width.val]!| < binary64.overflowThreshold) :
    centre_scores scores width count ⦃ result => ∀ first < scores.length, ∀ second < scores.length,
      first / width.val = second / width.val →
        ∃ centredFirst centredSecond : ℝ, floatValue result.val[first]! = some centredFirst ∧
          floatValue result.val[second]! = some centredSecond ∧
          |(centredFirst - centredSecond) - (scoreValues[first]! - scoreValues[second]!)| ≤
            binary64.unitRoundoff * (|scoreValues[first]! - meanValues[first / width.val]!| +
              |scoreValues[second]! - meanValues[second / width.val]!|) + binary64.minSubnormal ⦄ := by
  apply WP.spec_mono (centre_scores_spec scores width count hwidth hdivides)
  intro result hresult first hfirst second hsecond hsame
  have hlength : (rowMeans FeatureValues.zero scores.val width.val count).length = scores.length / width.val := by
    simp [rowMeans]
  rw [hresult]
  exact centreRows_difference scores.val (rowMeans FeatureValues.zero scores.val width.val count) width.val
    scoreValues meanValues hwidth hdivides (by rw [hlength]) hscores
    (fun row hrow => hmean_values row (by rw [hlength] at hrow; exact hrow)) hover
    first second hfirst hsecond hsame

end EBaMlProofs.Kernels.MulticlassCentringError
