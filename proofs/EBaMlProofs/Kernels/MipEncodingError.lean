import Mathlib
import EBaMlProofs.Kernels.MipEncoding
import EBaMlProofs.LocalExplanations.FloatLowest

/-!
# The meaning of the numbers of kernel K11

This file says what the numbers of the linear model mean for the margins of the covering problem.

1. `scaled_margin_iff`: the division of a margin by a positive scale keeps the set of solutions. The scaled margin is at
   least `epsilon` if and only if the margin is at least `epsilon` times the scale.
2. `row_close`: if each coefficient of a row is within `bound` of its exact value, the row moves by at most the number
   of variables times `bound` at each point of the model, whose values are from `0` to `1`.
3. `coefficient_value` and `coefficient_error`: a coefficient of the Rust code is the quotient rounded once, or zero
   when the size of the rounded quotient is below `noise`. It is within `noise + u |g / s| + η / 2` of `g / s`.
4. `rust_scaled_rows_value`, `rust_scaled_needs_value` and `rust_picked_eq`: the values of the results of the Rust
   functions.
-/

noncomputable section

namespace EBaMlProofs.Kernels.MipEncodingError

open Aeneas Aeneas.Std Result
open EBaMlKernels.MipEncoding EBaMlKernels.ThresholdSearch
open EBaMlProofs.Kernels.MipEncoding
open EBaMlProofs.GraphSimplification.FloatOrder
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.FloatLowest Rounded
open FP.Native
open ebaml_kernels

/-! ## The division keeps the set of solutions -/

/-- A scaled margin is at least `epsilon` if and only if the margin is at least `epsilon` times the scale. -/
theorem scaled_margin_iff {ι : Type} (choices : Finset ι) (gain picked : ι → ℝ) (worst scale epsilon : ℝ)
    (hscale : 0 < scale) :
    epsilon - worst / scale ≤ ∑ choice ∈ choices, gain choice / scale * picked choice ↔
      epsilon * scale ≤ worst + ∑ choice ∈ choices, gain choice * picked choice := by
  have hsum : ∑ choice ∈ choices, gain choice / scale * picked choice =
      (∑ choice ∈ choices, gain choice * picked choice) / scale := by
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [hsum, sub_le_iff_le_add, ← add_div, le_div_iff₀ hscale, add_comm]

/-! ## A row that moves -/

/-- A row whose coefficients are each within `bound` of the exact ones moves by at most the number of variables times
`bound`, at each point whose values are from `0` to `1`. -/
theorem row_close {ι : Type} (choices : Finset ι) (coefficient exact picked : ι → ℝ) (bound : ℝ)
    (hclose : ∀ choice ∈ choices, |coefficient choice - exact choice| ≤ bound)
    (hpicked : ∀ choice ∈ choices, 0 ≤ picked choice ∧ picked choice ≤ 1) :
    |∑ choice ∈ choices, coefficient choice * picked choice - ∑ choice ∈ choices, exact choice * picked choice| ≤
      choices.card * bound := by
  rw [← Finset.sum_sub_distrib]
  calc |∑ choice ∈ choices, (coefficient choice * picked choice - exact choice * picked choice)|
      ≤ ∑ choice ∈ choices, |coefficient choice * picked choice - exact choice * picked choice| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _choice ∈ choices, bound := Finset.sum_le_sum fun choice hchoice => by
        obtain ⟨hlow, hhigh⟩ := hpicked choice hchoice
        have hbound := hclose choice hchoice
        rw [← sub_mul, abs_mul, abs_of_nonneg hlow]
        calc |coefficient choice - exact choice| * picked choice ≤ bound * 1 :=
              mul_le_mul hbound hhigh hlow ((abs_nonneg _).trans hbound)
          _ = bound := mul_one _
    _ = choices.card * bound := by rw [Finset.sum_const, nsmul_eq_mul]

/-! ## One coefficient in floating point -/

/-- The real value of a coefficient of the Rust code: the quotient rounded once, or zero below `noise`. -/
def coefficientValue (gain scale noise : ℝ) : ℝ :=
  if noise ≤ |LocalExplanations.RoundedRun.round (gain / scale)| then LocalExplanations.RoundedRun.round
      (gain / scale) else 0

/-- The hypotheses of the division of a gain by its scale: a scale that is not zero, and a quotient that is zero or at
least the smallest subnormal number, and at most `2 ^ 1000` in size. -/
structure QuotientFits (gain scale : ℝ) : Prop where
  scale_ne : scale ≠ 0
  small : gain = 0 ∨ binary64.minSubnormal ≤ |gain / scale|
  large : |gain / scale| ≤ 2 ^ 1000

theorem agrees_quotient {gainFloat scaleFloat : Float} {gain scale : ℝ} (hgain : floatValue gainFloat = some gain)
    (hscale : floatValue scaleFloat = some scale) (hfits : QuotientFits gain scale) :
    Agrees (gainFloat / scaleFloat) (mk (LocalExplanations.RoundedRun.round (gain / scale))) :=
  div_value hgain hscale hfits.scale_ne hfits.small (abs_lt_overflow_of_le (hfits.large.trans (pow_le_pow_right₀
      (by norm_num) (by norm_num))))

/-- A coefficient of the Rust code has the value `coefficientValue`. -/
theorem coefficient_value {gainFloat scaleFloat noiseFloat : Float} {gain scale noise : ℝ}
    (hgain : floatValue gainFloat = some gain) (hscale : floatValue scaleFloat = some scale)
    (hnoise : floatValue noiseFloat = some noise) (hfits : QuotientFits gain scale) :
    floatValue (scaledCoefficient FeatureValues.zero gainFloat scaleFloat noiseFloat) =
      some (coefficientValue gain scale noise) := by
  have hquotient := agrees_quotient hgain hscale hfits
  have hnoise' : Agrees noiseFloat (mk noise) := hnoise
  have hsize := agrees_magnitude hquotient
  have hiff := le_iff_of_agrees hnoise' hsize
  have hvalue := magnitude_val (fixed_of_agrees hquotient)
  simp only [val_mk] at hvalue
  unfold scaledCoefficient coefficientValue
  by_cases hkeep : noise ≤ |LocalExplanations.RoundedRun.round (gain / scale)|
  · have hfloat : noiseFloat ≤ magnitude floatZero (gainFloat / scaleFloat) := by
      rw [hiff, le_iff, hvalue]
      exact hkeep
    simp only [hkeep, hfloat, ↓reduceIte]
    exact hquotient
  · have hfloat : ¬noiseFloat ≤ magnitude floatZero (gainFloat / scaleFloat) := by
      rw [hiff, le_iff, hvalue]
      exact hkeep
    simp only [hkeep, hfloat, ↓reduceIte]
    exact agrees_zero

/-- A coefficient is within `noise + u |g / s| + η / 2` of the exact quotient. -/
theorem coefficient_error (gain scale noise : ℝ) (hnoise : 0 ≤ noise) :
    |coefficientValue gain scale noise - gain / scale| ≤
      noise + binary64.unitRoundoff * |gain / scale| + binary64.minSubnormal / 2 := by
  have herror := round_error (gain / scale)
  unfold coefficientValue
  split_ifs with hkeep
  · linarith
  · have hdrop : |LocalExplanations.RoundedRun.round (gain / scale)| < noise := lt_of_not_ge hkeep
    have htriangle : |gain / scale| ≤ |LocalExplanations.RoundedRun.round
        (gain / scale)| + |LocalExplanations.RoundedRun.round (gain / scale) - gain / scale| := by
      have := abs_sub_abs_le_abs_sub (gain / scale) (LocalExplanations.RoundedRun.round (gain / scale))
      rw [abs_sub_comm (gain / scale)] at this
      linarith
    rw [zero_sub, abs_neg]
    linarith

/-! ## The results of the Rust functions -/

theorem getElem!_map_range {β : Type} [Inhabited β] (count index : Nat) (entry : Nat → β) (hindex : index < count) :
    ((List.range count).map entry)[index]! = entry index := by
  rw [getElem!_pos _ _ (by simpa using hindex)]
  simp

/-- Each coefficient of the Rust function `scaled_rows` has the value `coefficientValue` of its gain and its scale. -/
theorem rust_scaled_rows_value (gains scales : Slice Float) (noise : Float) (gainValues scaleValues : List ℝ)
    (noiseValue : ℝ) (hscales : gains.length = 0 ∨ 0 < scales.length)
    (hgains : ∀ index < gains.length, floatValue gains.val[index]! = some gainValues[index]!)
    (hscale_values : ∀ margin < scales.length, floatValue scales.val[margin]! = some scaleValues[margin]!)
    (hnoise : floatValue noise = some noiseValue)
    (hfits : ∀ index < gains.length,
      QuotientFits gainValues[index]! scaleValues[index % scales.length]!) :
    scaled_rows gains scales noise ⦃ result => result.val.length = gains.length ∧
      ∀ index < gains.length, floatValue result.val[index]! =
        some (coefficientValue gainValues[index]! scaleValues[index % scales.length]! noiseValue) ⦄ := by
  apply WP.spec_mono (scaled_rows_spec gains scales noise hscales)
  intro result hresult
  refine ⟨by simp [hresult, scaledRows], fun index hindex => ?_⟩
  have hpositive : 0 < scales.length := by
    rcases hscales with hzero | hpositive
    · omega
    · exact hpositive
  rw [hresult, scaledRows, getElem!_map_range _ _ _ hindex]
  exact coefficient_value (hgains index hindex) (hscale_values _ (Nat.mod_lt _ hpositive)) hnoise
    (hfits index hindex)

/-- Each need of the Rust function `scaled_needs` is `epsilon` minus the scaled worst case, each step rounded once,
when the difference does not overflow. -/
theorem rust_scaled_needs_value (worst scales : Slice Float) (epsilon : Float) (worstValues scaleValues : List ℝ)
    (epsilonValue : ℝ) (hscales : worst.length ≤ scales.length)
    (hworst : ∀ margin < worst.length, floatValue worst.val[margin]! = some worstValues[margin]!)
    (hscale_values : ∀ margin < worst.length, floatValue scales.val[margin]! = some scaleValues[margin]!)
    (hepsilon : floatValue epsilon = some epsilonValue)
    (hfits : ∀ margin < worst.length, QuotientFits worstValues[margin]! scaleValues[margin]!)
    (hover : ∀ margin < worst.length,
      |epsilonValue - LocalExplanations.RoundedRun.round
          (worstValues[margin]! / scaleValues[margin]!)| < binary64.overflowThreshold) :
    scaled_needs worst scales epsilon ⦃ result => result.val.length = worst.length ∧
      ∀ margin < worst.length, floatValue result.val[margin]! =
        some (LocalExplanations.RoundedRun.round (epsilonValue - LocalExplanations.RoundedRun.round
            (worstValues[margin]! / scaleValues[margin]!))) ⦄ := by
  apply WP.spec_mono (scaled_needs_spec worst scales epsilon hscales)
  intro result hresult
  refine ⟨by simp [hresult, scaledNeeds], fun margin hmargin => ?_⟩
  rw [hresult, scaledNeeds, getElem!_map_range _ _ _ hmargin]
  have hquotient := agrees_quotient (hworst margin hmargin) (hscale_values margin hmargin) (hfits margin hmargin)
  have hepsilon' : Agrees epsilon (mk epsilonValue) := hepsilon
  exact agrees_sub hepsilon' hquotient (hover margin hmargin)

/-- The Rust function `picked` returns the positions whose real value is above the real threshold. -/
theorem rust_picked_eq (values : Slice Float) (threshold : Float) (realValues : List ℝ) (thresholdValue : ℝ)
    (hvalues : ∀ index < values.length, floatValue values.val[index]! = some realValues[index]!)
    (hthreshold : floatValue threshold = some thresholdValue) :
    ebaml_kernels.picked values threshold ⦃ result => result.val.map (·.val) =
      (List.range values.length).filter fun index => !decide (realValues[index]! ≤ thresholdValue) ⦄ := by
  apply WP.spec_mono (picked_spec values threshold)
  intro result hresult
  rw [hresult, EBaMlKernels.MipEncoding.picked]
  apply List.filter_congr
  intro index hindex
  have hlt : index < values.length := by simpa using hindex
  have hiff := float_le_iff (hvalues index hlt) hthreshold
  simp only [hiff]

end EBaMlProofs.Kernels.MipEncodingError
