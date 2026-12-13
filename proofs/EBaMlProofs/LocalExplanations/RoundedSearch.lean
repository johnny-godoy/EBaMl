import EBaMlProofs.LocalExplanations.RoundedErrors
import EBaMlProofs.LocalExplanations.RoundedOrder

/-!
# The errors of the threshold search on rounded real numbers

This file follows `EBaMlKernels.ThresholdSearch.thresholdSearch` at `Rounded`, for inputs that `Valid` describes, and
bounds its errors in units of `errorUnit` of a size that covers the run:

* `value_error`: each value of a feature is within five units of the exact value with the exact lowest score, and
  within five units of the exact value with the robust score of the bin that the search chose.
* `base_error` and `threshold_error`: the base and the threshold are within `3 n + 2` units of their exact values, if
  the offset is within one unit of the exact offset (`offset_close_of_round`).

The bounds hold for each size `bound` that covers the run (`Covers`), and the unit is `errorUnit bound`. The largest
size of the search covers the run (`covers_largest`), so its unit is `Inputs.unit`.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedSearch

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedLowest
open EBaMlProofs.LocalExplanations.RoundedValues EBaMlProofs.LocalExplanations.RoundedErrors Rounded

/-- The sums of two functions over a list differ by at most the length times the largest difference. -/
theorem list_sum_sub_le {β : Type} (items : List β) (first second : β → ℝ) {bound : ℝ}
    (hbound : ∀ item ∈ items, |first item - second item| ≤ bound) :
    |(items.map first).sum - (items.map second).sum| ≤ items.length * bound := by
  induction items with
  | nil => simp
  | cons item rest ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_succ]
    have hitem := abs_le.1 (hbound item List.mem_cons_self)
    have hrest := abs_le.1 (ih fun other hother => hbound other (List.mem_cons_of_mem _ hother))
    rw [abs_le]
    constructor <;> linarith [hitem.1, hitem.2, hrest.1, hrest.2]

/-- The inputs of the threshold search at `Rounded`. -/
structure Inputs where
  scores : List Rounded
  deviations : List Rounded
  allowed : List Bool
  starts : List Nat
  instanceBins : List Nat
  featureCount : Nat
  sign : Rounded
  deviationWeight : Rounded
  offset : Rounded
  towardsOutcome : Bool

namespace Inputs

variable (input : Inputs)

/-- The values of the features. -/
abbrev features : Values Rounded :=
  featureValues zero input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
      input.starts
    input.instanceBins input.featureCount

/-- The signed offset `sign * offset`. -/
abbrev signedOffset : Rounded := input.sign * input.offset

/-- The base of the threshold: the signed offset plus the sum of the features. -/
abbrev base : Rounded := input.signedOffset + input.features.total

/-- The threshold of the search. -/
abbrev threshold : Rounded := if input.towardsOutcome then zero - input.base else input.base

/-- The order of the features. -/
abbrev order : List Nat := sortByValue input.features.values input.featureCount

/-- The partial sums of the order. -/
abbrev sums : Sums Rounded := prefixSums zero input.features.values input.order

/-- The largest size of a value of the run. -/
abbrev largest : Rounded :=
  widen zero (widen zero (widen zero input.features.largest input.sums.largest) input.signedOffset) input.base

/-- The error unit of the run. -/
abbrev unit : ℝ := errorUnit input.largest.val

/-- The lowest search of the feature `feature`. -/
abbrev lowest (feature : Nat) : Lowest Rounded :=
  lowestOf input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
      input.starts feature

/-- The anchor of the feature `feature`. -/
abbrev anchor (feature : Nat) : Rounded :=
  anchorOf input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.starts
      input.instanceBins feature

/-- The exact anchor of the feature `feature`: the exact guaranteed score of K4, or the signed score of K3, at the bin
of the instance. -/
def exactAnchor (feature : Nat) : ℝ :=
  let bin := instanceOf input.starts input.instanceBins feature
  if input.towardsOutcome then
    exactRobust input.sign.val input.deviationWeight.val true input.scores[bin]!.val input.deviations[bin]!.val
  else input.sign.val * input.scores[bin]!.val

/-- The exact robust score of the bin `bin`. -/
def exactAt (bin : Nat) : ℝ :=
  exactRobust input.sign.val input.deviationWeight.val input.towardsOutcome input.scores[bin]!.val
      input.deviations[bin]!.val

/-- The exact term of the feature `feature` in the sum of the threshold. -/
def exactSummand (lowestScore : Nat → ℝ) (feature : Nat) : ℝ :=
  if input.towardsOutcome then lowestScore feature else input.exactAnchor feature

/-- The exact threshold for the exact offset `exactOffset`: the margin of K3, or `0 - worst` of K4. The offset of the
inputs is a rounded value near `exactOffset`, for example the rounded difference of an intercept and a threshold. -/
def exactThreshold (exactOffset : ℝ) (lowestScore : Nat → ℝ) : ℝ :=
  let base := input.sign.val * exactOffset +
    ((List.range input.featureCount).map (input.exactSummand lowestScore)).sum
  if input.towardsOutcome then -base else base

/-- The inputs of the search are proper: the sign is `1` or `-1`, the scores and the offset are rounded values, and
each bin of the instance is a bin of its feature. -/
structure Proper : Prop where
  sign : input.sign.val = 1 ∨ input.sign.val = -1
  scores : ∀ bin : Nat, Fixed input.scores[bin]!
  offset : Fixed input.offset
  instance_lt : ∀ feature < input.featureCount,
    input.starts[feature]! ≤ instanceOf input.starts input.instanceBins feature ∧
      instanceOf input.starts input.instanceBins feature < input.starts[feature + 1]!

/-- The inputs of the search are valid: they are proper, and the run does not overflow. -/
structure Valid : Prop extends Proper input where
  largest : input.largest.val ≤ 2 ^ 1000

/-- The size `bound` covers the largest size of the values of the features, the size of the signed offset and the
size of the base, and it is at most `2 ^ 1000`. The largest size of the search covers them (`covers_largest`). So
does the largest size of the gain table of kernel K6, which runs the same steps without the order and the sums. -/
structure Covers (bound : ℝ) : Prop where
  features_le : input.features.largest.val ≤ bound
  signedOffset_le : (magnitude zero input.signedOffset).val ≤ bound
  base_le : (magnitude zero input.base).val ≤ bound
  small : bound ≤ 2 ^ 1000

/-- `lowestScore` gives the exact lowest robust score of each feature. -/
def ExactLowest (lowestScore : Nat → ℝ) : Prop :=
  ∀ feature < input.featureCount,
    IsExactLowest input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
      input.starts[feature]! input.starts[feature + 1]! (lowestScore feature)

/-! ## The bounds of the run -/

theorem features_le : input.features.largest.val ≤ input.largest.val :=
  ((le_widen _ _).trans (le_widen _ _)).trans (le_widen _ _)

theorem features_nonneg : 0 ≤ input.features.largest.val :=
  values_mono input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
      input.starts
    input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩

theorem largest_nonneg : 0 ≤ input.largest.val := input.features_nonneg.trans input.features_le

theorem sums_le : input.sums.largest.val ≤ input.largest.val := by
  have hnonneg : 0 ≤ input.sums.largest.val := sums_mono input.features.values input.order ⟨[zero], zero, zero⟩
  exact ((nonneg_le_widen _ hnonneg).trans (le_widen _ _)).trans (le_widen _ _)

theorem signedOffset_val (hproper : input.Proper) :
    input.signedOffset.val = input.sign.val * input.offset.val :=
  signed_val hproper.sign hproper.offset

theorem covers_largest (hvalid : input.Valid) : input.Covers input.largest.val where
  features_le := input.features_le
  signedOffset_le := (magnitude_le_widen _ _).trans (le_widen _ _)
  base_le := magnitude_le_widen _ _
  small := hvalid.largest

variable {input} {bound : ℝ}

theorem Covers.nonneg (hcovers : input.Covers bound) : 0 ≤ bound :=
  input.features_nonneg.trans hcovers.features_le

theorem Covers.signedOffset_abs_le (hproper : input.Proper) (hcovers : input.Covers bound) :
    |input.signedOffset.val| ≤ bound := by
  have hfixed : Fixed input.signedOffset := by
    unfold Fixed
    rw [input.signedOffset_val hproper]
    have hoffset := hproper.offset
    unfold Fixed at hoffset
    rcases hproper.sign with hsign | hsign <;> rw [hsign]
    · simpa using hoffset
    · simp only [neg_one_mul]
      rw [round_neg, hoffset]
  rw [← magnitude_val hfixed]
  exact hcovers.signedOffset_le

theorem Covers.base_bounds (hcovers : input.Covers bound) : Fixed input.base ∧ |input.base.val| ≤ bound :=
  bounded_of_magnitude_le (value := input.signedOffset.val + input.features.total.val) hcovers.base_le hcovers.small

variable (input)

theorem base_bounds (hvalid : input.Valid) : Fixed input.base ∧ |input.base.val| ≤ input.largest.val :=
  (input.covers_largest hvalid).base_bounds

/-- The bounds of each feature and of the partial totals. -/
theorem feature_bounds (hcovers : input.Covers bound) :
    (∀ feature < input.featureCount,
      FeatureBounds input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
          input.starts
        input.instanceBins feature input.features.largest.val) ∧
      ∀ count ≤ input.featureCount,
        |(partialAt zero ((List.range input.featureCount).map
            (summandOf input.sign input.deviationWeight input.towardsOutcome
          input.scores input.deviations input.allowed input.starts input.instanceBins)) count).val| ≤
          input.features.largest.val := by
  have hbounds := values_bounds input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations
      input.allowed
    input.starts input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩ (by simp)
    (hcovers.features_le.trans hcovers.small)
  refine ⟨fun feature hfeature => hbounds.1 feature (List.mem_range.2 hfeature), fun count hcount => ?_⟩
  exact hbounds.2 count (by simpa using hcount)

theorem values_get {feature : Nat} (hfeature : feature < input.featureCount) :
    input.features.values[feature]! =
      valueOf input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
          input.starts
        input.instanceBins feature := by
  have hvalues :=
      (values_eq input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
    input.starts input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩).1
  rw [show input.features.values = _ from hvalues]
  simp [hfeature]

theorem values_length : input.features.values.length = input.featureCount := by
  have hvalues :=
      (values_eq input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
    input.starts input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩).1
  rw [show input.features.values = _ from hvalues]
  simp

/-! ## The errors of the values -/

/-- The search for the lowest bin of the feature `feature` chooses an allowed bin of the feature, whose score is within
two units of the exact lowest score and of the exact robust score of the bin. -/
theorem lowest_facts (hproper : input.Proper) (hcovers : input.Covers bound) {lowestScore : Nat → ℝ}
    (hlowest : input.ExactLowest lowestScore)
    {feature : Nat} (hfeature : feature < input.featureCount) :
    let chosen := (input.lowest feature).bin
    input.starts[feature]! ≤ chosen ∧ chosen < input.starts[feature + 1]! ∧ input.allowed[chosen]! = true ∧
      |(input.lowest feature).score.val - lowestScore feature| ≤ 2 * errorUnit bound ∧
      |(input.lowest feature).score.val - input.exactAt chosen| ≤ 2 * errorUnit bound :=
  lowest_error input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed _ _
      hproper.sign
    hproper.scores (hlowest feature hfeature)
    (((input.feature_bounds hcovers).1 feature hfeature).lowest.trans hcovers.features_le) hcovers.small

/-- The anchor of each feature is within two units of the exact anchor. -/
theorem anchor_error (hproper : input.Proper) (hcovers : input.Covers bound) {feature : Nat}
    (hfeature : feature < input.featureCount) :
    |(input.anchor feature).val - input.exactAnchor feature| ≤ 2 * errorUnit bound := by
  have hunit : 0 ≤ errorUnit bound := errorUnit_nonneg hcovers.nonneg
  have hbounds := (input.feature_bounds hcovers).1 feature hfeature
  unfold exactAnchor
  by_cases htowards : input.towardsOutcome = true
  · have hstart := hproper.instance_lt feature hfeature
    have hproducts := lowest_bounds input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations
        input.allowed
      (List.range' input.starts[feature]! (input.starts[feature + 1]! - input.starts[feature]!))
      ⟨input.starts[feature]!, zero, false, zero⟩ (hbounds.lowest.trans (hcovers.features_le.trans hcovers.small))
      _ (List.mem_range'_1.2 ⟨hstart.1, by omega⟩)
    have hproduct := (hproducts.1.2.trans hbounds.lowest).trans hcovers.features_le
    have hanchor := hbounds.anchor_le.trans hcovers.features_le
    simp only [anchorOf, htowards, ↓reduceIte] at hanchor
    simp only [Inputs.anchor, anchorOf, htowards, ↓reduceIte]
    exact robust_error true hproper.sign (hproper.scores _) hproduct hanchor
  · simp only [Inputs.anchor, anchorOf, htowards, Bool.false_eq_true, ↓reduceIte]
    rw [signed_val hproper.sign (hproper.scores _), sub_self, abs_zero]
    linarith

/-- The value of each feature is within five units of the exact value with the exact lowest score, and of the exact
value with the robust score of the chosen bin. -/
theorem value_error (hproper : input.Proper) (hcovers : input.Covers bound) {lowestScore : Nat → ℝ}
    (hlowest : input.ExactLowest lowestScore) {feature : Nat} (hfeature : feature < input.featureCount) :
    |input.features.values[feature]!.val - (input.exactAnchor feature - lowestScore feature)| ≤ 5 * errorUnit bound ∧
      |input.features.values[feature]!.val -
        (input.exactAnchor feature - input.exactAt (input.lowest feature).bin)| ≤ 5 * errorUnit bound := by
  obtain ⟨-, -, -, hlowest_error, hchosen_error⟩ := input.lowest_facts hproper hcovers hlowest hfeature
  have hanchor := input.anchor_error hproper hcovers hfeature
  have hvalue_le := ((input.feature_bounds hcovers).1 feature hfeature).value_le.trans hcovers.features_le
  rw [input.values_get hfeature]
  have hround := round_error_of_le (value := (input.anchor feature).val - (input.lowest feature).score.val) hvalue_le
  change |(input.anchor feature - (input.lowest feature).score).val| ≤ _ at hvalue_le
  simp only [valueOf, val_sub] at hround ⊢
  rw [abs_le] at hround hanchor hlowest_error hchosen_error
  unfold errorUnit at *
  constructor <;> rw [abs_le] <;> constructor <;>
    linarith [hround.1, hround.2, hanchor.1, hanchor.2, hlowest_error.1, hlowest_error.2, hchosen_error.1,
      hchosen_error.2]

/-! ## The error of the threshold -/

/-- The term of each feature in the sum of the threshold is within two units of its exact term. -/
theorem summand_error (hproper : input.Proper) (hcovers : input.Covers bound) {lowestScore : Nat → ℝ}
    (hlowest : input.ExactLowest lowestScore) {feature : Nat} (hfeature : feature < input.featureCount) :
    |(summandOf input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
        input.starts
      input.instanceBins feature).val - input.exactSummand lowestScore feature| ≤ 2 * errorUnit bound := by
  unfold exactSummand
  by_cases htowards : input.towardsOutcome = true
  · have hscore := (input.lowest_facts hproper hcovers hlowest hfeature).2.2.2.1
    simp only [Inputs.lowest, htowards] at hscore
    simpa only [summandOf, htowards, ↓reduceIte] using hscore
  · have hanchor := input.anchor_error hproper hcovers hfeature
    simp only [Inputs.anchor, htowards] at hanchor
    simpa only [summandOf, htowards, Bool.false_eq_true, ↓reduceIte] using hanchor

theorem total_eq :
    input.features.total =
      ((List.range input.featureCount).map (summandOf input.sign input.deviationWeight input.towardsOutcome input.scores
        input.deviations input.allowed input.starts input.instanceBins)).foldl (· + ·) zero :=
  (values_eq input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
      input.starts
    input.instanceBins (List.range input.featureCount) ⟨[], [], zero, zero⟩).2.2

/-- The offset of the inputs is within one unit of the exact offset that it rounds. -/
theorem offset_close_of_round (hproper : input.Proper) (hcovers : input.Covers bound) {exactOffset : ℝ}
    (hround : input.offset.val = RoundedRun.round exactOffset) :
    |input.offset.val - exactOffset| ≤ errorUnit bound := by
  have hle : |RoundedRun.round exactOffset| ≤ bound := by
    have hsigned := hcovers.signedOffset_abs_le hproper
    rw [input.signedOffset_val hproper, abs_mul, hround] at hsigned
    rcases hproper.sign with hsign | hsign <;> simpa [hsign] using hsigned
  rw [hround]
  exact round_error_of_le hle

/-- The exact base for the exact offset `exactOffset`: the margin of K3, or the worst case of K4. -/
def exactBase (exactOffset : ℝ) (lowestScore : Nat → ℝ) : ℝ :=
  input.sign.val * exactOffset + ((List.range input.featureCount).map (input.exactSummand lowestScore)).sum

/-- With `towardsOutcome = false`, the term of each feature is its anchor, which is within two units of its exact
term for any `lowestScore`. -/
theorem summand_error_of_anchor (hproper : input.Proper) (hcovers : input.Covers bound)
    (htowards : input.towardsOutcome = false) (lowestScore : Nat → ℝ) {feature : Nat}
    (hfeature : feature < input.featureCount) :
    |(summandOf input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
        input.starts
      input.instanceBins feature).val - input.exactSummand lowestScore feature| ≤ 2 * errorUnit bound := by
  have hanchor := input.anchor_error hproper hcovers hfeature
  simp only [Inputs.anchor, htowards] at hanchor
  simpa only [exactSummand, summandOf, htowards, Bool.false_eq_true, ↓reduceIte] using hanchor

/-- The base is within `3 n + 2` units of the exact base, if the offset is within one unit of the exact offset and
the term of each feature is within two units of its exact term. -/
theorem base_error_of_summands (hproper : input.Proper) (hcovers : input.Covers bound) {exactOffset : ℝ}
    (hoffset : |input.offset.val - exactOffset| ≤ errorUnit bound) {lowestScore : Nat → ℝ}
    (hsummand : ∀ feature < input.featureCount,
      |(summandOf input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
          input.starts
        input.instanceBins feature).val - input.exactSummand lowestScore feature| ≤ 2 * errorUnit bound) :
    |input.base.val - input.exactBase exactOffset lowestScore| ≤ (3 * input.featureCount + 2) * errorUnit bound := by
  set summands := (List.range input.featureCount).map (summandOf input.sign input.deviationWeight input.towardsOutcome
    input.scores input.deviations input.allowed input.starts input.instanceBins) with hsummands
  have hlength : summands.length = input.featureCount := by simp [hsummands]
  have hpartial := (input.feature_bounds hcovers).2
  have hsum := sum_error summands zero (largest := bound) fun count hcount _ =>
    (hpartial count (hlength ▸ hcount)).trans hcovers.features_le
  rw [hlength, ← input.total_eq] at hsum
  have hterms := list_sum_sub_le (List.range input.featureCount)
    (fun feature =>
        (summandOf input.sign input.deviationWeight input.towardsOutcome input.scores input.deviations input.allowed
      input.starts input.instanceBins feature).val) (input.exactSummand lowestScore)
    fun feature hfeature => hsummand feature (List.mem_range.1 hfeature)
  rw [List.length_range] at hterms
  rw [hsummands, List.map_map] at hsum
  have hround := round_error_of_le (value := input.signedOffset.val + input.features.total.val)
    hcovers.base_bounds.2
  have hbase_val : input.base.val = RoundedRun.round (input.signedOffset.val + input.features.total.val) := rfl
  rw [← hbase_val, input.signedOffset_val hproper] at hround
  simp only [Function.comp_def, val_mk, zero_add] at hsum
  have hsigned : |input.sign.val * input.offset.val - input.sign.val * exactOffset| ≤ errorUnit bound := by
    rw [← mul_sub, abs_mul]
    rcases hproper.sign with hsign | hsign <;> simpa [hsign] using hoffset
  unfold exactBase
  rw [abs_le] at hsum hterms hround hsigned ⊢
  unfold errorUnit at *
  constructor <;> nlinarith [hsum.1, hsum.2, hterms.1, hterms.2, hround.1, hround.2, hsigned.1, hsigned.2]

/-- The base is within `3 n + 2` units of the exact base, if the offset is within one unit of the exact offset. -/
theorem base_error (hproper : input.Proper) (hcovers : input.Covers bound) {exactOffset : ℝ}
    (hoffset : |input.offset.val - exactOffset| ≤ errorUnit bound) {lowestScore : Nat → ℝ}
    (hlowest : input.ExactLowest lowestScore) :
    |input.base.val - input.exactBase exactOffset lowestScore| ≤ (3 * input.featureCount + 2) * errorUnit bound :=
  input.base_error_of_summands hproper hcovers hoffset fun _ hfeature =>
    input.summand_error hproper hcovers hlowest hfeature

/-- The threshold is within `3 n + 2` units of the exact threshold, if the offset is within one unit of the exact
offset. -/
theorem threshold_error (hproper : input.Proper) (hcovers : input.Covers bound) {exactOffset : ℝ}
    (hoffset : |input.offset.val - exactOffset| ≤ errorUnit bound) {lowestScore : Nat → ℝ}
    (hlowest : input.ExactLowest lowestScore) :
    |input.threshold.val - input.exactThreshold exactOffset lowestScore| ≤
      (3 * input.featureCount + 2) * errorUnit bound := by
  have hgoal := input.base_error hproper hcovers hoffset hlowest
  have hthreshold : input.threshold.val = if input.towardsOutcome then -input.base.val else input.base.val := by
    unfold Inputs.threshold
    split
    · rw [val_sub, val_mk, zero_sub, round_neg, hcovers.base_bounds.1]
    · rfl
  rw [hthreshold]
  unfold exactThreshold
  unfold exactBase at hgoal
  split
  · rw [← abs_neg]
    convert hgoal using 2
    ring
  · exact hgoal

end Inputs

end EBaMlProofs.LocalExplanations.RoundedSearch
