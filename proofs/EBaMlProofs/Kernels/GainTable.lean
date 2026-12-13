import Mathlib
import EBaMlKernels.GainTable
import EBaMlProofs.Kernels.FeatureValues
import EBaMlProofs.LocalExplanations.FloatSearch

/-!
# The Rust kernel K6 and the errors of its gain table

`ebaml_kernels.gain_table` is the Aeneas translation of the Rust function `gain_table` of `rust/kernels`.

* `gain_table_spec`: if the bins of the features are in bounds, the Rust function does not fail, and it returns
  `gainTable` at `Float`.
* `rounded_table`: at `Rounded`, the gain table is the base and the values of the features of the threshold search of
  K4, and its largest size `tableLargest` covers the run (`RoundedSearch.Inputs.Covers`).
* `rust_gain_table_error`: if the inputs at `Float` agree with proper inputs at `Rounded`, each gain of the Rust
  function is within five units of the exact gain, and the worst case is within `3 n + 2` units of the exact worst case.
  The unit is `errorUnit` of the largest size that the Rust function returns, so the caller can compute it.

The exact gain of a feature is its exact guaranteed score at the bin of the instance minus its exact lowest guaranteed
score over the allowed bins, and the exact worst case is `sign * offset` plus the sum of the exact lowest scores. For
the model that the inputs describe, these are the gain `m.gain` and the worst case `m.worst ∅`
(`ThresholdModel.exact_value_eq`, `ThresholdModel.exact_threshold_eq`).
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.ThresholdSearch EBaMlKernels.GainTable
open EBaMlProofs.Kernels.FeatureValues
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedSearch
open EBaMlProofs.LocalExplanations.FloatLowest EBaMlProofs.LocalExplanations.FloatValues
open EBaMlProofs.LocalExplanations.FloatSearch
open EBaMlProofs.LocalExplanations FP.Native

namespace EBaMlProofs.Kernels.GainTable

open ebaml_kernels

/-- The Rust kernel K6 refines the Lean kernel K6. If the bins of the features are in bounds, the Rust function
`gain_table` does not fail, and it returns the worst case, the gains and the largest size of `gainTable` at `Float`. -/
theorem gain_table_spec (scores deviations : Slice Float) (allowed : Slice Bool) (starts instance_bins : Slice Usize)
    (feature_count : Usize) (sign deviationWeight offset : Float)
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count) :
    gain_table scores deviations allowed starts instance_bins feature_count sign deviationWeight offset ⦃ result =>
      let table := gainTable FeatureValues.zero scores.val deviations.val allowed.val (starts.val.map (·.val))
        (instance_bins.val.map (·.val)) feature_count.val sign deviationWeight offset
      result.worst = table.worst ∧ result.gains.val = table.gains ∧ result.largest = table.largest ⦄ := by
  unfold gain_table
  step as ⟨features, hvalues, _hbins, htotal, hlargest⟩
  step as ⟨first, hfirst⟩
  step as ⟨largest, hlargest'⟩
  simp only [gainTable, hvalues, htotal, hlargest, hfirst, hlargest', float_mul_eq, float_add_eq, and_self]

/-! ## The gain table at `Rounded` -/

noncomputable section

namespace AtRounded

variable (input : Inputs)

/-- The gain table of the inputs at `Rounded`. -/
abbrev table : Table RoundedRun.Rounded :=
  gainTable RoundedRun.zero input.scores input.deviations input.allowed input.starts input.instanceBins
      input.featureCount
    input.sign input.deviationWeight input.offset

/-- The largest size of a value of the gain table at `Rounded`. -/
abbrev tableLargest : RoundedRun.Rounded :=
  widen RoundedRun.zero (widen RoundedRun.zero input.features.largest input.signedOffset) input.base

variable {input}

/-- With `towardsOutcome = true`, the gain table at `Rounded` is the base and the values of the features of the
threshold search, and its largest size is `tableLargest`. -/
theorem rounded_table (htowards : input.towardsOutcome = true) :
    table input = ⟨input.base, input.features.values, tableLargest input⟩ := by
  simp only [table, tableLargest, gainTable, Inputs.base, Inputs.signedOffset, Inputs.features, htowards]

/-- The largest size of the gain table covers the run, if it is at most `2 ^ 1000`. -/
theorem covers_table (hsmall : (tableLargest input).val ≤ 2 ^ 1000) : input.Covers (tableLargest input).val where
  features_le := (le_widen _ _).trans (le_widen _ _)
  signedOffset_le := (magnitude_le_widen _ _).trans (le_widen _ _)
  base_le := magnitude_le_widen _ _
  small := hsmall

end AtRounded

end

/-! ## The Rust kernel K6 against the exact numbers -/

open AtRounded

variable (scores deviations : Slice Float) (allowed : Slice Bool) (starts instance_bins : Slice Usize)
  (feature_count : Usize) (sign deviationWeight offset : Float) {input : Inputs} {exactOffset : ℝ}
      {lowestScore : Nat → ℝ}

/-- The inputs at `Rounded` have the bins, the flags and the count of the call, and they ask for the guaranteed
scores. -/
structure SameShape (input : Inputs) : Prop where
  allowed : input.allowed = allowed.val
  starts : input.starts = starts.val.map (·.val)
  instance_bins : input.instanceBins = instance_bins.val.map (·.val)
  feature_count : input.featureCount = feature_count.val
  towards_outcome : input.towardsOutcome = true

/-- The error bound of the Rust kernel K6. Let the bins be in bounds, the inputs at `Float` agree with proper inputs
at `Rounded` of the same shape, the run at `Rounded` stay at most `2 ^ 1000` in size, the offset be the rounded value of
`exactOffset`, and `lowestScore` give the exact lowest score of each feature. Then the largest size that the Rust
function returns is the largest size `L` of the run at `Rounded`, each gain is within `5` units of the exact gain, and
the worst case is within `3 n + 2` units of the exact worst case, where a unit is `errorUnit L`. -/
theorem rust_gain_table_error
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count)
    (hshape : SameShape allowed starts instance_bins feature_count input) (hproper : input.Proper)
    (hmatch : ValuesMatch ⟨scores.val, deviations.val, sign, deviationWeight, offset, floatZero, floatZero⟩ input)
    (hsmall : (tableLargest input).val ≤ 2 ^ 1000) (hoffset : input.offset.val = RoundedRun.round exactOffset)
    (hlowest : input.ExactLowest lowestScore) :
    gain_table scores deviations allowed starts instance_bins feature_count sign deviationWeight offset ⦃ result =>
      floatValue result.largest = some (tableLargest input).val ∧
        (∃ worst, floatValue result.worst = some worst ∧
          |worst - input.exactBase exactOffset lowestScore| ≤
            (3 * feature_count.val + 2) * errorUnit (tableLargest input).val) ∧
        result.gains.length = feature_count.val ∧
        ∀ feature < feature_count.val, ∃ gain, floatValue result.gains.val[feature]! = some gain ∧
          |gain - (input.exactAnchor feature - lowestScore feature)| ≤ 5 * errorUnit (tableLargest input).val ⦄ :=
  WP.spec_mono (gain_table_spec scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
      hbounds)
    fun result hresult => by
    obtain ⟨hworst, hgains, hlargest⟩ := hresult
    have hcovers := covers_table hsmall
    have hfeatures := agrees_features_of hcovers hmatch
    have hbase := agrees_base_of hcovers hmatch
    have hsigned := agrees_signed hmatch.inputs_agree.sign_agrees hmatch.offset_agrees hmatch.inputs_agree.sign_unit
    rw [← hshape.allowed, ← hshape.starts, ← hshape.instance_bins, ← hshape.feature_count] at hworst hgains hlargest
    have hfloat_values : (floatFeatures ⟨scores.val, deviations.val, sign, deviationWeight, offset, floatZero,
        floatZero⟩ input) =
        featureValues floatZero sign deviationWeight true scores.val deviations.val input.allowed input.starts
            input.instanceBins
          input.featureCount := by
      simp only [floatFeatures, hshape.towards_outcome]
    rw [← hshape.feature_count]
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hlargest]
      simp only [gainTable]
      rw [← hfloat_values]
      exact agrees_widen (agrees_widen hfeatures.largest hsigned) hbase
    · refine ⟨input.base.val, ?_, ?_⟩
      · rw [hworst]
        simp only [gainTable]
        rw [← hfloat_values]
        exact hbase
      · exact input.base_error hproper hcovers (input.offset_close_of_round hproper hcovers hoffset) hlowest
    · rw [alloc.vec.Vec.length, hgains]
      simp only [gainTable]
      rw [← hfloat_values, hfeatures.values.length, input.values_length]
    · intro feature hfeature
      refine ⟨input.features.values[feature]!.val, ?_, ?_⟩
      · rw [hgains]
        simp only [gainTable]
        rw [← hfloat_values]
        exact hfeatures.values.get feature (by rw [hfeatures.values.length, input.values_length]; exact hfeature)
      · exact (input.value_error hproper hcovers hlowest hfeature).1

end EBaMlProofs.Kernels.GainTable
