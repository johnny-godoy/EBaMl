import Mathlib
import EBaMlProofs.Kernels.Alternatives
import EBaMlProofs.LocalExplanations.FloatSearch

/-!
# The errors of the alternatives of a counterfactual

Kernel K6 of a counterfactual (`EBaMlKernels.Alternatives.alternativeGains`) runs at `Float` in the Rust function
`alternative_gains`. This file compares the run at `Float` with the run at `Rounded` (`RoundedRun`) and with the
exact run at `ℝ`, on the same inputs.

* `gains_match`: the gains of the three runs come in one order. Each gain at `Float` agrees with the gain at
  `Rounded`, and each gain at `Rounded` is within three units of the exact gain: two units for the robust score
  (`robust_error`) and one for the subtraction. The anchor `sign * score` is exact.
* `rust_alternatives_error`: if the inputs at `Float` agree with proper inputs at `Rounded`, each gain of the Rust
  function is within three units of the exact gain, and the worst case is within `3 n + 2` units of the exact worst
  case `± (sign * offset + Σ sign * score)`. The unit is `errorUnit` of the largest size that the Rust function
  returns.

The exact gains are the gains of `alternativeGains` at `ℝ`, on the real values of the inputs. A rounded number is a
real number (`Rounded := ℝ`), so the lists of the inputs at `Rounded` are the lists at `ℝ`.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch EBaMlKernels.Alternatives
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedLowest
open EBaMlProofs.LocalExplanations.RoundedErrors EBaMlProofs.LocalExplanations.RoundedValues
open EBaMlProofs.LocalExplanations.RoundedSearch EBaMlProofs.LocalExplanations.FloatLowest
open EBaMlProofs.LocalExplanations.FloatValues EBaMlProofs.LocalExplanations.FloatSearch
open EBaMlProofs.LocalExplanations FP.Native Rounded

namespace EBaMlProofs.Kernels.AlternativesError

noncomputable section

/-! ## Lists of gains that are close -/

/-- Two lists of gains have one length, and each gain at `Rounded` is within three units of `largest` of the exact
gain. -/
structure ListClose (largest : ℝ) (values : List Rounded) (exact : List ℝ) : Prop where
  length : values.length = exact.length
  get : ∀ index < values.length, |values[index]!.val - exact[index]!| ≤ 3 * errorUnit largest

theorem listClose_append {largest : ℝ} {values : List Rounded} {exact : List ℝ}
    (hlists : ListClose largest values exact) {value : Rounded} {exactValue : ℝ}
    (hvalue : |value.val - exactValue| ≤ 3 * errorUnit largest) :
    ListClose largest (values ++ [value]) (exact ++ [exactValue]) := by
  refine ⟨by simp [hlists.length], fun index hindex => ?_⟩
  simp only [List.length_append, List.length_singleton] at hindex
  rcases Nat.lt_or_ge index values.length with hlt | hge
  · have hlt' : index < exact.length := hlists.length ▸ hlt
    have hentry := hlists.get index hlt
    rw [getElem!_pos values index hlt, getElem!_pos exact index hlt'] at hentry
    rw [getElem!_pos (values ++ [value]) index (by simp; omega), getElem!_pos (exact ++ [exactValue]) index
      (by simp; omega), List.getElem_append_left hlt, List.getElem_append_left hlt']
    exact hentry
  · have hindex_eq : index = values.length := by omega
    subst hindex_eq
    rw [getElem!_pos (values ++ [value]) values.length (by simp),
      getElem!_pos (exact ++ [exactValue]) values.length (by simp [hlists.length])]
    simpa [hlists.length] using hvalue

/-! ## One bin -/

/-- Three states of the alternatives match: the gains at `Float` agree with the gains at `Rounded`, which are close to
the exact gains, and the largest sizes at `Float` and at `Rounded` agree. -/
structure GainsMatch (largest : ℝ) (floatState : Gains Float) (state : Gains Rounded) (exactState : Gains ℝ) :
    Prop where
  agrees : ListAgrees floatState.gains state.gains
  close : ListClose largest state.gains exactState.gains
  largest_agrees : Agrees floatState.largest state.largest

variable (sign deviationWeight : Rounded) (towards : Bool) (scores deviations : List Rounded) (allowed : List Bool)
  (instanceBin : Nat) (anchor : Rounded)

theorem roundedStep_largest (state : Gains Rounded) (bin : Nat) :
    state.largest.val ≤
      (gainStep zero sign deviationWeight towards scores deviations allowed instanceBin anchor state bin).largest.val :=
          by
  unfold gainStep
  split_ifs <;> first
    | exact le_of_eq rfl
    | exact ((le_widen _ _).trans (le_widen _ _)).trans (le_widen _ _)

theorem roundedGains_largest (bins : List Nat) (state : Gains Rounded) :
    state.largest.val ≤
      (bins.foldl (gainStep zero sign deviationWeight towards scores deviations allowed instanceBin anchor)
          state).largest.val := by
  induction bins generalizing state with
  | nil => exact le_of_eq rfl
  | cons bin rest ih =>
    rw [List.foldl_cons]
    exact (roundedStep_largest sign deviationWeight towards scores deviations allowed instanceBin anchor state
        bin).trans (ih _)

variable {floatSign floatDeviationWeight : Float} {floatScores floatDeviations : List Float} {floatAnchor : Float}

/-- One step keeps three states matched, if the largest size at `Rounded` after the step is at most `largest ≤
2 ^ 1000`. The exact step reads the real values of the inputs at `Rounded`, with the same anchor. -/
theorem match_step {largest : ℝ} (hsmall : largest ≤ 2 ^ 1000)
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    (hanchor : Agrees floatAnchor anchor) {floatState : Gains Float} {state : Gains Rounded}
    {exactState : Gains ℝ} (hmatch : GainsMatch largest floatState state exactState) {bin : Nat}
    (hscores : bin < floatScores.length) (hdeviations : bin < floatDeviations.length)
    (hle : (gainStep zero sign deviationWeight towards scores deviations allowed instanceBin anchor state
        bin).largest.val ≤
      largest) :
    GainsMatch largest
      (gainStep floatZero floatSign floatDeviationWeight towards floatScores floatDeviations allowed instanceBin
          floatAnchor
        floatState bin)
      (gainStep zero sign deviationWeight towards scores deviations allowed instanceBin anchor state bin)
      (gainStep (0 : ℝ) sign.val deviationWeight.val towards (scores : List ℝ) (deviations : List ℝ) allowed instanceBin
        anchor.val exactState bin) := by
  unfold gainStep at hle ⊢
  by_cases hallowed : allowed[bin]! = true
  swap
  · simpa only [hallowed, Bool.false_eq_true, ↓reduceIte] using hmatch
  by_cases hother : bin ≠ instanceBin
  swap
  · simpa only [hallowed, hother, ↓reduceIte] using hmatch
  simp only [hallowed, hother, ↓reduceIte, ne_eq, not_false_eq_true] at hle ⊢
  have hscore_agrees := hinputs.scores_agree.get bin hscores
  have hdeviation_agrees := hinputs.deviations_agree.get bin hdeviations
  have hscore := fixed_of_agrees hscore_agrees
  -- the sizes of the product, the robust score and the gain are at most the largest size after the step
  set robust := robustScore sign deviationWeight towards scores[bin]! deviations[bin]! with hrobust_def
  set gain := (if towards = true then robust - anchor else anchor - robust) with hgain_def
  have hgain_magnitude := (magnitude_le_widen _ gain).trans hle
  have hrobust_magnitude := ((magnitude_le_widen _ robust).trans (le_widen _ _)).trans hle
  have hproduct_magnitude :=
    (((magnitude_le_widen _ (deviationWeight * deviations[bin]!)).trans (le_widen _ _)).trans (le_widen _ _)).trans hle
  have hproduct : |(deviationWeight * deviations[bin]!).val| ≤ largest :=
    (bounded_of_magnitude_le (value := deviationWeight.val * deviations[bin]!.val) hproduct_magnitude hsmall).2
  rw [hrobust_def, robustScore_eq_round] at hrobust_magnitude
  have hrobust : |robust.val| ≤ largest := by
    rw [hrobust_def, robustScore_eq_round]
    exact (bounded_of_magnitude_le hrobust_magnitude hsmall).2
  have hgain_round : gain = mk (RoundedRun.round (if towards = true then robust.val - anchor.val
      else anchor.val - robust.val)) := by
    rw [hgain_def]
    cases towards <;> rfl
  rw [hgain_round] at hgain_magnitude
  have hgain := (bounded_of_magnitude_le hgain_magnitude hsmall).2
  have hpow : largest ≤ 2 ^ 1000 := hsmall
  -- the numbers at `Float` agree with the numbers at `Rounded`
  have hproduct_agrees := agrees_mul_of_le hinputs.deviationWeight_agrees hdeviation_agrees (hproduct.trans hpow)
  have hrobust_agrees := agrees_robustScore towards hinputs.sign_agrees hinputs.deviationWeight_agrees hscore_agrees
    hdeviation_agrees hinputs.sign_unit (hproduct.trans hpow) (hrobust.trans hpow)
  have hgain_agrees : Agrees
      (if towards = true then robustScore floatSign floatDeviationWeight towards floatScores[bin]! floatDeviations[bin]!
          - floatAnchor
        else floatAnchor - robustScore floatSign floatDeviationWeight towards floatScores[bin]! floatDeviations[bin]!)
            gain := by
    rw [hgain_def]
    have hover := abs_lt_overflow_of_round (hgain.trans hpow)
    cases towards <;> simp only [Bool.false_eq_true, ↓reduceIte] at hover ⊢
    · exact agrees_sub hanchor hrobust_agrees hover
    · exact agrees_sub hrobust_agrees hanchor hover
  -- the gain at `Rounded` is within three units of the exact gain
  have hrobust_error := robust_error towards hinputs.sign_unit hscore hproduct hrobust
  have hround := round_error_of_le hgain
  refine ⟨listAgrees_append hmatch.agrees hgain_agrees, listClose_append hmatch.close ?_,
    agrees_widen (agrees_widen (agrees_widen hmatch.largest_agrees hproduct_agrees) hrobust_agrees) hgain_agrees⟩
  rw [hgain_round, val_mk]
  change |_ - (if towards = true then
      exactRobust sign.val deviationWeight.val towards scores[bin]!.val deviations[bin]!.val - anchor.val
    else anchor.val - exactRobust sign.val deviationWeight.val towards scores[bin]!.val deviations[bin]!.val)| ≤ _
  rw [← hrobust_def] at hrobust_error
  rw [abs_le] at hrobust_error hround ⊢
  unfold errorUnit at *
  cases towards <;> simp only [Bool.false_eq_true, ↓reduceIte] at hround ⊢ <;>
    constructor <;> linarith [hrobust_error.1, hrobust_error.2, hround.1, hround.2]

/-- The bins of a list keep three states matched, if the largest size at `Rounded` at the end is at most `largest ≤
2 ^ 1000`. -/
theorem match_bins {largest : ℝ} (hsmall : largest ≤ 2 ^ 1000)
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    (hanchor : Agrees floatAnchor anchor) (bins : List Nat)
    (hbins : ∀ bin ∈ bins, bin < floatScores.length ∧ bin < floatDeviations.length) {floatState : Gains Float}
    {state : Gains Rounded} {exactState : Gains ℝ} (hmatch : GainsMatch largest floatState state exactState)
    (hle : (bins.foldl
        (gainStep zero sign deviationWeight towards scores deviations allowed instanceBin anchor) state).largest.val ≤
      largest) :
    GainsMatch largest
      (bins.foldl (gainStep floatZero floatSign floatDeviationWeight towards floatScores floatDeviations allowed
          instanceBin
        floatAnchor) floatState)
      (bins.foldl (gainStep zero sign deviationWeight towards scores deviations allowed instanceBin anchor) state)
      (bins.foldl (gainStep (0 : ℝ) sign.val deviationWeight.val towards (scores : List ℝ) (deviations : List ℝ) allowed
        instanceBin anchor.val) exactState) := by
  induction bins generalizing floatState state exactState with
  | nil => exact hmatch
  | cons bin rest ih =>
    simp only [List.foldl_cons] at hle ⊢
    have hbin := hbins bin (List.mem_cons_self ..)
    refine ih (fun other hother => hbins other (List.mem_cons_of_mem _ hother)) ?_ hle
    exact match_step sign deviationWeight towards scores deviations allowed instanceBin anchor hsmall hinputs hanchor
        hmatch
      hbin.1 hbin.2 ((roundedGains_largest sign deviationWeight towards scores deviations allowed instanceBin anchor
          rest _).trans
        hle)

variable (starts instanceBins : List Nat)

omit anchor instanceBin in
/-- The bins of one feature keep three states matched. The anchor at `Rounded` is the exact anchor, because the sign
is `1` or `-1` and the score is a rounded value. -/
theorem match_feature {largest : ℝ} (hsmall : largest ≤ 2 ^ 1000)
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations) {feature : Nat}
    (hrange : FeatureRange starts instanceBins floatScores.length floatDeviations.length feature)
    {floatState : Gains Float} {state : Gains Rounded} {exactState : Gains ℝ}
    (hmatch : GainsMatch largest floatState state exactState)
    (hle : (featureGains zero sign deviationWeight towards scores deviations allowed starts instanceBins state
        feature).largest.val ≤
      largest) :
    GainsMatch largest
      (featureGains floatZero floatSign floatDeviationWeight towards floatScores floatDeviations allowed starts
          instanceBins
        floatState feature)
      (featureGains zero sign deviationWeight towards scores deviations allowed starts instanceBins state feature)
      (featureGains (0 : ℝ) sign.val deviationWeight.val towards (scores : List ℝ) (deviations : List ℝ) allowed starts
        instanceBins exactState feature) := by
  have hinstance : starts[feature]! + instanceBins[feature]! < floatScores.length :=
    (hrange.instance_lt.trans_le hrange.scores)
  have hscore_agrees := hinputs.scores_agree.get _ hinstance
  unfold featureGains binGains at hle ⊢
  dsimp only at hle ⊢
  have hbins : ∀ bin ∈ List.range' starts[feature]! (starts[feature + 1]! - starts[feature]!),
      bin < floatScores.length ∧ bin < floatDeviations.length := by
    intro bin hbin
    have hlt := (List.mem_range'_1.1 hbin).2
    have hge := hrange.instance_ge
    have hinst := hrange.instance_lt
    simp only [instanceOf] at hge hinst
    exact ⟨by have := hrange.scores; omega, by have := hrange.deviations; omega⟩
  have hkey := match_bins sign deviationWeight towards scores deviations allowed _ _ hsmall hinputs
    (agrees_signed hinputs.sign_agrees hscore_agrees hinputs.sign_unit) _ hbins hmatch hle
  convert hkey using 4
  exact (signed_val hinputs.sign_unit (fixed_of_agrees hscore_agrees)).symm

omit anchor instanceBin in
theorem roundedFeature_largest (state : Gains Rounded) (feature : Nat) :
    state.largest.val ≤
      (featureGains zero sign deviationWeight towards scores deviations allowed starts instanceBins state
          feature).largest.val := by
  unfold featureGains binGains
  exact roundedGains_largest sign deviationWeight towards scores deviations allowed _ _ _ state

omit anchor instanceBin in
theorem roundedFeatures_largest (features : List Nat) (state : Gains Rounded) :
    state.largest.val ≤ (features.foldl (featureGains zero sign deviationWeight towards scores deviations allowed starts
      instanceBins) state).largest.val := by
  induction features generalizing state with
  | nil => exact le_of_eq rfl
  | cons feature rest ih =>
    rw [List.foldl_cons]
    exact (roundedFeature_largest sign deviationWeight towards scores deviations allowed starts instanceBins state
        feature).trans
      (ih _)

omit anchor instanceBin in
/-- The features of a list keep three states matched, if the largest size at `Rounded` at the end is at most
`largest ≤ 2 ^ 1000`. -/
theorem match_features {largest : ℝ} (hsmall : largest ≤ 2 ^ 1000)
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    (features : List Nat)
    (hranges : ∀ feature ∈ features,
      FeatureRange starts instanceBins floatScores.length floatDeviations.length feature)
    {floatState : Gains Float} {state : Gains Rounded} {exactState : Gains ℝ}
    (hmatch : GainsMatch largest floatState state exactState)
    (hle : (features.foldl
        (featureGains zero sign deviationWeight towards scores deviations allowed starts instanceBins)
      state).largest.val ≤ largest) :
    GainsMatch largest
      (features.foldl
          (featureGains floatZero floatSign floatDeviationWeight towards floatScores floatDeviations allowed starts
        instanceBins) floatState)
      (features.foldl
          (featureGains zero sign deviationWeight towards scores deviations allowed starts instanceBins) state)
      (features.foldl (featureGains (0 : ℝ) sign.val deviationWeight.val towards (scores : List ℝ)
          (deviations : List ℝ) allowed
        starts instanceBins) exactState) := by
  induction features generalizing floatState state exactState with
  | nil => exact hmatch
  | cons feature rest ih =>
    simp only [List.foldl_cons] at hle ⊢
    refine ih (fun other hother => hranges other (List.mem_cons_of_mem _ hother)) ?_ hle
    exact match_feature sign deviationWeight towards scores deviations allowed starts instanceBins hsmall hinputs
      (hranges feature (List.mem_cons_self ..)) hmatch
      ((roundedFeatures_largest sign deviationWeight towards scores deviations allowed starts instanceBins rest _).trans
          hle)


/-! ## The table -/

variable (floats : FloatInputs) (input : Inputs)

/-- The alternatives at `Float`. -/
abbrev floatTable : Table Float :=
  alternativeGains floatZero floats.scores floats.deviations input.allowed input.starts input.instanceBins
    input.featureCount floats.sign floats.deviationWeight floats.offset towards

/-- The alternatives at `Rounded`. -/
abbrev roundedTable : Table Rounded :=
  alternativeGains zero input.scores input.deviations input.allowed input.starts input.instanceBins input.featureCount
    input.sign input.deviationWeight input.offset towards

/-- The exact alternatives, at `ℝ`, on the real values of the inputs at `Rounded`. -/
abbrev exactTable : Table ℝ :=
  alternativeGains (0 : ℝ) (input.scores : List ℝ) (input.deviations : List ℝ) input.allowed input.starts
    input.instanceBins input.featureCount input.sign.val input.deviationWeight.val input.offset.val towards

/-- The exact worst case: `sign * exactOffset` plus the exact anchor of each feature, negated for a flip. -/
def exactWorst (exactOffset : ℝ) : ℝ :=
  if towards then input.exactBase exactOffset (fun _ => 0) else -input.exactBase exactOffset (fun _ => 0)

variable {floats input}

/-- The three runs of the alternatives match. Let the inputs at `Float` agree with proper inputs at `Rounded` that ask
for the anchors (`towardsOutcome = false`), let the largest size `L` of the run at `Rounded` be at most `2 ^ 1000`, and
let the offset be the rounded value of `exactOffset`. Then the worst case, the gains and the largest size at `Float`
agree with those at `Rounded`, each gain at `Rounded` is within three units of the exact gain, and the worst case is
within `3 n + 2` units of the exact worst case, where a unit is `errorUnit L`. -/
theorem table_match (hfalse : input.towardsOutcome = false) (hproper : input.Proper)
    (hmatch : ValuesMatch floats input) (hsmall : (roundedTable towards input).largest.val ≤ 2 ^ 1000)
    {exactOffset : ℝ} (hoffset : input.offset.val = RoundedRun.round exactOffset) :
    Agrees (floatTable towards floats input).worst (roundedTable towards input).worst ∧
      Agrees (floatTable towards floats input).largest (roundedTable towards input).largest ∧
      ListAgrees (floatTable towards floats input).gains (roundedTable towards input).gains ∧
      ListClose (roundedTable towards input).largest.val (roundedTable towards input).gains
        (exactTable towards input).gains ∧
      |(roundedTable towards input).worst.val - exactWorst towards input exactOffset| ≤
        (3 * input.featureCount + 2) * errorUnit (roundedTable towards input).largest.val := by
  -- the tables are the folds over the features, from the base and the largest size of the anchors
  set roundedFold := (List.range input.featureCount).foldl
      (featureGains zero input.sign input.deviationWeight towards input.scores
    input.deviations input.allowed input.starts input.instanceBins)
    ⟨[], widen zero (widen zero input.features.largest input.signedOffset) input.base⟩ with hroundedFold
  have hrounded : roundedTable towards input =
      ⟨if towards then input.base else zero - input.base, roundedFold.gains, roundedFold.largest⟩ := by
    simp only [roundedTable, alternativeGains, hroundedFold, Inputs.features, Inputs.base, Inputs.signedOffset,
      hfalse]
  set floatFold := (List.range input.featureCount).foldl
      (featureGains floatZero floats.sign floats.deviationWeight towards
    floats.scores floats.deviations input.allowed input.starts input.instanceBins)
    ⟨[], widen floatZero (widen floatZero (floatFeatures floats input).largest (floats.sign * floats.offset))
      (floatBase floats input)⟩ with hfloatFold
  have hfloat : floatTable towards floats input =
      ⟨if towards then floatBase floats input else floatZero - floatBase floats input, floatFold.gains,
        floatFold.largest⟩ := by
    simp only [floatTable, alternativeGains, hfloatFold, floatFeatures, floatBase, hfalse]
  set exactStart : Gains ℝ := ⟨[], (exactTable towards input).largest⟩
  have hexact : (exactTable towards input).gains = ((List.range input.featureCount).foldl (featureGains (0 : ℝ)
      input.sign.val input.deviationWeight.val towards (input.scores : List ℝ) (input.deviations : List ℝ) input.allowed
      input.starts input.instanceBins) ⟨[], _⟩).gains := rfl
  rw [hrounded] at hsmall ⊢
  rw [hfloat, hexact]
  set largest := roundedFold.largest.val with hlargest_def
  have hfirst : (widen zero (widen zero input.features.largest input.signedOffset) input.base).val ≤ largest :=
    roundedFeatures_largest input.sign input.deviationWeight towards input.scores input.deviations input.allowed
        input.starts
      input.instanceBins (List.range input.featureCount) ⟨[], _⟩
  have hcovers : input.Covers largest :=
    ⟨((le_widen _ _).trans (le_widen _ _)).trans hfirst,
      ((magnitude_le_widen _ _).trans (le_widen _ _)).trans hfirst, (magnitude_le_widen _ _).trans hfirst, hsmall⟩
  have hfloat_features : featureValues floatZero floats.sign floats.deviationWeight false floats.scores
      floats.deviations
      input.allowed input.starts input.instanceBins input.featureCount = floatFeatures floats input := by
    simp only [floatFeatures, hfalse]
  have hvalues := agrees_features_of hcovers hmatch
  have hsigned := agrees_signed hmatch.inputs_agree.sign_agrees hmatch.offset_agrees hmatch.inputs_agree.sign_unit
  have hbase := agrees_base_of hcovers hmatch
  have hstart (exactLargest : ℝ) : GainsMatch largest
      ⟨[], widen floatZero (widen floatZero (floatFeatures floats input).largest (floats.sign * floats.offset))
        (floatBase floats input)⟩
      ⟨[], widen zero (widen zero input.features.largest input.signedOffset) input.base⟩ ⟨[], exactLargest⟩ :=
    ⟨⟨rfl, by simp⟩, ⟨rfl, by simp⟩, agrees_widen (agrees_widen hvalues.largest hsigned) hbase⟩
  have hgains (exactLargest : ℝ) := match_features input.sign input.deviationWeight towards input.scores
      input.deviations
    input.allowed input.starts input.instanceBins hsmall hmatch.inputs_agree (List.range input.featureCount)
    (fun feature hfeature => hmatch.ranges feature (List.mem_range.1 hfeature)) (hstart exactLargest) le_rfl
  have hbase_error := input.base_error_of_summands hproper hcovers
    (input.offset_close_of_round hproper hcovers hoffset)
    fun _ hfeature => input.summand_error_of_anchor hproper hcovers hfalse (fun _ => 0) hfeature
  have hbase_fixed := hcovers.base_bounds.1
  refine ⟨?_, (hgains 0).largest_agrees, (hgains 0).agrees, (hgains _).close, ?_⟩
  · cases towards
    · refine agrees_sub agrees_zero hbase ?_
      rw [val_mk, zero_sub, abs_neg]
      exact abs_lt_of_agrees hbase
    · exact hbase
  · unfold exactWorst
    cases towards
    · simp only [Bool.false_eq_true, ↓reduceIte, val_sub, val_mk, zero_sub, round_neg]
      rw [hbase_fixed, ← abs_neg]
      convert hbase_error using 2
      ring
    · exact hbase_error


end

/-! ## The Rust kernel K6 against the exact numbers -/

open ebaml_kernels EBaMlProofs.Kernels.Alternatives EBaMlProofs.Kernels.FeatureValues

variable (scores deviations : Slice Float) (allowed : Slice Bool) (starts instance_bins : Slice Usize)
  (feature_count : Usize) (sign deviationWeight offset : Float) (towards : Bool) {input : Inputs} {exactOffset : ℝ}

/-- The inputs at `Rounded` have the bins, the flags and the count of the call, and they ask for the anchors. -/
structure SameShape (input : Inputs) : Prop where
  allowed : input.allowed = allowed.val
  starts : input.starts = starts.val.map (·.val)
  instance_bins : input.instanceBins = instance_bins.val.map (·.val)
  feature_count : input.featureCount = feature_count.val
  towards_outcome : input.towardsOutcome = false

/-- The error bound of the Rust kernel K6 of a counterfactual. Let the bins be in bounds, the inputs at `Float` agree
with proper inputs at `Rounded` of the same shape, the run at `Rounded` stay at most `2 ^ 1000` in size, and the
offset be the rounded value of `exactOffset`. Then the largest size that the Rust function returns is the largest size
`L` of the run at `Rounded`, the gains come in the order of the exact gains and each is within `3` units of its exact
gain, and the worst case is within `3 n + 2` units of the exact worst case, where a unit is `errorUnit L`. -/
theorem rust_alternatives_error
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count)
    (hshape : SameShape allowed starts instance_bins feature_count input) (hproper : input.Proper)
    (hmatch : ValuesMatch ⟨scores.val, deviations.val, sign, deviationWeight, offset, floatZero, floatZero⟩ input)
    (hsmall : (roundedTable towards input).largest.val ≤ 2 ^ 1000)
    (hoffset : input.offset.val = RoundedRun.round exactOffset) :
    alternative_gains scores deviations allowed starts instance_bins feature_count sign deviationWeight offset towards
        ⦃ result =>
      floatValue result.largest = some (roundedTable towards input).largest.val ∧
        (∃ worst, floatValue result.worst = some worst ∧
          |worst - exactWorst towards input exactOffset| ≤
            (3 * feature_count.val + 2) * errorUnit (roundedTable towards input).largest.val) ∧
        result.gains.length = (exactTable towards input).gains.length ∧
        ∀ index < (exactTable towards input).gains.length, ∃ gain,
          floatValue result.gains.val[index]! = some gain ∧
            |gain - (exactTable towards input).gains[index]!| ≤
              3 * errorUnit (roundedTable towards input).largest.val ⦄ :=
  WP.spec_mono (alternative_gains_spec scores deviations allowed starts instance_bins feature_count sign deviationWeight
      offset
    towards hbounds) fun result hresult => by
    obtain ⟨hworst, hgains, hlargest⟩ := hresult
    obtain ⟨hworst_agrees, hlargest_agrees, hgains_agree, hclose, herror⟩ :=
      table_match towards hshape.towards_outcome hproper hmatch hsmall hoffset
    rw [← hshape.allowed, ← hshape.starts, ← hshape.instance_bins, ← hshape.feature_count] at hworst hgains hlargest
    change result.worst = (floatTable towards ⟨scores.val, deviations.val, sign, deviationWeight, offset, floatZero,
        floatZero⟩
      input).worst at hworst
    change result.gains.val = (floatTable towards ⟨scores.val, deviations.val, sign, deviationWeight, offset, floatZero,
      floatZero⟩ input).gains at hgains
    change result.largest = (floatTable towards ⟨scores.val, deviations.val, sign, deviationWeight, offset, floatZero,
      floatZero⟩ input).largest at hlargest
    rw [← hshape.feature_count]
    have hlength : result.gains.length = (exactTable towards input).gains.length := by
      rw [alloc.vec.Vec.length, hgains, hgains_agree.length, hclose.length]
    refine ⟨by rw [hlargest]; exact hlargest_agrees, ⟨_, by rw [hworst]; exact hworst_agrees, herror⟩, hlength,
      fun index hindex => ⟨((roundedTable towards input).gains[index]!).val, ?_, ?_⟩⟩
    · have hrounded : index < (roundedTable towards input).gains.length := hclose.length ▸ hindex
      rw [hgains]
      exact hgains_agree.get index (hgains_agree.length ▸ hrounded)
    · exact hclose.get index (hclose.length ▸ hindex)

end EBaMlProofs.Kernels.AlternativesError
