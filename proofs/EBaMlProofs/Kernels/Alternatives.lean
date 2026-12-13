import Mathlib
import EBaMlKernels.Alternatives
import EBaMlProofs.Kernels.FeatureValues

/-!
# The Rust kernel K6 of the alternatives of a counterfactual

`ebaml_kernels.alternative_gains` is the Aeneas translation of the Rust function `alternative_gains` of
`rust/kernels`. `alternative_gains_spec` says that, if the bins of the features are in bounds, the Rust function does
not fail, and it returns `alternativeGains` at `Float`. The proof follows the two loops of the function:
`bin_gains_loop_spec` for the bins of one feature, and `alternative_gains_loop_spec` for the features. The invariant
that the gains so far are at most the bins so far keeps each `Vec.push` below the largest `usize`.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch EBaMlKernels.Alternatives
open EBaMlProofs.Kernels.RobustScores EBaMlProofs.Kernels.FeatureValues

namespace EBaMlProofs.Kernels.Alternatives

open ebaml_kernels

/-! ## The bins of one feature -/

/-- The gains of the bins `bin` to `stop - 1`, from a state. -/
def gainsFrom (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool)
    (instanceBin : Nat) (anchor : Float) (state : Gains Float) (bin stop : Nat) : Gains Float :=
  (List.range' bin (stop - bin)).foldl
    (gainStep FeatureValues.zero sign deviationWeight towardsOutcome scores deviations allowed instanceBin anchor) state

theorem gainsFrom_step (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool) (instanceBin : Nat) (anchor : Float) (state : Gains Float) {bin stop : Nat}
    (hbin : bin < stop) :
    gainsFrom sign deviationWeight towardsOutcome scores deviations allowed instanceBin anchor state bin stop =
      gainsFrom sign deviationWeight towardsOutcome scores deviations allowed instanceBin anchor
        (gainStep FeatureValues.zero sign deviationWeight towardsOutcome scores deviations allowed instanceBin anchor
            state bin)
        (bin + 1) stop := by
  have hcount : stop - bin = (stop - (bin + 1)) + 1 := by omega
  rw [gainsFrom, hcount, List.range'_succ, List.foldl_cons]
  rfl

/-- The bins `bin` to `stop - 1` add at most one gain each. -/
theorem gainsFrom_length (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool) (instanceBin : Nat) (anchor : Float) (state : Gains Float) (bin stop : Nat) :
    (gainsFrom sign deviationWeight towardsOutcome scores deviations allowed instanceBin anchor state bin
        stop).gains.length ≤
      state.gains.length + (stop - bin) := by
  induction h : stop - bin generalizing state bin with
  | zero => simp [gainsFrom, h]
  | succ count ih =>
    rw [gainsFrom_step _ _ _ _ _ _ _ _ _ (by omega)]
    refine (ih _ (bin + 1) (by omega)).trans ?_
    dsimp only [gainStep]
    split_ifs <;> simp <;> omega

@[step]
theorem bin_gains_loop_spec (scores deviations : Slice Float) (allowed : Slice Bool) (stop instance_bin : Usize)
    (anchor sign deviationWeight : Float) (towards_outcome : Bool) (gains : alloc.vec.Vec Float) (largest : Float)
        (bin : Usize)
    (hscores : stop.val ≤ scores.length) (hdeviations : stop.val ≤ deviations.length)
    (hallowed : stop.val ≤ allowed.length) (hgains : gains.length ≤ bin.val) :
    bin_gains_loop scores deviations allowed stop instance_bin anchor sign deviationWeight towards_outcome gains largest
        bin
      ⦃ result =>
        let state := gainsFrom sign deviationWeight towards_outcome scores.val deviations.val allowed.val
            instance_bin.val anchor
          ⟨gains.val, largest⟩ bin.val stop.val
        result.1.val = state.gains ∧ result.2 = state.largest ⦄ := by
  unfold bin_gains_loop
  split
  · rename_i hbin
    step as ⟨isAllowed, hisAllowed⟩
    have hallowed' : allowed.val[bin.val]! = isAllowed := by
      rw [hisAllowed]; exact getElem!_pos _ _ (by scalar_tac)
    rw [gainsFrom_step _ _ _ _ _ _ _ _ _ (by scalar_tac)]
    by_cases hchosen : isAllowed = true ∧ bin ≠ instance_bin
    · obtain ⟨hisTrue, hother⟩ := hchosen
      have hother' : bin.val ≠ instance_bin.val := fun hsame => hother (by scalar_tac)
      simp only [hisTrue, ↓reduceIte, bne_iff_ne, ne_eq, hother, not_false_eq_true]
      step as ⟨score, hscore⟩
      step as ⟨deviation, hdeviation⟩
      have hscore' : scores.val[bin.val]! = score := by
        rw [hscore]; exact getElem!_pos _ _ (by scalar_tac)
      have hdeviation' : deviations.val[bin.val]! = deviation := by
        rw [hdeviation]; exact getElem!_pos _ _ (by scalar_tac)
      step as ⟨robust, hrobust⟩
      have hstep : gainStep FeatureValues.zero sign deviationWeight towards_outcome scores.val deviations.val
          allowed.val
          instance_bin.val anchor ⟨gains.val, largest⟩ bin.val =
          ⟨gains.val ++ [if towards_outcome then robust - anchor else anchor - robust],
            EBaMlKernels.ThresholdSearch.widen FeatureValues.zero (EBaMlKernels.ThresholdSearch.widen
              FeatureValues.zero (EBaMlKernels.ThresholdSearch.widen FeatureValues.zero largest
                  (deviationWeight * deviation))
              robust) (if towards_outcome then robust - anchor else anchor - robust)⟩ := by
        simp only [gainStep, hallowed', hisTrue, ↓reduceIte, hscore', hdeviation', ← hrobust]
        rw [ite_eq_left hother']
      rw [hstep]
      cases towards_outcome <;> simp only [Bool.false_eq_true, ↓reduceIte] at hstep ⊢ <;>
      · step as ⟨widened1, hwidened1⟩
        step as ⟨widened2, hwidened2⟩
        step as ⟨largest1, hlargest1⟩
        step as ⟨pushed, hpushed⟩
        step as ⟨next, hnext⟩
        refine WP.spec_mono
            (bin_gains_loop_spec scores deviations allowed stop instance_bin anchor sign deviationWeight _
          pushed largest1 next hscores hdeviations hallowed (by simp only [alloc.vec.Vec.length, hpushed, float_sub_eq,
              List.length_append, List.length_cons, List.length_nil, zero_add, Order.add_one_le_iff]; scalar_tac)) ?_
        intro result hresult
        simp_all
    · have hstep : gainStep FeatureValues.zero sign deviationWeight towards_outcome scores.val deviations.val
        allowed.val
          instance_bin.val anchor ⟨gains.val, largest⟩ bin.val = ⟨gains.val, largest⟩ := by
        by_cases hisTrue : isAllowed = true
        · have hsame : bin.val = instance_bin.val := by
            by_contra hother; exact hchosen ⟨hisTrue, fun hsame => hother (by rw [hsame])⟩
          simp [gainStep, hsame]
        · simp [gainStep, hallowed', hisTrue]
      rw [hstep]
      have hbranch : (if isAllowed then (if bin != instance_bin then (do
            let fl ← Slice.index_usize scores bin
            let fl1 ← Slice.index_usize deviations bin
            let robust ← robust_score sign deviationWeight towards_outcome fl fl1
            let gain ← if towards_outcome then ok (Float.sub robust anchor) else ok (Float.sub anchor robust)
            let fl2 ← ebaml_kernels.widen largest (Float.mul deviationWeight fl1)
            let fl3 ← ebaml_kernels.widen fl2 robust
            let largest2 ← ebaml_kernels.widen fl3 gain
            let gains2 ← alloc.vec.Vec.push gains gain
            ok (gains2, largest2)) else ok (gains, largest)) else ok (gains, largest)) = ok (gains, largest) := by
        by_cases hisTrue : isAllowed = true
        · have hsame : bin = instance_bin := by
            by_contra hother; exact hchosen ⟨hisTrue, hother⟩
          simp [hisTrue, hsame]
        · simp [hisTrue]
      simp only [hbranch]
      step as ⟨next, hnext⟩
      refine WP.spec_mono (bin_gains_loop_spec scores deviations allowed stop instance_bin anchor sign deviationWeight _
        gains largest next hscores hdeviations hallowed (by scalar_tac)) ?_
      intro result hresult
      simp_all
  · have hdone : stop.val - bin.val = 0 := by scalar_tac
    simp [gainsFrom, hdone]
termination_by stop.val - bin.val
decreasing_by all_goals scalar_tac

@[step]
theorem bin_gains_spec (scores deviations : Slice Float) (allowed : Slice Bool) (start stop instance_bin : Usize)
    (anchor sign deviationWeight : Float) (towards_outcome : Bool) (gains : alloc.vec.Vec Float) (largest : Float)
    (hscores : stop.val ≤ scores.length) (hdeviations : stop.val ≤ deviations.length)
    (hallowed : stop.val ≤ allowed.length) (hgains : gains.length ≤ start.val) :
    bin_gains scores deviations allowed start stop instance_bin anchor sign deviationWeight towards_outcome gains
        largest
      ⦃ result =>
        let state := binGains FeatureValues.zero sign deviationWeight towards_outcome scores.val deviations.val
            allowed.val start.val
          stop.val instance_bin.val anchor ⟨gains.val, largest⟩
        result.gains.val = state.gains ∧ result.largest = state.largest ⦄ := by
  unfold bin_gains
  step as ⟨result, largest1, hgains1, hlargest1⟩
  exact ⟨hgains1, hlargest1⟩

/-! ## The features -/

/-- The gains of the features `feature` to `count - 1`, from a state. -/
def featuresFrom (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool)
    (starts instanceBins : List Nat) (state : Gains Float) (feature count : Nat) : Gains Float :=
  (List.range' feature (count - feature)).foldl
    (featureGains FeatureValues.zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins)
        state

theorem featuresFrom_step (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool) (starts instanceBins : List Nat) (state : Gains Float) {feature count : Nat}
    (hfeature : feature < count) :
    featuresFrom sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins state feature count =
      featuresFrom sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
        (featureGains FeatureValues.zero sign deviationWeight towardsOutcome scores deviations allowed starts
            instanceBins state
          feature) (feature + 1) count := by
  have hcount : count - feature = (count - (feature + 1)) + 1 := by omega
  rw [featuresFrom, hcount, List.range'_succ, List.foldl_cons]
  rfl

@[step]
theorem alternative_gains_loop_spec (scores deviations : Slice Float) (allowed : Slice Bool)
    (starts instance_bins : Slice Usize) (feature_count : Usize) (sign deviationWeight : Float) (towards_outcome : Bool)
    (gains : alloc.vec.Vec Float) (largest : Float) (feature : Usize)
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count)
    (hfeature : feature.val ≤ feature_count.val) (hgains : gains.length ≤ (starts.val[feature.val]!).val) :
    alternative_gains_loop scores deviations allowed starts instance_bins feature_count sign deviationWeight
        towards_outcome gains
      largest feature ⦃ result =>
        let state := featuresFrom sign deviationWeight towards_outcome scores.val deviations.val allowed.val
          (starts.val.map (·.val)) (instance_bins.val.map (·.val)) ⟨gains.val, largest⟩ feature.val feature_count.val
        result.1.val = state.gains ∧ result.2 = state.largest ⦄ := by
  unfold alternative_gains_loop
  split
  · rename_i hless
    have hstarts := hbounds.starts_length
    have hordered := hbounds.ordered feature.val hless
    have hscores := hbounds.scores_length feature.val hless
    have hdeviations := hbounds.deviations_length feature.val hless
    have hallowed := hbounds.allowed_length feature.val hless
    have hinstance := hbounds.instance_in feature.val hless
    have hinstances := hbounds.instances_length
    step as ⟨start, hstart⟩
    step as ⟨offset_bin, hoffset_bin⟩
    have hstart' : start = starts.val[feature.val]! := by rw [hstart]; exact (getElem!_pos _ _ (by scalar_tac)).symm
    have hoffset' : offset_bin = instance_bins.val[feature.val]! := by
      rw [hoffset_bin]; exact (getElem!_pos _ _ (by scalar_tac)).symm
    step as ⟨instance_bin, hinstance_bin⟩
    have hinstance_lt : instance_bin.val < scores.length := by rw [hinstance_bin, hstart', hoffset']; omega
    step as ⟨score, hscore⟩
    step as ⟨next, hnext⟩
    step as ⟨stop, hstop⟩
    have hstop' : stop = starts.val[feature.val + 1]! := by
      rw [getElem!_pos _ _ (by scalar_tac), hstop]; simp [hnext]
    have hstarts_map : (starts.val.map fun value : Usize => value.val)[feature.val]! = start.val := by
      rw [map_val_getElem! _ _ (by scalar_tac), hstart']
    have hstarts_map' : (starts.val.map fun value : Usize => value.val)[feature.val + 1]! = stop.val := by
      rw [map_val_getElem! _ _ (by scalar_tac), hstop']
    have hinstances_map : (instance_bins.val.map fun value : Usize => value.val)[feature.val]! = offset_bin.val := by
      rw [map_val_getElem! _ _ (by scalar_tac), hoffset']
    have hscore_at : scores.val[instance_bin.val]! = score := by
      rw [hscore]; exact getElem!_pos _ _ (by scalar_tac)
    step as ⟨step_result, hgains_result, hlargest_result⟩
    have hlength : (binGains FeatureValues.zero sign deviationWeight towards_outcome scores.val deviations.val
        allowed.val start.val
        stop.val instance_bin.val (sign.mul score) ⟨gains.val, largest⟩).gains.length ≤
        gains.val.length + (stop.val - start.val) :=
      gainsFrom_length sign deviationWeight towards_outcome _ _ _ instance_bin.val (sign.mul score) _ start.val stop.val
    have hstart_le : start.val ≤ stop.val := by rw [hstart', hstop']; exact hordered
    have hgains_le : gains.val.length ≤ start.val := by rw [hstart']; exact hgains
    refine WP.spec_mono (alternative_gains_loop_spec scores deviations allowed starts instance_bins feature_count sign
      deviationWeight towards_outcome step_result.gains step_result.largest next hbounds (by scalar_tac) ?_) ?_
    · have hpush : step_result.gains.length = step_result.gains.val.length := rfl
      have hnext_get : (starts.val[next.val]!).val = stop.val := by rw [hnext, ← hstop']
      rw [hpush, hgains_result, hnext_get]
      omega
    · intro result hresult
      rw [featuresFrom_step _ _ _ _ _ _ _ _ _ hless]
      have hstep : featureGains FeatureValues.zero sign deviationWeight towards_outcome scores.val deviations.val
          allowed.val
          (starts.val.map fun value : Usize => value.val) (instance_bins.val.map fun value : Usize => value.val)
          ⟨gains.val, largest⟩ feature.val = ⟨step_result.gains.val, step_result.largest⟩ := by
        simp only [featureGains, hstarts_map, hstarts_map', hinstances_map, ← hinstance_bin, hscore_at]
        rw [hgains_result, hlargest_result]
        rfl
      rw [hstep]
      rw [hnext] at hresult
      exact hresult
  · have hdone : feature_count.val - feature.val = 0 := by scalar_tac
    simp [featuresFrom, hdone]
termination_by feature_count.val - feature.val
decreasing_by all_goals scalar_tac

/-- The Rust kernel K6 of the alternatives refines the Lean kernel. If the bins of the features are in bounds, the Rust
function `alternative_gains` does not fail, and it returns the worst case, the gains and the largest size of
`alternativeGains` at `Float`. -/
theorem alternative_gains_spec (scores deviations : Slice Float) (allowed : Slice Bool)
    (starts instance_bins : Slice Usize) (feature_count : Usize) (sign deviationWeight offset : Float)
        (towards_outcome : Bool)
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count) :
    alternative_gains scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome
      ⦃ result =>
        let table := alternativeGains FeatureValues.zero scores.val deviations.val allowed.val
          (starts.val.map (·.val)) (instance_bins.val.map
              (·.val)) feature_count.val sign deviationWeight offset towards_outcome
        result.worst = table.worst ∧ result.gains.val = table.gains ∧ result.largest = table.largest ⦄ := by
  unfold alternative_gains
  step as ⟨features, hvalues, _hbins, htotal, hlargest⟩
  cases towards_outcome <;> simp only [Bool.false_eq_true, ↓reduceIte] <;>
  · step as ⟨first, hfirst⟩
    step as ⟨largest, hlargest'⟩
    step as ⟨gains, largest1, hgains, hlargest1⟩
    simp only [featuresFrom, Nat.sub_zero, ← List.range_eq_range'] at hgains hlargest1
    refine ⟨?_, ?_, ?_⟩
    · simp [alternativeGains, htotal]
    · rw [hgains]; simp [alternativeGains, hlargest', hfirst, hlargest, htotal]
    · rw [hlargest1]; simp [alternativeGains, hlargest', hfirst, hlargest, htotal]

end EBaMlProofs.Kernels.Alternatives
