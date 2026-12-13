import Mathlib
import EBaMlKernels.ThresholdSearch
import EBaMlProofs.Kernels.Rust
import EBaMlProofs.Kernels.RobustScores

/-!
# The values of the features in the Rust kernel of K3 and K4

The first step of the threshold search finds the lowest bin of each feature and computes the value of each feature.
`feature_values_spec` says that the Rust function `feature_values` of `rust/kernels` does not fail when the bins of the
features are in bounds (`Bounds`), and that it returns `featureValues` of the Lean kernel at `Float`. The proof follows
the two loops of the step: `lowest_bin_loop_spec` and `feature_values_loop_spec`.
`EBaMlProofs.Kernels.ThresholdSearch` proves the other steps.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.Kernels.RobustScores

namespace EBaMlProofs.Kernels.FeatureValues

open ebaml_kernels

/-- The zero of `Float`, as the translation writes it. -/
abbrev zero : Float := Float.ofBits 0

/-- The translation writes the operations of `Float` by name. -/
@[simp] theorem float_mul_eq (first second : Float) : first.mul second = first * second := rfl
@[simp] theorem float_add_eq (first second : Float) : first.add second = first + second := rfl
@[simp] theorem float_sub_eq (first second : Float) : first.sub second = first - second := rfl

@[step]
theorem magnitude_spec (value : Float) :
    magnitude value ⦃ result => result = EBaMlKernels.ThresholdSearch.magnitude zero value ⦄ := by
  unfold ebaml_kernels.magnitude EBaMlKernels.ThresholdSearch.magnitude
  split <;> simp_all

@[step]
theorem widen_spec (largest value : Float) :
    widen largest value ⦃ result => result = EBaMlKernels.ThresholdSearch.widen zero largest value ⦄ := by
  unfold ebaml_kernels.widen EBaMlKernels.ThresholdSearch.widen
  step as ⟨size, hsize⟩
  rw [hsize]
  split <;> simp_all

/-! ## The lowest bin -/

/-- The search for the lowest bin over the bins `bin` to `stop - 1`, from a state. -/
def lowestFrom (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool)
    (state : Lowest Float) (bin stop : Nat) : Lowest Float :=
  (List.range' bin (stop - bin)).foldl
      (lowestStep zero sign deviationWeight towardsOutcome scores deviations allowed) state

theorem lowestFrom_step (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool) (state : Lowest Float) {bin stop : Nat} (hbin : bin < stop) :
    lowestFrom sign deviationWeight towardsOutcome scores deviations allowed state bin stop =
      lowestFrom sign deviationWeight towardsOutcome scores deviations allowed
        (lowestStep zero sign deviationWeight towardsOutcome scores deviations allowed state bin) (bin + 1) stop := by
  have hcount : stop - bin = (stop - (bin + 1)) + 1 := by omega
  rw [lowestFrom, hcount, List.range'_succ, List.foldl_cons]
  rfl

/-- Each bin of the search is at least `start` when the state starts there. -/
theorem lowestFrom_bin_ge (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool) (state : Lowest Float) (bin stop start : Nat) (hstate : start ≤ state.bin)
    (hbin : start ≤ bin) :
    start ≤ (lowestFrom sign deviationWeight towardsOutcome scores deviations allowed state bin stop).bin := by
  induction h : stop - bin generalizing state bin with
  | zero => simp [lowestFrom, h, hstate]
  | succ count ih =>
    rw [lowestFrom_step _ _ _ _ _ _ _ (by omega)]
    refine ih _ (bin + 1) ?_ (by omega) (by omega)
    dsimp only [lowestStep]
    split_ifs <;> simp [hstate, hbin]

@[step]
theorem lowest_bin_loop_spec (scores deviations : Slice Float) (allowed : Slice Bool) (stop : Usize)
    (sign deviationWeight : Float)
    (towards_outcome : Bool) (bin_of_lowest : Usize) (lowest : Float) (found : Bool) (largest : Float) (bin : Usize)
    (hscores : stop.val ≤ scores.length) (hdeviations : stop.val ≤ deviations.length)
    (hallowed : stop.val ≤ allowed.length) :
    lowest_bin_loop scores deviations allowed stop sign deviationWeight towards_outcome bin_of_lowest lowest found
        largest bin
      ⦃ result =>
        let state := lowestFrom sign deviationWeight towards_outcome scores.val deviations.val allowed.val
          ⟨bin_of_lowest.val, lowest, found, largest⟩ bin.val stop.val
        result.1.val = state.bin ∧ result.2.1 = state.score ∧ result.2.2 = state.largest ⦄ := by
  unfold lowest_bin_loop
  split
  · rename_i hbin
    step as ⟨score, hscore⟩
    step as ⟨deviation, hdeviation⟩
    step as ⟨robust, hrobust⟩
    step as ⟨widened, hwidened⟩
    step as ⟨largest1, hlargest1⟩
    step as ⟨isAllowed, hisAllowed⟩
    have hscore' : scores.val[bin.val]! = score := by
      rw [hscore]; exact getElem!_pos _ _ (by scalar_tac)
    have hdeviation' : deviations.val[bin.val]! = deviation := by
      rw [hdeviation]; exact getElem!_pos _ _ (by scalar_tac)
    have hallowed' : allowed.val[bin.val]! = isAllowed := by
      rw [hisAllowed]; exact getElem!_pos _ _ (by scalar_tac)
    rw [lowestFrom_step _ _ _ _ _ _ _ (by scalar_tac)]
    simp only [lowestStep, hscore', hdeviation', hallowed', ← hrobust]
    split <;> [split <;> [split; skip]; skip] <;>
      (step as ⟨next, hnext⟩; step; simp_all)
  · have hdone : stop.val - bin.val = 0 := by scalar_tac
    simp [lowestFrom, hdone]
termination_by stop.val - bin.val
decreasing_by all_goals scalar_tac

@[step]
theorem lowest_bin_spec (scores deviations : Slice Float) (allowed : Slice Bool) (start stop : Usize)
    (sign deviationWeight : Float) (towards_outcome : Bool)
    (hscores : stop.val ≤ scores.length) (hdeviations : stop.val ≤ deviations.length)
    (hallowed : stop.val ≤ allowed.length) :
    lowest_bin scores deviations allowed start stop sign deviationWeight towards_outcome ⦃ result =>
      let state := lowestBin zero sign deviationWeight towards_outcome scores.val deviations.val allowed.val start.val
          stop.val
      result.bin.val = state.bin - start.val ∧ result.score = state.score ∧ result.largest = state.largest ⦄ := by
  unfold lowest_bin
  have hge := lowestFrom_bin_ge sign deviationWeight towards_outcome scores.val deviations.val allowed.val
    ⟨start.val, zero, false, zero⟩ start.val stop.val start.val le_rfl le_rfl
  step
  step as ⟨local_bin, hlocal_bin⟩
  simp only [lowestBin, lowestFrom] at *
  exact ⟨by rw [hlocal_bin, bin_of_lowest_post], lowest_post, largest_post⟩

/-! ## The values of the features -/

/-- The bins of the features are in bounds: feature `f` has the bins `starts[f]` to `starts[f + 1] - 1` of the three
slices, and its instance bin is one of them. -/
structure Bounds (scores deviations : Slice Float) (allowed : Slice Bool) (starts instance_bins : Slice Usize)
    (feature_count : Usize) : Prop where
  starts_length : feature_count.val + 1 ≤ starts.length
  instances_length : feature_count.val ≤ instance_bins.length
  ordered : ∀ feature < feature_count.val, (starts.val[feature]!).val ≤ (starts.val[feature + 1]!).val
  scores_length : ∀ feature < feature_count.val, (starts.val[feature + 1]!).val ≤ scores.length
  deviations_length : ∀ feature < feature_count.val, (starts.val[feature + 1]!).val ≤ deviations.length
  allowed_length : ∀ feature < feature_count.val, (starts.val[feature + 1]!).val ≤ allowed.length
  instance_in : ∀ feature < feature_count.val,
    (starts.val[feature]!).val + (instance_bins.val[feature]!).val < (starts.val[feature + 1]!).val

/-- The values of the features `feature` to `count - 1`, from a state. -/
def valuesFrom (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool)
    (starts instanceBins : List Nat) (state : Values Float) (feature count : Nat) : Values Float :=
  (List.range' feature (count - feature)).foldl
    (featureStep zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins) state

theorem valuesFrom_step (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool) (starts instanceBins : List Nat) (state : Values Float) {feature count : Nat}
    (hfeature : feature < count) :
    valuesFrom sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins state feature count =
      valuesFrom sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
        (featureStep zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins state
            feature)
        (feature + 1) count := by
  have hcount : count - feature = (count - (feature + 1)) + 1 := by omega
  rw [valuesFrom, hcount, List.range'_succ, List.foldl_cons]
  rfl

theorem map_val_getElem! (values : List Usize) (index : Nat) (hindex : index < values.length) :
    ((values.map fun value : Usize => value.val) : List ℕ)[index]! = (values[index]!).val := by
  have hmapped : index < (values.map fun value : Usize => value.val).length := by simpa using hindex
  rw [getElem!_pos _ index hmapped, getElem!_pos values index hindex, List.getElem_map]

@[step]
theorem feature_values_loop_spec (scores deviations : Slice Float) (allowed : Slice Bool)
    (starts instance_bins : Slice Usize) (feature_count : Usize) (sign deviationWeight : Float) (towards_outcome : Bool)
    (values : alloc.vec.Vec Float) (bins : alloc.vec.Vec Usize) (total largest : Float) (feature : Usize)
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count)
    (hfeature : feature.val ≤ feature_count.val) (hvalues : values.length = feature.val)
    (hbins : bins.length = feature.val) :
    feature_values_loop scores deviations allowed starts instance_bins feature_count sign deviationWeight
        towards_outcome values bins total largest feature ⦃ result =>
        let state := valuesFrom sign deviationWeight towards_outcome scores.val deviations.val allowed.val
          (starts.val.map (·.val)) (instance_bins.val.map (·.val)) ⟨values.val, bins.val.map (·.val), total, largest⟩
          feature.val feature_count.val
        result.1.val = state.values ∧ result.2.1.val.map (·.val) = state.bins ∧ result.2.2.1 = state.total ∧
          result.2.2.2 = state.largest ⦄ := by
  unfold feature_values_loop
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
    step as ⟨next, hnext⟩
    step as ⟨stop, hstop⟩
    have hstart' : start = starts.val[feature.val]! := by rw [hstart]; exact (getElem!_pos _ _ (by scalar_tac)).symm
    have hstop' : stop = starts.val[feature.val + 1]! := by
      rw [getElem!_pos _ _ (by scalar_tac), hstop]; simp [hnext]
    step as ⟨lowest, hlowest_bin, hlowest_score, hlowest_largest⟩
    step as ⟨offset_bin, hoffset_bin⟩
    have hoffset' : offset_bin = instance_bins.val[feature.val]! := by
      rw [hoffset_bin]; exact (getElem!_pos _ _ (by scalar_tac)).symm
    step as ⟨instance_bin, hinstance_bin⟩
    have hstarts_map : (starts.val.map fun value : Usize => value.val)[feature.val]! = start.val := by
      rw [map_val_getElem! _ _ (by scalar_tac), hstart']
    have hstarts_map' : (starts.val.map fun value : Usize => value.val)[feature.val + 1]! = stop.val := by
      rw [map_val_getElem! _ _ (by scalar_tac), hstop']
    have hinstances_map : (instance_bins.val.map fun value : Usize => value.val)[feature.val]! = offset_bin.val := by
      rw [map_val_getElem! _ _ (by scalar_tac), hoffset']
    have hinstance_lt : instance_bin.val < scores.length ∧ instance_bin.val < deviations.length := by
      rw [hinstance_bin, hstart', hoffset']; constructor <;> omega
    have hscore_at : scores.val[instance_bin.val]! = scores.val[instance_bin.val]'(by scalar_tac) :=
      getElem!_pos _ _ _
    have hdeviation_at : deviations.val[instance_bin.val]! = deviations.val[instance_bin.val]'(by scalar_tac) :=
      getElem!_pos _ _ _
    rw [valuesFrom_step _ _ _ _ _ _ _ _ _ hless]
    cases towards_outcome <;> simp only [Bool.false_eq_true, ↓reduceIte]
    · step as ⟨score, hscore⟩
      step as ⟨widened1, hwidened1⟩
      step as ⟨widened2, hwidened2⟩
      step as ⟨widened3, hwidened3⟩
      step as ⟨largest1, hlargest1⟩
      step as ⟨values1, hvalues1⟩
      step as ⟨bins1, hbins1⟩
      refine WP.spec_mono (feature_values_loop_spec scores deviations allowed starts instance_bins feature_count sign
        deviationWeight false values1 bins1 _ largest1 next hbounds (by scalar_tac)
        (by simp only [alloc.vec.Vec.length, hvalues1, float_mul_eq, float_sub_eq, List.length_append, List.length_cons,
            List.length_nil, zero_add]; scalar_tac)
        (by simp only [alloc.vec.Vec.length, hbins1, List.length_append, List.length_cons, List.length_nil,
            zero_add]; scalar_tac)) ?_
      intro result hresult
      have hstep : featureStep zero sign deviationWeight false scores.val deviations.val allowed.val
          (starts.val.map fun value : Usize => value.val) (instance_bins.val.map fun value : Usize => value.val)
          ⟨values.val, bins.val.map fun value : Usize => value.val, total, largest⟩ feature.val =
          ⟨values1.val, bins1.val.map fun value : Usize => value.val, total + sign * score, largest1⟩ := by
        simp only [featureStep, hstarts_map, hinstances_map, ← hinstance_bin, Bool.false_eq_true,
          ↓reduceIte, hscore_at, ← hscore]
        simp_all
      rw [hnext] at hresult
      rwa [hstep]
    · step as ⟨score, hscore⟩
      step as ⟨deviation, hdeviation⟩
      step as ⟨anchor, hanchor⟩
      step as ⟨widened1, hwidened1⟩
      step as ⟨widened2, hwidened2⟩
      step as ⟨widened3, hwidened3⟩
      step as ⟨largest1, hlargest1⟩
      step as ⟨values1, hvalues1⟩
      step as ⟨bins1, hbins1⟩
      refine WP.spec_mono (feature_values_loop_spec scores deviations allowed starts instance_bins feature_count sign
        deviationWeight true values1 bins1 _ largest1 next hbounds (by scalar_tac)
        (by simp only [alloc.vec.Vec.length, hvalues1, float_sub_eq, List.length_append, List.length_cons,
            List.length_nil, zero_add]; scalar_tac)
        (by simp only [alloc.vec.Vec.length, hbins1, List.length_append, List.length_cons, List.length_nil,
            zero_add]; scalar_tac)) ?_
      intro result hresult
      have hstep : featureStep zero sign deviationWeight true scores.val deviations.val allowed.val
          (starts.val.map fun value : Usize => value.val) (instance_bins.val.map fun value : Usize => value.val)
          ⟨values.val, bins.val.map fun value : Usize => value.val, total, largest⟩ feature.val =
          ⟨values1.val, bins1.val.map fun value : Usize => value.val, total + lowest.score, largest1⟩ := by
        simp only [featureStep, hstarts_map, hinstances_map, ← hinstance_bin, ↓reduceIte, hscore_at,
          hdeviation_at, ← hscore, ← hdeviation, ← hanchor]
        simp_all
      rw [hnext] at hresult
      rwa [hstep]
  · have hdone : feature_count.val - feature.val = 0 := by scalar_tac
    simp [valuesFrom, hdone]
termination_by feature_count.val - feature.val
decreasing_by all_goals scalar_tac

/-- The number of values is the number of features. -/
theorem featureValues_length (sign deviationWeight : Float) (towardsOutcome : Bool) (scores deviations : List Float)
    (allowed : List Bool) (starts instanceBins : List Nat) (featureCount : Nat) :
    (featureValues zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
        featureCount).values.length
        =
      featureCount := by
  unfold featureValues
  suffices hfold : ∀ (features : List Nat) (state : Values Float),
      (features.foldl
          (featureStep zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins)
        state).values.length = state.values.length + features.length by
    simpa using hfold (List.range featureCount) ⟨[], [], zero, zero⟩
  intro features
  induction features with
  | nil => simp
  | cons feature rest ih =>
    intro state
    simp only [List.foldl_cons, ih, featureStep, List.length_append, List.length_cons, List.length_nil]
    omega

/-- The Rust function `feature_values` refines `featureValues`. If the bins of the features are in bounds, it does not
fail, and it returns the values, the bins, the sum and the largest size of `featureValues` at `Float`. -/
@[step]
theorem feature_values_spec (scores deviations : Slice Float) (allowed : Slice Bool)
    (starts instance_bins : Slice Usize) (feature_count : Usize) (sign deviationWeight : Float) (towards_outcome : Bool)
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count) :
    feature_values scores deviations allowed starts instance_bins feature_count sign deviationWeight towards_outcome
        ⦃ result =>
      let state := featureValues zero sign deviationWeight towards_outcome scores.val deviations.val allowed.val
        (starts.val.map (·.val)) (instance_bins.val.map (·.val)) feature_count.val
      result.values.val = state.values ∧ result.bins.val.map (·.val) = state.bins ∧ result.total = state.total ∧
        result.largest = state.largest ⦄ := by
  unfold feature_values
  step as ⟨values, bins, total, largest, hvalues, hbins, htotal, hlargest⟩
  simp only [valuesFrom, Nat.sub_zero, ← List.range_eq_range'] at hvalues hbins htotal hlargest
  exact ⟨by simpa [featureValues] using hvalues, by simpa [featureValues] using hbins,
    by simpa [featureValues] using htotal, by simpa [featureValues] using hlargest⟩

end EBaMlProofs.Kernels.FeatureValues
