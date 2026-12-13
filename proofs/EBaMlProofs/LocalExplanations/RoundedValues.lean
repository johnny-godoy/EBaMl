import EBaMlProofs.LocalExplanations.RoundedLowest

/-!
# The values of the features and the partial sums on rounded real numbers

This file studies `featureValues` and `prefixSums` of `EBaMlKernels.ThresholdSearch` at `Rounded`:

* `sum_error`: a sum that rounds after each term, with each partial sum at most `largest` in size, is within
  `length * errorUnit largest` of the exact sum.
* `values_eq` and `values_bounds`: the values, the bins and the sum that `featureValues` returns, and the bounds on each
  value of its run.
* `sums_eq` and `sums_bounds`: the same for `prefixSums`.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedValues

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedLowest Rounded

/-! ## Sums that round after each term -/

/-- The sum of the first `count` terms, from `start`, rounded after each term. -/
def partialAt (start : Rounded) (terms : List Rounded) (count : Nat) : Rounded :=
  (terms.take count).foldl (· + ·) start

theorem sum_error (terms : List Rounded) (start : Rounded) {largest : ℝ}
    (hbound : ∀ count ≤ terms.length, 0 < count → |(partialAt start terms count).val| ≤ largest) :
    |(terms.foldl (· + ·) start).val - (start.val + (terms.map Rounded.val).sum)| ≤
      terms.length * errorUnit largest := by
  induction terms generalizing start with
  | nil => simp
  | cons term rest ih =>
    simp only [List.foldl_cons, List.map_cons, List.sum_cons, List.length_cons, Nat.cast_succ]
    have hfirst : |(start + term).val| ≤ largest := by
      simpa [partialAt] using hbound 1 (by simp) one_pos
    have hround : |RoundedRun.round (start.val + term.val) - (start.val + term.val)| ≤ errorUnit largest :=
      round_error_of_le (show |RoundedRun.round (start.val + term.val)| ≤ largest from hfirst)
    have hrest := ih (start + term) fun count hcount hpos => by
      simpa [partialAt] using hbound (count + 1) (by simp; omega) (by omega)
    simp only [val_add] at hrest hround
    have := abs_sub_le ((rest.foldl (· + ·) (start + term)).val)
      (RoundedRun.round (start.val + term.val) + (rest.map Rounded.val).sum) (start.val + (term.val +
          (rest.map Rounded.val).sum))
    have hsplit : |RoundedRun.round (start.val + term.val) + (rest.map Rounded.val).sum -
        (start.val + (term.val + (rest.map Rounded.val).sum))| = |RoundedRun.round (start.val + term.val) -
            (start.val + term.val)|
      := by ring_nf
    linarith

/-! ## The values of the features -/

theorem nonneg_le_widen (largest : Rounded) {value : Rounded} (hvalue : 0 ≤ value.val) :
    value.val ≤ (widen zero largest value).val := by
  have hmagnitude : (magnitude zero value).val = value.val := by
    unfold magnitude
    rw [ite_eq_left (show zero ≤ value by simpa using hvalue)]
  rw [← hmagnitude]
  exact magnitude_le_widen _ _

variable (sign deviationWeight : Rounded) (towardsOutcome : Bool) (scores deviations : List Rounded)
    (allowed : List Bool)
  (starts instanceBins : List Nat)

/-- The lowest bin of the feature `feature`. -/
abbrev lowestOf (feature : Nat) : Lowest Rounded :=
  lowestBin zero sign deviationWeight towardsOutcome scores deviations allowed starts[feature]! starts[feature + 1]!

/-- The bin of the instance for the feature `feature`. -/
abbrev instanceOf (feature : Nat) : Nat := starts[feature]! + instanceBins[feature]!

/-- The anchor of the feature `feature`: the guaranteed score of K4, or the signed score of K3, at the bin of the
instance. -/
abbrev anchorOf (feature : Nat) : Rounded :=
  if towardsOutcome then
    robustScore sign deviationWeight true scores[instanceOf starts instanceBins feature]! deviations[instanceOf starts
        instanceBins
        feature]!
  else sign * scores[instanceOf starts instanceBins feature]!

/-- The value of the feature `feature`. -/
abbrev valueOf (feature : Nat) : Rounded :=
  anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins feature -
    (lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).score

/-- The term that the feature `feature` adds to the sum of the threshold. -/
abbrev summandOf (feature : Nat) : Rounded :=
  if towardsOutcome then (lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).score
  else anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins feature

/-- The step of `featureValues` at `Rounded`. -/
abbrev valuesStep : Values Rounded → Nat → Values Rounded :=
  featureStep zero sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins

theorem valuesStep_eq (state : Values Rounded) (feature : Nat) :
    valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins state feature =
      ⟨state.values ++
          [valueOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature],
        state.bins ++ [(lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).bin -
            starts[feature]!],
        state.total + summandOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
            feature,
        widen zero (widen zero (widen zero (widen zero state.largest
          (lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).largest)
          (anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins feature))
          (valueOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature))
          (state.total + summandOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
              feature)⟩ := rfl

theorem values_eq (features : List Nat) (state : Values Rounded) :
    let result := features.foldl
        (valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins) state
    result.values = state.values ++
        features.map (valueOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins) ∧
      result.bins = state.bins ++
        features.map (fun feature =>
            (lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).bin -
          starts[feature]!) ∧
      result.total =
        (features.map (summandOf sign deviationWeight towardsOutcome scores deviations allowed starts
            instanceBins)).foldl (· + ·)
          state.total := by
  induction features generalizing state with
  | nil => simp
  | cons feature rest ih =>
    obtain ⟨hvalues, hbins, htotal⟩ := ih
        (valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts
      instanceBins state feature)
    simp only [List.foldl_cons, List.map_cons]
    refine ⟨by rw [hvalues, valuesStep_eq]; simp, by rw [hbins, valuesStep_eq]; simp, by rw [htotal, valuesStep_eq]⟩

theorem values_mono (features : List Nat) (state : Values Rounded) :
    state.largest.val ≤
      (features.foldl
          (valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins)
              state).largest.val
  := by
  induction features generalizing state with
  | nil => exact le_rfl
  | cons feature rest ih =>
    refine le_trans ?_ (ih _)
    rw [valuesStep_eq]
    exact (((le_widen _ _).trans (le_widen _ _)).trans (le_widen _ _)).trans (le_widen _ _)

theorem lowestOf_nonneg (feature : Nat) :
    0 ≤ (lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).largest.val :=
  lowest_largest_mono sign deviationWeight towardsOutcome scores deviations allowed _ ⟨_, zero, false, zero⟩

/-- The bounds of one feature, given the largest size after the feature. -/
structure FeatureBounds (feature : Nat) (largest : ℝ) : Prop where
  lowest : (lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).largest.val ≤ largest
  anchor_fixed : Fixed (anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins feature)
  anchor_le : |(anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins feature).val| ≤
      largest
  value_fixed : Fixed
      (valueOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature)
  value_le : |(valueOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature).val| ≤
      largest

theorem anchorOf_eq_round (feature : Nat) :
    ∃ exact : ℝ, anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins feature = mk
        (RoundedRun.round exact) := by
  unfold anchorOf
  split
  · exact ⟨_, robustScore_eq_round sign deviationWeight true _ _⟩
  · exact ⟨_, rfl⟩

theorem values_bounds (features : List Nat) (state : Values Rounded)
    (hstate : |state.total.val| ≤ state.largest.val)
    (hlast : (features.foldl
        (valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins)
      state).largest.val ≤ 2 ^ 1000) :
    let largest :=
      (features.foldl
          (valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins)
              state).largest.val
    (∀ feature ∈ features,
      FeatureBounds sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature largest) ∧
      ∀ count ≤ features.length,
        |(partialAt state.total
          (features.map (summandOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins))
              count).val| ≤
          largest := by
  induction features generalizing state with
  | nil =>
    simp only [List.foldl_nil, List.not_mem_nil, false_imp_iff, implies_true, List.length_nil, nonpos_iff_eq_zero,
      true_and]
    intro count hcount
    subst hcount
    simpa [partialAt] using hstate
  | cons feature rest ih =>
    simp only [List.foldl_cons] at hlast ⊢
    have hnext_eq := valuesStep_eq sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
        state feature
    set next := valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins state
        feature
    have hmono := values_mono sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins rest
        next
    have htotal_bound : (magnitude zero next.total).val ≤ next.largest.val := by
      rw [hnext_eq]; exact magnitude_le_widen _ _
    have htotal := bounded_of_magnitude_le (htotal_bound.trans hmono) hlast
    have hnext_total : |next.total.val| ≤ next.largest.val := by
      have hfixed : Fixed next.total := by rw [hnext_eq]; exact htotal.1
      exact (magnitude_val hfixed).symm.le.trans htotal_bound
    obtain ⟨hrest, hpartial⟩ := ih next hnext_total hlast
    have hvalue_bound : (magnitude zero
        (valueOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
        feature)).val ≤ next.largest.val := by
      rw [hnext_eq]; exact (magnitude_le_widen _ _).trans (le_widen _ _)
    have hanchor_bound : (magnitude zero
        (anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins
        feature)).val ≤ next.largest.val := by
      rw [hnext_eq]; exact ((magnitude_le_widen _ _).trans (le_widen _ _)).trans (le_widen _ _)
    have hlowest_bound :
        (lowestOf sign deviationWeight towardsOutcome scores deviations allowed starts feature).largest.val ≤
        next.largest.val := by
      rw [hnext_eq]
      exact (((nonneg_le_widen _ (lowestOf_nonneg sign deviationWeight towardsOutcome scores deviations allowed starts
        feature)).trans (le_widen _ _)).trans (le_widen _ _)).trans (le_widen _ _)
    obtain ⟨anchorExact, hanchor_eq⟩ :=
      anchorOf_eq_round sign deviationWeight towardsOutcome scores deviations starts instanceBins feature
    rw [hanchor_eq] at hanchor_bound
    have hanchor := bounded_of_magnitude_le (hanchor_bound.trans hmono) hlast
    have hvalue := bounded_of_magnitude_le (hvalue_bound.trans hmono) hlast
    refine ⟨fun other hother => ?_, fun count hcount => ?_⟩
    · rcases List.mem_cons.1 hother with rfl | hother
      · exact ⟨hlowest_bound.trans hmono, hanchor_eq ▸ hanchor.1, hanchor_eq ▸ hanchor.2, hvalue.1, hvalue.2⟩
      · exact hrest other hother
    · cases count with
      | zero =>
        simpa [partialAt] using hstate.trans
          (values_mono sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins
            (feature :: rest) state)
      | succ count =>
        have := hpartial count (by simpa using hcount)
        simpa [partialAt, hnext_eq] using this

/-! ## The partial sums -/

/-- The step of `prefixSums` at `Rounded`. -/
abbrev sumsStep (values : List Rounded) : Sums Rounded → Nat → Sums Rounded := sumStep zero values

theorem sums_eq (values : List Rounded) (order : List Nat) (state : Sums Rounded) :
    let result := order.foldl (sumsStep values) state
    result.sums = state.sums ++
      (List.range order.length).map (fun count => partialAt state.sum (order.map (values[·]!)) (count + 1)) := by
  induction order generalizing state with
  | nil => simp
  | cons index rest ih =>
    simp only [List.foldl_cons, List.length_cons]
    rw [ih, List.range_succ_eq_map]
    simp [sumsStep, sumStep, partialAt, Function.comp_def]

theorem sums_mono (values : List Rounded) (order : List Nat) (state : Sums Rounded) :
    state.largest.val ≤ (order.foldl (sumsStep values) state).largest.val := by
  induction order generalizing state with
  | nil => exact le_rfl
  | cons index rest ih => exact (le_widen state.largest _).trans (ih (sumsStep values state index))

theorem sums_bounds (values : List Rounded) (order : List Nat) (state : Sums Rounded)
    (hstate : |state.sum.val| ≤ state.largest.val)
    (hlast : (order.foldl (sumsStep values) state).largest.val ≤ 2 ^ 1000) :
    ∀ count ≤ order.length,
      |(partialAt state.sum (order.map (values[·]!)) count).val| ≤ (order.foldl (sumsStep values) state).largest.val
  := by
  induction order generalizing state with
  | nil =>
    intro count hcount
    simp only [List.length_nil, nonpos_iff_eq_zero] at hcount
    subst hcount
    simpa [partialAt] using hstate
  | cons index rest ih =>
    simp only [List.foldl_cons] at hlast ⊢
    set next := sumsStep values state index
    have hmono := sums_mono values rest next
    have hbound : (magnitude zero next.sum).val ≤ next.largest.val := magnitude_le_widen _ _
    have hsum := bounded_of_magnitude_le (hbound.trans hmono) hlast
    have hnext : |next.sum.val| ≤ next.largest.val := (magnitude_val hsum.1).symm.le.trans hbound
    intro count hcount
    cases count with
    | zero => simpa [partialAt] using hstate.trans ((le_widen _ _).trans hmono)
    | succ count =>
      have := ih next hnext hlast count (by simpa using hcount)
      simpa [partialAt, next, sumsStep, sumStep] using this

end EBaMlProofs.LocalExplanations.RoundedValues
