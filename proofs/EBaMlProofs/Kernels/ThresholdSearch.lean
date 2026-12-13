import Mathlib
import EBaMlKernels.ThresholdSearch
import EBaMlProofs.Kernels.Rust
import EBaMlProofs.Kernels.FeatureValues
import EBaMlProofs.Kernels.StableSort

/-!
# The Rust kernel of K3 and K4 refines the Lean kernel

`ebaml_kernels.threshold_search` is the Aeneas translation of the Rust function `threshold_search` of `rust/kernels`.
The theorem `threshold_search_spec` says that the Rust function does not fail when the bins of the features are in
bounds, and that it returns the answer `thresholdSearch` of the Lean kernel at `Float`. The binding `rust/binding`
checks the bounds before it calls the kernel, so the precondition holds for every call from Python.

The proof follows the steps of the kernel: `feature_values_spec` of `EBaMlProofs.Kernels.FeatureValues`, the sort
(`sort_descending_spec` and `insertionSort_eq_sortByValue`), and the three loops of this file:
`prefix_sums_loop_spec`, `first_passing_loop_spec` and `clear_of_threshold_loop_spec`.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.ThresholdSearch
open EBaMlProofs.Kernels.FeatureValues EBaMlProofs.Kernels.StableSort

namespace EBaMlProofs.Kernels.ThresholdSearch

open ebaml_kernels

/-! ## The partial sums -/

/-- The partial sums of the values in the order from the position `position` on, from a state. -/
def sumsFrom (values : List Float) (order : List Nat) (state : Sums Float) (position : Nat) : Sums Float :=
  (order.drop position).foldl (sumStep zero values) state

@[step]
theorem prefix_sums_loop_spec (values : Slice Float) (order : Slice Usize) (sums : alloc.vec.Vec Float)
    (sum largest : Float) (position : Usize)
    (horder : ∀ index ∈ order.val, index.val < values.length) (hlength : order.length < Usize.max)
    (hposition : position.val ≤ order.length) (hsums : sums.length = position.val + 1) :
    prefix_sums_loop values order sums sum largest position ⦃ result =>
      let state := sumsFrom values.val (order.val.map (·.val)) ⟨sums.val, sum, largest⟩ position.val
      result.1.val = state.sums ∧ result.2 = state.largest ⦄ := by
  unfold prefix_sums_loop
  dsimp only
  split
  · rename_i hless
    step as ⟨index, hindex⟩
    have hmember : index ∈ order.val := by rw [hindex]; exact List.getElem_mem _
    have hindex_lt := horder index hmember
    step as ⟨value, hvalue⟩
    step as ⟨largest1, hlargest1⟩
    step as ⟨sums1, hsums1⟩
    step as ⟨position1, hposition1⟩
    refine WP.spec_mono (prefix_sums_loop_spec values order sums1 _ largest1 position1 horder hlength
      (by scalar_tac) (by simp [hsums1, hsums, hposition1])) ?_
    intro result hresult
    have hdrop : (order.val.map (·.val)).drop position.val =
        index.val :: (order.val.map (·.val)).drop position1.val := by
      rw [hposition1]
      have hbound : position.val < (order.val.map (·.val)).length := by simpa using hless
      rw [List.drop_eq_getElem_cons hbound]
      simp [hindex]
    have hvalue' : values.val[index.val]! = value := by
      rw [hvalue]; exact getElem!_pos (↑values : List Float) index.val _
    simp only [sumsFrom, hdrop, List.foldl_cons, sumStep, hvalue', hlargest1] at hresult ⊢
    simpa [hsums1] using hresult
  · have hdone : (order.val.map (·.val)).drop position.val = [] := by
      simp only [List.drop_eq_nil_iff, List.length_map]; scalar_tac
    simp [sumsFrom, hdone]
termination_by order.length - position.val
decreasing_by all_goals scalar_tac

@[step]
theorem prefix_sums_spec (values : Slice Float) (order : Slice Usize)
    (horder : ∀ index ∈ order.val, index.val < values.length) (hlength : order.length < Usize.max) :
    prefix_sums values order ⦃ result =>
      let state := prefixSums zero values.val (order.val.map (·.val))
      result.sums.val = state.sums ∧ result.largest = state.largest ⦄ := by
  unfold prefix_sums
  step as ⟨sums, hsums⟩
  step as ⟨sums1, largest, hsums1, hlargest⟩
  simp only [sumsFrom, List.drop_zero, hsums] at hsums1 hlargest
  exact ⟨by simpa [prefixSums, zero] using hsums1, by simpa [prefixSums, zero] using hlargest⟩

/-! ## The first passing position -/

/-- The sum at `position` is above the threshold. -/
def passesAt (sums : List Float) (threshold : Float) (position : Nat) : Bool := !decide (sums[position]! ≤ threshold)

@[step]
theorem first_passing_loop_spec (sums : Slice Float) (threshold : Float) (first : Usize) (found : Bool)
    (count position : Usize) (hposition : position.val ≤ sums.length) :
    first_passing_loop sums threshold first found count position ⦃ result =>
      match (List.range' first.val (position.val - first.val)).find? (passesAt sums.val threshold) with
      | some passing => result.1 = true ∧ result.2.val = passing
      | none => result.1 = found ∧ result.2 = count ⦄ := by
  unfold first_passing_loop
  split
  · rename_i hgreater
    step as ⟨previous, hprevious⟩
    step as ⟨sum, hsum⟩
    have hsum' : sums.val[previous.val]! = sum := by rw [hsum]; exact getElem!_pos _ _ (by scalar_tac)
    have hsplit : List.range' first.val (position.val - first.val) =
        List.range' first.val (previous.val - first.val) ++ [previous.val] := by
      have hcount : position.val - first.val = (previous.val - first.val) + 1 := by scalar_tac
      rw [hcount, List.range'_concat]
      congr 2
      scalar_tac
    rw [hsplit, List.find?_append]
    split
    · rename_i hle
      refine WP.spec_mono (first_passing_loop_spec sums threshold first found count previous (by scalar_tac)) ?_
      intro result hresult
      have hnot : passesAt sums.val threshold previous.val = false := by simp [passesAt, hsum', hle]
      cases hfind : (List.range' first.val (previous.val - first.val)).find? (passesAt sums.val threshold) <;>
        rw [hfind] at hresult <;> clear hfind <;> simp_all
    · rename_i hle
      refine WP.spec_mono (first_passing_loop_spec sums threshold first true previous previous
        (by scalar_tac)) ?_
      intro result hresult
      have hpasses : passesAt sums.val threshold previous.val = true := by simp [passesAt, hsum', hle]
      cases hfind : (List.range' first.val (previous.val - first.val)).find? (passesAt sums.val threshold) <;>
        rw [hfind] at hresult <;> clear hfind <;> simp_all
  · have hdone : position.val - first.val = 0 := by scalar_tac
    simp [hdone]
termination_by position.val
decreasing_by all_goals scalar_tac

/-- The first passing position of the Lean kernel is the first position from `first` on whose sum is above the
threshold. -/
theorem firstPassing_eq (sums : List Float) (threshold : Float) (first : Nat) :
    firstPassing sums threshold first =
      (List.range' first (sums.length - first)).find? (passesAt sums threshold) := by
  unfold firstPassing
  by_cases hfirst : first ≤ sums.length
  · have hsplit : List.range sums.length = List.range' 0 first ++ List.range' first (sums.length - first) := by
      have happend := @List.range'_append_1 0 first (sums.length - first)
      rw [Nat.zero_add, Nat.add_sub_cancel' hfirst] at happend
      rw [List.range_eq_range', happend]
    rw [hsplit, List.find?_append]
    have hnone : (List.range' 0 first).find?
        (fun position => decide (first ≤ position) && !decide (sums[position]! ≤ threshold)) = none := by
      rw [List.find?_eq_none]
      intro position hposition
      simp only [List.mem_range'_1] at hposition
      simp [show ¬ first ≤ position by omega]
    rw [hnone, Option.none_or]
    apply List.find?_congr
    intro position hposition
    simp only [List.mem_range'_1] at hposition
    simp [passesAt, show first ≤ position by omega]
  · have hempty : sums.length - first = 0 := by omega
    rw [hempty, List.range'_zero, List.find?_nil, List.find?_eq_none]
    intro position hposition
    simp only [List.mem_range] at hposition
    simp [show ¬ first ≤ position by omega]

@[step]
theorem first_passing_spec (sums : Slice Float) (threshold : Float) (first : Usize) :
    first_passing sums threshold first ⦃ result =>
      result.found = (firstPassing sums.val threshold first.val).isSome ∧
        result.count.val = (firstPassing sums.val threshold first.val).getD 0 ⦄ := by
  unfold first_passing
  step as ⟨found, count, hresult⟩
  rw [firstPassing_eq]
  cases hfind : (List.range' first.val (sums.val.length - first.val)).find? (passesAt sums.val threshold) <;>
    simp_all

/-! ## The tolerance test -/

@[step]
theorem clear_of_threshold_loop_spec (sums : Slice Float) (threshold : Float) (passing : Passing)
    (tolerance : Float) (clear : Bool) (position : Usize) (answer : Option Nat)
    (hfound : passing.found = answer.isSome) (hcount : ∀ count, answer = some count → passing.count.val = count) :
    clear_of_threshold_loop sums threshold passing tolerance clear position ⦃ result =>
      result = (clear && (List.range' position.val (sums.length - position.val)).all
        (clearAt sums.val threshold answer tolerance)) ⦄ := by
  unfold clear_of_threshold_loop
  dsimp only
  split
  · rename_i hless
    have hsplit : List.range' position.val (sums.length - position.val) =
        position.val :: List.range' (position.val + 1) (sums.length - (position.val + 1)) := by
      have hcount : sums.length - position.val = (sums.length - (position.val + 1)) + 1 := by scalar_tac
      rw [hcount, List.range'_succ]
    have hrest : ∀ (next : Bool) (position1 : Usize), position1.val = position.val + 1 →
        next = (clear && clearAt sums.val threshold answer tolerance position.val) →
        clear_of_threshold_loop sums threshold passing tolerance next position1 ⦃ result =>
          result = (clear && (List.range' position.val (sums.length - position.val)).all
            (clearAt sums.val threshold answer tolerance)) ⦄ := by
      intro next position1 hposition1 hnext
      refine WP.spec_mono (clear_of_threshold_loop_spec sums threshold passing tolerance next position1 answer
        hfound hcount) ?_
      intro result hresult
      rw [hresult, hnext, hsplit, List.all_cons, hposition1, Bool.and_assoc]
    rcases answer with _ | count
    · simp only [Option.isSome_none] at hfound
      simp only [hfound, Bool.false_eq_true, ↓reduceIte]
      by_cases hclear : clear = true
      · subst hclear
        simp only [↓reduceIte]
        step as ⟨sum, hsum⟩
        step as ⟨position1, hposition1⟩
        refine hrest _ _ hposition1 ?_
        simp [clearAt, hsum, getElem!_pos (↑sums : List Float) position.val (by scalar_tac)]
      · simp only [Bool.not_eq_true] at hclear
        subst hclear
        simp only [Bool.false_eq_true, ↓reduceIte]
        step as ⟨position1, hposition1⟩
        refine hrest _ _ hposition1 ?_
        simp_all
    · simp only [Option.isSome_some] at hfound
      have hcount := hcount count rfl
      simp only [hfound, ↓reduceIte]
      by_cases hbefore : position.val < count
      · have hlt : position < passing.count := by scalar_tac
        simp only [hlt, ↓reduceIte]
        by_cases hclear : clear = true
        · subst hclear
          simp only [↓reduceIte]
          step as ⟨sum, hsum⟩
          step as ⟨position1, hposition1⟩
          refine hrest _ _ hposition1 ?_
          simp [clearAt, hsum, hbefore, getElem!_pos (↑sums : List Float) position.val (by scalar_tac)]
        · simp only [Bool.not_eq_true] at hclear
          subst hclear
          simp only [Bool.false_eq_true, ↓reduceIte]
          step as ⟨position1, hposition1⟩
          refine hrest _ _ hposition1 ?_
          simp_all
      · have hlt : ¬ position < passing.count := by scalar_tac
        simp only [hlt, ↓reduceIte]
        by_cases hat : position.val = count
        · have heq : position = passing.count := by scalar_tac
          simp only [show (position = passing.count) = True from eq_true heq, ↓reduceIte]
          by_cases hclear : clear = true
          · subst hclear
            simp only [↓reduceIte]
            step as ⟨sum, hsum⟩
            step as ⟨position1, hposition1⟩
            refine hrest _ _ hposition1 ?_
            simp [clearAt, hsum, hat, getElem!_pos (↑sums : List Float) count (by scalar_tac)]
          · simp only [Bool.not_eq_true] at hclear
            subst hclear
            simp only [Bool.false_eq_true, ↓reduceIte]
            step as ⟨position1, hposition1⟩
            refine hrest _ _ hposition1 ?_
            simp_all
        · have hne : ¬ position = passing.count := by scalar_tac
          simp only [hne, ↓reduceIte]
          step as ⟨position1, hposition1⟩
          refine hrest _ _ hposition1 ?_
          simp [clearAt, hbefore, hat]
  · have hdone : sums.length - position.val = 0 := by scalar_tac
    simp [hdone]
termination_by sums.length - position.val
decreasing_by all_goals scalar_tac

/-- The answer of the Rust loop as an option: the position if the loop found one. -/
def answerOf (passing : Passing) : Option Nat := if passing.found then some passing.count.val else none

@[step]
theorem clear_of_threshold_spec (sums : Slice Float) (threshold : Float) (passing : Passing) (tolerance : Float) :
    clear_of_threshold sums threshold passing tolerance ⦃ result =>
      result = clearOfThreshold sums.val threshold (answerOf passing) tolerance ⦄ := by
  unfold clear_of_threshold
  refine WP.spec_mono (clear_of_threshold_loop_spec sums threshold passing tolerance true 0#usize (answerOf passing)
    (by unfold answerOf; split <;> simp_all) (by unfold answerOf; split <;> simp_all)) ?_
  intro result hresult
  simp [hresult, clearOfThreshold, List.range_eq_range']

/-! ## The sort -/

theorem insertByValue_eq (values : List Float) (index : Nat) (sorted : List Nat) :
    insertByValue values index sorted = sorted.orderedInsert (keyLE values) index := by
  induction sorted with
  | nil => rfl
  | cons other rest ih =>
    simp only [insertByValue, List.orderedInsert_cons, keyLE, ih]
    by_cases hle : values[other]! ≤ values[index]! <;> simp

/-- The insertion sort of the code is the insertion sort of Mathlib by `keyLE`. -/
theorem insertionSort_eq_sortByValue (values : List Float) (count : Nat) :
    (List.range count).insertionSort (keyLE values) = sortByValue values count := by
  unfold sortByValue List.insertionSort
  congr
  funext index sorted
  exact (insertByValue_eq values index sorted).symm

/-! ## The lengths -/

theorem prefixSums_length (values : List Float) (order : List Nat) :
    (prefixSums zero values order).sums.length = order.length + 1 := by
  unfold prefixSums
  suffices hfold : ∀ (state : Sums Float),
      (order.foldl (sumStep zero values) state).sums.length = state.sums.length + order.length by
    simpa [Nat.add_comm] using hfold ⟨[zero], zero, zero⟩
  induction order with
  | nil => simp
  | cons index rest ih =>
    intro state
    simp only [List.foldl_cons, ih, sumStep, List.length_append, List.length_cons, List.length_nil]
    omega

theorem firstPassing_lt (sums : List Float) (threshold : Float) (first : Nat) :
    (firstPassing sums threshold first).getD 0 < sums.length ∨ sums = [] := by
  cases hfind : firstPassing sums threshold first with
  | none => cases sums <;> simp
  | some position =>
    left
    have hmember := List.mem_of_find?_eq_some hfind
    simpa using hmember

/-! ## The whole search -/

/-- The slice of a vector holds the values of the vector. -/
@[simp] theorem deref_val {T : Type} (vector : alloc.vec.Vec T) : (alloc.vec.Vec.deref vector).val = vector.val := by
  simp only [alloc.vec.Vec.deref, Slice.from]
  exact Data.ListN.ListN.from_to_inverse

/-- The Rust kernel of K3 and K4 refines the Lean kernel. If the bins of the features are in bounds, the Rust function
`threshold_search` does not fail (no overflow, no index out of bounds, no failed push), and it returns the answer of
`thresholdSearch` at `Float`: the order, the bins, the passing position, the total and the test. -/
theorem threshold_search_spec (scores deviations : Slice Float) (allowed : Slice Bool)
    (starts instance_bins : Slice Usize) (feature_count : Usize) (sign deviationWeight offset : Float)
        (towards_outcome : Bool)
    (first : Usize) (slack floor : Float)
    (hbounds : Bounds scores deviations allowed starts instance_bins feature_count) :
    threshold_search scores deviations allowed starts instance_bins feature_count sign deviationWeight offset
        towards_outcome first
      slack floor ⦃ result =>
      let answer := thresholdSearch zero scores.val deviations.val allowed.val (starts.val.map (·.val))
        (instance_bins.val.map
            (·.val)) feature_count.val sign deviationWeight offset towards_outcome first.val slack floor
      result.order.val.map (·.val) = answer.order ∧ result.bins.val.map (·.val) = answer.bins ∧
        answerOf ⟨result.found, result.count⟩ = answer.passing ∧ result.total = answer.total ∧
        result.certified = answer.certified ⦄ := by
  have hstarts := hbounds.starts_length
  have hcount_max : feature_count.val < Usize.max := by scalar_tac
  unfold threshold_search
  step as ⟨features, hvalues, hbins, htotal, hlargest⟩
  have hvalues_length : features.values.length = feature_count.val := by
    simp [alloc.vec.Vec.length, hvalues, featureValues_length]
  rw [show ∀ (first second : Float), (if towards_outcome then ok first else ok second : Result Float) =
    ok (if towards_outcome then first else second) from fun _ _ => by split <;> rfl]
  simp only [bind_ok]
  set threshold := if towards_outcome then Float.sub (Float.ofBits 0) (Float.add (Float.mul sign offset)
    features.total) else Float.add (Float.mul sign offset) features.total with hthreshold
  · step with sort_descending_spec as ⟨order, horder⟩
    · simp [alloc.vec.Vec.deref, hvalues_length]
    rw [deref_val] at horder
    have hperm := List.perm_insertionSort (keyLE features.values.val) (List.range feature_count.val)
    have horder_in : ∀ index ∈ order.val, index.val < features.values.length := by
      intro index hindex
      have hmapped : index.val ∈ order.val.map (·.val) := List.mem_map_of_mem hindex
      rw [horder, hperm.mem_iff, List.mem_range] at hmapped
      omega
    have horder_map_length : (order.val.map (·.val)).length = feature_count.val := by
      rw [horder, hperm.length_eq, List.length_range]
    have horder_length : order.length < Usize.max := by
      simp only [List.length_map] at horder_map_length
      scalar_tac
    step as ⟨sums, hsums, hsums_largest⟩
    · simpa using horder_in
    · simpa using horder_length
    step as ⟨widened1, hwidened1⟩
    step as ⟨widened2, hwidened2⟩
    step as ⟨largest, hlargest1⟩
    step as ⟨passing, hfound, hcount⟩
    step as ⟨certified, hcertified⟩
    simp only [deref_val] at hsums hsums_largest hfound hcount hcertified
    have hpassing : answerOf passing = firstPassing sums.sums.val threshold first.val := by
      unfold answerOf
      cases hfind : firstPassing sums.sums.val threshold first.val <;> simp_all
    have hsums_length : sums.sums.val.length = feature_count.val + 1 := by
      rw [hsums, prefixSums_length, horder_map_length]
    have hcount_lt : passing.count.val < sums.sums.length := by
      rcases firstPassing_lt sums.sums.val threshold first.val with hlt | hempty
      · rw [← hcount] at hlt; simpa using hlt
      · rw [hempty] at hsums_length; simp at hsums_length
    step as ⟨sum, hsum⟩
    have hsort : sortByValue features.values.val feature_count.val = order.val.map (·.val) := by
      rw [← insertionSort_eq_sortByValue, horder]
    have hgetD : (answerOf passing).getD 0 = passing.count.val := by rw [hpassing]; exact hcount.symm
    have hsum' : sums.sums.val[passing.count.val]! = sum := by
      rw [hsum]; exact getElem!_pos (↑sums.sums : List Float) passing.count.val (by simpa using hcount_lt)
    simp only [float_mul_eq, float_add_eq, float_sub_eq] at hthreshold hlargest1 hwidened2 hcertified ⊢
    simp only [thresholdSearch, ← hvalues, ← htotal, ← hlargest, ← hbins, hsort, ← hsums, ← hsums_largest,
      ← hwidened1, ← hwidened2, ← hlargest1, ← hthreshold, ← hpassing, ← hcertified]
    refine ⟨trivial, trivial, trivial, ?_, trivial⟩
    rw [hgetD, hsum']

end EBaMlProofs.Kernels.ThresholdSearch
