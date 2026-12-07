import Mathlib
import EBaMlKernels.StableSort
import EBaMlProofs.Kernels.Rust
import EBaMlProofs.GraphSimplification.FloatOrder

/-!
# The Rust sort refines the stable sort of the kernels

`ebaml_kernels.sort_descending` is the Aeneas translation of the Rust function `sort_descending` of `rust/kernels`. The
theorem `sort_descending_spec` says that the Rust function does not fail when the slice holds at least `count` keys,
and that it returns the insertion sort `List.insertionSort` of Mathlib of the indices `0` to `count - 1`, by the
relation `keyLE`: the key of the second index is at most the key of the first.

`sort_descending_eq` then says that, when no key is a NaN or infinite, the result is `sortDescending` at `ℝ` of the
values of the keys: the merge sort of the Lean core library, which is stable. The proof uses the uniqueness lemma
`List.mergeSort_eq_insertionSort` of Mathlib: two stable sorts by a total and transitive relation give the same list.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.StableSort
open EBaMlProofs.GraphSimplification.FloatOrder
open FP.Native

namespace EBaMlProofs.Kernels.StableSort

open ebaml_kernels

/-! ## Insertion into a list -/

section Insert

variable {α : Type} (r : α → α → Prop) [DecidableRel r]

/-- If no index of `front` takes `item` before it, the insertion goes past all of `front`. -/
theorem orderedInsert_append_of_none (item : α) (front back : List α)
    (hnone : front.any (fun other => decide (r item other)) = false) :
    (front ++ back).orderedInsert r item = front ++ back.orderedInsert r item := by
  induction front with
  | nil => rfl
  | cons head rest ih =>
    simp only [List.any_cons, Bool.or_eq_false_iff, decide_eq_false_iff_not] at hnone
    simp [List.orderedInsert_of_not_le r _ hnone.1, ih hnone.2]

/-- If an index of `front` takes `item` before it, an index at the end of the list stays at the end. -/
theorem orderedInsert_append_of_some (item last : α) (front : List α)
    (hsome : front.any (fun other => decide (r item other)) = true) :
    (front ++ [last]).orderedInsert r item = front.orderedInsert r item ++ [last] := by
  induction front with
  | nil => simp at hsome
  | cons head rest ih =>
    by_cases hhead : r item head
    · simp [hhead]
    · simp only [List.any_cons, hhead, decide_false, Bool.false_or] at hsome
      simp [hhead, ih hsome]

/-- Two relations that agree on the items of a list give the same insertion. -/
theorem orderedInsert_congr (other : α → α → Prop) [DecidableRel other] (item : α) (items : List α)
    (hagree : ∀ entry ∈ items, (r item entry ↔ other item entry)) :
    items.orderedInsert r item = items.orderedInsert other item := by
  induction items with
  | nil => rfl
  | cons head rest ih =>
    have hhead := hagree head (by simp)
    simp only [List.orderedInsert_cons]
    rw [ih fun entry hentry => hagree entry (by simp [hentry])]
    by_cases hr : r item head <;> simp_all

/-- Two relations that agree on the items of a list give the same insertion sort. -/
theorem insertionSort_congr (other : α → α → Prop) [DecidableRel other] (items : List α)
    (hagree : ∀ first ∈ items, ∀ second ∈ items, (r first second ↔ other first second)) :
    items.insertionSort r = items.insertionSort other := by
  induction items with
  | nil => rfl
  | cons head rest ih =>
    simp only [List.insertionSort_cons]
    rw [ih fun first hfirst second hsecond => hagree first (by simp [hfirst]) second (by simp [hsecond])]
    apply orderedInsert_congr
    intro entry hentry
    exact hagree head (by simp) entry (by simp at hentry; simp [hentry])

end Insert

/-! ## The Rust functions -/

/-- The order of the sort: the key of `second` is at most the key of `first`, so `first` may come before `second`. -/
def keyLE (keys : List Float) (first second : Nat) : Prop := keys[second]! ≤ keys[first]!

instance (keys : List Float) : DecidableRel (keyLE keys) := fun _ _ => inferInstanceAs (Decidable (_ ≤ _))

/-- The insertion of `index` after the first `position` indices of `sorted`, as the loop holds it: the indices so far,
and whether `index` is placed. -/
def insertedPrefix (keys : List Float) (index : Nat) (front : List Nat) : List Nat :=
  if front.any (fun other => decide (keyLE keys index other)) then front.orderedInsert (keyLE keys) index else front

theorem insertedPrefix_of_none (keys : List Float) (index : Nat) (front : List Nat)
    (hnone : front.any (fun other => decide (keyLE keys index other)) = false) :
    insertedPrefix keys index front = front := by
  simp [insertedPrefix, hnone]

theorem insertedPrefix_length_le (keys : List Float) (index : Nat) (front : List Nat) :
    (insertedPrefix keys index front).length ≤ front.length + 1 := by
  unfold insertedPrefix
  split <;> simp [List.orderedInsert_length]

/-- One more index at the end: the loop appends it, after `index` if `index` goes before it. -/
theorem insertedPrefix_concat (keys : List Float) (index last : Nat) (front : List Nat) :
    insertedPrefix keys index (front ++ [last]) =
      if front.any (fun other => decide (keyLE keys index other)) then insertedPrefix keys index front ++ [last]
      else if keyLE keys index last then front ++ [index, last] else front ++ [last] := by
  by_cases hany : front.any (fun other => decide (keyLE keys index other))
  · simp only [insertedPrefix, List.any_append, hany, Bool.true_or, ite_true]
    exact orderedInsert_append_of_some _ _ _ _ hany
  · simp only [Bool.not_eq_true] at hany
    by_cases hlast : keyLE keys index last
    · simp [insertedPrefix, hany, hlast, orderedInsert_append_of_none _ _ _ _ hany]
    · simp [insertedPrefix, hany, hlast]

@[step]
theorem ordered_insert_loop_spec (keys : Slice Float) (sorted : Slice Usize) (index : Usize) (key : Float)
    (inserted : alloc.vec.Vec Usize) (placed : Bool) (position : Usize)
    (hkey : keys.val[index.val]! = key)
    (hsorted : ∀ other ∈ sorted.val, other.val < keys.length)
    (hlength : sorted.length < Usize.max)
    (hposition : position.val ≤ sorted.length)
    (hplaced : placed = ((sorted.val.take position.val).map (·.val)).any
      (fun other => decide (keyLE keys.val index.val other)))
    (hinserted : inserted.val.map (·.val) = insertedPrefix keys.val index.val
      ((sorted.val.take position.val).map (·.val))) :
    ordered_insert_loop keys sorted index key inserted placed position ⦃ result =>
      result.2 = (sorted.val.map (·.val)).any (fun other => decide (keyLE keys.val index.val other)) ∧
      result.1.val.map (·.val) = insertedPrefix keys.val index.val (sorted.val.map (·.val)) ⦄ := by
  unfold ordered_insert_loop
  dsimp only
  split
  · rename_i hloop
    have hposition_lt : position.val < sorted.length := by simpa using hloop
    step as ⟨other, hother⟩
    have hother_bound : other.val < keys.length := hsorted other (by rw [hother]; exact List.getElem_mem _)
    have htake : (sorted.val.take (position.val + 1)).map (·.val) =
        (sorted.val.take position.val).map (·.val) ++ [other.val] := by
      rw [List.take_succ_eq_append_getElem (by scalar_tac), List.map_append, hother]
      rfl
    have hinserted_length : inserted.length ≤ position.val + 1 := by
      have := congrArg List.length hinserted
      have := insertedPrefix_length_le keys.val index.val ((sorted.val.take position.val).map (·.val))
      simp only [List.length_map, List.length_take] at *
      scalar_tac
    split
    · rename_i hplaced_true
      step as ⟨inserted2, hinserted2⟩
      step as ⟨position1, hposition1⟩
      step as ⟨result, hresult, hresult'⟩
      · rw [hposition1, htake, List.any_append, ← hplaced, hplaced_true, Bool.true_or]
      · rw [hposition1, htake, insertedPrefix_concat, ← hplaced, hplaced_true, ← hinserted, hinserted2]
        simp
      · exact ⟨hresult, hresult'⟩
    · rename_i hplaced_false
      simp only [Bool.not_eq_true] at hplaced_false
      have hnone : ((sorted.val.take position.val).map (·.val)).any
          (fun other => decide (keyLE keys.val index.val other)) = false := by rw [← hplaced, hplaced_false]
      have hfront : inserted.val.map (·.val) = (sorted.val.take position.val).map (·.val) := by
        rw [hinserted, insertedPrefix_of_none _ _ _ hnone]
      have hfront_length : inserted.length = position.val := by
        have hlengths : inserted.val.length = min position.val sorted.val.length := by
          simpa using congrArg List.length hfront
        have hsorted_length : position.val ≤ sorted.val.length := hposition
        simp only [alloc.vec.Vec.length, hlengths]
        omega
      step as ⟨other_key, hother_key⟩
      have hkeyLE : keyLE keys.val index.val other.val ↔ other_key ≤ key := by
        rw [keyLE, ← hkey, hother_key, getElem!_pos keys.val other.val hother_bound]
      split
      · rename_i hle
        step as ⟨inserted2, hinserted2⟩
        have hinserted2_length : inserted2.length = position.val + 1 := by
          simp only [alloc.vec.Vec.length, hinserted2, List.length_append, List.length_singleton]
          simp only [alloc.vec.Vec.length] at hfront_length
          omega
        step as ⟨inserted3, hinserted3⟩
        step as ⟨position1, hposition1⟩
        step as ⟨result, hresult, hresult'⟩
        · rw [hposition1, htake, List.any_append, hnone]
          simp [hkeyLE.mpr hle]
        · rw [hposition1, htake, insertedPrefix_concat, hnone, ← hfront, hinserted3, hinserted2]
          simp [hkeyLE.mpr hle]
        · exact ⟨hresult, hresult'⟩
      · rename_i hle
        step as ⟨inserted3, hinserted3⟩
        step as ⟨position1, hposition1⟩
        step as ⟨result, hresult, hresult'⟩
        · rw [hposition1, htake, List.any_append, hnone, hplaced_false]
          simp [hkeyLE, hle]
        · rw [hposition1, htake, insertedPrefix_concat, hnone, ← hfront, hinserted3]
          simp [hkeyLE, hle]
        · exact ⟨hresult, hresult'⟩
  · rename_i hdone
    have hposition_eq : position.val = sorted.length := by scalar_tac
    rw [List.take_of_length_le (by simp [hposition_eq])] at hplaced hinserted
    simp only [WP.spec_ok]
    exact ⟨hplaced, hinserted⟩
termination_by sorted.length - position.val
decreasing_by all_goals scalar_tac

@[step]
theorem ordered_insert_spec (keys : Slice Float) (sorted : Slice Usize) (index : Usize)
    (hindex : index.val < keys.length)
    (hsorted : ∀ other ∈ sorted.val, other.val < keys.length)
    (hlength : sorted.length < Usize.max) :
    ordered_insert keys sorted index ⦃ result =>
      result.val.map (·.val) = (sorted.val.map (·.val)).orderedInsert (keyLE keys.val) index.val ⦄ := by
  unfold ordered_insert
  step as ⟨key, hkey⟩
  step as ⟨inserted, placed, hplaced, hinserted⟩
  · rw [hkey]
    exact getElem!_pos keys.val index.val hindex
  · simp
  · simp [insertedPrefix]
  · split
    · rename_i hplaced_true
      simp only [WP.spec_ok]
      rw [hinserted, insertedPrefix, ← hplaced, hplaced_true]
      rfl
    · rename_i hplaced_false
      simp only [Bool.not_eq_true] at hplaced_false
      have hnone : (sorted.val.map (·.val)).any (fun other => decide (keyLE keys.val index.val other)) = false := by
        rw [← hplaced, hplaced_false]
      have hfront : inserted.val.map (·.val) = sorted.val.map (·.val) := by
        rw [hinserted, insertedPrefix_of_none _ _ _ hnone]
      have hfront_length : inserted.length = sorted.length := by
        simpa [alloc.vec.Vec.length] using congrArg List.length hfront
      step as ⟨pushed, hpushed⟩
      rw [hpushed, List.map_append, hfront]
      simpa using (orderedInsert_append_of_none (keyLE keys.val) index.val (sorted.val.map (·.val)) [] hnone).symm

@[step]
theorem sort_descending_loop_spec (keys : Slice Float) (sorted : alloc.vec.Vec Usize) (index : Usize) (count : Nat)
    (hcount : count ≤ keys.length) (hindex : index.val ≤ count)
    (hsorted : sorted.val.map (·.val) =
      (List.range' index.val (count - index.val)).insertionSort (keyLE keys.val)) :
    sort_descending_loop keys sorted index ⦃ result =>
      result.val.map (·.val) = (List.range count).insertionSort (keyLE keys.val) ⦄ := by
  unfold sort_descending_loop
  split
  · rename_i hpositive
    step as ⟨previous, hprevious⟩
    have hmembers : ∀ other ∈ sorted.val, other.val < keys.length := by
      intro other hother
      have hmember : other.val ∈ (List.range' index.val (count - index.val)).insertionSort (keyLE keys.val) := by
        rw [← hsorted]
        exact List.mem_map_of_mem hother
      simp only [List.mem_insertionSort, List.mem_range'_1] at hmember
      omega
    have hsorted_length : sorted.length = count - index.val := by
      simpa [alloc.vec.Vec.length] using congrArg List.length hsorted
    have hderef : (alloc.vec.Vec.deref sorted).val = sorted.val := Slice.from_val _ _
    step as ⟨inserted, hinserted⟩
    refine sort_descending_loop_spec keys inserted previous count hcount (by scalar_tac) ?_
    rw [hinserted, hderef, hsorted]
    have hcount_previous : count - previous.val = (count - index.val) + 1 := by scalar_tac
    have hnext : previous.val + 1 = index.val := by scalar_tac
    rw [hcount_previous, List.range'_succ, List.insertionSort_cons, hnext]
  · have hzero : index.val = 0 := by scalar_tac
    simp only [WP.spec_ok]
    rw [hsorted, hzero, List.range_eq_range']
    simp
termination_by index.val
decreasing_by all_goals scalar_tac

/-- The Rust sort refines the insertion sort of Mathlib. If the slice holds at least `count` keys, `sort_descending`
does not fail (no overflow, no index out of bounds, no failed push), and it returns the insertion sort of the indices
`0` to `count - 1` by `keyLE`. -/
theorem sort_descending_spec (keys : Slice Float) (count : Usize) (hcount : count.val ≤ keys.length) :
    sort_descending keys count ⦃ result =>
      result.val.map (·.val) = (List.range count.val).insertionSort (keyLE keys.val) ⦄ := by
  unfold sort_descending
  exact sort_descending_loop_spec keys (alloc.vec.Vec.new Usize) count count.val hcount le_rfl (by simp)

/-! ## The link to the merge sort -/

/-- The real order of the sort: the value of `second` is at most the value of `first`. -/
def valueLE (values : ℕ → ℝ) (first second : ℕ) : Prop := values second ≤ values first

noncomputable instance (values : ℕ → ℝ) : DecidableRel (valueLE values) := fun _ _ =>
  inferInstanceAs (Decidable (_ ≤ _))

/-- The order of the sort with ties broken by the index, as `List.zipIdxLE` of the Lean core library breaks them: the
value of `second` is at most the value of `first`, and if the two values are equal, `first` is at most `second`. -/
def indexedLE (values : ℕ → ℝ) (first second : ℕ) : Prop :=
  valueLE values first second ∧ (¬ valueLE values second first ∨ first ≤ second)

noncomputable instance (values : ℕ → ℝ) : DecidableRel (indexedLE values) := fun _ _ =>
  inferInstanceAs (Decidable (_ ∧ (_ ∨ _)))

instance (values : ℕ → ℝ) : Std.Total (indexedLE values) where
  total first second := by
    unfold indexedLE valueLE
    rcases lt_trichotomy (values first) (values second) with hlt | heq | hgt
    · right; exact ⟨hlt.le, Or.inl (not_le.mpr hlt)⟩
    · rcases le_total first second with hle | hle
      · left; exact ⟨heq.ge, Or.inr hle⟩
      · right; exact ⟨heq.le, Or.inr hle⟩
    · left; exact ⟨hgt.le, Or.inl (not_le.mpr hgt)⟩

instance (values : ℕ → ℝ) : IsTrans ℕ (indexedLE values) where
  trans first second third hfirst hsecond := by
    unfold indexedLE valueLE at *
    refine ⟨le_trans hsecond.1 hfirst.1, ?_⟩
    by_cases hback : values first ≤ values third
    · right
      have hfirst_equal : values first = values second := le_antisymm (le_trans hback hsecond.1) hfirst.1
      have hsecond_equal : values second = values third := le_antisymm (hfirst_equal ▸ hback) hsecond.1
      rcases hfirst.2 with hnot | hle
      · exact absurd hfirst_equal.le hnot
      rcases hsecond.2 with hnot | hle'
      · exact absurd hsecond_equal.le hnot
      exact le_trans hle hle'
    · left; exact hback

instance (values : ℕ → ℝ) : Std.Antisymm (indexedLE values) where
  antisymm first second hfirst hsecond := by
    unfold indexedLE at *
    rcases hfirst.2 with hnot | hle
    · exact absurd hsecond.1 hnot
    rcases hsecond.2 with hnot | hle'
    · exact absurd hfirst.1 hnot
    omega

/-- The insertion sort of an increasing list does not depend on the tie break by the index: each index is inserted
into the sort of the larger indices. -/
theorem insertionSort_valueLE_eq (values : ℕ → ℝ) (items : List ℕ) (hincreasing : items.Pairwise (· < ·)) :
    items.insertionSort (valueLE values) = items.insertionSort (indexedLE values) := by
  induction items with
  | nil => rfl
  | cons head rest ih =>
    rw [List.pairwise_cons] at hincreasing
    simp only [List.insertionSort_cons]
    rw [ih hincreasing.2]
    apply orderedInsert_congr
    intro entry hentry
    have hlarger : head ≤ entry := (hincreasing.1 entry (by simpa using hentry)).le
    simp only [indexedLE, hlarger, or_true, and_true]

/-- The merge sort of the indices does not depend on the tie break by the index, because the merge sort is stable:
`List.mergeSort_zipIdx` of the Lean core library. -/
theorem mergeSort_valueLE_eq (values : ℕ → ℝ) (count : ℕ) :
    (List.range count).mergeSort (fun first second => decide (valueLE values first second)) =
      (List.range count).mergeSort (fun first second => decide (indexedLE values first second)) := by
  have hpairs : (List.range count).zipIdx = (List.range count).map fun index => (index, index) := by
    apply List.ext_getElem <;> simp
  rw [← List.mergeSort_zipIdx, hpairs, ← List.map_mergeSort (r := fun first second => decide (indexedLE values first
    second)), List.map_map]
  · exact List.map_id _
  · intro first _ second _
    simp only [List.zipIdxLE, indexedLE]
    by_cases hfirst : valueLE values first second <;> by_cases hsecond : valueLE values second first <;> simp [hfirst,
      hsecond]

/-- If the first `count` keys are finite, the insertion sort by `keyLE` is `sortDescending` at `ℝ` of their values. -/
theorem insertionSort_keyLE_eq (keys : List Float) (count : ℕ) (values : ℕ → ℝ)
    (hvalues : ∀ index < count, floatValue keys[index]! = some (values index)) :
    (List.range count).insertionSort (keyLE keys) = sortDescending values count := by
  rw [insertionSort_congr (keyLE keys) (valueLE values), insertionSort_valueLE_eq values _ List.pairwise_lt_range]
  · unfold sortDescending
    rw [← List.mergeSort_eq_insertionSort (indexedLE values) (List.range count)]
    exact (mergeSort_valueLE_eq values count).symm
  · intro first hfirst second hsecond
    simp only [List.mem_range] at hfirst hsecond
    exact float_le_iff (hvalues second hsecond) (hvalues first hfirst)

/-- The Rust sort is the stable sort of the kernels. If the slice holds at least `count` keys and none of the first
`count` keys is a NaN or infinite, `sort_descending` does not fail, and it returns `sortDescending` at `ℝ` of the values
of the keys: the merge sort of the Lean core library, from the largest value to the smallest, with the indices of equal
values in their order. -/
theorem sort_descending_eq (keys : Slice Float) (count : Usize) (hcount : count.val ≤ keys.length)
    (values : ℕ → ℝ) (hvalues : ∀ index < count.val, floatValue keys.val[index]! = some (values index)) :
    sort_descending keys count ⦃ result => result.val.map (·.val) = sortDescending values count.val ⦄ :=
  WP.spec_mono (sort_descending_spec keys count hcount) fun result hresult => by
    rw [hresult, insertionSort_keyLE_eq keys.val count.val values hvalues]

end EBaMlProofs.Kernels.StableSort
