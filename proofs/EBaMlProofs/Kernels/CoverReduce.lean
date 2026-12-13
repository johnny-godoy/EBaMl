import Mathlib
import EBaMlKernels.CoverReduce
import EBaMlProofs.Kernels.FeatureValues

/-!
# The Rust kernel K9 of the reduction

`ebaml_kernels.reduce_cover` is the Aeneas translation of the Rust function `reduce_cover` of `rust/kernels`.
`reduce_cover_spec` says that, if the bounds of the groups do not decrease and the rows of each group have their gains
inside the slice, the Rust function does not fail, and it returns `reduceCover` at `Float`. The proof follows the loops
of the helpers: `row_useful_loop_spec`, `row_dominates_loop_spec`, `row_kept_loop_spec`, `kept_rows_loop_spec` and
`reduce_cover_loop_spec`.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.CoverReduce
open EBaMlProofs.Kernels.FeatureValues

namespace EBaMlProofs.Kernels.CoverReduce

open ebaml_kernels

/-! ## One gain -/

/-- A row below `stop` has its gains inside the slice when the rows below `stop` have theirs inside it. -/
theorem fits_of_lt {length marginCount row stop : Nat} (hstop : stop * marginCount ≤ length) (hrow : row < stop) :
    row * marginCount + marginCount ≤ length := by
  have := Nat.mul_le_mul_right marginCount (Nat.succ_le_of_lt hrow)
  rw [Nat.succ_mul] at this
  omega

/-! ## The test of one row -/

@[step]
theorem row_useful_loop_spec (gains : Slice Float) (margin_count row : Usize) (useful : Bool) (margin : Usize)
    (hfit : row.val * margin_count.val + margin_count.val ≤ gains.length) :
    row_useful_loop gains margin_count row useful margin ⦃ result =>
      result = (useful || (List.range' margin.val (margin_count.val - margin.val)).any fun other =>
        !decide (gainAt gains.val margin_count.val row.val other ≤ FeatureValues.zero)) ⦄ := by
  unfold row_useful_loop
  split
  · rename_i hloop
    have hlength : gains.length ≤ Usize.max := gains.property
    step as ⟨start, hstart⟩
    step as ⟨index, hindex⟩
    step as ⟨gain, hgain⟩
    have hget : gainAt gains.val margin_count.val row.val margin.val = gain := by
      rw [hgain]
      simp only [gainAt]
      rw [getElem!_pos gains.val _ (by scalar_tac)]
      congr 1
      omega
    have hcount : margin_count.val - margin.val = (margin_count.val - (margin.val + 1)) + 1 := by scalar_tac
    split
    · rename_i hle
      step as ⟨next_margin, hnext_margin⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_margin, hcount, List.range'_succ, List.any_cons, hget]
      simp [hle]
    · rename_i hle
      step as ⟨next_margin, hnext_margin⟩
      step as ⟨result, hresult⟩
      rw [hresult, hcount, List.range'_succ, List.any_cons, hget]
      simp [hle]
  · have hempty : margin_count.val - margin.val = 0 := by scalar_tac
    simp [hempty]
termination_by margin_count.val - margin.val
decreasing_by all_goals scalar_decr_tac

@[step]
theorem row_useful_spec (gains : Slice Float) (margin_count row : Usize)
    (hfit : row.val * margin_count.val + margin_count.val ≤ gains.length) :
    row_useful gains margin_count row ⦃ result =>
      result = rowUseful FeatureValues.zero gains.val margin_count.val row.val ⦄ := by
  unfold row_useful
  step as ⟨result, hresult⟩
  rw [hresult]
  simp [rowUseful, List.range_eq_range']

/-! ## The dominance of one row over another -/

@[step]
theorem row_dominates_loop_spec (gains : Slice Float) (margin_count stronger weaker : Usize) (at_least larger : Bool)
    (margin : Usize) (hstrong : stronger.val * margin_count.val + margin_count.val ≤ gains.length)
    (hweak : weaker.val * margin_count.val + margin_count.val ≤ gains.length) :
    row_dominates_loop gains margin_count stronger weaker at_least larger margin ⦃ result =>
      result = ((at_least && (List.range' margin.val (margin_count.val - margin.val)).all fun other =>
          decide (gainAt gains.val margin_count.val weaker.val other ≤
            gainAt gains.val margin_count.val stronger.val other)),
        (larger || (List.range' margin.val (margin_count.val - margin.val)).any fun other =>
          !decide (gainAt gains.val margin_count.val stronger.val other ≤
            gainAt gains.val margin_count.val weaker.val other))) ⦄ := by
  unfold row_dominates_loop
  split
  · rename_i hloop
    have hlength : gains.length ≤ Usize.max := gains.property
    step as ⟨strong_start, hstrong_start⟩
    step as ⟨strong_index, hstrong_index⟩
    step as ⟨strong, hstrong_gain⟩
    step as ⟨weak_start, hweak_start⟩
    step as ⟨weak_index, hweak_index⟩
    step as ⟨weak, hweak_gain⟩
    have hget_strong : gainAt gains.val margin_count.val stronger.val margin.val = strong := by
      rw [hstrong_gain]
      simp only [gainAt]
      rw [getElem!_pos gains.val _ (by scalar_tac)]
      congr 1
      omega
    have hget_weak : gainAt gains.val margin_count.val weaker.val margin.val = weak := by
      rw [hweak_gain]
      simp only [gainAt]
      rw [getElem!_pos gains.val _ (by scalar_tac)]
      congr 1
      omega
    have hcount : margin_count.val - margin.val = (margin_count.val - (margin.val + 1)) + 1 := by scalar_tac
    split <;> split <;>
    · step as ⟨next_margin, hnext_margin⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_margin, hcount, List.range'_succ, List.all_cons, List.any_cons, hget_strong, hget_weak]
      simp_all
  · have hempty : margin_count.val - margin.val = 0 := by scalar_tac
    simp [hempty]
termination_by margin_count.val - margin.val
decreasing_by all_goals scalar_decr_tac

@[step]
theorem row_dominates_spec (gains : Slice Float) (margin_count stronger weaker : Usize)
    (hstrong : stronger.val * margin_count.val + margin_count.val ≤ gains.length)
    (hweak : weaker.val * margin_count.val + margin_count.val ≤ gains.length) :
    row_dominates gains margin_count stronger weaker ⦃ result =>
      result = rowDominates gains.val margin_count.val stronger.val weaker.val ⦄ := by
  unfold row_dominates
  step as ⟨at_least, larger, hat_least, hlarger⟩
  simp only [Bool.true_and, Bool.false_or, Nat.sub_zero] at hat_least hlarger
  simp only [rowDominates, List.range_eq_range', ← hat_least, ← hlarger]
  split <;> (try split) <;> simp_all [WP.spec_ok]

/-! ## The kept rows of one group -/

@[step]
theorem row_kept_loop_spec (gains : Slice Float) (margin_count stop row : Usize) (dominated : Bool) (other : Usize)
    (hstop : stop.val * margin_count.val ≤ gains.length) (hrow : row.val < stop.val) :
    row_kept_loop gains margin_count stop row dominated other ⦃ result =>
      result = (dominated || (List.range' other.val (stop.val - other.val)).any fun candidate =>
        rowUseful FeatureValues.zero gains.val margin_count.val candidate &&
          rowDominates gains.val margin_count.val candidate row.val) ⦄ := by
  unfold row_kept_loop
  split
  · rename_i hloop
    have hrow_fit := fits_of_lt hstop hrow
    have hother_fit := fits_of_lt hstop hloop
    have hcount : stop.val - other.val = (stop.val - (other.val + 1)) + 1 := by scalar_tac
    step as ⟨useful, huseful⟩
    split
    · rename_i htrue
      step as ⟨dominates, hdominates⟩
      split <;>
      · rename_i hdom
        step as ⟨next_other, hnext_other⟩
        step as ⟨result, hresult⟩
        rw [hresult, hnext_other, hcount, List.range'_succ, List.any_cons]
        simp_all
    · rename_i hfalse
      step as ⟨next_other, hnext_other⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_other, hcount, List.range'_succ, List.any_cons]
      simp_all
  · have hempty : stop.val - other.val = 0 := by scalar_tac
    simp [hempty]
termination_by stop.val - other.val
decreasing_by all_goals scalar_decr_tac

@[step]
theorem row_kept_spec (gains : Slice Float) (margin_count start stop row : Usize)
    (hstop : stop.val * margin_count.val ≤ gains.length) (hrow : row.val < stop.val) :
    row_kept gains margin_count start stop row ⦃ result =>
      result = rowKept FeatureValues.zero gains.val margin_count.val start.val stop.val row.val ⦄ := by
  unfold row_kept
  have hrow_fit := fits_of_lt hstop hrow
  step as ⟨dominated, hdominated⟩
  step as ⟨useful, huseful⟩
  simp only [rowKept, Bool.false_or] at hdominated ⊢
  rw [← hdominated, ← huseful]
  cases useful <;> cases dominated <;> simp [WP.spec_ok]

@[step]
theorem kept_rows_loop_spec (gains : Slice Float) (margin_count start stop : Usize) (rows : alloc.vec.Vec Usize)
    (row : Usize) (hstop : stop.val * margin_count.val ≤ gains.length) (hrow : row.val ≤ stop.val)
    (hlength : rows.val.length ≤ row.val) :
    kept_rows_loop gains margin_count start stop rows row ⦃ result =>
      result.val.map (·.val) = rows.val.map (·.val) ++ (List.range' row.val (stop.val - row.val)).filter
        (rowKept FeatureValues.zero gains.val margin_count.val start.val stop.val) ∧
      result.val.length ≤ stop.val ⦄ := by
  unfold kept_rows_loop
  split
  · rename_i hloop
    have hcount : stop.val - row.val = (stop.val - (row.val + 1)) + 1 := by scalar_tac
    have hmax : stop.val ≤ Usize.max := by scalar_tac
    step as ⟨kept, hkept⟩
    split
    · rename_i htrue
      step as ⟨pushed, hpushed⟩
      step as ⟨next_row, hnext_row⟩
      step as ⟨result, hresult, hresult_length⟩
      · simp only [hpushed, List.length_append, List.length_cons, List.length_nil, zero_add, Order.add_one_le_iff]
        scalar_tac
      refine ⟨?_, hresult_length⟩
      rw [hresult, hpushed, hnext_row, hcount, List.range'_succ, List.filter_cons]
      simp_all
    · rename_i hfalse
      step as ⟨next_row, hnext_row⟩
      step as ⟨result, hresult, hresult_length⟩
      refine ⟨?_, hresult_length⟩
      rw [hresult, hnext_row, hcount, List.range'_succ, List.filter_cons]
      simp_all
  · have hempty : stop.val - row.val = 0 := by scalar_tac
    simp only [hempty, List.range'_zero, List.filter_nil, List.append_nil, WP.spec_ok, true_and]
    scalar_tac
termination_by stop.val - row.val
decreasing_by all_goals scalar_decr_tac

@[step]
theorem kept_rows_spec (gains : Slice Float) (margin_count start stop : Usize) (kept : alloc.vec.Vec Usize)
    (hstop : stop.val * margin_count.val ≤ gains.length) (hstart : start.val ≤ stop.val)
    (hlength : kept.val.length ≤ start.val) :
    kept_rows gains margin_count start stop kept ⦃ result =>
      result.val.map (·.val) = kept.val.map (·.val) ++
        keptRows FeatureValues.zero gains.val margin_count.val start.val stop.val ∧
      result.val.length ≤ stop.val ⦄ := by
  unfold kept_rows
  exact kept_rows_loop_spec gains margin_count start stop kept start hstop hstart hlength

/-! ## The groups -/

/-- The bounds of the groups do not decrease. -/
def Sorted (bounds : Slice Usize) : Prop :=
  ∀ group, group + 1 < bounds.length → bounds.val[group]!.val ≤ bounds.val[group + 1]!.val

/-- The rows below each bound have their gains inside the slice. -/
def BoundsFit (gains : Slice Float) (margin_count : Usize) (bounds : Slice Usize) : Prop :=
  ∀ bound ∈ bounds.val, bound.val * margin_count.val ≤ gains.length

/-- A bound read from the values of the bounds is the value of the bound. -/
theorem map_val_get (bounds : List Usize) (group : Nat) (hgroup : group < bounds.length) :
    (bounds.map (·.val))[group]! = (bounds[group]!).val := by
  rw [getElem!_pos (bounds.map (·.val)) group (by simpa using hgroup), getElem!_pos bounds group hgroup]
  simp

/-- One step of the fold of `reduceCover`. -/
def groupStep (gains : List Float) (marginCount : Nat) (bounds : List Nat) (kept : List Nat) (group : Nat) :
    List Nat :=
  kept ++ keptRows FeatureValues.zero gains marginCount bounds[group]! bounds[group + 1]!

@[step]
theorem reduce_cover_loop_spec (gains : Slice Float) (margin_count : Usize) (bounds : Slice Usize)
    (kept : alloc.vec.Vec Usize) (group : Usize) (hsorted : Sorted bounds) (hfit : BoundsFit gains margin_count bounds)
    (hgroup : group.val = 0 ∨ group.val < bounds.length)
    (hlength : group.val < bounds.length → kept.val.length ≤ bounds.val[group.val]!.val) :
    reduce_cover_loop gains margin_count bounds kept group ⦃ result =>
      result.val.map (·.val) = (List.range' group.val (bounds.length - 1 - group.val)).foldl
        (groupStep gains.val margin_count.val (bounds.val.map (·.val))) (kept.val.map (·.val)) ⦄ := by
  unfold reduce_cover_loop
  have hmax : bounds.length ≤ Usize.max := bounds.property
  step as ⟨next_group, hnext_group⟩
  split
  · rename_i hloop
    have hgroup : group.val < bounds.length := by scalar_tac
    step as ⟨start, hstart⟩
    step as ⟨stop, hstop⟩
    have hstart_get : start = bounds.val[group.val]! := by
      rw [hstart, getElem!_pos bounds.val _ (by scalar_tac)]
    have hstop_get : stop = bounds.val[group.val + 1]! := by
      rw [getElem!_pos bounds.val _ (by scalar_tac), hstop]
      simp [hnext_group]
    have hstop_fit : stop.val * margin_count.val ≤ gains.length := by
      apply hfit
      rw [hstop]
      exact List.getElem_mem _
    have hle : start.val ≤ stop.val := by
      rw [hstart_get, hstop_get]
      exact hsorted group.val (by scalar_tac)
    have hkept_length : kept.val.length ≤ start.val := by
      rw [hstart_get]
      exact hlength hgroup
    step as ⟨next_kept, hnext_kept, hnext_length⟩
    step as ⟨result, hresult⟩
    have hcount : bounds.length - 1 - group.val = (bounds.length - 1 - (group.val + 1)) + 1 := by scalar_tac
    rw [hresult, hnext_kept, hnext_group, hcount, List.range'_succ, List.foldl_cons]
    congr 1
    simp only [groupStep, hstart_get, hstop_get]
    rw [map_val_get _ _ (by scalar_tac), map_val_get _ _ (by scalar_tac)]
  · have hempty : bounds.length - 1 - group.val = 0 := by scalar_tac
    simp [hempty]
termination_by bounds.length - group.val
decreasing_by all_goals scalar_decr_tac

/-! ## The Rust kernel K9 -/

/-- The Rust kernel K9 refines the Lean kernel K9. If the bounds of the groups do not decrease and the rows below each
bound have their gains inside the slice, `reduce_cover` does not fail, and it returns `reduceCover` at `Float`. -/
theorem reduce_cover_spec (gains : Slice Float) (margin_count : Usize) (bounds : Slice Usize)
    (hsorted : Sorted bounds) (hfit : BoundsFit gains margin_count bounds) :
    reduce_cover gains margin_count bounds ⦃ result =>
      result.val.map (·.val) = reduceCover FeatureValues.zero gains.val margin_count.val (bounds.val.map
          (·.val)) ⦄ := by
  unfold reduce_cover
  step as ⟨result, hresult⟩
  rw [hresult]
  simp only [reduceCover, List.range_eq_range', Nat.sub_zero, List.length_map, Slice.length]
  rfl

end EBaMlProofs.Kernels.CoverReduce
