import Mathlib
import EBaMlKernels.GroupStarts
import EBaMlProofs.Kernels.Rust
import EBaMlProofs.GraphSimplification.Model

/-!
# The Rust kernel K1 refines the Lean kernel K1

`ebaml_kernels.group_starts` is the Aeneas translation of the Rust function `group_starts` of `rust/kernels`. The
theorem `group_starts_spec` says that the Rust function does not fail when the slice holds `bin_count * width` scores,
and that it returns `groupStarts (rowsClose threshold)` of the rows. The binding `rust/binding` passes the
`bin_count * width` scores of a NumPy array, so the precondition holds for every call from Python.

`rust_float_groups` then carries `float_groups` of `EBaMlProofs.GraphSimplification.Model` over to the Rust code: the
groups are greedy, each bin inside a group is within the threshold plus half a unit in the last place of its anchor at
`ℝ`, and each bin that opens a group is not close to its anchor at `ℝ`.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.GroupStarts
open EBaMlProofs.GraphSimplification.Greedy
open EBaMlProofs.GraphSimplification.FloatOrder
open EBaMlProofs.GraphSimplification.Model
open FP.Native

namespace EBaMlProofs.Kernels.GroupStarts


open ebaml_kernels

/-- The row of `width` scores of the bin `bin`, read from the flat list `scores`. -/
def row (scores : List Float) (width bin : Nat) : List Float :=
  (List.range width).map fun column => scores[bin * width + column]!

/-- The rows of `binCount` bins, from the bin `first` on. -/
def rowsFrom (scores : List Float) (width first binCount : Nat) : List (List Float) :=
  (List.range' first (binCount - first)).map (row scores width)

/-- The closeness test of one column, as `rowsClose` computes it. -/
def columnClose (threshold anchorScore rowScore : Float) : Bool :=
  decide (anchorScore - rowScore ≤ threshold ∧ rowScore - anchorScore ≤ threshold)

@[step]
theorem rows_close_loop_spec (scores : Slice Float) (width : Usize) (threshold : Float)
    (anchor_start row_start : Usize) (close : Bool) (column : Usize)
    (hcolumn : column.val ≤ width.val)
    (hanchor : anchor_start.val + width.val ≤ scores.length)
    (hrow : row_start.val + width.val ≤ scores.length) :
    rows_close_loop scores width threshold anchor_start row_start close column ⦃ result =>
      result = (close && (List.range' column.val (width.val - column.val)).all fun index =>
        columnClose threshold scores.val[anchor_start.val + index]! scores.val[row_start.val + index]!) ⦄ := by
  unfold rows_close_loop
  split
  · step as ⟨anchor_index, hanchor_index⟩
    step as ⟨anchor_score, hanchor_score⟩
    step as ⟨row_index, hrow_index⟩
    step as ⟨row_score, hrow_score⟩
    have hstep : (if anchor_score.sub row_score ≤ threshold then
          (if row_score.sub anchor_score ≤ threshold then ok close else ok false) else ok false : Result Bool)
        = ok (close && columnClose threshold anchor_score row_score) := by
      unfold columnClose
      by_cases hfirst : anchor_score.sub row_score ≤ threshold <;>
        by_cases hsecond : row_score.sub anchor_score ≤ threshold <;>
        simp_all [HSub.hSub, Sub.sub]
    rw [hstep]
    step as ⟨next_column, hnext_column⟩
    step as ⟨result, hresult⟩
    rw [hresult]
    have hcount : width.val - column.val = (width.val - next_column.val) + 1 := by scalar_tac
    rw [hcount, List.range'_succ, List.all_cons, hnext_column]
    have hanchor_get : (↑scores : List Float)[anchor_start.val + column.val]! = anchor_score := by
      have hbound : anchor_start.val + column.val < (↑scores : List Float).length := by scalar_tac
      simp_all [getElem!_pos]
    have hrow_get : (↑scores : List Float)[row_start.val + column.val]! = row_score := by
      have hbound : row_start.val + column.val < (↑scores : List Float).length := by scalar_tac
      simp_all [getElem!_pos]
    rw [hanchor_get, hrow_get, Bool.and_assoc]
  · have hempty : width.val - column.val = 0 := by scalar_tac
    simp [hempty]
termination_by width.val - column.val
decreasing_by scalar_decr_tac

@[step]
theorem rows_close_spec (scores : Slice Float) (width anchor bin : Usize) (threshold : Float)
    (hanchor : anchor.val * width.val + width.val ≤ scores.length)
    (hbin : bin.val * width.val + width.val ≤ scores.length) :
    rows_close scores width anchor bin threshold ⦃ result =>
      result = rowsClose threshold (row scores.val width anchor.val) (row scores.val width bin.val) ⦄ := by
  unfold rows_close
  step as ⟨anchor_start, hanchor_start⟩
  step as ⟨row_start, hrow_start⟩
  step as ⟨result, hresult⟩
  rw [hresult]
  unfold rowsClose row
  rw [List.zip_map', List.all_map]
  simp [List.range_eq_range', columnClose, hanchor_start, hrow_start, Function.comp_def]

/-- A bin before `bin_count` has its row inside the slice. -/
theorem row_fits {scores : Slice Float} {bin_count width bin : Usize}
    (hfits : bin_count.val * width.val ≤ scores.length) (hbin : bin.val < bin_count.val) :
    bin.val * width.val + width.val ≤ scores.length := by
  have hmono := Nat.mul_le_mul_right width.val (Nat.succ_le_of_lt hbin)
  rw [Nat.succ_mul] at hmono
  omega

/-- The rows from the bin `bin` on start with the row of `bin`, when `bin` is before `binCount`. -/
theorem rowsFrom_cons (scores : List Float) (width bin binCount : Nat) (hbin : bin < binCount) :
    rowsFrom scores width bin binCount = row scores width bin :: rowsFrom scores width (bin + 1) binCount := by
  unfold rowsFrom
  have hcount : binCount - bin = (binCount - (bin + 1)) + 1 := by omega
  rw [hcount, List.range'_succ, List.map_cons]

@[step]
theorem group_starts_loop_spec (scores : Slice Float) (bin_count width : Usize) (threshold : Float)
    (starts : alloc.vec.Vec Usize) (anchor bin : Usize)
    (hfits : bin_count.val * width.val ≤ scores.length)
    (hanchor : anchor.val < bin.val)
    (hbin : bin.val ≤ bin_count.val)
    (hstarts : starts.length ≤ anchor.val + 1) :
    group_starts_loop scores bin_count width threshold starts anchor bin ⦃ result =>
      result.val.map (·.val) = starts.val.map (·.val) ++
        startsAfter (rowsClose threshold) (row scores.val width anchor.val)
          (rowsFrom scores.val width bin.val bin_count.val) bin.val ⦄ := by
  unfold group_starts_loop
  split
  · have hanchor_fits := row_fits hfits (show anchor.val < bin_count.val by scalar_tac)
    have hbin_fits := row_fits hfits (show bin.val < bin_count.val by scalar_tac)
    step as ⟨close, hclose⟩
    rw [rowsFrom_cons _ _ _ _ (by scalar_tac)]
    by_cases hb : close
    · simp only [hb, ite_true]
      step as ⟨next_bin, hnext_bin⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_bin]
      simp [startsAfter, ← hclose, hb]
    · simp only [hb, ite_false, Bool.false_eq_true]
      step as ⟨pushed, hpushed⟩
      step as ⟨next_bin, hnext_bin⟩
      step as ⟨result, hresult⟩
      · have hlength : pushed.val.length = starts.val.length + 1 := by simp [hpushed]
        scalar_tac
      · rw [hresult, hnext_bin, hpushed]
        simp [startsAfter, ← hclose, hb]
  · have hempty : bin_count.val - bin.val = 0 := by scalar_tac
    simp [rowsFrom, hempty, startsAfter]
termination_by bin_count.val - bin.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust kernel K1 refines the Lean kernel K1. If the slice holds the `bin_count * width` scores of the graph,
`group_starts` does not fail (no overflow, no index out of bounds, no failed push), and it returns the starts that
`groupStarts (rowsClose threshold)` computes from the rows of the graph. -/
theorem group_starts_spec (scores : Slice Float) (bin_count width : Usize) (threshold : Float)
    (hfits : bin_count.val * width.val ≤ scores.length) :
    group_starts scores bin_count width threshold ⦃ result =>
      result.val.map (·.val) =
        groupStarts (rowsClose threshold) (rowsFrom scores.val width.val 0 bin_count.val) ⦄ := by
  unfold group_starts
  split
  · simp_all [rowsFrom, groupStarts]
  · step as ⟨starts, hstarts⟩
    step as ⟨result, hresult⟩
    rw [hresult, hstarts, rowsFrom_cons _ _ 0 _ (by scalar_tac)]
    simp [groupStarts]

/-- The claims of `float_groups` hold for the groups of the Rust kernel K1. -/
theorem rust_float_groups {limit : Float} {bound : ℝ} (hlimit : floatValue limit = some bound)
    (scores : Slice Float) (bin_count width : Usize)
    (hfits : bin_count.val * width.val ≤ scores.length)
    (rowReals : List (List ℝ))
    (hrows : List.Forall₂ Values (rowsFrom scores.val width.val 0 bin_count.val) rowReals)
    (hover : ∀ (first second : ℕ) (hfirst : first < rowReals.length) (hsecond : second < rowReals.length),
      ∀ pair ∈ List.zip rowReals[first] rowReals[second], |pair.1 - pair.2| < binary64.overflowThreshold) :
    group_starts scores bin_count width limit ⦃ result =>
      IsGreedy (rowsClose limit) (rowsFrom scores.val width.val 0 bin_count.val) (result.val.map (·.val)) ∧
      ∀ (index anchor : ℕ) (hindex : index < rowReals.length) (hanchor : anchor < rowReals.length),
        IsAnchor (result.val.map (·.val)) index anchor →
          (index ∉ result.val.map (·.val) →
            ∀ pair ∈ List.zip rowReals[anchor] rowReals[index],
              |pair.1 - pair.2| ≤ bound + binary64.quantum (pair.1 - pair.2) / 2) ∧
          (index ∈ result.val.map (·.val) → rowsClose bound rowReals[anchor] rowReals[index] = false) ⦄ :=
  WP.spec_mono (group_starts_spec scores bin_count width limit hfits) fun result hresult => by
    rw [hresult]
    exact float_groups hlimit _ rowReals hrows hover

end EBaMlProofs.Kernels.GroupStarts
