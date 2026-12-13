import Mathlib
import EBaMlKernels.MulticlassCentring
import EBaMlProofs.Kernels.FeatureValues

/-!
# The Rust kernel K13 of the centring of scores

`ebaml_kernels.sum_scores`, `row_means` and `centre_rows` are the Aeneas translations of the Rust functions of the
same names in `rust/kernels`. `sum_scores_spec`, `row_means_spec` and `centre_rows_spec` say that the Rust functions
do not fail and return `sumScores`, `rowMeans` and `centreRows` at `Float`. The proof follows the loop of each
function. `row_means` needs a width that is not zero, and `centre_rows` needs one mean for each bin.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.MulticlassCentring
open EBaMlProofs.Kernels.FeatureValues

namespace EBaMlProofs.Kernels.MulticlassCentring

open ebaml_kernels

/-- The translation writes `Float.add` for the sum of `Float`. -/
theorem float_add_eq (first second : Float) : first.add second = first + second := rfl

/-- The translation writes `Float.sub` for the difference of `Float`. -/
theorem float_sub_eq (first second : Float) : first.sub second = first - second := rfl

/-- The translation writes `Float.div` for the quotient of `Float`. -/
theorem float_div_eq (first second : Float) : first.div second = first / second := rfl

/-! ## The sum of a bin -/

@[step]
theorem sum_scores_loop_spec (scores : Slice Float) (stop : Usize) (total : Float) (index : Usize)
    (hstop : stop.val ≤ scores.length) :
    sum_scores_loop scores stop total index ⦃ result =>
      result = sumScores scores.val index.val stop.val total ⦄ := by
  unfold sum_scores_loop
  split
  · rename_i hloop
    have hlt : index.val < scores.val.length := by scalar_tac
    have hrest : stop.val - index.val = (stop.val - (index.val + 1)) + 1 := by scalar_tac
    step as ⟨score, hscore⟩
    step as ⟨next_index, hnext_index⟩
    step as ⟨result, hresult⟩
    rw [hresult, hnext_index]
    simp only [sumScores, hrest, List.range'_succ, List.foldl_cons, float_add_eq]
    rw [hscore, getElem!_pos scores.val _ hlt]
  · have hempty : stop.val - index.val = 0 := by scalar_tac
    simp [sumScores, hempty, WP.spec_ok]
termination_by stop.val - index.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `sum_scores` returns `sumScores`. -/
theorem sum_scores_spec (scores : Slice Float) (start stop : Usize) (sum : Float)
    (hstop : stop.val ≤ scores.length) :
    sum_scores scores start stop sum ⦃ result => result = sumScores scores.val start.val stop.val sum ⦄ := by
  unfold sum_scores
  step as ⟨result, hresult⟩
  exact hresult

/-! ## The means -/

/-- The means of the bins from `start` on. -/
def meansFrom (scores : List Float) (width : Nat) (count : Float) (start : Nat) : List Float :=
  (List.range' start (scores.length / width - start)).map fun row =>
    sumScores scores (row * width) (row * width + width) FeatureValues.zero / count

@[step]
theorem row_means_loop_spec (scores : Slice Float) (width : Usize) (count : Float) (means : alloc.vec.Vec Float)
    (row : Usize) (hwidth : 0 < width.val) (hrow : row.val ≤ scores.length / width.val)
    (hlength : means.val.length ≤ row.val) :
    row_means_loop scores width count means row ⦃ result =>
      result.val = means.val ++ meansFrom scores.val width.val count row.val ⦄ := by
  unfold row_means_loop
  step as ⟨rows, hrows⟩
  split
  · rename_i hloop
    have hmax : scores.length ≤ Usize.max := scores.property
    have hbound : (row.val + 1) * width.val ≤ scores.length := by
      have hlt : row.val < scores.length / width.val := by scalar_tac
      calc (row.val + 1) * width.val ≤ (scores.length / width.val) * width.val :=
            Nat.mul_le_mul_right _ hlt
        _ ≤ scores.length := Nat.div_mul_le_self _ _
    have hrest : scores.length / width.val - row.val = (scores.length / width.val - (row.val + 1)) + 1 := by
      scalar_tac
    have hstart : row.val * width.val + width.val = (row.val + 1) * width.val := by ring
    step as ⟨start, hstart_val⟩
    step as ⟨stop, hstop_val⟩
    step as ⟨sum, hsum⟩
    step as ⟨pushed, hpushed⟩
    step as ⟨next_row, hnext_row⟩
    step as ⟨result, hresult⟩
    · simp only [hpushed, List.length_append, List.length_cons, List.length_nil, zero_add, Order.add_one_le_iff]
      scalar_tac
    rw [hresult, hpushed, hnext_row]
    simp only [meansFrom, hrest, List.range'_succ, List.map_cons, List.append_assoc, List.singleton_append]
    congr 2
    rw [float_div_eq, hsum, hstop_val, hstart_val, hstart]
  · have hempty : scores.length / width.val - row.val = 0 := by scalar_tac
    simp [meansFrom, hempty, WP.spec_ok]
termination_by scores.length / width.val - row.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `row_means` returns `rowMeans`. -/
@[step]
theorem row_means_spec (scores : Slice Float) (width : Usize) (count : Float) (hwidth : 0 < width.val) :
    row_means scores width count ⦃ result =>
      result.val = rowMeans FeatureValues.zero scores.val width.val count ⦄ := by
  unfold row_means
  step as ⟨result, hresult⟩
  rw [hresult]
  simp [meansFrom, rowMeans, List.range_eq_range']

/-! ## The centred scores -/

/-- The centred scores from the position `start` on. -/
def centredFrom (scores means : List Float) (width : Nat) (start : Nat) : List Float :=
  (List.range' start (scores.length - start)).map fun index => scores[index]! - means[index / width]!

@[step]
theorem centre_rows_loop_spec (scores means : Slice Float) (width : Usize) (centred : alloc.vec.Vec Float)
    (index : Usize) (hwidth : 0 < width.val) (hdivides : scores.length % width.val = 0)
    (hmeans : scores.length / width.val ≤ means.length)
    (hindex : index.val ≤ scores.length) (hlength : centred.val.length ≤ index.val) :
    centre_rows_loop scores means width centred index ⦃ result =>
      result.val = centred.val ++ centredFrom scores.val means.val width.val index.val ⦄ := by
  unfold centre_rows_loop
  dsimp only
  split
  · rename_i hloop
    have hmax : scores.length ≤ Usize.max := scores.property
    have hlt : index.val < scores.val.length := by scalar_tac
    have hrest : scores.length - index.val = (scores.length - (index.val + 1)) + 1 := by scalar_tac
    have hrow : index.val / width.val < means.length := by
      have hmul : scores.length / width.val * width.val = scores.length := Nat.div_mul_cancel
          (Nat.dvd_of_mod_eq_zero hdivides)
      have : index.val / width.val < scores.length / width.val := by
        rw [Nat.div_lt_iff_lt_mul hwidth, hmul]
        scalar_tac
      omega
    step as ⟨score, hscore⟩
    step as ⟨position, hposition⟩
    step as ⟨mean, hmean⟩
    step as ⟨pushed, hpushed⟩
    step as ⟨next_index, hnext_index⟩
    step as ⟨result, hresult⟩
    · simp only [hpushed, FeatureValues.float_sub_eq, List.length_append, List.length_cons, List.length_nil, zero_add,
        Order.add_one_le_iff]
      scalar_tac
    rw [hresult, hpushed, hnext_index]
    simp only [centredFrom, hrest, List.range'_succ, List.map_cons, List.append_assoc, List.singleton_append]
    congr 2
    have hposition_lt : position.val < means.val.length := by rw [hposition]; exact hrow
    rw [float_sub_eq, hscore, hmean, getElem!_pos scores.val _ hlt, ← hposition, getElem!_pos means.val _ hposition_lt]
  · have hempty : scores.length - index.val = 0 := by scalar_tac
    simp [centredFrom, hempty, WP.spec_ok]
termination_by scores.length - index.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `centre_rows` returns `centreRows`. -/
@[step]
theorem centre_rows_spec (scores means : Slice Float) (width : Usize) (hwidth : 0 < width.val)
    (hdivides : scores.length % width.val = 0) (hmeans : scores.length / width.val ≤ means.length) :
    centre_rows scores means width ⦃ result =>
      result.val = centreRows scores.val means.val width.val ⦄ := by
  unfold centre_rows
  step as ⟨result, hresult⟩
  rw [hresult]
  simp [centredFrom, centreRows, List.range_eq_range']

/-! ## The centred scores of a graph -/

/-- The Rust function `centre_scores` returns the scores minus the means of their bins. -/
theorem centre_scores_spec (scores : Slice Float) (width : Usize) (count : Float) (hwidth : 0 < width.val)
    (hdivides : scores.length % width.val = 0) :
    centre_scores scores width count ⦃ result =>
      result.val = centreRows scores.val (rowMeans FeatureValues.zero scores.val width.val count) width.val ⦄ := by
  unfold centre_scores
  step as ⟨means, hmeans⟩
  have hlength : (rowMeans FeatureValues.zero scores.val width.val count).length = scores.length / width.val := by
    simp [rowMeans]
  have hderef : (alloc.vec.Vec.deref means).val = means.val := Slice.from_val _ _
  step as ⟨result, hresult⟩
  rw [hresult, hderef, hmeans]

end EBaMlProofs.Kernels.MulticlassCentring
