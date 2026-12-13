import Mathlib
import EBaMlKernels.MipEncoding
import EBaMlProofs.Kernels.FeatureValues

/-!
# The Rust kernel K11 of the linear model

`ebaml_kernels.scaled_rows`, `scaled_needs` and `picked` are the Aeneas translations of the Rust functions of the same
names in `rust/kernels`. `scaled_rows_spec`, `scaled_needs_spec` and `picked_spec` say that the Rust functions do not
fail and return `scaledRows`, `scaledNeeds` and `picked` at `Float`. `scaled_rows` needs a scale when it has a gain,
and `scaled_needs` needs a scale for each worst case. The proof follows the loop of each function.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.MipEncoding
open EBaMlProofs.Kernels.FeatureValues

namespace EBaMlProofs.Kernels.MipEncoding

open ebaml_kernels

/-- The translation writes `Float.div` for the division of `Float`. -/
theorem float_div_eq (first second : Float) : first.div second = first / second := rfl

/-- The translation writes `Float.sub` for the subtraction of `Float`. -/
theorem float_sub_eq (first second : Float) : first.sub second = first - second := rfl

/-! ## The coefficients -/

@[step]
theorem scaled_coefficient_spec (gain scale noise : Float) :
    scaled_coefficient gain scale noise ⦃ result =>
      result = scaledCoefficient FeatureValues.zero gain scale noise ⦄ := by
  unfold scaled_coefficient
  step as ⟨size, hsize⟩
  simp only [scaledCoefficient, float_div_eq] at hsize ⊢
  rw [← hsize]
  split <;> simp_all [WP.spec_ok]

/-- The coefficients of the gains from `start` on. -/
def rowsFrom (gains scales : List Float) (noise : Float) (start : Nat) : List Float :=
  (List.range' start (gains.length - start)).map fun index =>
    scaledCoefficient FeatureValues.zero gains[index]! scales[index % scales.length]! noise

@[step]
theorem scaled_rows_loop_spec (gains scales : Slice Float) (noise : Float) (margin_count : Usize)
    (rows : alloc.vec.Vec Float) (index : Usize) (hcount : margin_count.val = scales.length)
    (hscales : gains.length = 0 ∨ 0 < scales.length) (hindex : index.val ≤ gains.length)
    (hlength : rows.val.length ≤ index.val) :
    scaled_rows_loop gains scales noise margin_count rows index ⦃ result =>
      result.val = rows.val ++ rowsFrom gains.val scales.val noise index.val ⦄ := by
  unfold scaled_rows_loop
  dsimp only
  split
  · rename_i hloop
    have hmax : gains.length ≤ Usize.max := gains.property
    have hpositive : 0 < margin_count.val := by
      rcases hscales with hzero | hpositive
      · have hlt : index.val < gains.length := by scalar_tac
        omega
      · omega
    have hcount_rest : gains.length - index.val = (gains.length - (index.val + 1)) + 1 := by scalar_tac
    step as ⟨gain, hgain⟩
    step as ⟨margin, hmargin⟩
    have hmargin_lt : margin.val < scales.length := by
      rw [hmargin, ← hcount]
      exact Nat.mod_lt _ hpositive
    step as ⟨scale, hscale⟩
    step as ⟨coefficient, hcoefficient⟩
    step as ⟨pushed, hpushed⟩
    step as ⟨next_index, hnext_index⟩
    step as ⟨result, hresult⟩
    · simp only [hpushed, List.length_append, List.length_cons, List.length_nil, zero_add, Order.add_one_le_iff]
      scalar_tac
    rw [hresult, hpushed, hnext_index]
    simp only [rowsFrom, hcount_rest, List.range'_succ, List.map_cons, List.append_assoc,
      List.singleton_append]
    have hgain' : gains.val[index.val]! = gain := by
      rw [hgain, getElem!_pos gains.val _ (by scalar_tac)]
    have hmod : index.val % scales.val.length = margin.val := by
      rw [hmargin, hcount]
    have hscale' : scales.val[index.val % scales.val.length]! = scale := by
      rw [hscale, hmod, getElem!_pos scales.val _ hmargin_lt]
    congr 2
    rw [hcoefficient, hgain', hscale']
  · have hempty : gains.length - index.val = 0 := by scalar_tac
    simp [rowsFrom, hempty, WP.spec_ok]
termination_by gains.length - index.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `scaled_rows` returns `scaledRows`. -/
theorem scaled_rows_spec (gains scales : Slice Float) (noise : Float)
    (hscales : gains.length = 0 ∨ 0 < scales.length) :
    scaled_rows gains scales noise ⦃ result =>
      result.val = scaledRows FeatureValues.zero gains.val scales.val noise ⦄ := by
  unfold scaled_rows
  step as ⟨result, hresult⟩
  rw [hresult]
  simp [rowsFrom, scaledRows, List.range_eq_range']

/-! ## The needs -/

/-- The needs of the margins from `start` on. -/
def needsFrom (worst scales : List Float) (epsilon : Float) (start : Nat) : List Float :=
  (List.range' start (worst.length - start)).map fun margin => epsilon - worst[margin]! / scales[margin]!

@[step]
theorem scaled_needs_loop_spec (worst scales : Slice Float) (epsilon : Float) (needs : alloc.vec.Vec Float)
    (margin : Usize) (hscales : worst.length ≤ scales.length) (hmargin : margin.val ≤ worst.length)
    (hlength : needs.val.length ≤ margin.val) :
    scaled_needs_loop worst scales epsilon needs margin ⦃ result =>
      result.val = needs.val ++ needsFrom worst.val scales.val epsilon margin.val ⦄ := by
  unfold scaled_needs_loop
  dsimp only
  split
  · rename_i hloop
    have hmax : worst.length ≤ Usize.max := worst.property
    have hcount_rest : worst.length - margin.val = (worst.length - (margin.val + 1)) + 1 := by scalar_tac
    step as ⟨bad, hbad⟩
    step as ⟨scale, hscale⟩
    step as ⟨pushed, hpushed⟩
    step as ⟨next_margin, hnext_margin⟩
    step as ⟨result, hresult⟩
    · simp only [hpushed, FeatureValues.float_sub_eq, List.length_append, List.length_cons, List.length_nil, zero_add,
        Order.add_one_le_iff]
      scalar_tac
    rw [hresult, hpushed, hnext_margin]
    simp only [needsFrom, hcount_rest, List.range'_succ, List.map_cons, List.append_assoc,
      List.singleton_append]
    congr 2
    rw [hbad, hscale, float_sub_eq, float_div_eq, getElem!_pos worst.val _ (by scalar_tac),
      getElem!_pos scales.val _ (by scalar_tac)]
  · have hempty : worst.length - margin.val = 0 := by scalar_tac
    simp [needsFrom, hempty, WP.spec_ok]
termination_by worst.length - margin.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `scaled_needs` returns `scaledNeeds`. -/
theorem scaled_needs_spec (worst scales : Slice Float) (epsilon : Float) (hscales : worst.length ≤ scales.length) :
    scaled_needs worst scales epsilon ⦃ result =>
      result.val = scaledNeeds worst.val scales.val epsilon ⦄ := by
  unfold scaled_needs
  step as ⟨result, hresult⟩
  rw [hresult]
  simp [needsFrom, scaledNeeds, List.range_eq_range']

/-! ## The picks -/

@[step]
theorem picked_loop_spec (values : Slice Float) (threshold : Float) (picks : alloc.vec.Vec Usize) (index : Usize)
    (hindex : index.val ≤ values.length) (hlength : picks.val.length ≤ index.val) :
    picked_loop values threshold picks index ⦃ result =>
      result.val.map (·.val) = picks.val.map (·.val) ++ (List.range' index.val (values.length - index.val)).filter
        (fun position => !decide (values.val[position]! ≤ threshold)) ∧
      result.val.length ≤ values.length ⦄ := by
  unfold picked_loop
  dsimp only
  split
  · rename_i hloop
    have hmax : values.length ≤ Usize.max := values.property
    have hcount_rest : values.length - index.val = (values.length - (index.val + 1)) + 1 := by scalar_tac
    step as ⟨value, hvalue⟩
    have hlt : index.val < values.val.length := by scalar_tac
    split
    · rename_i hle
      step as ⟨next_index, hnext_index⟩
      step as ⟨result, hresult, hresult_length⟩
      refine ⟨?_, hresult_length⟩
      rw [hresult, hnext_index, hcount_rest, List.range'_succ, List.filter_cons]
      simp_all
    · rename_i hle
      step as ⟨pushed, hpushed⟩
      step as ⟨next_index, hnext_index⟩
      step as ⟨result, hresult, hresult_length⟩
      · simp only [hpushed, List.length_append, List.length_cons, List.length_nil, zero_add, Order.add_one_le_iff]
        scalar_tac
      refine ⟨?_, hresult_length⟩
      rw [hresult, hpushed, hnext_index, hcount_rest, List.range'_succ, List.filter_cons]
      simp_all
  · have hempty : values.length - index.val = 0 := by scalar_tac
    simp only [hempty, List.range'_zero, List.filter_nil, List.append_nil, WP.spec_ok, true_and]
    scalar_tac
termination_by values.length - index.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `picked` returns `picked`. -/
theorem picked_spec (values : Slice Float) (threshold : Float) :
    ebaml_kernels.picked values threshold ⦃ result =>
      result.val.map (·.val) = EBaMlKernels.MipEncoding.picked values.val threshold ⦄ := by
  unfold ebaml_kernels.picked
  step as ⟨result, hresult, _⟩
  rw [hresult]
  simp [EBaMlKernels.MipEncoding.picked, List.range_eq_range']

end EBaMlProofs.Kernels.MipEncoding
