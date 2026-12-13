import Mathlib
import EBaMlKernels.CoverCheck
import EBaMlProofs.Kernels.FeatureValues

/-!
# The Rust kernel K7 of the check of a set of picks

`ebaml_kernels.cover_check` is the Aeneas translation of the Rust function `cover_check` of `rust/kernels`.
`cover_check_spec` says that, if each pick has its gains inside the slice and the worst cases cover the margins, the
Rust function does not fail, and it returns `coverCheck` at `Float`. The proof follows the three loops of the function:
`margin_total_loop_spec` for the picks of one margin, `cover_check_loop0_spec` for the margins, and
`cover_check_loop1_spec` for the two tests.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.ThresholdSearch EBaMlKernels.CoverCheck
open EBaMlProofs.Kernels.FeatureValues

namespace EBaMlProofs.Kernels.CoverCheck

open ebaml_kernels

/-! ## The picks of one margin -/

/-- The total of one margin from the pick at `position` on, from a state. -/
def totalFrom (gains : List Float) (marginCount margin : Nat) (choices : List Nat) (state : Total Float)
    (position : Nat) : Total Float :=
  (choices.drop position).foldl (addStep FeatureValues.zero gains marginCount margin) state

/-- Each pick has its gains inside the slice of the gains. -/
def Fits (gains : Slice Float) (margin_count : Usize) (choices : Slice Usize) : Prop :=
  ∀ choice ∈ choices.val, choice.val * margin_count.val + margin_count.val ≤ gains.length

@[step]
theorem margin_total_loop_spec (gains : Slice Float) (margin_count : Usize) (choices : Slice Usize) (margin : Usize)
    (total size : Float) (position : Usize) (hfits : Fits gains margin_count choices)
    (hmargin : margin.val < margin_count.val) :
    margin_total_loop gains margin_count choices margin total size position ⦃ result =>
      result = ((totalFrom gains.val margin_count.val margin.val (choices.val.map (·.val)) ⟨total, size⟩
        position.val).total, (totalFrom gains.val margin_count.val margin.val (choices.val.map (·.val))
        ⟨total, size⟩ position.val).largest) ⦄ := by
  unfold margin_total_loop
  dsimp only
  split
  · rename_i hloop
    step as ⟨choice, hchoice⟩
    have hmem : choice ∈ choices.val := by
      rw [hchoice]
      exact List.getElem_mem _
    have hfit := hfits choice hmem
    have hlength : gains.length ≤ Usize.max := gains.property
    step as ⟨start, hstart⟩
    step as ⟨index, hindex⟩
    step as ⟨gain, hgain⟩
    step as ⟨next_size, hnext_size⟩
    step as ⟨next_position, hnext_position⟩
    step as ⟨result, hresult⟩
    have hposition : position.val < (choices.val.map (·.val)).length := by simp only [List.length_map]; scalar_tac
    have hdrop : (choices.val.map (·.val)).drop position.val =
        choice.val :: (choices.val.map (·.val)).drop (position.val + 1) := by
      rw [List.drop_eq_getElem_cons hposition]
      simp [hchoice]
    have hgain_get : (↑gains : List Float)[choice.val * margin_count.val + margin.val]! = gain := by
      have hbound : choice.val * margin_count.val + margin.val < (↑gains : List Float).length := by
        have : choice.val * margin_count.val + margin.val < gains.length := by omega
        simpa using this
      rw [getElem!_pos (↑gains : List Float) (choice.val * margin_count.val + margin.val) hbound, hgain]
      congr 1
      omega
    have hstep : totalFrom gains.val margin_count.val margin.val (choices.val.map (·.val)) ⟨total, size⟩ position.val =
        totalFrom gains.val margin_count.val margin.val (choices.val.map (·.val))
          ⟨total + gain, widen FeatureValues.zero size (total + gain)⟩ (position.val + 1) := by
      rw [totalFrom, hdrop, List.foldl_cons]
      simp only [addStep, hgain_get]
      rfl
    rw [hstep, hresult, hnext_position, hnext_size]
    simp
  · have hempty : (choices.val.map (·.val)).drop position.val = [] := by
      apply List.drop_eq_nil_of_le
      simp only [List.length_map]; scalar_tac
    simp [totalFrom, hempty]
termination_by choices.length - position.val
decreasing_by scalar_decr_tac

@[step]
theorem margin_total_spec (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize) (margin : Usize)
    (largest : Float) (hfits : Fits gains margin_count choices) (hmargin : margin.val < margin_count.val)
    (hworst : margin_count.val ≤ worst.length) :
    margin_total worst gains margin_count choices margin largest ⦃ result =>
      result = ((marginTotal FeatureValues.zero worst.val gains.val margin_count.val (choices.val.map (·.val))
        margin.val largest).total, (marginTotal FeatureValues.zero worst.val gains.val margin_count.val
        (choices.val.map (·.val)) margin.val largest).largest) ⦄ := by
  unfold margin_total
  step as ⟨total, htotal⟩
  step as ⟨size, hsize⟩
  step as ⟨result, hresult⟩
  have hworst_get : (↑worst : List Float)[margin.val]! = total := by
    have hbound : margin.val < (↑worst : List Float).length := by simpa using (show margin.val < worst.length by omega)
    rw [getElem!_pos (↑worst : List Float) margin.val hbound, htotal]
  rw [hresult, hsize]
  simp [totalFrom, marginTotal, hworst_get]

/-! ## The margins -/

/-- The totals of the margins `margin` to `marginCount - 1`, from a state. -/
def totalsFrom (worst gains : List Float) (marginCount : Nat) (choices : List Nat) (state : Totals Float)
    (margin : Nat) : Totals Float :=
  (List.range' margin (marginCount - margin)).foldl
    (totalsStep FeatureValues.zero worst gains marginCount choices) state

theorem totalsFrom_step (worst gains : List Float) (marginCount : Nat) (choices : List Nat) (state : Totals Float)
    {margin : Nat} (hmargin : margin < marginCount) :
    totalsFrom worst gains marginCount choices state margin =
      totalsFrom worst gains marginCount choices
        (totalsStep FeatureValues.zero worst gains marginCount choices state margin) (margin + 1) := by
  have hcount : marginCount - margin = (marginCount - (margin + 1)) + 1 := by omega
  rw [totalsFrom, hcount, List.range'_succ, List.foldl_cons]
  rfl

/-- Each margin from `margin` on appends one total. -/
theorem totalsFrom_length (worst gains : List Float) (marginCount : Nat) (choices : List Nat) (state : Totals Float)
    (margin : Nat) :
    (totalsFrom worst gains marginCount choices state margin).margins.length =
      state.margins.length + (marginCount - margin) := by
  induction h : marginCount - margin generalizing state margin with
  | zero =>
    have hempty : marginCount - margin = 0 := h
    simp [totalsFrom, hempty]
  | succ count ih =>
    rw [totalsFrom_step _ _ _ _ _ (by omega), ih _ (margin + 1) (by omega)]
    simp only [totalsStep, List.length_append, List.length_singleton]
    omega

@[step]
theorem cover_check_loop0_spec (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (margins : alloc.vec.Vec Float) (largest : Float) (margin : Usize) (hfits : Fits gains margin_count choices)
    (hworst : margin_count.val ≤ worst.length) (hmargin : margin.val ≤ margin_count.val)
    (hlength : margins.length = margin.val) :
    cover_check_loop0 worst gains margin_count choices margins largest margin ⦃ result =>
      result.1.val = (totalsFrom worst.val gains.val margin_count.val (choices.val.map (·.val))
        ⟨margins.val, largest⟩ margin.val).margins ∧
      result.2 = (totalsFrom worst.val gains.val margin_count.val (choices.val.map (·.val))
        ⟨margins.val, largest⟩ margin.val).largest ⦄ := by
  unfold cover_check_loop0
  split
  · rename_i hloop
    have hworst_max : worst.length ≤ Usize.max := worst.property
    step as ⟨total, size, htotal, hsize⟩
    step as ⟨pushed, hpushed⟩
    step as ⟨next_margin, hnext_margin⟩
    step as ⟨result, hresult_margins, hresult_largest⟩
    · simp only [alloc.vec.Vec.length, hpushed, List.length_append, List.length_cons, List.length_nil, zero_add]
      scalar_tac
    have hstep := totalsFrom_step worst.val gains.val margin_count.val (choices.val.map (·.val))
      ⟨margins.val, largest⟩ (show margin.val < margin_count.val by scalar_tac)
    rw [hstep]
    simp only [totalsStep, ← htotal, ← hsize]
    simp only [hpushed, hnext_margin] at hresult_margins hresult_largest
    exact ⟨hresult_margins, hresult_largest⟩
  · have hempty : margin_count.val - margin.val = 0 := by scalar_tac
    simp [totalsFrom, hempty]
termination_by margin_count.val - margin.val
decreasing_by scalar_decr_tac

/-! ## The two tests -/

/-- One step of the two tests of the check. -/
def flagStep (tolerance : Float) (flags : Bool × Bool) (total : Float) : Bool × Bool :=
  (flags.1 && !decide (total ≤ FeatureValues.zero),
    flags.2 && !decide (magnitude FeatureValues.zero total ≤ tolerance))

/-- The tests of the totals from `position` on, from a state. -/
def flagsFrom (tolerance : Float) (margins : List Float) (flags : Bool × Bool) (position : Nat) : Bool × Bool :=
  (margins.drop position).foldl (flagStep tolerance) flags

@[step]
theorem cover_check_loop1_spec (margin_count : Usize) (margins : alloc.vec.Vec Float) (tolerance : Float)
    (sufficient certified : Bool) (position : Usize) (hlength : margins.length = margin_count.val) :
    cover_check_loop1 margin_count margins tolerance sufficient certified position ⦃ result =>
      result = flagsFrom tolerance margins.val (sufficient, certified) position.val ⦄ := by
  unfold cover_check_loop1
  split
  · rename_i hloop
    step as ⟨total, htotal⟩
    have hposition : position.val < margins.val.length := by
      have : margins.val.length = margin_count.val := hlength
      scalar_tac
    have hdrop : margins.val.drop position.val = total :: margins.val.drop (position.val + 1) := by
      rw [List.drop_eq_getElem_cons hposition, htotal]
    split
    · rename_i hsufficient
      split
      · rename_i hcertified
        step as ⟨size, hsize⟩
        step as ⟨next_position, hnext_position⟩
        step as ⟨result, hresult⟩
        rw [hresult, hnext_position, flagsFrom, flagsFrom, hdrop, List.foldl_cons, hsize]
        simp [flagStep, hsufficient, hcertified]
      · rename_i hcertified
        step as ⟨next_position, hnext_position⟩
        step as ⟨result, hresult⟩
        rw [hresult, hnext_position, flagsFrom, flagsFrom, hdrop, List.foldl_cons]
        simp [flagStep, hsufficient, hcertified]
    · rename_i hsufficient
      split
      · rename_i hcertified
        step as ⟨size, hsize⟩
        step as ⟨next_position, hnext_position⟩
        step as ⟨result, hresult⟩
        rw [hresult, hnext_position, flagsFrom, flagsFrom, hdrop, List.foldl_cons, hsize]
        simp [flagStep, hsufficient, hcertified]
      · rename_i hcertified
        step as ⟨next_position, hnext_position⟩
        step as ⟨result, hresult⟩
        rw [hresult, hnext_position, flagsFrom, flagsFrom, hdrop, List.foldl_cons]
        simp [flagStep, hsufficient, hcertified]
  · have hempty : margins.val.drop position.val = [] := by
      apply List.drop_eq_nil_of_le
      have : margins.val.length = margin_count.val := hlength
      scalar_tac
    simp [flagsFrom, hempty]
termination_by margin_count.val - position.val
decreasing_by all_goals scalar_decr_tac

/-- The two tests over a list are the two `List.all`, and-ed with the flags they start from. -/
theorem foldl_flagStep (tolerance : Float) (totals : List Float) (flags : Bool × Bool) :
    totals.foldl (flagStep tolerance) flags =
      (flags.1 && totals.all (fun total => !decide (total ≤ FeatureValues.zero)),
        flags.2 && totals.all (fun total => !decide (magnitude FeatureValues.zero total ≤ tolerance))) := by
  induction totals generalizing flags with
  | nil => simp
  | cons total rest ih =>
    rw [List.foldl_cons, ih]
    simp only [flagStep, List.all_cons, Bool.and_assoc]

/-! ## The Rust kernel K7 -/

/-- The Rust kernel K7 refines the Lean kernel K7. If each pick has its gains inside the slice and the slice of the
worst cases holds a value for each margin, `cover_check` does not fail, and it returns `coverCheck` at `Float`. -/
theorem cover_check_spec (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (slack floor : Float) (hfits : Fits gains margin_count choices) (hworst : margin_count.val ≤ worst.length) :
    cover_check worst gains margin_count choices slack floor ⦃ result =>
      let check := coverCheck FeatureValues.zero worst.val gains.val margin_count.val (choices.val.map (·.val))
        slack floor
      result.margins.val = check.margins ∧ result.sufficient = check.sufficient ∧
        result.certified = check.certified ∧ result.largest = check.largest ⦄ := by
  unfold cover_check
  step as ⟨margins, largest, hmargins, hlargest⟩
  · simp [alloc.vec.Vec.with_capacity]
  step as ⟨sufficient, certified, hflags⟩
  · have := totalsFrom_length worst.val gains.val margin_count.val (choices.val.map (·.val))
      ⟨[], FeatureValues.zero⟩ 0
    simpa [alloc.vec.Vec.with_capacity, alloc.vec.Vec.length, hmargins] using this
  have htotals : totalsFrom worst.val gains.val margin_count.val (choices.val.map (·.val))
      ⟨(alloc.vec.Vec.with_capacity Float margin_count).val, FeatureValues.zero⟩ 0 =
      totals FeatureValues.zero worst.val gains.val margin_count.val (choices.val.map (·.val)) := by
    simp [totalsFrom, totals, alloc.vec.Vec.with_capacity, List.range_eq_range']
  rw [htotals] at hmargins hlargest
  rw [flagsFrom, List.drop_zero, foldl_flagStep, hmargins, hlargest] at hflags
  simp only [Prod.mk.injEq, Bool.true_and] at hflags
  simp only [coverCheck, hmargins, hlargest, hflags, float_mul_eq, float_add_eq, and_self]

end EBaMlProofs.Kernels.CoverCheck
