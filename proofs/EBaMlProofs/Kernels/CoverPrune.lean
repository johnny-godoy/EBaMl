import Mathlib
import EBaMlKernels.CoverPrune
import EBaMlProofs.Kernels.CoverCheck

/-!
# The Rust kernel K8 of the removal pass

`ebaml_kernels.prune_cover` is the Aeneas translation of the Rust function `prune_cover` of `rust/kernels`.
`prune_cover_spec` says that, if each pick has its gains inside the slice and the worst cases cover the margins, the
Rust function does not fail, and it returns `pruneCover` at `Float`. The proof follows the loops of the helpers:
`cover_sufficient_loop_spec` for the test of a set, `copy_picks_loop_spec` for the copy of the picks,
`without_pick_loop_spec` for the removal of one pick, and `prune_cover_loop_spec` for the pass.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.ThresholdSearch EBaMlKernels.CoverCheck EBaMlKernels.CoverPrune
open EBaMlProofs.Kernels.FeatureValues EBaMlProofs.Kernels.CoverCheck

namespace EBaMlProofs.Kernels.CoverPrune

open ebaml_kernels

/-! ## The test of a set -/

/-- The test of one margin: its total is above zero. -/
def marginAbove (worst gains : List Float) (marginCount : Nat) (choices : List Nat) (margin : Nat) : Bool :=
  !decide ((marginTotal FeatureValues.zero worst gains marginCount choices margin FeatureValues.zero).total ≤
    FeatureValues.zero)

@[step]
theorem cover_sufficient_loop_spec (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (sufficient : Bool) (margin : Usize) (hfits : Fits gains margin_count choices)
    (hworst : margin_count.val ≤ worst.length) :
    cover_sufficient_loop worst gains margin_count choices sufficient margin ⦃ result =>
      result = (sufficient && (List.range' margin.val (margin_count.val - margin.val)).all
        (marginAbove worst.val gains.val margin_count.val (choices.val.map (·.val)))) ⦄ := by
  unfold cover_sufficient_loop
  split
  · rename_i hloop
    step as ⟨total, size, htotal, hsize⟩
    have hcount : margin_count.val - margin.val = (margin_count.val - (margin.val + 1)) + 1 := by scalar_tac
    split
    · rename_i hsufficient
      step as ⟨next_margin, hnext_margin⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_margin, hcount, List.range'_succ, List.all_cons]
      simp [marginAbove, ← htotal, hsufficient]
    · rename_i hsufficient
      step as ⟨next_margin, hnext_margin⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_margin]
      simp [hsufficient]
  · have hempty : margin_count.val - margin.val = 0 := by scalar_tac
    simp [hempty]
termination_by margin_count.val - margin.val
decreasing_by all_goals scalar_decr_tac

@[step]
theorem cover_sufficient_spec (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (hfits : Fits gains margin_count choices) (hworst : margin_count.val ≤ worst.length) :
    cover_sufficient worst gains margin_count choices ⦃ result =>
      result = coverSufficient FeatureValues.zero worst.val gains.val margin_count.val (choices.val.map (·.val)) ⦄ := by
  unfold cover_sufficient
  step as ⟨result, hresult⟩
  rw [hresult]
  simp only [Bool.true_and, Nat.sub_zero, coverSufficient, List.range_eq_range']
  rfl

/-! ## The copy and the removal of one pick -/

@[step]
theorem copy_picks_loop_spec (choices : Slice Usize) (copy : alloc.vec.Vec Usize) (position : Usize)
    (hlength : copy.val.length = position.val) :
    copy_picks_loop choices copy position ⦃ result => result.val = copy.val ++ choices.val.drop position.val ⦄ := by
  unfold copy_picks_loop
  dsimp only
  split
  · rename_i hloop
    have hmax : choices.length ≤ Usize.max := choices.property
    step as ⟨choice, hchoice⟩
    step as ⟨pushed, hpushed⟩
    step as ⟨next_position, hnext_position⟩
    step as ⟨result, hresult⟩
    · simp only [hpushed, List.length_append, hlength, List.length_cons, List.length_nil, zero_add]
      scalar_tac
    have hposition : position.val < choices.val.length := by scalar_tac
    rw [hresult, hpushed, hnext_position, List.drop_eq_getElem_cons hposition, hchoice]
    simp
  · have hempty : choices.val.drop position.val = [] := by
      apply List.drop_eq_nil_of_le
      scalar_tac
    simp [hempty]
termination_by choices.length - position.val
decreasing_by scalar_decr_tac

@[step]
theorem copy_picks_spec (choices : Slice Usize) :
    copy_picks choices ⦃ result => result.val = choices.val ⦄ := by
  unfold copy_picks
  step as ⟨result, hresult⟩
  · simp [alloc.vec.Vec.with_capacity]
  simpa [alloc.vec.Vec.with_capacity] using hresult

@[step]
theorem without_pick_loop_spec (choices : Slice Usize) (pick : Usize) (kept : alloc.vec.Vec Usize) (position : Usize)
    (hlength : kept.val.length ≤ position.val) :
    without_pick_loop choices pick kept position ⦃ result =>
      result.val = kept.val ++ (choices.val.drop position.val).filter (· != pick) ⦄ := by
  unfold without_pick_loop
  dsimp only
  split
  · rename_i hloop
    have hmax : choices.length ≤ Usize.max := choices.property
    have hposition : position.val < choices.val.length := by scalar_tac
    step as ⟨choice, hchoice⟩
    have hdrop : choices.val.drop position.val = choice :: choices.val.drop (position.val + 1) := by
      rw [List.drop_eq_getElem_cons hposition, hchoice]
    split
    · rename_i hother
      step as ⟨pushed, hpushed⟩
      step as ⟨next_position, hnext_position⟩
      step as ⟨result, hresult⟩
      · simp only [hpushed, List.length_append, List.length_cons, List.length_nil, zero_add, Order.add_one_le_iff]
        scalar_tac
      rw [hresult, hpushed, hnext_position, hdrop, List.filter_cons]
      simp [hother]
    · rename_i hother
      step as ⟨next_position, hnext_position⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_position, hdrop, List.filter_cons]
      simp_all
  · have hempty : choices.val.drop position.val = [] := by
      apply List.drop_eq_nil_of_le
      scalar_tac
    simp [hempty]
termination_by choices.length - position.val
decreasing_by all_goals scalar_decr_tac

@[step]
theorem without_pick_spec (choices : Slice Usize) (pick : Usize) :
    without_pick choices pick ⦃ result => result.val = choices.val.filter (· != pick) ⦄ := by
  unfold without_pick
  step as ⟨result, hresult⟩
  · simp [alloc.vec.Vec.with_capacity]
  rw [hresult]
  simp [alloc.vec.Vec.with_capacity]

/-- The removal of one pick commutes with the values of the picks. -/
theorem map_filter_ne (picks : List Usize) (pick : Usize) :
    (picks.filter (· != pick)).map (·.val) = (picks.map (·.val)).filter (· != pick.val) := by
  rw [List.filter_map]
  congr 1

/-! ## The removal pass -/

/-- The picks of a sublist of the picks have their gains inside the slice. -/
theorem fits_of_subset {gains : Slice Float} {margin_count : Usize} {choices picks : Slice Usize}
    (hfits : Fits gains margin_count choices) (hsubset : ∀ pick ∈ picks.val, pick ∈ choices.val) :
    Fits gains margin_count picks :=
  fun pick hpick => hfits pick (hsubset pick hpick)

@[step]
theorem prune_cover_loop_spec (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (kept : alloc.vec.Vec Usize) (position : Usize) (hfits : Fits gains margin_count choices)
    (hworst : margin_count.val ≤ worst.length) (hposition : position.val ≤ choices.length)
    (hkept : ∀ pick ∈ kept.val, pick ∈ choices.val) :
    prune_cover_loop worst gains margin_count choices kept position ⦃ result =>
      result.val.map (·.val) = ((choices.val.take position.val).map (·.val)).reverse.foldl
        (pruneStep FeatureValues.zero worst.val gains.val margin_count.val) (kept.val.map (·.val)) ⦄ := by
  unfold prune_cover_loop
  split
  · rename_i hloop
    step as ⟨previous, hprevious⟩
    step as ⟨pick, hpick⟩
    step as ⟨without, hwithout⟩
    have hderef : (alloc.vec.Vec.deref kept).val = kept.val := Slice.from_val _ _
    rw [hderef] at hwithout
    have hwithout_kept : ∀ other ∈ without.val, other ∈ choices.val := by
      intro other hother
      rw [hwithout] at hother
      exact hkept other (List.mem_filter.mp hother).1
    have hderef_without : (alloc.vec.Vec.deref without).val = without.val := Slice.from_val _ _
    step as ⟨sufficient, hsufficient⟩
    · apply fits_of_subset hfits
      intro other hother
      rw [hderef_without] at hother
      exact hwithout_kept other hother
    rw [hderef_without] at hsufficient
    have hbound : previous.val < choices.val.length := by
      have : position.val ≤ choices.val.length := hposition
      omega
    have htake : (choices.val.take position.val).map (·.val) =
        (choices.val.take previous.val).map (·.val) ++ [pick.val] := by
      have hlast : position.val = previous.val + 1 := by scalar_tac
      rw [hlast, List.take_succ_eq_append_getElem hbound, hpick,
        List.map_append, List.map_singleton]
    have hstep : pruneStep FeatureValues.zero worst.val gains.val margin_count.val (kept.val.map (·.val)) pick.val =
        if sufficient then without.val.map (·.val) else kept.val.map (·.val) := by
      have hmap : without.val.map (·.val) = (kept.val.map (·.val)).filter (· != pick.val) := by
        rw [hwithout]
        exact map_filter_ne kept.val pick
      simp only [pruneStep, ← hmap, hsufficient]
    rw [htake, List.reverse_append]
    split
    · rename_i htrue
      step as ⟨result, hresult⟩
      rw [hresult]
      simp [hstep, htrue]
    · rename_i hfalse
      step as ⟨result, hresult⟩
      rw [hresult]
      simp [hstep, hfalse]
  · have hzero : position.val = 0 := by scalar_tac
    simp [hzero]
termination_by position.val
decreasing_by all_goals scalar_decr_tac

/-! ## The Rust kernel K8 -/

/-- The Rust kernel K8 refines the Lean kernel K8. If each pick has its gains inside the slice and the slice of the
worst cases holds a value for each margin, `prune_cover` does not fail, and it returns `pruneCover` at `Float`. -/
theorem prune_cover_spec (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (hfits : Fits gains margin_count choices) (hworst : margin_count.val ≤ worst.length) :
    prune_cover worst gains margin_count choices ⦃ result =>
      result.val.map (·.val) =
        pruneCover FeatureValues.zero worst.val gains.val margin_count.val (choices.val.map (·.val)) ⦄ := by
  unfold prune_cover
  step as ⟨kept, hkept⟩
  step as ⟨result, hresult⟩
  rw [hresult, hkept, List.take_of_length_le (by simp)]
  rfl

end EBaMlProofs.Kernels.CoverPrune
