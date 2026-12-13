import Mathlib
import EBaMlProofs.Kernels.DiversePlans
import EBaMlProofs.Recourse.Plans

/-!
# The meaning of the reachable bins of kernel K12

This file says that kernel K12 computes the limits `excludeUsed` of the recourse paper.

1. `excludeBins_getElem`, `usesBin_iff` and `excludeBins_nil`: the value of one bin, the test of one bin, and a plan
   that does not change the feature.
2. `exclude_bins_limits`: if the masks of the features are the limits `L`, the masks after the plan `p` are the limits
   `excludeUsed L [p]`.
3. `excludeUsed_append`: the limits after the plans `ps` and then the plan `p` are the limits after `ps ++ [p]`. So
   the masks after each plan of the code are the limits of Theorem 3 of the recourse paper.
4. `rust_exclude_bins_limits` and `rust_exclude_bins_after`: items 2 and 3 for the Rust function `exclude_bins`.
-/

namespace EBaMlProofs.Kernels.DiversePlansLimits

open Aeneas Aeneas.Std Result
open EBaMlKernels.DiversePlans EBaMlProofs.Recourse
open EBaMlProofs.Kernels.DiversePlans

/-! ## One bin -/

theorem usesBin_iff (used : List Nat) (bin : Nat) : usesBin used bin = true ↔ bin ∈ used := by
  simp [usesBin]

theorem excludeBins_getElem (reachable : List Bool) (used : List Nat) (bin : Nat) (hbin : bin < reachable.length) :
    (excludeBins reachable used)[bin]! = (reachable[bin]! && !usesBin used bin) := by
  rw [excludeBins, getElem!_pos _ _ (by simpa using hbin)]
  simp

/-- A plan that does not change the feature keeps its mask. -/
theorem excludeBins_nil (reachable : List Bool) : excludeBins reachable [] = reachable := by
  apply List.ext_getElem (by simp [excludeBins])
  intro bin hbin _
  simp only [excludeBins, List.getElem_map, List.getElem_range]
  simp [usesBin, getElem!_pos reachable bin (by simpa [excludeBins] using hbin)]

/-! ## The limits after a plan -/

variable {ι : Type} {α : ι → Type}

/-- The bins of the changes of the plan `p` to the feature `group`: one bin or none. -/
def usedBins (binOf : ∀ group, α group → Nat) (p : Plan ι α) (group : ι) : List Nat :=
  ((p group).map (binOf group)).toList

/-- If the masks are the limits `L`, the masks after the plan `p` are the limits `excludeUsed L [p]`. -/
theorem exclude_bins_limits (binOf : ∀ group, α group → Nat) (hinjective : ∀ group, Function.Injective (binOf group))
    (masks : ι → List Bool) (L : Limits ι α) (hlength : ∀ group alternative, binOf group alternative <
        (masks group).length)
    (hlimits : ∀ group alternative, L.excluded group alternative ↔ (masks group)[binOf group alternative]! = false)
    (p : Plan ι α) (group : ι) (alternative : α group) :
    (Problem.excludeUsed L [p]).excluded group alternative ↔
      (excludeBins (masks group) (usedBins binOf p group))[binOf group alternative]! = false := by
  rw [excludeBins_getElem _ _ _ (hlength group alternative)]
  have huses : usesBin (usedBins binOf p group) (binOf group alternative) = true ↔ p group = some alternative := by
    rw [usesBin_iff, usedBins]
    cases hpick : p group with
    | none => simp
    | some picked =>
      simp only [Option.map_some, Option.toList_some, List.mem_singleton, Option.some.injEq]
      exact ⟨fun hequal => (hinjective group hequal).symm, fun hequal => hequal ▸ rfl⟩
  simp only [Problem.excludeUsed, List.mem_singleton, exists_eq_left, hlimits, Bool.and_eq_false_iff,
      Bool.not_eq_false',
    huses]

/-- The limits after the plans `ps` and then the plan `p` are the limits after `ps ++ [p]`. -/
theorem excludeUsed_append (L : Limits ι α) (ps : List (Plan ι α)) (p : Plan ι α) (group : ι) (alternative : α group) :
    (Problem.excludeUsed (Problem.excludeUsed L ps) [p]).excluded group alternative ↔
      (Problem.excludeUsed L (ps ++ [p])).excluded group alternative := by
  simp only [Problem.excludeUsed, List.mem_singleton, exists_eq_left, List.mem_append, or_and_right, exists_or,
      or_assoc]

/-! ## The Rust function -/

/-- The Rust function `exclude_bins` writes the masks of the limits `excludeUsed L [p]`. -/
theorem rust_exclude_bins_limits (binOf : ∀ group, α group → Nat)
    (hinjective : ∀ group, Function.Injective (binOf group)) (masks : ι → List Bool) (L : Limits ι α)
    (hlength : ∀ group alternative, binOf group alternative < (masks group).length)
    (hlimits : ∀ group alternative, L.excluded group alternative ↔ (masks group)[binOf group alternative]! = false)
    (p : Plan ι α) (group : ι) (reachable : Slice Bool) (used : Slice Usize) (hreachable : reachable.val = masks group)
    (hused : used.val.map (·.val) = usedBins binOf p group) :
    ebaml_kernels.exclude_bins reachable used ⦃ result => ∀ alternative : α group,
      (Problem.excludeUsed L [p]).excluded group alternative ↔ result.val[binOf group alternative]! = false ⦄ := by
  apply WP.spec_mono (exclude_bins_spec reachable used)
  intro result hresult alternative
  rw [hresult, hreachable, hused]
  exact exclude_bins_limits binOf hinjective masks L hlength hlimits p group alternative

/-- After the plans `ps`, the Rust function `exclude_bins` writes the masks of the limits after `ps ++ [p]`. So the
masks of the code after each plan are the limits of Theorem 3 of the recourse paper. -/
theorem rust_exclude_bins_after (binOf : ∀ group, α group → Nat)
    (hinjective : ∀ group, Function.Injective (binOf group)) (masks : ι → List Bool) (L : Limits ι α)
    (ps : List (Plan ι α)) (hlength : ∀ group alternative, binOf group alternative < (masks group).length)
    (hlimits : ∀ group alternative,
      (Problem.excludeUsed L ps).excluded group alternative ↔ (masks group)[binOf group alternative]! = false)
    (p : Plan ι α) (group : ι) (reachable : Slice Bool) (used : Slice Usize) (hreachable : reachable.val = masks group)
    (hused : used.val.map (·.val) = usedBins binOf p group) :
    ebaml_kernels.exclude_bins reachable used ⦃ result => ∀ alternative : α group,
      (Problem.excludeUsed L (ps ++ [p])).excluded group alternative ↔
        result.val[binOf group alternative]! = false ⦄ := by
  apply WP.spec_mono (rust_exclude_bins_limits binOf hinjective masks (Problem.excludeUsed L ps) hlength hlimits p
    group reachable used hreachable hused)
  intro result hresult alternative
  rw [← excludeUsed_append]
  exact hresult alternative

end EBaMlProofs.Kernels.DiversePlansLimits
