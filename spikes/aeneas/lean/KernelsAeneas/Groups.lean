import KernelsAeneas.Refinement
import EBaMlProofs.GraphSimplification.Model

/-!
# The groups of the Rust kernel K1

`float_groups` of `EBaMlProofs.GraphSimplification.Model` describes the groups of `groupStarts (rowsClose limit)` on
any rows of floats. `group_starts_spec` says that the Rust code computes exactly these groups, so the same claims hold
for the output of the Rust code: the groups are greedy, each bin inside a group is within the threshold plus half a
unit in the last place of its anchor at `ℝ`, and each bin that opens a group is not close to its anchor at `ℝ`.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.GroupStarts
open EBaMlProofs.GraphSimplification.Greedy
open EBaMlProofs.GraphSimplification.FloatOrder
open EBaMlProofs.GraphSimplification.Model
open FP.Native

namespace KernelsAeneas.Groups

open KernelsAeneas.Refinement
open ebaml_kernels_core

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

end KernelsAeneas.Groups
