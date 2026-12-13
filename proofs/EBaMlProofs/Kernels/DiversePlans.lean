import Mathlib
import EBaMlKernels.DiversePlans
import EBaMlProofs.Kernels.Rust

/-!
# The Rust kernel K12 of the diverse plans

`ebaml_kernels.uses_bin` and `exclude_bins` are the Aeneas translations of the Rust functions of the same names in
`rust/kernels`. `uses_bin_spec` and `exclude_bins_spec` say that the Rust functions do not fail and return `usesBin`
and `excludeBins` of the values of their inputs. The proof follows the loop of each function.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.DiversePlans

namespace EBaMlProofs.Kernels.DiversePlans

open ebaml_kernels

/-! ## The test of one bin -/

@[step]
theorem uses_bin_loop_spec (used : Slice Usize) (bin : Usize) (found : Bool) (index : Usize)
    (hindex : index.val ≤ used.length) :
    uses_bin_loop used bin found index ⦃ result =>
      result = (found || usesBin ((used.val.map (·.val)).drop index.val) bin.val) ⦄ := by
  unfold uses_bin_loop
  dsimp only
  split
  · rename_i hloop
    have hlt : index.val < used.val.length := by scalar_tac
    step as ⟨value, hvalue⟩
    have hdrop : (used.val.map (·.val)).drop index.val =
        value.val :: (used.val.map (·.val)).drop (index.val + 1) := by
      rw [List.drop_eq_getElem_cons (by simpa using hlt)]
      simp [hvalue]
    split
    · rename_i hequal
      step as ⟨next_index, hnext_index⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_index, hdrop]
      simp [usesBin, hequal]
    · rename_i hequal
      step as ⟨next_index, hnext_index⟩
      step as ⟨result, hresult⟩
      rw [hresult, hnext_index, hdrop]
      have hne : ¬value.val = bin.val := fun hval => hequal (UScalar.eq_equiv value bin |>.mpr hval)
      have hfalse : (value.val == bin.val) = false := by simpa using hne
      simp [usesBin, hfalse]
  · have hempty : used.val.length ≤ index.val := by scalar_tac
    have hnil : (used.val.map (·.val)).drop index.val = [] := List.drop_eq_nil_of_le (by simpa using hempty)
    simp [usesBin, hnil, WP.spec_ok]
termination_by used.length - index.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `uses_bin` returns `usesBin`. -/
@[step]
theorem uses_bin_spec (used : Slice Usize) (bin : Usize) :
    uses_bin used bin ⦃ result => result = usesBin (used.val.map (·.val)) bin.val ⦄ := by
  unfold uses_bin
  step as ⟨result, hresult⟩
  simp [hresult]

/-! ## The reachable bins -/

/-- The reachable bins after the plan, from the bin `start` on. -/
def binsFrom (reachable : List Bool) (used : List Nat) (start : Nat) : List Bool :=
  (List.range' start (reachable.length - start)).map fun bin => reachable[bin]! && !usesBin used bin

@[step]
theorem exclude_bins_loop_spec (reachable : Slice Bool) (used : Slice Usize) (kept : alloc.vec.Vec Bool) (bin : Usize)
    (hbin : bin.val ≤ reachable.length) (hlength : kept.val.length ≤ bin.val) :
    exclude_bins_loop reachable used kept bin ⦃ result =>
      result.val = kept.val ++ binsFrom reachable.val (used.val.map (·.val)) bin.val ⦄ := by
  unfold exclude_bins_loop
  dsimp only
  split
  · rename_i hloop
    have hmax : reachable.length ≤ Usize.max := reachable.property
    have hlt : bin.val < reachable.val.length := by scalar_tac
    have hcount_rest : reachable.length - bin.val = (reachable.length - (bin.val + 1)) + 1 := by scalar_tac
    step as ⟨value, hvalue⟩
    have hvalue' : reachable.val[bin.val]! = value := by rw [hvalue, getElem!_pos reachable.val _ hlt]
    split
    · rename_i htrue
      step as ⟨found, hfound⟩
      step as ⟨pushed, hpushed⟩
      step as ⟨next_bin, hnext_bin⟩
      step as ⟨result, hresult⟩
      · simp only [hpushed, Bool.not_eq_true, Bool.decide_eq_false, List.length_append, List.length_cons,
          List.length_nil, zero_add, Order.add_one_le_iff]
        scalar_tac
      rw [hresult, hpushed, hnext_bin]
      simp only [binsFrom, hcount_rest, List.range'_succ, List.map_cons, List.append_assoc,
        List.singleton_append]
      congr 2
      simp [hvalue', htrue, hfound]
    · rename_i hfalse
      step as ⟨pushed, hpushed⟩
      step as ⟨next_bin, hnext_bin⟩
      step as ⟨result, hresult⟩
      · simp only [hpushed, List.length_append, List.length_cons, List.length_nil, zero_add, Order.add_one_le_iff]
        scalar_tac
      rw [hresult, hpushed, hnext_bin]
      simp only [binsFrom, hcount_rest, List.range'_succ, List.map_cons, List.append_assoc,
        List.singleton_append]
      congr 2
      simp [hvalue', hfalse]
  · have hempty : reachable.length - bin.val = 0 := by scalar_tac
    simp [binsFrom, hempty, WP.spec_ok]
termination_by reachable.length - bin.val
decreasing_by all_goals scalar_decr_tac

/-- The Rust function `exclude_bins` returns `excludeBins`. -/
theorem exclude_bins_spec (reachable : Slice Bool) (used : Slice Usize) :
    exclude_bins reachable used ⦃ result =>
      result.val = excludeBins reachable.val (used.val.map (·.val)) ⦄ := by
  unfold exclude_bins
  step as ⟨result, hresult⟩
  rw [hresult]
  simp [binsFrom, excludeBins, List.range_eq_range']

end EBaMlProofs.Kernels.DiversePlans
