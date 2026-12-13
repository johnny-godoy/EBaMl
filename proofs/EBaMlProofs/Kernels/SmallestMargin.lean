import Mathlib
import EBaMlKernels.SmallestMargin
import EBaMlProofs.Kernels.Rust

/-!
# The Rust kernel of K5 refines the Lean kernel

`ebaml_kernels.smallest_margin` is the Aeneas translation of the Rust function `smallest_margin` of `rust/kernels`.
The theorem `smallest_margin_spec` says that the Rust function does not fail when the three lists hold an entry for
each margin, and that it returns the choice `smallestMargin` and the test `allCertified` of the Lean kernel.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.SmallestMargin

namespace EBaMlProofs.Kernels.SmallestMargin

open ebaml_kernels

/-- The flag and the index of the Rust loop hold the choice `choice`: no flag for no choice, else the flag and the
margin of the choice. -/
def Holds (chosen : Bool) (best : Usize) : Option Nat → Prop
  | none => chosen = false
  | some margin => chosen = true ∧ best.val = margin

theorem holds_some {chosen : Bool} {best : Usize} {choice : Option Nat} (hholds : Holds chosen best choice)
    (hchosen : chosen = true) : ∃ index, choice = some index ∧ best.val = index := by
  cases choice with
  | none => simp [Holds, hchosen] at hholds
  | some index => exact ⟨index, rfl, hholds.2⟩

theorem holds_none {chosen : Bool} {best : Usize} {choice : Option Nat} (hholds : Holds chosen best choice)
    (hchosen : ¬ chosen = true) : choice = none := by
  cases choice with
  | none => rfl
  | some index => simp [Holds, hchosen] at hholds

theorem range_succ_reverse (count : Nat) :
    (List.range (count + 1)).reverse = count :: (List.range count).reverse := by
  simp [List.range_succ]

theorem chooseStep_lt {found : List Bool} {counts : List Nat} {choice : Option Nat} {margin bound : Nat}
    (hchoice : ∀ index, choice = some index → index < bound) (hmargin : margin < bound) :
    ∀ index, chooseStep found counts choice margin = some index → index < bound := by
  intro index hindex
  unfold chooseStep at hindex
  split at hindex
  · cases hindex
    exact hmargin
  · exact hchoice index hindex

theorem count_at (counts : Slice Usize) {index : Nat} (hindex : index < counts.length) :
    (counts.val.map (·.val))[index]! = (counts.val[index]!).val := by
  have hlength : index < counts.val.length := hindex
  simp [getElem!_pos, hlength]

@[step]
theorem smallest_margin_loop_spec (found : Slice Bool) (counts : Slice Usize) (certified : Slice Bool)
    (chosen : Bool) (best : Usize) (clear : Bool) (margin : Usize) (choice : Option Nat)
    (hholds : Holds chosen best choice) (hchoice : ∀ index, choice = some index → index < counts.length)
    (hfound : margin.val ≤ found.length) (hcounts : margin.val ≤ counts.length)
    (hcertified : margin.val ≤ certified.length) :
    smallest_margin_loop found counts certified chosen best clear margin ⦃ result =>
      Holds result.1 result.2.1
          ((List.range margin.val).reverse.foldl (chooseStep found.val (counts.val.map (·.val))) choice) ∧
        result.2.2 = (clear && (List.range margin.val).all fun index => certified.val[index]!) ⦄ := by
  have hfound' : margin.val ≤ found.val.length := hfound
  have hcounts' : margin.val ≤ counts.val.length := hcounts
  have hcertified' : margin.val ≤ certified.val.length := hcertified
  unfold smallest_margin_loop
  split
  · rename_i hpositive
    step as ⟨previous, hprevious⟩
    have hmargin : margin.val = previous.val + 1 := by omega
    step as ⟨flag, hflag⟩
    have hflag' : found.val[previous.val]! = flag := by rw [hflag]; exact getElem!_pos _ _ (by omega)
    have hprevious_lt : previous.val < counts.length := by omega
    obtain ⟨next, hnext⟩ : ∃ next, next = chooseStep found.val (counts.val.map (·.val)) choice previous.val :=
      ⟨_, rfl⟩
    have hnext_lt : ∀ index, next = some index → index < counts.length :=
      hnext ▸ chooseStep_lt (found := found.val) (counts := counts.val.map (·.val)) hchoice hprevious_lt
    have hstep : ∀ (chosenNext : Bool) (bestNext : Usize), Holds chosenNext bestNext next →
        (if clear then do
            let certainty ← Slice.index_usize certified previous
            smallest_margin_loop found counts certified chosenNext bestNext certainty previous
          else smallest_margin_loop found counts certified chosenNext bestNext false previous) ⦃ result =>
          Holds result.1 result.2.1
              ((List.range margin.val).reverse.foldl (chooseStep found.val (counts.val.map (·.val))) choice) ∧
            result.2.2 = (clear && (List.range margin.val).all fun index => certified.val[index]!) ⦄ := by
      intro chosenNext bestNext hpair
      rw [hmargin, range_succ_reverse, List.foldl_cons, ← hnext, List.range_succ, List.all_append]
      split
      · rename_i hclear
        step as ⟨certainty, hcertainty⟩
        have hcertainty' : certified.val[previous.val]! = certainty := by
          rw [hcertainty]; exact getElem!_pos _ _ (by omega)
        refine WP.spec_mono (smallest_margin_loop_spec found counts certified chosenNext bestNext certainty previous
          next hpair hnext_lt (by omega) (by omega) (by omega)) ?_
        rintro result ⟨hresult, hclear_result⟩
        refine ⟨hresult, ?_⟩
        rw [hclear_result, ← hcertainty']
        simp [hclear, Bool.and_comm]
      · rename_i hclear
        refine WP.spec_mono (smallest_margin_loop_spec found counts certified chosenNext bestNext false previous next
          hpair hnext_lt (by omega) (by omega) (by omega)) ?_
        rintro result ⟨hresult, hclear_result⟩
        exact ⟨hresult, by simp [hclear_result, hclear]⟩
    split
    · rename_i hflag_true
      split
      · rename_i hchosen
        obtain ⟨index, rfl, hbest⟩ := holds_some hholds hchosen
        have hindex_lt : index < counts.length := hchoice index rfl
        step as ⟨changes, hchanges⟩
        step as ⟨bestChanges, hbest_changes⟩
        have hchanges' : (counts.val.map (·.val))[previous.val]! = changes.val := by
          rw [count_at counts hprevious_lt, hchanges, getElem!_pos _ _ (by omega)]
        have hbest_changes' : (counts.val.map (·.val))[index]! = bestChanges.val := by
          subst hbest
          rw [count_at counts hindex_lt, hbest_changes, getElem!_pos _ _ (by omega)]
        split
        · rename_i hle
          simp only [bind_ok]
          refine hstep true previous ?_
          have hnext_eq : next = some previous.val := by
            simp only [hnext, chooseStep, improves, hflag', hflag_true, Bool.true_and, hchanges', hbest_changes']
            simp [show changes.val ≤ bestChanges.val from hle]
          rw [hnext_eq]
          exact ⟨rfl, rfl⟩
        · rename_i hle
          simp only [bind_ok]
          refine hstep chosen best ?_
          have hnext_eq : next = some index := by
            simp only [hnext, chooseStep, improves, hflag', hflag_true, Bool.true_and, hchanges', hbest_changes']
            simp [show ¬ changes.val ≤ bestChanges.val from hle]
          rw [hnext_eq]
          exact hholds
      · rename_i hchosen
        simp only [bind_ok]
        refine hstep true previous ?_
        have hnone : choice = none := holds_none hholds hchosen
        have hnext_eq : next = some previous.val := by simp [hnext, chooseStep, improves, hflag', hflag_true, hnone]
        rw [hnext_eq]
        exact ⟨rfl, rfl⟩
    · rename_i hflag_false
      simp only [bind_ok]
      refine hstep chosen best ?_
      have hnext_eq : next = choice := by simp [hnext, chooseStep, improves, hflag', hflag_false]
      rw [hnext_eq]
      exact hholds
  · have hzero : margin.val = 0 := by scalar_tac
    simp [hzero, hholds]
termination_by margin.val
decreasing_by all_goals omega

/-- The Rust function `smallest_margin` does not fail when each list holds an entry for each margin, and it returns
the choice `smallestMargin` and the test `allCertified` of the Lean kernel. -/
theorem smallest_margin_spec (found : Slice Bool) (counts : Slice Usize) (certified : Slice Bool)
    (margin_count : Usize) (hfound : margin_count.val ≤ found.length) (hcounts : margin_count.val ≤ counts.length)
    (hcertified : margin_count.val ≤ certified.length) :
    smallest_margin found counts certified margin_count ⦃ result =>
      (if result.found then some result.margin.val else none) =
          smallestMargin found.val (counts.val.map (·.val)) margin_count.val ∧
        result.certified = allCertified certified.val margin_count.val ⦄ := by
  unfold smallest_margin
  step with smallest_margin_loop_spec found counts certified false 0#usize true margin_count none rfl
    (by simp) hfound hcounts hcertified as ⟨chosen, best, clear, hholds, hclear⟩
  refine ⟨?_, by simp [hclear, allCertified]⟩
  unfold smallestMargin
  cases hchoice : (List.range margin_count.val).reverse.foldl (chooseStep found.val (counts.val.map (·.val))) none <;>
    rw [hchoice] at hholds <;> simp_all [Holds]

end EBaMlProofs.Kernels.SmallestMargin
