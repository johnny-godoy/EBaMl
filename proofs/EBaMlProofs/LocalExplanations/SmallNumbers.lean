import EBaMlProofs.LocalExplanations.Covering
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.ENat.Lattice
import Mathlib.Order.Interval.Finset.Nat

/-!
# The dynamic program for a covering problem with small integers

This file describes no function of the code. It proves that a dynamic program solves the covering problem when the worst
cases and the gains are integers. The number of its entries is polynomial in the number of features and in the largest
need when the number of margins is fixed.

* `fewest` is the program. A row of its table belongs to a list of features, and an entry of the row belongs to what the
  margins still need. Each entry reads two entries of the row before.
* `fewest_le_iff` is Theorem 35 (b): the entry is the size of a smallest set that meets the needs.
* `sub_mem_remaining` and `card_remaining` count the entries: what remains after a feature is an entry of the same
  table.
* `sufficient_iff_needs` turns a covering problem with integers into the needs of the program.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Covering

variable {ι κ : Type*}

open scoped Classical in
/-- The fewest features of a list whose gains meet the needs, and `⊤` if no set of them does. The program skips the
first feature, or it uses the feature and subtracts its gains from the needs. A need that is met becomes `0`. -/
noncomputable def fewest (gain : κ → ι → ℕ) : List ι → (κ → ℕ) → ℕ∞
  | [], needs => if needs = 0 then 0 else ⊤
  | i :: rest, needs => min (fewest gain rest needs) (fewest gain rest (fun k => needs k - gain k i) + 1)

theorem add_one_le_succ {count : ℕ∞} {size : ℕ} : count + 1 ≤ ((size + 1 : ℕ) : ℕ∞) ↔ count ≤ size := by
  cases count with
  | top => simp
  | coe count => norm_cast; omega

theorem not_add_one_le_zero {count : ℕ∞} : ¬ count + 1 ≤ ((0 : ℕ) : ℕ∞) := by
  cases count with
  | top => simp
  | coe count => norm_cast; omega

/-- Theorem 35 (b) (the dynamic program). An entry is at most `size` iff a set of at most `size` features of the list
meets the needs. So the entry of all features is the size of a smallest such set. -/
theorem fewest_le_iff (gain : κ → ι → ℕ) {features : List ι} (hnodup : features.Nodup) :
    ∀ (needs : κ → ℕ) (size : ℕ), fewest gain features needs ≤ size ↔
      ∃ F : Finset ι, (∀ i ∈ F, i ∈ features) ∧ F.card ≤ size ∧ ∀ k, needs k ≤ ∑ i ∈ F, gain k i := by
  classical
  induction features with
  | nil =>
    intro needs size
    unfold fewest
    constructor
    · intro h
      split_ifs at h with hzero
      · exact ⟨∅, by simp, by simp, fun k => by simp [hzero]⟩
      · exact absurd h (by simp)
    · rintro ⟨F, hF, -, hneeds⟩
      have hempty : F = ∅ := eq_empty_of_forall_notMem fun i hi => by simpa using hF i hi
      subst hempty
      have hzero : needs = 0 := funext fun k => by simpa using hneeds k
      rw [ite_eq_left hzero]
      exact_mod_cast Nat.zero_le size
  | cons first rest ih =>
    intro needs size
    obtain ⟨hfirst, hrest⟩ := List.nodup_cons.1 hnodup
    rw [fewest, min_le_iff, ih hrest]
    constructor
    · rintro (⟨F, hF, hcard, hneeds⟩ | h)
      · exact ⟨F, fun i hi => List.mem_cons_of_mem _ (hF i hi), hcard, hneeds⟩
      · cases size with
        | zero => exact absurd h not_add_one_le_zero
        | succ size =>
          have h' : fewest gain rest (fun k => needs k - gain k first) ≤ size := add_one_le_succ.1 h
          obtain ⟨F, hF, hcard, hneeds⟩ := (ih hrest _ _).1 h'
          have hnot : first ∉ F := fun h => hfirst (hF _ h)
          refine ⟨insert first F, fun i hi => ?_, by rw [card_insert_of_notMem hnot]; omega, fun k => ?_⟩
          · rcases mem_insert.1 hi with rfl | hi
            · exact List.mem_cons_self
            · exact List.mem_cons_of_mem _ (hF i hi)
          · rw [sum_insert hnot]
            have := hneeds k
            omega
    · rintro ⟨F, hF, hcard, hneeds⟩
      by_cases hmem : first ∈ F
      · right
        have hpos : 0 < F.card := card_pos.2 ⟨first, hmem⟩
        have hle : fewest gain rest (fun k => needs k - gain k first) ≤ (F.card - 1 : ℕ) := by
          refine (ih hrest _ _).2 ⟨F.erase first, fun i hi => ?_, (card_erase_of_mem hmem).le, fun k => ?_⟩
          · obtain ⟨hne, hi⟩ := mem_erase.1 hi
            exact (List.mem_cons.1 (hF i hi)).resolve_left hne
          · have := hneeds k
            rw [← add_sum_erase _ _ hmem] at this
            omega
        exact (add_one_le_succ.2 hle).trans (by exact_mod_cast (by omega : F.card - 1 + 1 ≤ size))
      · left
        refine ⟨F, fun i hi => (List.mem_cons.1 (hF i hi)).resolve_left ?_, hcard, hneeds⟩
        rintro rfl
        exact hmem hi

/-- What the margins can still need, when they need `needs` at the start: the entries of a row of the table. -/
def remaining [Fintype κ] [DecidableEq κ] (needs : κ → ℕ) : Finset (κ → ℕ) :=
  Fintype.piFinset fun k => Finset.range (needs k + 1)

/-- An entry reads entries of the same table. -/
theorem sub_mem_remaining [Fintype κ] [DecidableEq κ] {needs rest : κ → ℕ} (h : rest ∈ remaining needs)
    (gain : κ → ℕ) :
    (fun k => rest k - gain k) ∈ remaining needs := by
  simp only [remaining, Fintype.mem_piFinset, Finset.mem_range] at h ⊢
  exact fun k => (Nat.sub_le _ _).trans_lt (h k)

/-- A row of the table has at most `(largest + 1) ^ m` entries for `m` margins. So the table for `n` features has at
most `(n + 1) * (largest + 1) ^ m` entries. -/
theorem card_remaining [Fintype κ] [DecidableEq κ] {needs : κ → ℕ} {largest : ℕ} (h : ∀ k, needs k ≤ largest) :
    (remaining needs).card ≤ (largest + 1) ^ Fintype.card κ := by
  rw [remaining, Fintype.card_piFinset]
  refine (prod_le_prod fun k _ => ?_).trans_eq (by rw [prod_const, card_univ])
  rw [card_range]
  exact Nat.succ_le_succ (h k)

/-- A covering problem with integers. A set is sufficient iff its gains meet `1 - worst k` for each margin `k`. -/
theorem sufficient_iff_needs (P : Problem ι κ) {worst : κ → ℤ} {gain : κ → ι → ℕ} (hworst : ∀ k, P.worst k = worst k)
    (hgain : ∀ k i, P.gain k i = gain k i) (F : Finset ι) :
    P.Sufficient F ↔ ∀ k, (1 - worst k).toNat ≤ ∑ i ∈ F, gain k i := by
  refine forall_congr' fun k => ?_
  have hcast : P.worst k + ∑ i ∈ F, P.gain k i = ((worst k + ∑ i ∈ F, (gain k i : ℕ) : ℤ) : ℝ) := by
    rw [hworst, sum_congr rfl fun i _ => hgain k i, Int.cast_add, Int.cast_natCast, Nat.cast_sum]
  rw [hcast, Int.cast_pos, Int.toNat_le]
  push_cast
  omega

/-- Theorem 35 (b) for the covering problem: the entry of all features is the size of a smallest sufficient set. -/
theorem fewest_le_iff_sufficient [Fintype ι] (P : Problem ι κ) {worst : κ → ℤ} {gain : κ → ι → ℕ}
    (hworst : ∀ k, P.worst k = worst k) (hgain : ∀ k i, P.gain k i = gain k i) (size : ℕ) :
    fewest gain (univ : Finset ι).toList (fun k => (1 - worst k).toNat) ≤ size ↔
      ∃ F : Finset ι, F.card ≤ size ∧ P.Sufficient F := by
  rw [fewest_le_iff gain (nodup_toList _)]
  simp only [sufficient_iff_needs P hworst hgain, mem_toList, mem_univ, implies_true, true_and]

end EBaMlProofs.LocalExplanations.Covering
