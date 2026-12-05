import Mathlib
import EBaMlKernels.GroupStarts

/-!
# The greedy merge of neighbouring bins

`groupStarts close rows` is kernel K1 for any closeness test `close`. This file states what a list of group starts
must satisfy (`IsGreedy`) and proves that `groupStarts` satisfies it and that no other list does. The theorems hold
for every `close`, so they hold for the `Float` test of the code as it is.

A group starts at each index of the list. The anchor of a bin is the start of the group that is open when the merge
reaches the bin: the last start before the bin. A bin opens a group exactly when it is not close to its anchor.
-/

namespace EBaMlProofs.GraphSimplification.Greedy

open EBaMlKernels.GroupStarts

variable {β : Type}

/-- `anchor` is the last element of `starts` before `index`. -/
def IsAnchor (starts : List ℕ) (index anchor : ℕ) : Prop :=
  anchor ∈ starts ∧ anchor < index ∧ ∀ start ∈ starts, start < index → start ≤ anchor

/-- The conditions that the starts of the greedy merge of `rows` satisfy: the starts increase, each start is the index
of a bin, the first bin is a start, and a bin after the first is a start exactly when it is not close to its anchor. -/
structure IsGreedy (close : β → β → Bool) (rows : List β) (starts : List ℕ) : Prop where
  sorted : starts.Pairwise (· < ·)
  bounded : ∀ start ∈ starts, start < rows.length
  first : rows ≠ [] → 0 ∈ starts
  rule : ∀ (index anchor : ℕ) (hindex : index < rows.length) (hanchor : anchor < rows.length),
    IsAnchor starts index anchor → (index ∈ starts ↔ close rows[anchor] rows[index] = false)

/-- A bin after the first has an anchor, because the first bin is a start. -/
theorem exists_anchor {starts : List ℕ} {index : ℕ} (hzero : 0 ∈ starts) (hindex : 0 < index) :
    ∃ anchor, IsAnchor starts index anchor := by
  classical
  let before := starts.toFinset.filter (· < index)
  have hne : before.Nonempty := ⟨0, by simp [before, hzero, hindex]⟩
  refine ⟨before.max' hne, ?_, ?_, ?_⟩
  · have := before.max'_mem hne
    simp only [before, Finset.mem_filter, List.mem_toFinset] at this
    exact this.1
  · have := before.max'_mem hne
    simp only [before, Finset.mem_filter] at this
    exact this.2
  · intro start hstart hlt
    exact before.le_max' start (by simp [before, hstart, hlt])

/-- The anchor of the bin `k` is `anchor` when `anchor` is the largest of the earlier starts `prev` and every later
start is at least `k`. -/
theorem anchor_eq {prev later : List ℕ} {anchor k other : ℕ} (hanchor : anchor ∈ prev) (hlt : anchor < k)
    (hle : ∀ start ∈ prev, start ≤ anchor) (hlater : ∀ start ∈ later, k ≤ start)
    (hother : IsAnchor (prev ++ later) k other) : other = anchor := by
  obtain ⟨hmem, hother_lt, hmax⟩ := hother
  have hprev : other ∈ prev := by
    rcases List.mem_append.mp hmem with h | h
    · exact h
    · exact absurd (hlater other h) (by omega)
  exact le_antisymm (hle other hprev) (hmax anchor (List.mem_append_left _ hanchor) hlt)

/-- The invariant of `startsAfter`: the starts that it adds lie in `[k, rows.length)`, increase, and follow the rule
of `IsGreedy` after the earlier starts `prev`, whose largest element `anchor` is the start of the open group. -/
theorem startsAfter_spec (close : β → β → Bool) (rows : List β) :
    ∀ (rest : List β) (prev : List ℕ) (anchor k : ℕ) (hanchor_lt : anchor < rows.length),
      rows.drop k = rest → anchor < k → anchor ∈ prev → (∀ start ∈ prev, start ≤ anchor) →
      let added := startsAfter close rows[anchor] rest k
      (∀ start ∈ added, k ≤ start ∧ start < rows.length) ∧ added.Pairwise (· < ·) ∧
      ∀ (index other : ℕ) (hindex : index < rows.length) (hother : other < rows.length), k ≤ index →
        IsAnchor (prev ++ added) index other → (index ∈ added ↔ close rows[other] rows[index] = false)
  | [], prev, anchor, k, _, hdrop, _, _, _ => by
    have hk : rows.length ≤ k := List.drop_eq_nil_iff.mp hdrop
    refine ⟨by simp [startsAfter], by simp [startsAfter], ?_⟩
    intro index _ hindex _ hk_index
    omega
  | row :: rest, prev, anchor, k, hanchor_lt, hdrop, hlt, hmem, hle => by
    have hk : k < rows.length := by
      by_contra hcon
      rw [List.drop_eq_nil_of_le (by omega)] at hdrop
      simp at hdrop
    have hsplit := hdrop
    rw [List.drop_eq_getElem_cons hk] at hsplit
    obtain ⟨hrow, hrest⟩ := List.cons.inj hsplit
    subst hrow
    by_cases hclose : close rows[anchor] rows[k] = true
    · obtain ⟨hbound, hsorted, hrule⟩ :=
        startsAfter_spec close rows rest prev anchor (k + 1) hanchor_lt hrest (by omega) hmem hle
      simp only [startsAfter, hclose, ite_true]
      refine ⟨fun start h => ⟨by have := (hbound start h).1; omega, (hbound start h).2⟩, hsorted, ?_⟩
      intro index other hindex hother hk_index hisanchor
      rcases Nat.eq_or_lt_of_le hk_index with heq | hgt
      · subst heq
        have hnot : k ∉ startsAfter close rows[anchor] rest (k + 1) :=
          fun h => absurd (hbound k h).1 (by omega)
        have heq := anchor_eq hmem hlt hle (fun start h => by have := (hbound start h).1; omega) hisanchor
        subst heq
        simp [hnot, hclose]
      · exact hrule index other hindex hother hgt hisanchor
    · have hfalse : close rows[anchor] rows[k] = false := by simpa using hclose
      obtain ⟨hbound, hsorted, hrule⟩ :=
        startsAfter_spec close rows rest (prev ++ [k]) k (k + 1) hk hrest (by omega)
          (by simp) (fun start h => by
            rcases List.mem_append.mp h with h | h
            · have := hle start h; omega
            · simp at h; omega)
      simp only [startsAfter, hfalse, Bool.false_eq_true, ite_false]
      refine ⟨?_, ?_, ?_⟩
      · intro start h
        rcases List.mem_cons.mp h with rfl | h
        · exact ⟨le_rfl, hk⟩
        · exact ⟨by have := (hbound start h).1; omega, (hbound start h).2⟩
      · exact List.Pairwise.cons (fun start h => by have := (hbound start h).1; omega) hsorted
      · intro index other hindex hother hk_index hisanchor
        rcases Nat.eq_or_lt_of_le hk_index with heq | hgt
        · subst heq
          have heq := anchor_eq (later := k :: startsAfter close rows[k] rest (k + 1)) hmem hlt hle
            (fun start h => by
              rcases List.mem_cons.mp h with rfl | h
              · exact le_rfl
              · have := (hbound start h).1; omega) hisanchor
          subst heq
          simp [hfalse]
        · have hshift : prev ++ k :: startsAfter close rows[k] rest (k + 1) =
              (prev ++ [k]) ++ startsAfter close rows[k] rest (k + 1) := by simp
          rw [hshift] at hisanchor
          rw [List.mem_cons, hrule index other hindex hother hgt hisanchor]
          constructor
          · rintro (rfl | h)
            · omega
            · exact h
          · exact Or.inr

/-- `groupStarts` satisfies the conditions of the greedy merge, for every closeness test. -/
theorem groupStarts_isGreedy (close : β → β → Bool) (rows : List β) :
    IsGreedy close rows (groupStarts close rows) := by
  cases hrows : rows with
  | nil => exact ⟨by simp [groupStarts], by simp [groupStarts], by simp, by simp⟩
  | cons first rest =>
    have hlen : 0 < rows.length := by simp [hrows]
    have hfirst : rows[0] = first := by simp [hrows]
    obtain ⟨hbound, hsorted, hrule⟩ :=
      startsAfter_spec close rows rest [0] 0 1 hlen (by simp [hrows]) (by omega) (by simp) (by simp)
    rw [hfirst] at hbound hsorted hrule
    rw [← hrows]
    refine ⟨?_, ?_, fun _ => by simp [groupStarts, hrows], ?_⟩
    · simp only [groupStarts, hrows]
      exact List.Pairwise.cons (fun start h => by have := (hbound start (by simpa [hrows] using h)).1; omega)
        (by simpa [hrows] using hsorted)
    · intro start h
      simp only [groupStarts, hrows, List.mem_cons] at h
      rcases h with rfl | h
      · exact hlen
      · exact (hbound start (by simpa [hrows] using h)).2
    · intro index other hindex hother hisanchor
      have hpos : 1 ≤ index := by have := hisanchor.2.1; omega
      have hgroup : groupStarts close rows = [0] ++ startsAfter close first rest 1 := by
        simp [groupStarts, hrows]
      rw [hgroup] at hisanchor ⊢
      rw [List.mem_append, hrule index other hindex hother hpos hisanchor]
      simp only [List.mem_singleton]
      constructor
      · rintro (rfl | h)
        · omega
        · exact h
      · exact Or.inr

/-- At most one list satisfies the conditions of the greedy merge: the conditions fix each start, from the first
bin to the last. -/
theorem isGreedy_unique {close : β → β → Bool} {rows : List β} {starts other : List ℕ}
    (hstarts : IsGreedy close rows starts) (hother : IsGreedy close rows other) : starts = other := by
  have hmem : ∀ index, index ∈ starts ↔ index ∈ other := by
    intro index
    induction index using Nat.strong_induction_on with
    | _ index ih =>
      by_cases hindex : index < rows.length
      · have hne : rows ≠ [] := by
          intro h
          simp [h] at hindex
        rcases Nat.eq_zero_or_pos index with rfl | hpos
        · exact iff_of_true (hstarts.first hne) (hother.first hne)
        · obtain ⟨anchor, hanchor⟩ := exists_anchor (hstarts.first hne) hpos
          have hanchor_lt : anchor < rows.length := hstarts.bounded anchor hanchor.1
          have hanchor' : IsAnchor other index anchor :=
            ⟨(ih anchor hanchor.2.1).mp hanchor.1, hanchor.2.1,
              fun start h hlt => hanchor.2.2 start ((ih start hlt).mpr h) hlt⟩
          rw [hstarts.rule index anchor hindex hanchor_lt hanchor,
            hother.rule index anchor hindex hanchor_lt hanchor']
      · exact iff_of_false (fun h => hindex (hstarts.bounded index h))
          (fun h => hindex (hother.bounded index h))
  have hperm : starts.Perm other :=
    (List.perm_ext_iff_of_nodup hstarts.sorted.nodup hother.sorted.nodup).mpr hmem
  exact hperm.eq_of_sortedLE (List.sortedLT_iff_pairwise.mpr hstarts.sorted).sortedLE
    (List.sortedLT_iff_pairwise.mpr hother.sorted).sortedLE

/-- `groupStarts` is the one list that satisfies the conditions of the greedy merge. -/
theorem isGreedy_iff (close : β → β → Bool) (rows : List β) (starts : List ℕ) :
    IsGreedy close rows starts ↔ starts = groupStarts close rows :=
  ⟨fun h => isGreedy_unique h (groupStarts_isGreedy close rows), fun h => h ▸ groupStarts_isGreedy close rows⟩

end EBaMlProofs.GraphSimplification.Greedy
