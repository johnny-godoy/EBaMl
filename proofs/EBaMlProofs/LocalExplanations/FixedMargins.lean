import EBaMlProofs.LocalExplanations.Hardness

/-!
# The sufficient reason of a fixed number of margins contains the partition problem

The reduction of `Hardness.lean` needs one margin for each element of Set Cover. This file gives a reduction that needs
two margins only, so the smallest sufficient reason is hard for a classifier with three classes. The source is the
partition problem of Karp: do some of the numbers `x i` add up to half of the sum of all numbers? The running time of
the reduction and Karp's theorem are in the paper.

* `Partition` holds the numbers, and `Partition.HasHalf` is the question.
* `Partition.problem` is the covering problem of the reduction. It has two features for each number, and each margin is
  of one of two kinds. `side` gives the kind of each margin, so the reduction covers each number of margins from two up.
* `Partition.sufficient_iff_half` is Theorem 32: a set of at most `n` features is sufficient iff it has exactly `n`
  features and its numbers add up to half of the sum.
* `Partition.small_sufficient_iff` is Theorem 33: a sufficient set of at most `n` features exists iff the numbers have a
  half. `Partition.classifier_small_sufficient_iff` says the same for a multiclass classifier with one rival class for
  each margin.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Hardness

/-- An instance of the partition problem: natural numbers, and a positive number that no number exceeds. -/
structure Partition (ι : Type) where
  /-- The numbers. -/
  number : ι → ℕ
  /-- An upper bound of the numbers. -/
  bound : ℕ
  bound_pos : 0 < bound
  number_le : ∀ i, number i ≤ bound

namespace Partition

variable {ι κ : Type} [Fintype ι] (I : Partition ι)

/-- The question of the partition problem: some of the numbers add up to half of the sum of all numbers. -/
def HasHalf : Prop := ∃ F : Finset ι, 2 * ∑ i ∈ F, I.number i = ∑ i, I.number i

omit [Fintype ι] in
/-- The number of a feature. The reduction has two features for each `i`: `inl i` has the number of `i`, and `inr i` has
the number zero. The zeros fill a set of features up to a fixed size. -/
def padded : ι ⊕ ι → ℕ := Sum.elim I.number fun _ => 0

omit [Fintype ι] in
theorem padded_le (i : ι ⊕ ι) : I.padded i ≤ I.bound := by
  cases i with
  | inl i => exact I.number_le i
  | inr i => exact Nat.zero_le _

/-- The covering problem of the reduction. A margin of the kind `true` counts `bound + x` for each feature, and a margin
of the kind `false` counts `bound - x`. The worst cases ask for the size `n` and for half of the sum of the numbers. -/
noncomputable def problem (side : κ → Bool) : Covering.Problem (ι ⊕ ι) κ where
  worst k := 1 / 2 - (Fintype.card ι * I.bound + (if side k then 1 else -1) * ((∑ i, I.number i : ℕ) / 2 : ℝ))
  gain k i := I.bound + (if side k then 1 else -1) * I.padded i
  gain_nonneg k i := by
    have hle : (I.padded i : ℝ) ≤ I.bound := by exact_mod_cast I.padded_le i
    have hnonneg : (0 : ℝ) ≤ I.padded i := Nat.cast_nonneg _
    split_ifs <;> linarith

/-- The gains of a set for one margin: the size times the bound, plus or minus the sum of the numbers. -/
theorem sum_gain (side : κ → Bool) (k : κ) (F : Finset (ι ⊕ ι)) :
    ∑ i ∈ F, (I.problem side).gain k i =
      F.card * I.bound + (if side k then 1 else -1) * ((∑ i ∈ F, I.padded i : ℕ) : ℝ) := by
  simp only [problem, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum, Nat.cast_sum]

/-- Theorem 32. Let both kinds of margins occur, and let the sum of the numbers be even. Then a set of at most `n`
features is sufficient iff it has `n` features and its numbers add up to half of the sum. -/
theorem sufficient_iff_half {side : κ → Bool} (hside : Function.Surjective side) {half : ℕ}
    (hhalf : ∑ i, I.number i = 2 * half) {F : Finset (ι ⊕ ι)} (hcard : F.card ≤ Fintype.card ι) :
    (I.problem side).Sufficient F ↔ F.card = Fintype.card ι ∧ ∑ i ∈ F, I.padded i = half := by
  have hcast : ((∑ i, I.number i : ℕ) / 2 : ℝ) = half := by
    rw [hhalf]
    push_cast
    ring
  have hmargin : ∀ k, (I.problem side).worst k + ∑ i ∈ F, (I.problem side).gain k i =
      1 / 2 - (Fintype.card ι * I.bound + (if side k then 1 else -1) * (half : ℝ)) +
        (F.card * I.bound + (if side k then 1 else -1) * ((∑ i ∈ F, I.padded i : ℕ) : ℝ)) := by
    intro k
    rw [sum_gain, ← hcast]
    rfl
  constructor
  · intro h
    obtain ⟨up, hup⟩ := hside true
    obtain ⟨down, hdown⟩ := hside false
    have h₁ := h up
    have h₂ := h down
    rw [hmargin, hup] at h₁
    rw [hmargin, hdown] at h₂
    simp only [ite_true, Bool.false_eq_true, ite_false] at h₁ h₂
    have h₁' : Fintype.card ι * I.bound + half < F.card * I.bound + ∑ i ∈ F, I.padded i + 1 := by
      have : (Fintype.card ι * I.bound + half : ℝ) < F.card * I.bound + (∑ i ∈ F, I.padded i : ℕ) + 1 := by linarith
      exact_mod_cast this
    have h₂' : Fintype.card ι * I.bound + ∑ i ∈ F, I.padded i < F.card * I.bound + half + 1 := by
      have : (Fintype.card ι * I.bound + (∑ i ∈ F, I.padded i : ℕ) : ℝ) < F.card * I.bound + half + 1 := by linarith
      exact_mod_cast this
    have hge : Fintype.card ι * I.bound ≤ F.card * I.bound := by omega
    have heq : F.card = Fintype.card ι := le_antisymm hcard (Nat.le_of_mul_le_mul_right hge I.bound_pos)
    rw [heq] at h₁' h₂'
    exact ⟨heq, by omega⟩
  · rintro ⟨heq, hsum⟩ k
    rw [hmargin, heq, hsum]
    linarith

/-- Fill a set of indices up to `n` features with features of the number zero. -/
theorem exists_padded (G : Finset ι) :
    ∃ F : Finset (ι ⊕ ι), F.card = Fintype.card ι ∧ ∑ i ∈ F, I.padded i = ∑ i ∈ G, I.number i := by
  obtain ⟨Z, -, hZ⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset ι))
    (n := Fintype.card ι - G.card) (by simp)
  refine ⟨G.disjSum Z, ?_, ?_⟩
  · rw [Finset.card_disjSum, hZ]
    have := Finset.card_le_univ G
    omega
  · simp [Finset.sum_disjSum, padded]

/-- Theorem 33. Let both kinds of margins occur, and let the sum of the numbers be even. Then a sufficient set of at
most `n` features exists iff some of the numbers add up to half of the sum. So an algorithm for the minimum sufficient
reason of two margins decides the partition problem. -/
theorem small_sufficient_iff {side : κ → Bool} (hside : Function.Surjective side)
    (heven : Even (∑ i, I.number i)) :
    (∃ F, F.card ≤ Fintype.card ι ∧ (I.problem side).Sufficient F) ↔ I.HasHalf := by
  classical
  obtain ⟨half, hhalf⟩ := heven.two_dvd
  constructor
  · rintro ⟨F, hcard, hF⟩
    obtain ⟨-, hsum⟩ := (I.sufficient_iff_half hside hhalf hcard).1 hF
    refine ⟨F.toLeft, ?_⟩
    have hleft : ∑ i ∈ F, I.padded i = ∑ i ∈ F.toLeft, I.number i := by
      conv_lhs => rw [← Finset.toLeft_disjSum_toRight (u := F)]
      simp [Finset.sum_disjSum, padded]
    rw [← hleft, hsum, hhalf]
  · rintro ⟨G, hG⟩
    obtain ⟨F, hcard, hsum⟩ := I.exists_padded G
    exact ⟨F, hcard.le, (I.sufficient_iff_half hside hhalf hcard.le).2 ⟨hcard, by omega⟩⟩

/-- The set of all features is sufficient, so the predicted class of the classifier of the reduction wins. -/
theorem all_sufficient (side : κ → Bool) : (I.problem side).Sufficient Finset.univ := by
  intro k
  have hall : ∑ i, I.padded i = ∑ i, I.number i := by simp [padded, Fintype.sum_sum_type]
  have hle : ∑ i, I.number i ≤ Fintype.card ι * I.bound := by
    simpa using Finset.sum_le_card_nsmul Finset.univ I.number I.bound fun i _ => I.number_le i
  have hle' : ((∑ i, I.number i : ℕ) : ℝ) ≤ Fintype.card ι * I.bound := by exact_mod_cast hle
  have hnonneg : (0 : ℝ) ≤ (∑ i, I.number i : ℕ) := Nat.cast_nonneg _
  rw [sum_gain, hall, Finset.card_univ, Fintype.card_sum]
  simp only [problem]
  push_cast at hle' hnonneg ⊢
  split_ifs <;> linarith

/-- Theorem 33 for a multiclass classifier with one rival class for each margin. With one margin of each kind, the
classifier has three classes. -/
theorem classifier_small_sufficient_iff [DecidableEq ι] {side : κ → Bool}
    (hside : Function.Surjective side) (heven : Even (∑ i, I.number i)) :
    (∃ F, F.card ≤ Fintype.card ι ∧ (classifier (I.problem side)).problem.Sufficient F) ↔ I.HasHalf := by
  simp only [classifier_sufficient_iff (I.problem side) (I.all_sufficient side)]
  exact I.small_sufficient_iff hside heven

end Partition

end EBaMlProofs.LocalExplanations.Hardness
