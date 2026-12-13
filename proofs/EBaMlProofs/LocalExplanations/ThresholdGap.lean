import EBaMlProofs.LocalExplanations.Greedy

/-!
# The greedy threshold rule with approximate values

This file is abstract: it knows nothing about EBMs or floating point. The code sorts approximate values, not the exact
values of the model, so its order is a top order of the approximate values only. If each approximate value is within
`δ` of its exact value, and each tested partial sum is clear of the threshold by `δ` for each of its terms, the answer
of the approximate values is the answer of the exact values.

* `sum_sub_le` bounds the sum of the errors over a set.
* `gap_threshold_minimal` is the analogue of `Greedy.threshold_minimal`.
* `gap_no_answer` is the analogue of `Greedy.no_answer`.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.ThresholdGap

open EBaMlProofs.LocalExplanations.Greedy

variable {ι : Type*} [Fintype ι] {n : ℕ}

omit [Fintype ι] in
/-- The sums of two families over a set differ by at most the size of the set times the largest difference. -/
theorem sum_sub_le {exact approx : ι → ℝ} {δ : ℝ} (hδ : ∀ i, |approx i - exact i| ≤ δ) (S : Finset ι) :
    |∑ i ∈ S, approx i - ∑ i ∈ S, exact i| ≤ S.card * δ := by
  rw [← Finset.sum_sub_distrib]
  calc |∑ i ∈ S, (approx i - exact i)| ≤ ∑ i ∈ S, |approx i - exact i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _i ∈ S, δ := Finset.sum_le_sum fun i _ => hδ i
    _ = S.card * δ := by rw [Finset.sum_const, nsmul_eq_mul]

omit [Fintype ι] in
/-- A set of size `j` has an exact sum of at most the `j`-th partial sum of the approximate order plus `j δ`. -/
theorem sum_le_partialSum {exact approx : ι → ℝ} {δ : ℝ} {e : Fin n ≃ ι}
    (he : Antitone (approx ∘ e))
    (hδ : ∀ i, |approx i - exact i| ≤ δ) (S : Finset ι) :
    ∑ i ∈ S, exact i ≤ partialSum approx e S.card + S.card * δ := by
  classical
  have : Fintype ι := Fintype.ofEquiv _ e
  have hSn : S.card ≤ n := (Finset.card_le_univ S).trans (card_eq e).le
  have htop := topSet_sum_le (isTopSet_prefixSet he hSn) (card_prefixSet e hSn).symm
  rw [sum_prefixSet] at htop
  have herror := abs_le.1 (sum_sub_le hδ S)
  linarith [herror.1]

omit [Fintype ι] in
/-- The greedy threshold rule with approximate values. Let the order be antitone in the approximate values, each
within `δ` of its exact value. If the `k`-th partial sum passes `τ + k δ`, and no earlier partial sum passes `τ - j δ`,
then the first `k` elements have an exact sum above `τ`, and every set with an exact sum above `τ` has at least `k`
elements. -/
theorem gap_threshold_minimal {exact approx : ι → ℝ} {δ : ℝ} {e : Fin n ≃ ι}
    (he : Antitone (approx ∘ e))
    (hδ : ∀ i, |approx i - exact i| ≤ δ) {τ : ℝ} {k : ℕ} (hk : k ≤ n)
    (hgt : τ + k * δ < partialSum approx e k) (hbefore : ∀ j < k, partialSum approx e j + j * δ ≤ τ) :
    τ < ∑ i ∈ prefixSet e hk, exact i ∧ ∀ S : Finset ι, τ < ∑ i ∈ S, exact i → k ≤ S.card := by
  classical
  have : Fintype ι := Fintype.ofEquiv _ e
  refine ⟨?_, fun S hS => ?_⟩
  · have herror := abs_le.1 (sum_sub_le hδ (prefixSet e hk))
    rw [sum_prefixSet, card_prefixSet] at herror
    linarith [herror.2]
  · by_contra hlt
    have hbound := sum_le_partialSum he hδ S
    have := hbefore S.card (not_le.1 hlt)
    linarith

omit [Fintype ι] in
/-- No answer with approximate values. If every partial sum of the approximate order is below `τ - j δ`, then no set
has an exact sum above `τ`. -/
theorem gap_no_answer {exact approx : ι → ℝ} {δ : ℝ} {e : Fin n ≃ ι}
    (he : Antitone (approx ∘ e))
    (hδ : ∀ i, |approx i - exact i| ≤ δ) {τ : ℝ} (h : ∀ j ≤ n, partialSum approx e j + j * δ ≤ τ)
    (S : Finset ι) : ∑ i ∈ S, exact i ≤ τ := by
  classical
  have : Fintype ι := Fintype.ofEquiv _ e
  have hSn : S.card ≤ n := (Finset.card_le_univ S).trans (card_eq e).le
  exact (sum_le_partialSum he hδ S).trans (h _ hSn)

end EBaMlProofs.LocalExplanations.ThresholdGap
