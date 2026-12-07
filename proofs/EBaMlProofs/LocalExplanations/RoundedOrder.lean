import EBaMlProofs.LocalExplanations.RoundedValues
import EBaMlProofs.LocalExplanations.Greedy

/-!
# The order, the tolerance and the tests of the threshold search on rounded real numbers

* `sortByValue_perm` and `sortByValue_pairwise`: at `Rounded`, the order of the kernel holds each feature once, from
  the largest value to the smallest.
* `orderEquiv` and `partialSum_orderEquiv`: the order as a permutation of `Fin n`, and its partial sums as sums of
  lists.
* `tolerance_ge`: the tolerance `slack * largest + floor` of the code covers `N` error units.
* `round_sub_le`: a rounded difference of two values at most `largest` in size is within one error unit of the exact
  difference.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedOrder

open EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.Greedy Rounded

/-! ## The order -/

/-- The order of the sort: the value of `second` is at most the value of `first`. -/
def valueLE (values : List Rounded) (first second : Nat) : Prop := values[second]! ≤ values[first]!

instance (values : List Rounded) : DecidableRel (valueLE values) := fun _ _ => inferInstanceAs (Decidable (_ ≤ _))

instance (values : List Rounded) : Std.Total (valueLE values) :=
  ⟨fun first second => le_total (values[second]!).val (values[first]!).val⟩

instance (values : List Rounded) : IsTrans Nat (valueLE values) :=
  ⟨fun _ _ _ hfirst hsecond => le_trans (α := ℝ) hsecond hfirst⟩

theorem insertByValue_eq (values : List Rounded) (index : Nat) (sorted : List Nat) :
    insertByValue values index sorted = sorted.orderedInsert (valueLE values) index := by
  induction sorted with
  | nil => rfl
  | cons other rest ih =>
    simp only [insertByValue, List.orderedInsert_cons, valueLE, ih]
    by_cases hle : values[other]! ≤ values[index]! <;> simp [hle]

theorem sortByValue_eq (values : List Rounded) (count : Nat) :
    sortByValue values count = (List.range count).insertionSort (valueLE values) := by
  unfold sortByValue List.insertionSort
  congr
  funext index sorted
  exact insertByValue_eq values index sorted

theorem sortByValue_perm (values : List Rounded) (count : Nat) :
    (sortByValue values count).Perm (List.range count) := by
  rw [sortByValue_eq]
  exact List.perm_insertionSort _ _

theorem sortByValue_pairwise (values : List Rounded) (count : Nat) :
    (sortByValue values count).Pairwise (valueLE values) := by
  rw [sortByValue_eq]
  exact List.pairwise_insertionSort _ _

/-- A list that holds each of `0` to `n - 1` once, as a permutation of `Fin n`. -/
def orderEquiv {n : Nat} (order : List Nat) (hperm : order.Perm (List.range n)) : Fin n ≃ Fin n :=
  Equiv.ofBijective
    (fun position => ⟨order[position.val]'(by rw [hperm.length_eq, List.length_range]; exact position.2), by
      have hlength : position.val < order.length := by rw [hperm.length_eq, List.length_range]; exact position.2
      have := hperm.mem_iff.1 (List.getElem_mem hlength)
      simpa using this⟩)
    (Finite.injective_iff_bijective.1 fun first second hequal => Fin.ext <|
      (hperm.nodup_iff.2 List.nodup_range).getElem_inj_iff.1 (congrArg Fin.val hequal))

@[simp] theorem orderEquiv_val {n : Nat} (order : List Nat) (hperm : order.Perm (List.range n)) (position : Fin n) :
    (orderEquiv order hperm position).val = order[position.val]! := by
  have hlength : position.val < order.length := by rw [hperm.length_eq, List.length_range]; exact position.2
  simp [orderEquiv, getElem!_pos order position.val hlength]

/-- The partial sums of the permutation are the sums of the first entries of the list. -/
theorem partialSum_orderEquiv {n : Nat} (order : List Nat) (hperm : order.Perm (List.range n)) (value : Nat → ℝ)
    {count : Nat} (hcount : count ≤ n) :
    partialSum (fun index : Fin n => value index.val) (orderEquiv order hperm) count =
      ((order.take count).map value).sum := by
  have hlength : order.length = n := by rw [hperm.length_eq, List.length_range]
  induction count with
  | zero => simp [partialSum]
  | succ count ih =>
    rw [partialSum, Finset.sum_range_succ, ← partialSum, ih (by omega), List.take_add_one,
      List.getElem?_eq_getElem (by omega), List.map_append, List.sum_append]
    simp only [Option.toList_some, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    congr 1
    simp [seq, show count < n by omega, getElem!_pos order count (by omega)]

/-- The order is antitone in the values. -/
theorem antitone_orderEquiv {n : Nat} (values : List Rounded) :
    Antitone ((fun index : Fin n => (values[index.val]!).val) ∘
      orderEquiv (sortByValue values n) (sortByValue_perm values n)) := by
  intro first second hle
  rcases hle.lt_or_eq with hlt | heq
  · have hpairwise := List.pairwise_iff_getElem.1 (sortByValue_pairwise values n) first.val second.val
      (by rw [(sortByValue_perm values n).length_eq, List.length_range]; exact first.2)
      (by rw [(sortByValue_perm values n).length_eq, List.length_range]; exact second.2) hlt
    have hlength : ∀ position : Fin n, position.val < (sortByValue values n).length := fun position => by
      rw [(sortByValue_perm values n).length_eq, List.length_range]; exact position.2
    simp only [Function.comp, orderEquiv_val, getElem!_pos (sortByValue values n) first.val (hlength first),
      getElem!_pos (sortByValue values n) second.val (hlength second)]
    exact hpairwise
  · rw [heq]

/-! ## The tolerance -/

/-- The tolerance of the code covers `count` error units, when `slack` is at least `4 count u` and `floor` at least
`2 count η`, for `count ≥ 2`. -/
theorem tolerance_ge {slack floor largest count : ℝ} (hcount : 2 ≤ count) (hlargest : 0 ≤ largest)
    (hslack : 4 * count * binary64.unitRoundoff ≤ slack) (hfloor : 2 * count * binary64.minSubnormal ≤ floor) :
    count * errorUnit largest ≤ RoundedRun.round (RoundedRun.round (slack * largest) + floor) := by
  have hu := unitRoundoff_le
  have hu0 := unitRoundoff_nonneg
  have hη := minSubnormal_nonneg
  have hcount0 : (0 : ℝ) ≤ count := by linarith
  have hslack0 : 0 ≤ slack := le_trans (by positivity) hslack
  have hproduct0 : 0 ≤ slack * largest := mul_nonneg hslack0 hlargest
  have hproduct : 4 * count * binary64.unitRoundoff * largest ≤ slack * largest :=
    mul_le_mul_of_nonneg_right hslack hlargest
  have hfirst := abs_le.1 (round_error (slack * largest))
  rw [abs_of_nonneg hproduct0] at hfirst
  set first := RoundedRun.round (slack * largest)
  have hone : (3 : ℝ) / 4 ≤ 1 - binary64.unitRoundoff := by linarith
  have hscaled : (3 / 4) * (slack * largest) ≤ (1 - binary64.unitRoundoff) * (slack * largest) :=
    mul_le_mul_of_nonneg_right hone hproduct0
  have hcη : 2 * binary64.minSubnormal ≤ count * binary64.minSubnormal := mul_le_mul_of_nonneg_right hcount hη
  have hcul : 0 ≤ count * binary64.unitRoundoff * largest := mul_nonneg (mul_nonneg hcount0 hu0) hlargest
  have hsum0 : 0 ≤ first + floor := by nlinarith [hfirst.1]
  have hsecond := abs_le.1 (round_error (first + floor))
  rw [abs_of_nonneg hsum0] at hsecond
  have hy : (3 / 4) * (first + floor) ≤ (1 - binary64.unitRoundoff) * (first + floor) :=
    mul_le_mul_of_nonneg_right hone hsum0
  unfold errorUnit
  nlinarith [hfirst.1, hsecond.1]

/-! ## The tests -/

/-- A rounded difference of two values at most `largest` in size is within one error unit of the exact difference. -/
theorem round_sub_le {first second largest : ℝ} (hfirst : |first| ≤ largest) (hsecond : |second| ≤ largest) :
    |RoundedRun.round (first - second) - (first - second)| ≤ errorUnit largest := by
  have herror := round_error (first - second)
  have hdifference : |first - second| ≤ 2 * largest := by
    calc |first - second| ≤ |first| + |second| := abs_sub _ _
      _ ≤ 2 * largest := by linarith
  have hu0 := unitRoundoff_nonneg
  have hη := minSubnormal_nonneg
  unfold errorUnit
  have hscaled := mul_le_mul_of_nonneg_left hdifference hu0
  linarith

end EBaMlProofs.LocalExplanations.RoundedOrder
