import EBaMlProofs.Recourse.Target
import EBaMlProofs.Recourse.Bounds
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.NormNum

/-!
# One change is enough where the bin with the largest sum of gains needs two

This file states the counterexample of the unit test
`test_a_target_counterfactual_finds_one_change_where_the_bin_with_the_largest_sum_needs_two` with its numbers, as a
classifier with the target class `0` of `Target.lean`. It shows why `_target_counterfactual` keeps every bin of a
feature as an alternative. A search that keeps only the bin with the largest sum of gains over the margins misses the
smallest plan.

* `exampleMulticlass` is the classifier: three classes, the feature `0` with three bins and the feature `1` with two.
* `gains_example` lists the gains of the alternatives, and `largest_sum_example` compares the two sums of feature `0`.
* `valid_example_iff` says when a plan is valid, in the numbers of its bins.
* `one_change_example`, `largest_sum_needs_two` and `two_changes_example` are Example 1 of the recourse paper.
-/

open Finset EBaMlProofs.LocalExplanations

namespace EBaMlProofs.Recourse.Multiclass

/-- The bins of the two features: three for the feature `0`, and two for the feature `1`. -/
abbrev ExampleBin (i : Fin 2) : Type := Fin (if i = 0 then 3 else 2)

/-- The score of a class for a bin of a feature. Each score that the table does not name is `0`. -/
def exampleScore : Fin 3 → Fin 2 → ℕ → ℝ
  | 0, 0, 1 => 10
  | 2, 0, 1 => 8
  | 0, 0, 2 => 6
  | 2, 0, 2 => -1
  | 0, 1, 1 => 4
  | 2, 1, 1 => 4
  | _, _, _ => 0

/-- The classifier of the unit test. The intercepts are `0`, `9` and `1`, the instance is in the bin `0` of each
feature, and no score has a deviation, so the class `1` is the predicted class. -/
noncomputable def exampleMulticlass : LocalExplanations.Multiclass (Fin 2) ExampleBin (Fin 3) where
  w := 1
  b := ![0, 9, 1]
  deviationWeight := 0
  s k i v := exampleScore k i v.val
  sd _ _ _ := 0
  P _ := univ
  c i := ⟨0, by split <;> decide⟩
  deviationWeight_nonneg := le_rfl
  sd_nonneg _ _ _ := le_rfl
  c_mem _ := mem_univ _

/-- Every bin of each feature is allowed. -/
def exampleAllowed : ∀ i, Finset (ExampleBin i) := fun _ => univ

/-- The alternatives of a feature of the example. -/
abbrev ExampleAlt (i : Fin 2) : Type := TargetAlt exampleMulticlass exampleAllowed i

/-- The plans of the example. -/
abbrev ExamplePlan : Type := Plan (Fin 2) ExampleAlt

/-- The covering problem of the example for the target class `0`. -/
noncomputable def exampleProblem (cost : ∀ i, ExampleAlt i → ℝ) (hcost : ∀ i a, 0 < cost i a) :
    Problem (Fin 2) ExampleAlt {j : Fin 3 // j ≠ 0} :=
  targetProblem exampleMulticlass exampleAllowed 0 cost hcost

/-- The number of the bin in which a plan puts a feature. -/
noncomputable def binOf (p : ExamplePlan) (i : Fin 2) : ℕ := (targetBins exampleMulticlass exampleAllowed p i).val

/-- The gain of a bin of a feature for the margin of the class `0` against the class `j`. -/
def exampleGain (j : Fin 3) (i : Fin 2) (v : ℕ) : ℝ := exampleScore 0 i v - exampleScore j i v

/-- A feature that a plan does not change stays in the bin `0`. -/
theorem binOf_of_none {p : ExamplePlan} {i : Fin 2} (h : p i = none) : binOf p i = 0 := by
  simp only [binOf, targetBins]
  rw [h]
  rfl

/-- The bin of the instance gains nothing. -/
theorem exampleGain_zero (j : Fin 3) (i : Fin 2) : exampleGain j i 0 = 0 := by
  fin_cases i <;> fin_cases j <;> simp [exampleGain, exampleScore]

/-- The predicted class is `1`: its score is above the scores of the other classes. -/
theorem predicted_example (j : Fin 3) (hj : j ≠ 1) : exampleMulticlass.score j < exampleMulticlass.score 1 := by
  fin_cases j <;> simp_all [LocalExplanations.Multiclass.score, exampleMulticlass, exampleScore]

/-- The gains of an alternative of the problem are the numbers of `exampleGain`. -/
theorem gain_exampleProblem (cost : ∀ i, ExampleAlt i → ℝ) (hcost : ∀ i a, 0 < cost i a) (i : Fin 2)
    (a : ExampleAlt i) (j : {j : Fin 3 // j ≠ 0}) :
    (exampleProblem cost hcost).gain i a j = exampleGain j.1 i a.1.val := by
  obtain ⟨j, hj⟩ := j
  fin_cases i <;> fin_cases j <;>
    simp [exampleProblem, targetProblem, movedTerm, keptTerm, exampleMulticlass, exampleGain, exampleScore]

/-- The gains for the margins against the classes `1` and `2`: `10` and `2` for the bin `1` of the feature `0`, `6`
and `7` for its bin `2`, and `4` and `0` for the bin `1` of the feature `1`. -/
theorem gains_example :
    (exampleGain 1 0 1 = 10 ∧ exampleGain 2 0 1 = 2) ∧ (exampleGain 1 0 2 = 6 ∧ exampleGain 2 0 2 = 7) ∧
      (exampleGain 1 1 1 = 4 ∧ exampleGain 2 1 1 = 0) := by
  norm_num [exampleGain, exampleScore]

/-- Example 1 (a). The bin `2` of the feature `0` has the larger sum of gains over the two margins, `13` against
`12`. -/
theorem largest_sum_example :
    exampleGain 1 0 1 + exampleGain 2 0 1 = 12 ∧ exampleGain 1 0 2 + exampleGain 2 0 2 = 13 := by
  norm_num [exampleGain, exampleScore]

/-- A plan is valid iff the gains of its bins raise the margins `-9` and `-1` above `0`. -/
theorem valid_example_iff (cost : ∀ i, ExampleAlt i → ℝ) (hcost : ∀ i a, 0 < cost i a) (p : ExamplePlan) :
    (exampleProblem cost hcost).Valid ⟨none, fun _ _ => False⟩ p ↔
      0 < -9 + (exampleGain 1 0 (binOf p 0) + exampleGain 1 1 (binOf p 1)) ∧
        0 < -1 + (exampleGain 2 0 (binOf p 0) + exampleGain 2 1 (binOf p 1)) := by
  have hmargin : ∀ j : {j : Fin 3 // j ≠ 0}, (exampleProblem cost hcost).margin p j =
      exampleMulticlass.b 0 - exampleMulticlass.b j.1 +
        (exampleGain j.1 0 (binOf p 0) + exampleGain j.1 1 (binOf p 1)) := by
    have hpick : ∀ i j, (exampleProblem cost hcost).pickGain p i j = exampleGain j.1 i (binOf p i) := by
      intro i j
      cases h : p i with
      | none => simp [Problem.pickGain, h, binOf_of_none h, exampleGain_zero]
      | some a => simp [Problem.pickGain, binOf, targetBins, h, gain_exampleProblem]
    intro j
    simp only [Problem.margin, Fin.sum_univ_two, hpick]
    congr 1
    simp [exampleProblem, targetProblem, keptTerm, exampleMulticlass, exampleScore]
  simp only [Problem.Valid, reduceCtorEq, false_implies, implies_true, not_false_eq_true, and_true, hmargin]
  constructor
  · intro h
    have h1 := h ⟨1, by decide⟩
    have h2 := h ⟨2, by decide⟩
    simp only [exampleMulticlass] at h1 h2
    norm_num at h1 h2
    constructor <;> linarith
  · rintro ⟨h1, h2⟩ ⟨j, hj⟩
    fin_cases j
    · exact absurd rfl hj
    · simp only [exampleMulticlass]
      norm_num
      linarith
    · simp only [exampleMulticlass]
      norm_num
      linarith

/-- A feature that a plan puts in a bin other than the bin `0` is changed. -/
theorem mem_changed_of_binOf (p : ExamplePlan) (i : Fin 2) (h : binOf p i ≠ 0) : i ∈ Problem.changed p := by
  simp only [Problem.changed, mem_filter, mem_univ, true_and]
  cases hp : p i with
  | none => exact absurd (binOf_of_none hp) h
  | some a => rfl

/-- The plan that puts each feature `i` in the bin `v i`. A feature with the bin `0` does not change. -/
noncomputable def examplePlan (v : ∀ i, ExampleBin i) : ExamplePlan := fun i =>
  if h : v i ≠ exampleMulticlass.c i then some ⟨v i, mem_filter.2 ⟨mem_univ _, h⟩⟩ else none

theorem mem_changed_examplePlan (v : ∀ i, ExampleBin i) (i : Fin 2) :
    i ∈ Problem.changed (examplePlan v) ↔ (v i).val ≠ 0 := by
  by_cases h : v i = exampleMulticlass.c i
  · have hnone : examplePlan v i = none := by simp [examplePlan, h]
    have hzero : (v i).val = 0 := congrArg Fin.val h
    simp [Problem.changed, hnone, hzero]
  · have hval : (v i).val ≠ 0 := fun hzero => h (Fin.ext hzero)
    simp [Problem.changed, examplePlan, h, hval]

theorem binOf_examplePlan (v : ∀ i, ExampleBin i) (i : Fin 2) : binOf (examplePlan v) i = (v i).val := by
  by_cases h : v i = exampleMulticlass.c i <;> simp [binOf, targetBins, examplePlan, h]

/-- Example 1 (b). The plan that moves only the feature `0` to its bin `1` is valid. Each valid plan changes at least
one feature, so one change is the fewest. -/
theorem one_change_example (cost : ∀ i, ExampleAlt i → ℝ) (hcost : ∀ i a, 0 < cost i a) :
    (∃ p, (exampleProblem cost hcost).Valid ⟨none, fun _ _ => False⟩ p ∧ binOf p 0 = 1 ∧
      Problem.changed p = {0}) ∧
      ∀ p, (exampleProblem cost hcost).Valid ⟨none, fun _ _ => False⟩ p → 1 ≤ (Problem.changed p).card := by
  constructor
  · let v : ∀ i, ExampleBin i := fun i => if h : i = 0 then ⟨1, by simp [h]⟩ else ⟨0, by simp [h]⟩
    have h0 : binOf (examplePlan v) 0 = 1 := by simp [binOf_examplePlan, v]
    have h1 : binOf (examplePlan v) 1 = 0 := by simp [binOf_examplePlan, v]
    refine ⟨examplePlan v, ?_, h0, ?_⟩
    · rw [valid_example_iff, h0, h1]
      norm_num [exampleGain, exampleScore]
    · ext i
      rw [mem_changed_examplePlan]
      fin_cases i <;> simp [v]
  · intro p hp
    refine Problem.one_le_card _ (fun h => ?_) hp
    have := h ⟨1, by decide⟩
    simp [exampleProblem, targetProblem, keptTerm, exampleMulticlass, exampleScore] at this
    linarith

/-- Example 1 (c). A valid plan that does not move the feature `0` to its bin `1` changes both features. The bin with
the largest sum of gains, the bin `2`, is such a case. -/
theorem largest_sum_needs_two (cost : ∀ i, ExampleAlt i → ℝ) (hcost : ∀ i a, 0 < cost i a) (p : ExamplePlan)
    (hp : (exampleProblem cost hcost).Valid ⟨none, fun _ _ => False⟩ p) (hbin : binOf p 0 ≠ 1) :
    Problem.changed p = univ := by
  rw [valid_example_iff] at hp
  have hlt0 : binOf p 0 < 3 := (targetBins exampleMulticlass exampleAllowed p 0).isLt
  have hlt1 : binOf p 1 < 2 := (targetBins exampleMulticlass exampleAllowed p 1).isLt
  have hboth : binOf p 0 ≠ 0 ∧ binOf p 1 ≠ 0 := by
    generalize binOf p 0 = first at *
    generalize binOf p 1 = second at *
    interval_cases first <;> interval_cases second <;> simp_all [exampleGain, exampleScore] <;> linarith
  ext i
  fin_cases i
  · simpa using mem_changed_of_binOf p 0 hboth.1
  · simpa using mem_changed_of_binOf p 1 hboth.2

/-- Example 1 (d). With the bin `2` of the feature `0`, the plan that also moves the feature `1` is valid. So a search
that keeps only the bin with the largest sum finds a plan, and the plan has two changes where one is enough. -/
theorem two_changes_example (cost : ∀ i, ExampleAlt i → ℝ) (hcost : ∀ i a, 0 < cost i a) :
    ∃ p, (exampleProblem cost hcost).Valid ⟨none, fun _ _ => False⟩ p ∧ binOf p 0 = 2 ∧
      (Problem.changed p).card = 2 := by
  let v : ∀ i, ExampleBin i := fun i => if h : i = 0 then ⟨2, by simp [h]⟩ else ⟨1, by simp [h]⟩
  have h0 : binOf (examplePlan v) 0 = 2 := by simp [binOf_examplePlan, v]
  have h1 : binOf (examplePlan v) 1 = 1 := by simp [binOf_examplePlan, v]
  have hvalid : (exampleProblem cost hcost).Valid ⟨none, fun _ _ => False⟩ (examplePlan v) := by
    rw [valid_example_iff, h0, h1]
    norm_num [exampleGain, exampleScore]
  refine ⟨examplePlan v, hvalid, h0, ?_⟩
  rw [largest_sum_needs_two cost hcost _ hvalid (by omega)]
  simp

end EBaMlProofs.Recourse.Multiclass
