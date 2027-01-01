import EBaMlProofs.LocalExplanations.EfficientFunctions
import EBaMlProofs.LocalExplanations.FixedMargins
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Rat.BigOperators
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Logic.Equiv.Fin.Basic

/-!
# The hardness of the sufficient reason, with each trusted result as a premise

This file proves Corollaries 3, 4 and 11 of the paper for an abstract class of efficient functions
(`EfficientFunctions.lean`). The published results enter as hypotheses with the name of their source: `karp_set_cover`,
`karp_partition` and `dinur_steurer`. The running time of each reduction enters as a hypothesis too. The signature of a
theorem therefore shows everything that its conclusion trusts.

* `CoveringTable` is a covering problem with rational numbers, and `ClassifierTable` is a multiclass classifier with two
  bins for each feature and rational numbers. An instance is a table with its two sizes.
* `coverTable`, `partitionTable` and `CoveringTable.classifier` are the three reductions. They are plain functions, and
  `HardnessCodes.lean` bounds their running time.
* `covering_hard` and `classifier_hard` are the hardness of Corollary 3. `fixed_covering_hard` and
  `fixed_classifier_hard` are the hardness of Corollary 11. The membership in NP is in `HardnessNP.lean`.
* `covering_approximation` and `classifier_approximation` are the first part of Corollary 4, for every ratio.
  `covering_hard_to_approximate` and `classifier_hard_to_approximate` are the second part, for `logRatio`.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Hardness

/-! ### The tables -/

/-- A covering problem with `features` features, `margins` margins and rational numbers. -/
structure CoveringTable (features margins : ℕ) where
  /-- The worst case of each margin. -/
  worst : Fin margins → ℚ
  /-- The gain of each feature for each margin. -/
  gain : Fin margins → Fin features → ℚ
  gain_nonneg : ∀ k i, 0 ≤ gain k i

/-- The covering problem of a table, over the real numbers. -/
noncomputable def CoveringTable.problem {features margins : ℕ} (T : CoveringTable features margins) :
    Covering.Problem (Fin features) (Fin margins) where
  worst k := T.worst k
  gain k i := T.gain k i
  gain_nonneg k i := by exact_mod_cast T.gain_nonneg k i

/-- A multiclass classifier with the predicted class `none`, one rival class for each margin, two bins for each feature
and rational numbers. These classifiers are a part of all classifiers, so a hardness result for them holds for all. -/
structure ClassifierTable (features margins : ℕ) where
  /-- The intercept of each class. -/
  intercept : Option (Fin margins) → ℚ
  /-- The number of standard deviations. -/
  deviationWeight : ℚ
  /-- The score of each bin, for each class. -/
  score : Option (Fin margins) → Fin features → Bool → ℚ
  /-- The standard deviation of each score. -/
  deviation : Option (Fin margins) → Fin features → Bool → ℚ
  /-- The plausible bins. -/
  plausible : Fin features → Finset Bool
  /-- The bin of the instance. -/
  bin : Fin features → Bool
  deviationWeight_nonneg : 0 ≤ deviationWeight
  deviation_nonneg : ∀ j i v, 0 ≤ deviation j i v
  bin_mem : ∀ i, bin i ∈ plausible i

/-- The classifier of a table, over the real numbers. -/
noncomputable def ClassifierTable.multiclass {features margins : ℕ} (T : ClassifierTable features margins) :
    Multiclass (Fin features) (fun _ => Bool) (Option (Fin margins)) where
  w := none
  b j := T.intercept j
  deviationWeight := T.deviationWeight
  s j i v := T.score j i v
  sd j i v := T.deviation j i v
  P := T.plausible
  c := T.bin
  deviationWeight_nonneg := by exact_mod_cast T.deviationWeight_nonneg
  sd_nonneg j i v := by exact_mod_cast T.deviation_nonneg j i v
  c_mem := T.bin_mem

/-- The class `none` is the predicted class: it has a higher score than every rival. -/
def ClassifierTable.Wins {features margins : ℕ} (T : ClassifierTable features margins) : Prop :=
  ∀ j, j ≠ none → T.multiclass.score j < T.multiclass.score none

/-- A set is a sufficient reason of the classifier: the class `none` is the predicted class, and the set keeps it. -/
def ClassifierTable.Reason {features margins : ℕ} (T : ClassifierTable features margins) (F : Finset (Fin features)) :
    Prop :=
  T.Wins ∧ T.multiclass.problem.Sufficient F

/-! ### The reductions -/

/-- The table of an instance of Set Cover: the problem of Theorem 7. -/
def coverTable {features margins : ℕ} (I : SetCover (Fin features) (Fin margins)) : CoveringTable features margins where
  worst _ := -1 / 2
  gain k i := if k ∈ I.sets i then 1 else 0
  gain_nonneg k i := by split_ifs <;> norm_num

theorem coverTable_problem {features margins : ℕ} (I : SetCover (Fin features) (Fin margins)) :
    (coverTable I).problem = I.problem := by
  simp only [CoveringTable.problem, coverTable, SetCover.problem, Covering.Problem.mk.injEq]
  refine ⟨funext fun _ => by norm_num, funext fun k => funext fun i => ?_⟩
  unfold SetCover.gain
  split_ifs <;> norm_num

/-- The classifier of a covering table: the classifier of Lemma 28 with rational numbers. -/
def CoveringTable.classifier {features margins : ℕ} (T : CoveringTable features margins) :
    ClassifierTable features margins where
  intercept j := j.elim 0 fun k => -T.worst k
  deviationWeight := 0
  score j i v := j.elim 0 fun k => if v then -T.gain k i else 0
  deviation _ _ _ := 0
  plausible _ := Finset.univ
  bin _ := true
  deviationWeight_nonneg := le_rfl
  deviation_nonneg _ _ _ := le_rfl
  bin_mem _ := Finset.mem_univ _

theorem classifier_multiclass {features margins : ℕ} (T : CoveringTable features margins) :
    T.classifier.multiclass = Hardness.classifier T.problem := by
  simp only [ClassifierTable.multiclass, CoveringTable.classifier, Hardness.classifier, CoveringTable.problem,
    Multiclass.mk.injEq, Rat.cast_zero, true_and, and_true]
  refine ⟨funext fun j => ?_, funext fun j => funext fun i => funext fun v => ?_⟩
  · cases j <;> simp
  · cases j <;> cases v <;> simp

/-- The class `none` wins iff the set of all features is sufficient for the covering problem. -/
theorem classifier_wins_iff {features margins : ℕ} (T : CoveringTable features margins) :
    T.classifier.Wins ↔ T.problem.Sufficient Finset.univ := by
  have hscore : ∀ k, (Hardness.classifier T.problem).score (some k) =
      -(T.problem.worst k + ∑ i, T.problem.gain k i) := by
    intro k
    simp [Multiclass.score, Hardness.classifier, Finset.sum_neg_distrib]
    ring
  have hnone : (Hardness.classifier T.problem).score none = 0 := by simp [Multiclass.score, Hardness.classifier]
  simp only [ClassifierTable.Wins, classifier_multiclass, hnone]
  constructor
  · intro h k
    have := h (some k) (Option.some_ne_none k)
    rw [hscore] at this
    linarith
  · intro h j hj
    cases j with
    | none => exact absurd rfl hj
    | some k =>
      rw [hscore]
      linarith [h k]

/-- The sufficient reasons of the classifier of a covering table are the sufficient sets of the table. No condition on
the table is necessary: if some set is sufficient, the set of all features is, so the class `none` wins. -/
theorem classifier_reason_iff {features margins : ℕ} (T : CoveringTable features margins)
    (F : Finset (Fin features)) : T.classifier.Reason F ↔ T.problem.Sufficient F := by
  rw [ClassifierTable.Reason, classifier_wins_iff, classifier_multiclass]
  constructor
  · rintro ⟨hall, hF⟩
    exact (classifier_sufficient_iff T.problem hall F).1 hF
  · intro hF
    have hall := T.problem.sufficient_mono (Finset.subset_univ F) hF
    exact ⟨hall, (classifier_sufficient_iff T.problem hall F).2 hF⟩

/-- Theorem 33 for every sum of the numbers. If the sum is odd, no half exists, and no set of at most `n` features is
sufficient. So the reduction needs no special case. -/
theorem Partition.small_sufficient_iff_hasHalf {ι κ : Type} [Fintype ι] (I : Partition ι) {side : κ → Bool}
    (hside : Function.Surjective side) :
    (∃ F, F.card ≤ Fintype.card ι ∧ (I.problem side).Sufficient F) ↔ I.HasHalf := by
  by_cases heven : Even (∑ i, I.number i)
  · exact I.small_sufficient_iff hside heven
  constructor
  · rintro ⟨F, hcard, hF⟩
    refine absurd ?_ heven
    obtain ⟨up, hup⟩ := hside true
    obtain ⟨down, hdown⟩ := hside false
    have h₁ := hF up
    have h₂ := hF down
    rw [Partition.sum_gain] at h₁ h₂
    simp only [Partition.problem, hup, hdown, ite_true, Bool.false_eq_true, ite_false] at h₁ h₂
    have hsize : F.card * I.bound ≤ Fintype.card ι * I.bound := Nat.mul_le_mul_right _ hcard
    have h₁' : ∑ i, I.number i + 2 * (Fintype.card ι * I.bound) <
        1 + 2 * (F.card * I.bound) + 2 * ∑ i ∈ F, I.padded i := by
      have : ((∑ i, I.number i : ℕ) : ℝ) + 2 * (Fintype.card ι * I.bound) <
          1 + 2 * (F.card * I.bound) + 2 * (∑ i ∈ F, I.padded i : ℕ) := by linarith
      exact_mod_cast this
    have h₂' : 2 * (Fintype.card ι * I.bound) + 2 * ∑ i ∈ F, I.padded i <
        1 + 2 * (F.card * I.bound) + ∑ i, I.number i := by
      have : 2 * (Fintype.card ι * I.bound : ℝ) + 2 * (∑ i ∈ F, I.padded i : ℕ) <
          1 + 2 * (F.card * I.bound) + (∑ i, I.number i : ℕ) := by linarith
      exact_mod_cast this
    exact ⟨∑ i ∈ F, I.padded i, by omega⟩
  · rintro ⟨G, hG⟩
    exact absurd ⟨∑ i ∈ G, I.number i, by omega⟩ heven

/-- The partition problem of a list of numbers. The bound is the sum of the numbers plus `1`. -/
def partitionOf {count : ℕ} (numbers : Fin count → ℕ) : Partition (Fin count) where
  number := numbers
  bound := ∑ i, numbers i + 1
  bound_pos := Nat.succ_pos _
  number_le i := (Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)).trans (Nat.le_succ _)

/-- The kind of each margin: the first margin asks for a large sum, and each other margin asks for a small one. -/
def firstSide (others : ℕ) (k : Fin (others + 2)) : Bool := decide (k = 0)

theorem firstSide_surjective (others : ℕ) : Function.Surjective (firstSide others) := by
  intro kind
  cases kind
  · exact ⟨1, by simp [firstSide]⟩
  · exact ⟨0, by simp [firstSide]⟩

/-- The table of a list of numbers: the problem of Theorem 32 with `others + 2` margins. The first `count` features
have the numbers, and the others have the number zero. -/
def partitionTable (others : ℕ) {count : ℕ} (numbers : Fin count → ℕ) : CoveringTable (count + count) (others + 2) where
  worst k := 1 / 2 - (count * (partitionOf numbers).bound +
    (if firstSide others k then 1 else -1) * ((∑ i, numbers i : ℕ) / 2 : ℚ))
  gain k i := (partitionOf numbers).bound +
    (if firstSide others k then 1 else -1) * (partitionOf numbers).padded (finSumFinEquiv.symm i)
  gain_nonneg k i := by
    have hle : ((partitionOf numbers).padded (finSumFinEquiv.symm i) : ℚ) ≤ (partitionOf numbers).bound := by
      exact_mod_cast (partitionOf numbers).padded_le _
    have hnonneg : (0 : ℚ) ≤ (partitionOf numbers).padded (finSumFinEquiv.symm i) := Nat.cast_nonneg _
    split_ifs <;> linarith

theorem partitionTable_sufficient_iff (others : ℕ) {count : ℕ} (numbers : Fin count → ℕ)
    (F : Finset (Fin (count + count))) :
    (partitionTable others numbers).problem.Sufficient F ↔
      ((partitionOf numbers).problem (firstSide others)).Sufficient (F.map finSumFinEquiv.symm.toEmbedding) := by
  refine forall_congr' fun k => ?_
  rw [Finset.sum_map]
  simp only [CoveringTable.problem, partitionTable, Partition.problem, Fintype.card_fin, Equiv.coe_toEmbedding]
  split_ifs <;> push_cast <;> rfl

/-- The numbers have a half iff the table has a sufficient set of at most `count` features. -/
theorem partitionTable_small_iff (others : ℕ) {count : ℕ} (numbers : Fin count → ℕ) :
    (∃ F, F.card ≤ count ∧ (partitionTable others numbers).problem.Sufficient F) ↔
      (partitionOf numbers).HasHalf := by
  rw [← (partitionOf numbers).small_sufficient_iff_hasHalf (firstSide_surjective others), Fintype.card_fin]
  constructor
  · rintro ⟨F, hcard, hF⟩
    exact ⟨F.map finSumFinEquiv.symm.toEmbedding, by rwa [Finset.card_map],
      (partitionTable_sufficient_iff others numbers F).1 hF⟩
  · rintro ⟨F, hcard, hF⟩
    refine ⟨F.map finSumFinEquiv.toEmbedding, by rwa [Finset.card_map], ?_⟩
    rw [partitionTable_sufficient_iff, Finset.map_map]
    simpa using hF

/-! ### The questions: does a set of at most `limit` elements exist -/

/-- An instance of Set Cover: the number of sets, the number of elements and the sets. -/
abbrev CoverInstance : Type := Σ sets elements : ℕ, SetCover (Fin sets) (Fin elements)

/-- A covering problem: the number of features, the number of margins and the table. -/
abbrev CoveringInstance : Type := Σ features margins : ℕ, CoveringTable features margins

/-- A classifier: the number of features, the number of rival classes and the table. -/
abbrev ClassifierInstance : Type := Σ features margins : ℕ, ClassifierTable features margins

/-- Does a cover of at most `limit` sets exist? -/
def coverQuestion (code : Code (CoverInstance × ℕ)) : Question where
  Instance := CoverInstance × ℕ
  code := code
  Yes x := ∃ F, F.card ≤ x.2 ∧ x.1.2.2.IsCover F

/-- Does a sufficient set of at most `limit` features exist? -/
def coveringQuestion (code : Code (CoveringInstance × ℕ)) : Question where
  Instance := CoveringInstance × ℕ
  code := code
  Yes x := ∃ F, F.card ≤ x.2 ∧ x.1.2.2.problem.Sufficient F

/-- Does a sufficient reason of at most `limit` features exist for the classifier? -/
def classifierQuestion (code : Code (ClassifierInstance × ℕ)) : Question where
  Instance := ClassifierInstance × ℕ
  code := code
  Yes x := ∃ F, F.card ≤ x.2 ∧ x.1.2.2.Reason F

/-- The partition problem: do some of the numbers add up to half of their sum? -/
def partitionQuestion (code : Code (Σ count : ℕ, Fin count → ℕ)) : Question where
  Instance := Σ count : ℕ, Fin count → ℕ
  code := code
  Yes x := (partitionOf x.2).HasHalf

/-- The question of `coveringQuestion` for a fixed number of margins. -/
def fixedCoveringQuestion (margins : ℕ) (code : Code ((Σ features : ℕ, CoveringTable features margins) × ℕ)) :
    Question where
  Instance := (Σ features : ℕ, CoveringTable features margins) × ℕ
  code := code
  Yes x := ∃ F, F.card ≤ x.2 ∧ x.1.2.problem.Sufficient F

/-- The question of `classifierQuestion` for a fixed number of rival classes. -/
def fixedClassifierQuestion (margins : ℕ) (code : Code ((Σ features : ℕ, ClassifierTable features margins) × ℕ)) :
    Question where
  Instance := (Σ features : ℕ, ClassifierTable features margins) × ℕ
  code := code
  Yes x := ∃ F, F.card ≤ x.2 ∧ x.1.2.Reason F

/-! ### The maps of the instances -/

/-- The covering problem of an instance of Set Cover. -/
def coverToCovering (x : CoverInstance) : CoveringInstance := ⟨x.1, x.2.1, coverTable x.2.2⟩

/-- The classifier of a covering problem. -/
def coveringToClassifier (x : CoveringInstance) : ClassifierInstance := ⟨x.1, x.2.1, x.2.2.classifier⟩

/-- The covering problem of a list of numbers, with the number of numbers as the limit. -/
def partitionToCovering (others : ℕ) (x : Σ count : ℕ, Fin count → ℕ) :
    (Σ features : ℕ, CoveringTable features (others + 2)) × ℕ :=
  (⟨x.1 + x.1, partitionTable others x.2⟩, x.1)

/-- The classifier of a covering problem with a fixed number of margins. -/
def fixedToClassifier (margins : ℕ) (x : Σ features : ℕ, CoveringTable features margins) :
    Σ features : ℕ, ClassifierTable features margins := ⟨x.1, x.2.classifier⟩

/-! ### Corollaries 3 and 11: the decision problems -/

section Decision

variable {C : EfficientFunctions} {NP : Set Question}

/-- Corollary 3, the hardness for covering problems. The premises are the theorem of Karp for Set Cover and the running
time of the reduction. -/
theorem covering_hard {coverCode : Code (CoverInstance × ℕ)} {coveringCode : Code (CoveringInstance × ℕ)}
    (karp_set_cover : C.Hard NP (coverQuestion coverCode))
    (reduction_efficient : C.Efficient coverCode coveringCode (Prod.map coverToCovering id)) :
    C.Hard NP (coveringQuestion coveringCode) := by
  refine karp_set_cover.of_reduces ⟨_, reduction_efficient, fun x => ?_⟩
  change _ ↔ ∃ F, F.card ≤ x.2 ∧ (coverTable x.1.2.2).problem.Sufficient F
  rw [coverTable_problem]
  exact (SetCover.min_size_iff x.1.2.2 x.2).symm

/-- Corollary 3, the hardness for classifiers. It follows from the hardness for covering problems, because the
classifier of a covering problem has the same sufficient sets. -/
theorem classifier_hard {coverCode : Code (CoverInstance × ℕ)} {coveringCode : Code (CoveringInstance × ℕ)}
    {classifierCode : Code (ClassifierInstance × ℕ)}
    (karp_set_cover : C.Hard NP (coverQuestion coverCode))
    (reduction_efficient : C.Efficient coverCode coveringCode (Prod.map coverToCovering id))
    (classifier_efficient : C.Efficient coveringCode classifierCode (Prod.map coveringToClassifier id)) :
    C.Hard NP (classifierQuestion classifierCode) := by
  refine (covering_hard karp_set_cover reduction_efficient).of_reduces ⟨_, classifier_efficient, fun x => ?_⟩
  exact exists_congr fun F => and_congr_right fun _ => (classifier_reason_iff x.1.2.2 F).symm

/-- Corollary 11, the hardness for covering problems with `others + 2` margins. The premises are the theorem of Karp for
the partition problem and the running time of the reduction. -/
theorem fixed_covering_hard (others : ℕ) {partitionCode : Code (Σ count : ℕ, Fin count → ℕ)}
    {coveringCode : Code ((Σ features : ℕ, CoveringTable features (others + 2)) × ℕ)}
    (karp_partition : C.Hard NP (partitionQuestion partitionCode))
    (reduction_efficient : C.Efficient partitionCode coveringCode (partitionToCovering others)) :
    C.Hard NP (fixedCoveringQuestion (others + 2) coveringCode) :=
  karp_partition.of_reduces ⟨_, reduction_efficient, fun x => (partitionTable_small_iff others x.2).symm⟩

/-- Corollary 11, the hardness for classifiers with `others + 3` classes: the predicted class and `others + 2` rivals.
For `others = 0`, the classifier has three classes. -/
theorem fixed_classifier_hard (others : ℕ) {partitionCode : Code (Σ count : ℕ, Fin count → ℕ)}
    {coveringCode : Code ((Σ features : ℕ, CoveringTable features (others + 2)) × ℕ)}
    {classifierCode : Code ((Σ features : ℕ, ClassifierTable features (others + 2)) × ℕ)}
    (karp_partition : C.Hard NP (partitionQuestion partitionCode))
    (reduction_efficient : C.Efficient partitionCode coveringCode (partitionToCovering others))
    (classifier_efficient :
      C.Efficient coveringCode classifierCode (Prod.map (fixedToClassifier (others + 2)) id)) :
    C.Hard NP (fixedClassifierQuestion (others + 2) classifierCode) := by
  refine (fixed_covering_hard others karp_partition reduction_efficient).of_reduces
    ⟨_, classifier_efficient, fun x => ?_⟩
  exact exists_congr fun F => and_congr_right fun _ => (classifier_reason_iff x.1.2 F).symm

end Decision

/-! ### Corollary 4: the approximation -/

/-- A property of sets of the numbers below `count`, as a property of sets of natural numbers. -/
def onNumbers {count : ℕ} (ok : Finset (Fin count) → Prop) (answer : Finset ℕ) : Prop :=
  ∃ F, answer = F.map Fin.valEmbedding ∧ ok F

/-- Set Cover as a search problem. The size is the number of elements. -/
def coverSearch : SearchProblem where
  Instance := CoverInstance
  size x := x.2.1
  Answer x := onNumbers x.2.2.IsCover

/-- The smallest sufficient set of a covering problem. The size is the number of margins. -/
def coveringSearch : SearchProblem where
  Instance := CoveringInstance
  size x := x.2.1
  Answer x := onNumbers x.2.2.problem.Sufficient

/-- The smallest sufficient reason of a classifier. The size is the number of rival classes. -/
def classifierSearch : SearchProblem where
  Instance := ClassifierInstance
  size x := x.2.1
  Answer x := onNumbers x.2.2.Reason

theorem coveringSearch_answer (x : CoverInstance) :
    coveringSearch.Answer (coverToCovering x) = coverSearch.Answer x := by
  change onNumbers (coverTable x.2.2).problem.Sufficient = onNumbers x.2.2.IsCover
  rw [coverTable_problem, SetCover.problem_sufficient_eq_cover]

theorem classifierSearch_answer (x : CoveringInstance) :
    classifierSearch.Answer (coveringToClassifier x) = coveringSearch.Answer x := by
  change onNumbers x.2.2.classifier.Reason = onNumbers x.2.2.problem.Sufficient
  rw [funext fun F => propext (classifier_reason_iff x.2.2 F)]

/-- The ratio `(1 - loss) ln m`, and `1` where this number is below `1`. No algorithm meets a ratio below `1`
(`not_isApprox_of_ratio_lt_one`), so without the maximum the hardness would hold for a trivial reason. -/
noncomputable def logRatio (loss : ℝ) (size : ℕ) : ℝ := max 1 ((1 - loss) * Real.log size)

section Approximation

variable {C : EfficientFunctions} {NP : Set Question} {bool : Code Bool} {answers : Code (Finset ℕ)}
  {coverCode : Code CoverInstance} {coveringCode : Code CoveringInstance} {classifierCode : Code ClassifierInstance}

/-- Corollary 4, part 1, for covering problems. An approximation algorithm for the smallest sufficient set gives one for
Set Cover with the same ratio. -/
theorem covering_approximation (reduction_efficient : C.Efficient coverCode coveringCode coverToCovering)
    {ratio : ℕ → ℝ} (happrox : C.Approximable coveringSearch coveringCode answers ratio) :
    C.Approximable coverSearch coverCode answers ratio :=
  EfficientFunctions.approximable_of_map (first := coverSearch) (second := coveringSearch) reduction_efficient
    (fun _ => rfl) (fun x _ => coveringSearch_answer x) happrox

/-- Corollary 4, part 1, for classifiers. -/
theorem classifier_approximation (reduction_efficient : C.Efficient coverCode coveringCode coverToCovering)
    (classifier_efficient : C.Efficient coveringCode classifierCode coveringToClassifier) {ratio : ℕ → ℝ}
    (happrox : C.Approximable classifierSearch classifierCode answers ratio) :
    C.Approximable coverSearch coverCode answers ratio :=
  covering_approximation reduction_efficient <|
    EfficientFunctions.approximable_of_map (first := coveringSearch) (second := classifierSearch)
      classifier_efficient (fun _ => rfl) (fun x _ => classifierSearch_answer x) happrox

/-- Corollary 4, part 2, for covering problems. The premises are Corollary 1.5 of Dinur and Steurer, with the number of
elements as the size of an instance, and the running time of the reduction. -/
theorem covering_hard_to_approximate
    (dinur_steurer : ∀ loss > 0, C.HardToApproximate NP bool coverSearch coverCode answers (logRatio loss))
    (reduction_efficient : C.Efficient coverCode coveringCode coverToCovering) :
    ∀ loss > 0, C.HardToApproximate NP bool coveringSearch coveringCode answers (logRatio loss) :=
  fun loss hloss happrox => dinur_steurer loss hloss (covering_approximation reduction_efficient happrox)

/-- Corollary 4, part 2, for classifiers. -/
theorem classifier_hard_to_approximate
    (dinur_steurer : ∀ loss > 0, C.HardToApproximate NP bool coverSearch coverCode answers (logRatio loss))
    (reduction_efficient : C.Efficient coverCode coveringCode coverToCovering)
    (classifier_efficient : C.Efficient coveringCode classifierCode coveringToClassifier) :
    ∀ loss > 0, C.HardToApproximate NP bool classifierSearch classifierCode answers (logRatio loss) :=
  fun loss hloss happrox =>
    dinur_steurer loss hloss (classifier_approximation reduction_efficient classifier_efficient happrox)

end Approximation

end EBaMlProofs.LocalExplanations.Hardness
