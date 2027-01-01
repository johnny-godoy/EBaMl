import EBaMlProofs.LocalExplanations.HardnessNP
import EBaMlProofs.Recourse.TargetHardness

/-!
# The counterfactual of a chosen class is NP-complete

This file completes Theorem 8 of the recourse paper. It proves that the fewest changes that reach a chosen class give an
NP-complete question, with the theorem of Karp for Set Cover as the only premise.

* `targetQuestion` is the question: does a valid plan with at most `limit` changes exist? The instance is a
  `ClassifierTable`. The chosen class is the class `none`, and each other class is a rival. Each feature has two bins,
  so a change of a feature is a move to the other bin.
* `targetProblem_predicted` says that the covering problem does not read the predicted class, so the table does not
  store it.
* `target_iff` writes the question over the rational numbers, and `target_mem_NP` is the membership in NP.
* `targetTable` is the reduction of Theorem 8 with rational numbers, and `coverToTarget_polyTime` is its running time.
* `target_complete` is the result.
-/

open Finset EBaMlProofs.LocalExplanations EBaMlProofs.LocalExplanations.Hardness

namespace EBaMlProofs.Recourse.Multiclass

open PolynomialTime Data

/-- The covering problem of the chosen class does not read the predicted class. -/
theorem targetProblem_predicted {ι κ : Type} [Fintype ι] {B : ι → Type} [∀ i, DecidableEq (B i)]
    (M : LocalExplanations.Multiclass ι B κ) (A : ∀ i, Finset (B i)) (τ predicted : κ)
    (cost : ∀ i, TargetAlt M A i → ℝ) (hcost : ∀ i a, 0 < cost i a) :
    targetProblem { M with w := predicted } A τ cost hcost = targetProblem M A τ cost hcost := rfl

/-- Does a valid plan with at most `limit` changes exist that reaches the class `none`? The allowed bins are the
plausible bins of the table, and each change has the cost `1`. -/
def targetQuestion (code : Code (ClassifierInstance × ℕ)) : Question where
  Instance := ClassifierInstance × ℕ
  code := code
  Yes x := ∃ p, (targetProblem x.1.2.2.multiclass x.1.2.2.plausible none (fun _ _ => 1) fun _ _ => one_pos).Valid
    ⟨none, fun _ _ => False⟩ p ∧ (Problem.changed p).card ≤ x.2

section Rational

variable {features margins : ℕ} (T : ClassifierTable features margins) (margin : Fin margins)

/-- The term of a feature that keeps its bin. -/
def kept (i : Fin features) : ℚ := T.score none i (T.bin i) - T.score (some margin) i (T.bin i)

/-- The term of a feature that a plan picks. If the other bin is not allowed, the feature keeps its bin. -/
def moved (i : Fin features) : ℚ :=
  if (!T.bin i) ∈ T.plausible i then guaranteed T margin i (!T.bin i) else kept T margin i

theorem rivalMargin_cast (S : Finset (Fin features)) (w : Fin features → Bool) :
    rivalMargin T.multiclass none (some margin) S w = ((T.intercept none - T.intercept (some margin) +
      ∑ i, if i ∈ S then guaranteed T margin i (w i) else kept T margin i : ℚ) : ℝ) := by
  have hterm : ∀ i, (if i ∈ S then movedTerm T.multiclass none (some margin) i (w i)
      else keptTerm T.multiclass none (some margin) i) =
        ((if i ∈ S then guaranteed T margin i (w i) else kept T margin i : ℚ) : ℝ) := by
    intro i
    split_ifs
    · simp only [movedTerm, ClassifierTable.multiclass, guaranteed]
      push_cast
      rfl
    · simp only [keptTerm, ClassifierTable.multiclass, kept]
      push_cast
      rfl
  simp only [rivalMargin, hterm]
  push_cast
  rfl

variable {T margin} in
theorem guaranteed_bin_le (i : Fin features) : guaranteed T margin i (T.bin i) ≤ kept T margin i :=
  sub_le_self _ (mul_nonneg T.deviationWeight_nonneg (add_nonneg (T.deviation_nonneg _ _ _) (T.deviation_nonneg _ _ _)))

/-- The question over the rational numbers. -/
theorem target_iff (limit : ℕ) :
    (∃ S w, Reaches T.multiclass T.plausible none S w ∧ S.card ≤ limit) ↔
      ∃ picked : Finset (Fin features), picked.card ≤ limit ∧ ∀ margin,
        0 < T.intercept none - T.intercept (some margin) +
        ∑ i, if i ∈ picked then moved T margin i else kept T margin i := by
  constructor
  · rintro ⟨S, w, ⟨hallowed, hmargin⟩, hcard⟩
    refine ⟨S.filter fun i => w i ≠ T.bin i, (Finset.card_filter_le _ _).trans hcard, fun margin => ?_⟩
    have h := hmargin (some margin) (Option.some_ne_none _)
    rw [rivalMargin_cast] at h
    refine (Rat.cast_pos.1 h).trans_le (add_le_add le_rfl (Finset.sum_le_sum fun i _ => ?_))
    by_cases hi : i ∈ S
    · by_cases hbin : w i = T.bin i
      · simpa [hi, hbin] using guaranteed_bin_le i
      · have hother : w i = !T.bin i := Bool.eq_not.2 hbin
        have hmem : (!T.bin i) ∈ T.plausible i := by
          rw [← hother]
          exact (Finset.mem_insert.1 (hallowed i hi)).resolve_left hbin
        simp [hi, hother, moved, hmem]
    · simp [hi]
  · rintro ⟨picked, hcard, hmargin⟩
    refine ⟨picked.filter fun i => (!T.bin i) ∈ T.plausible i, fun i => !T.bin i, ⟨fun i hi => ?_, fun j hj => ?_⟩,
      (Finset.card_filter_le _ _).trans hcard⟩
    · exact Finset.mem_insert_of_mem (Finset.mem_filter.1 hi).2
    · cases j with
      | none => exact absurd rfl hj
      | some margin =>
        rw [rivalMargin_cast]
        refine Rat.cast_pos.2 ((hmargin margin).trans_eq (congrArg _ (Finset.sum_congr rfl fun i _ => ?_)))
        by_cases hi : i ∈ picked <;> by_cases hmem : (!T.bin i) ∈ T.plausible i <;> simp [hi, hmem, moved]

end Rational

/-! ### The membership in NP -/

/-- The fraction of a feature that a plan picks. -/
def movedCell (weight : ℚ) (cell : ((Bool × Bool) × Bool) × Cell × Cell) : Fraction :=
  if pick (!cell.1.2) cell.1.1 = true then guaranteedCell weight cell.2.1 cell.2.2 (!cell.1.2)
  else differenceCell cell.2.1 cell.2.2 cell.1.2

/-- The rows of the question: one row for each rival. -/
def targetRows (raw : (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell)) : List Row :=
  raw.2.2.map fun rival => (baseOf raw.2.1.1 rival.1, (marginCells raw.1.2 raw.2.1.2 rival.2).map fun cell =>
    (movedCell raw.1.1 cell, differenceCell cell.2.1 cell.2.2 cell.1.2))

theorem movedCell_spec {features margins : ℕ} (T : ClassifierTable features margins) (margin : Fin margins)
    (i : Fin features) :
    (movedCell T.deviationWeight (featureBins T i, cellOf T none i, cellOf T (some margin) i)).Proper ∧
      (movedCell T.deviationWeight (featureBins T i, cellOf T none i, cellOf T (some margin) i)).value =
        moved T margin i := by
  simp only [movedCell, featureBins, pick_eq _ fun v => decide (v ∈ T.plausible i), decide_eq_true_eq, moved]
  split_ifs
  · exact guaranteedCell_spec T margin i _
  · exact differenceCell_spec T margin i _

theorem target_choice (x : ClassifierInstance × ℕ) :
    (targetQuestion (treeCode _)).Yes x ↔ ∃ picked : Finset (Fin x.1.1), picked.card ≤ x.2 ∧
      ∀ row ∈ targetRows (classifierRaw x.1),
        Fraction.less (0, 0, 1) (total row (List.ofFn fun i => decide (i ∈ picked))) = true := by
  refine (smallest_plan_iff _ _ _ _ _ _).trans ((target_iff x.1.2.2 x.2).trans ?_)
  refine exists_congr fun picked => and_congr_right fun _ => ?_
  obtain ⟨⟨features, margins, T⟩, limit⟩ := x
  simp only [targetRows, classifierRaw, marginCells, classRow, List.map_ofFn, zip_ofFn, forall_mem_ofFn,
    Function.comp_apply]
  refine forall_congr' fun margin => ?_
  refine Iff.trans ?_ (less_total (value_baseOf _ _).1 (fun i =>
    ⟨(movedCell_spec T margin i).1, (differenceCell_spec T margin i _).1⟩) _).symm
  simp only [(value_baseOf _ _).2, decide_eq_true_eq]
  refine iff_of_eq (congrArg (fun sum => 0 < _ + sum) (Finset.sum_congr rfl fun i _ => ?_))
  split_ifs
  · exact (movedCell_spec T margin i).2.symm
  · exact (differenceCell_spec T margin i _).2.symm

theorem targetRows_polyTime : PolyTime targetRows := by
  have hrow := polyTime_marginRow (cell := fun weight cell =>
    (movedCell weight cell, differenceCell cell.2.1 cell.2.2 cell.1.2)) (by unfold movedCell; fun_prop)
  have hrows := PolyTime.id (First := (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell))
  exact hrows.snd.snd.map hrow

theorem target_mem_NP : targetQuestion (treeCode _) ∈ NP :=
  mem_NP_of_choice (count := fun x => x.1.1) (limit := fun x => x.2)
    (((classifier_units_polyTime.comp PolyTime.fst').prodMk
      (targetRows_polyTime.comp (classifierRaw_polyTime.comp PolyTime.fst'))).prodMk PolyTime.snd') target_choice

/-! ### The reduction from Set Cover -/

/-- The classifier of Theorem 8 with rational numbers. Each rival starts with the lead `1/2`, and a move of a feature to
the bin `true` lowers the score of the rival `k` by `1` if the set holds `k`. -/
def targetTable {sets elements : ℕ} (I : SetCover (Fin sets) (Fin elements)) : ClassifierTable sets elements where
  intercept j := j.elim 0 fun _ => 1 / 2
  deviationWeight := 0
  score j i v := j.elim 0 fun k => if v then (if k ∈ I.sets i then -1 else 0) else 0
  deviation _ _ _ := 0
  plausible _ := Finset.univ
  bin _ := false
  deviationWeight_nonneg := le_rfl
  deviation_nonneg _ _ _ := le_rfl
  bin_mem _ := Finset.mem_univ _

/-- The classifier of an instance of Set Cover. -/
def coverToTarget (x : CoverInstance) : ClassifierInstance := ⟨x.1, x.2.1, targetTable x.2.2⟩

/-- The table is the classifier of Theorem 8, apart from the predicted class. -/
theorem targetTable_multiclass {sets elements : ℕ} (I : SetCover (Fin sets) (Fin elements)) (predicted : Fin elements) :
    { (targetTable I).multiclass with w := some predicted } = coverMulticlass I predicted := by
  simp only [ClassifierTable.multiclass, targetTable, coverMulticlass, LocalExplanations.Multiclass.mk.injEq,
    Rat.cast_zero, true_and, and_true]
  refine ⟨funext fun j => ?_, funext fun j => funext fun i => funext fun v => ?_⟩
  · cases j <;> simp
  · cases j <;> cases v <;> simp [SetCover.gain, apply_ite]

/-- A cover of at most `limit` sets exists iff a valid plan with at most `limit` changes exists. -/
theorem cover_iff_target (x : CoverInstance × ℕ) : (coverQuestion (treeCode _)).Yes x ↔
    (targetQuestion (treeCode _)).Yes (Prod.map coverToTarget id x) := by
  refine Iff.symm ((smallest_plan_iff _ _ _ _ _ _).trans ((target_iff (targetTable x.1.2.2) x.2).trans ?_))
  refine exists_congr fun picked => and_congr_right fun _ => ?_
  rw [← SetCover.sufficient_iff_cover, ← coverTable_problem, covering_sufficient_iff]
  refine forall_congr' fun margin => iff_of_eq (congrArg₂ (fun base sum => (0 : ℚ) < base + sum) ?_
    (Finset.sum_congr rfl fun i _ => ?_))
  · simp only [targetTable, coverTable, Option.elim]
    norm_num
  · simp only [moved, kept, guaranteed, targetTable, coverTable, Option.elim]
    split_ifs <;> simp_all

/-- The reduction from Set Cover to the counterfactual of a chosen class. -/
theorem coverToTarget_polyTime : PolyTime coverToTarget := by
  have hfeatures := coverRaw_polyTime.fst
  have hcell : PolyTime fun x : (CoverInstance × List Bool) × Bool =>
      (((0, if x.2 = true then -1 else 0), 0, 0) : Cell) := by
    fun_prop
  refine ((((PolyTime.const (0 : ℚ)).prodMk (hfeatures.map (f := fun _ _ => ((true, true), false))
      (by fun_prop))).prodMk
    (((PolyTime.const (0 : ℚ)).prodMk (hfeatures.map (f := fun _ _ => (((0, 0), 0, 0) : Cell)) (by fun_prop))).prodMk
      (coverRaw_polyTime.snd.map (f := fun _ row => ((1 / 2 : ℚ), row.map fun flag =>
        (((0, if flag = true then -1 else 0), 0, 0) : Cell)))
          ((PolyTime.const _).prodMk (PolyTime.snd'.map hcell)))))).congr_tree fun x => ?_
  change toTree (classifierRaw (coverToTarget x)) = _
  refine congrArg toTree ?_
  have hbins : featureBins (coverToTarget x).2.2 = fun _ => ((true, true), false) := by
    funext i
    simp [featureBins, coverToTarget, targetTable]
  simp only [classifierRaw, hbins]
  simp [coverRaw, coverToTarget, targetTable, classRow, units, List.map_ofFn, Function.comp_def, List.ofFn_const]

/-- Theorem 8 (c): the fewest changes that reach a chosen class give an NP-complete question. The only premise is the
theorem of Karp for Set Cover. -/
theorem target_complete (karp_set_cover : polynomialTime.Hard NP (coverQuestion (treeCode _))) :
    targetQuestion (treeCode _) ∈ NP ∧ polynomialTime.Hard NP (targetQuestion (treeCode _)) :=
  ⟨target_mem_NP, karp_set_cover.of_reduces
    ⟨_, (polyTime_map_id coverToTarget_polyTime).efficient, cover_iff_target⟩⟩

end EBaMlProofs.Recourse.Multiclass
