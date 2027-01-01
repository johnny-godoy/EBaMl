import EBaMlProofs.LocalExplanations.HardnessCodes

/-!
# The questions of the paper are in NP, and the complete results

This file proves that the questions of `HardnessPremises.lean` are in NP, and it joins the membership, the running times
of `HardnessCodes.lean` and the reductions.

* `covering_mem_NP`, `classifier_mem_NP`, `fixed_covering_mem_NP` and `fixed_classifier_mem_NP` are the memberships.
* `covering_complete` and `classifier_complete` are Corollary 3, and `fixed_covering_complete` and
  `fixed_classifier_complete` are Corollary 11. The only premise is the theorem of Karp for Set Cover or for the
  partition problem. Polynomial time is the time of a Turing machine (`polynomialTime`).
* `hard_to_approximate_of_le` compares two sizes of an instance. So `covering_ratio` and `classifier_ratio`, which are
  Corollary 4, hold for each meaning of "the size of the instance" in the result of Dinur and Steurer that is at least
  the number of elements.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Hardness

open PolynomialTime Data

/-! ### Covering problems -/

/-- The sufficient sets of a table, over the rational numbers. -/
theorem covering_sufficient_iff {features margins : ℕ} (T : CoveringTable features margins)
    (F : Finset (Fin features)) :
    T.problem.Sufficient F ↔ ∀ margin, 0 < T.worst margin + ∑ i, if i ∈ F then T.gain margin i else 0 := by
  refine forall_congr' fun margin => ?_
  rw [Finset.sum_ite_mem, Finset.univ_inter]
  simp only [CoveringTable.problem]
  exact_mod_cast Iff.rfl

theorem covering_choice (x : CoveringInstance × ℕ) :
    (∃ F, F.card ≤ x.2 ∧ x.1.2.2.problem.Sufficient F) ↔ ∃ picked : Finset (Fin x.1.1), picked.card ≤ x.2 ∧
      ∀ row ∈ (coveringRaw x.1).2.map fun row => ((Fraction.ofRat row.1,
        row.2.map fun gain => (Fraction.ofRat gain, ((0, 0, 1) : Fraction))) : Row),
        Fraction.less (0, 0, 1) (total row (List.ofFn fun i => decide (i ∈ picked))) = true := by
  refine exists_congr fun F => and_congr_right fun _ => ?_
  rw [covering_sufficient_iff, coveringRaw, List.map_ofFn, forall_mem_ofFn]
  refine forall_congr' fun margin => ?_
  simp only [Function.comp_apply, List.map_ofFn]
  have hzero : Fraction.Proper (0, 0, 1) := Nat.one_pos
  have hvalue : Fraction.value (0, 0, 1) = 0 := by simp [Fraction.value]
  refine Iff.trans ?_ (less_total (cells := fun i => (Fraction.ofRat (x.1.2.2.gain margin i), 0, 0, 1))
    (Fraction.proper_ofRat _) (fun i => ⟨Fraction.proper_ofRat _, hzero⟩) fun i => decide (i ∈ F)).symm
  simp only [Fraction.value_ofRat, hvalue, decide_eq_true_eq]

/-- Each question that a function with a polynomial running time turns into a covering problem is in NP. -/
theorem covering_mem_NP_of {Instance : Type} [Data Instance] {f : Instance → CoveringInstance × ℕ} (hf : PolyTime f) :
    (⟨Instance, treeCode Instance, fun x => ∃ F, F.card ≤ (f x).2 ∧ (f x).1.2.2.problem.Sufficient F⟩ : Question) ∈
      NP := by
  have hraw : PolyTime fun x : Instance => coveringRaw (f x).1 := coveringRaw_polyTime.comp hf.fst
  refine mem_NP_of_choice (count := fun x => (f x).1.1) (limit := fun x => (f x).2) ((hraw.fst.prodMk (hraw.snd.map
    (f := fun _ row => ((Fraction.ofRat row.1, row.2.map fun gain => (Fraction.ofRat gain, ((0, 0, 1) : Fraction))) :
      Row))
      ((by fun_prop : PolyTime fun x : Instance × ℚ × List ℚ => Fraction.ofRat x.2.1).prodMk
        (PolyTime.snd'.snd.map (f := fun _ gain => (Fraction.ofRat gain, ((0, 0, 1) : Fraction)))
          (by fun_prop))))).prodMk hf.snd) fun x => covering_choice (f x)

theorem covering_mem_NP : coveringQuestion (treeCode _) ∈ NP := covering_mem_NP_of PolyTime.id

/-- A covering problem with a fixed number of margins is a covering problem. -/
theorem fixed_covering_mem_NP (margins : ℕ) : fixedCoveringQuestion margins (treeCode _) ∈ NP :=
  covering_mem_NP_of (f := fun x : (Σ features : ℕ, CoveringTable features margins) × ℕ =>
    (⟨x.1.1, margins, x.1.2⟩, x.2)) (.of_tree fun _ => rfl)

/-! ### Classifiers -/

/-- The guaranteed score of a bin in the margin against a rival. -/
def guaranteed {features margins : ℕ} (T : ClassifierTable features margins) (margin : Fin margins) (i : Fin features)
    (v : Bool) : ℚ :=
  T.score none i v - T.score (some margin) i v - T.deviationWeight *
      (T.deviation none i v + T.deviation (some margin) i v)

/-- The least guaranteed score over the plausible bins. -/
def leastGuaranteed {features margins : ℕ} (T : ClassifierTable features margins) (margin : Fin margins)
    (i : Fin features) : ℚ :=
  if false ∈ T.plausible i then
    if true ∈ T.plausible i then min (guaranteed T margin i false) (guaranteed T margin i true)
    else guaranteed T margin i false
  else guaranteed T margin i true

theorem inf'_bool (bins : Finset Bool) (h : bins.Nonempty) (f : Bool → ℝ) : bins.inf' h f =
    if false ∈ bins then if true ∈ bins then min (f false) (f true) else f false else f true := by
  refine le_antisymm ?_ (Finset.le_inf' _ _ fun v hv => ?_)
  · split_ifs with hfalse htrue
    · exact le_min (Finset.inf'_le _ hfalse) (Finset.inf'_le _ htrue)
    · exact Finset.inf'_le _ hfalse
    · obtain ⟨v, hv⟩ := h
      cases v
      · exact absurd hv hfalse
      · exact Finset.inf'_le _ hv
  · cases v <;> split_ifs <;> simp_all

theorem wins_iff {features margins : ℕ} (T : ClassifierTable features margins) :
    T.Wins ↔ ∀ margin, 0 < T.intercept none - T.intercept (some margin) +
      ∑ i, (T.score none i (T.bin i) - T.score (some margin) i (T.bin i)) := by
  have hcast : ∀ margin, (T.multiclass.score (some margin) < T.multiclass.score none) ↔
      0 < T.intercept none - T.intercept (some margin) +
        ∑ i, (T.score none i (T.bin i) - T.score (some margin) i (T.bin i)) := by
    intro margin
    rw [← sub_pos, Finset.sum_sub_distrib, sub_add_sub_comm]
    simp only [Multiclass.score, ClassifierTable.multiclass]
    exact_mod_cast Iff.rfl
  constructor
  · exact fun h margin => (hcast margin).1 (h _ (Option.some_ne_none _))
  · intro h j hj
    cases j with
    | none => exact absurd rfl hj
    | some margin => exact (hcast margin).2 (h margin)

/-- The sufficient reasons of a table, over the rational numbers. -/
theorem reason_iff {features margins : ℕ} (T : ClassifierTable features margins) (F : Finset (Fin features)) :
    T.Reason F ↔ T.Wins ∧ ∀ margin, 0 < T.intercept none - T.intercept (some margin) +
      ∑ i, if i ∈ F then guaranteed T margin i (T.bin i) else leastGuaranteed T margin i := by
  refine and_congr_right fun hwins => ?_
  rw [Multiclass.sufficient_class_iff]
  have hmargin : ∀ margin, (T.multiclass.marginModel (some margin)).Sufficient F ↔
      0 < T.intercept none - T.intercept (some margin) +
        ∑ i, if i ∈ F then guaranteed T margin i (T.bin i) else leastGuaranteed T margin i := by
    intro margin
    have heps := T.multiclass.marginModel_eps (j := some margin) (by
      rw [Multiclass.logit_marginModel]
      exact sub_pos.2 (hwins _ (Option.some_ne_none _)))
    have hg : ∀ i v, (T.multiclass.marginModel (some margin)).g i v = (guaranteed T margin i v : ℚ) := by
      intro i v
      rw [Model.g, Model.t, heps]
      simp only [Multiclass.marginModel, ClassifierTable.multiclass, guaranteed]
      push_cast
      ring
    have hleast : ∀ i, (T.multiclass.marginModel (some margin)).pmin (T.multiclass.marginModel (some margin)).g i =
        (leastGuaranteed T margin i : ℚ) := by
      intro i
      refine (inf'_bool _ _ _).trans ?_
      simp only [hg, leastGuaranteed]
      change (if false ∈ T.plausible i then if true ∈ T.plausible i then _ else _ else _) = _
      split_ifs <;> push_cast <;> rfl
    rw [Model.Sufficient, Model.worst, heps]
    simp only [hleast, hg]
    rw [show (T.multiclass.marginModel (some margin)).b = ((T.intercept none - T.intercept (some margin) : ℚ) : ℝ) by
      push_cast; rfl]
    change (0 : ℝ) < _ + ∑ i, (if i ∈ F then ((guaranteed T margin i (T.bin i) : ℚ) : ℝ) else _) ↔ _
    have hsum : ∑ i, (if i ∈ F then ((guaranteed T margin i (T.bin i) : ℚ) : ℝ) else (leastGuaranteed T margin i : ℚ)) =
        ((∑ i, if i ∈ F then guaranteed T margin i (T.bin i) else leastGuaranteed T margin i : ℚ) : ℝ) := by
      rw [Rat.cast_sum]
      exact Finset.sum_congr rfl fun i _ => by split_ifs <;> rfl
    rw [one_mul, hsum]
    exact_mod_cast Iff.rfl
  constructor
  · exact fun h margin => (hmargin margin).1 (h _ (Option.some_ne_none _))
  · intro h j hj
    cases j with
    | none => exact absurd rfl hj
    | some margin => exact (hmargin margin).2 (h margin)

/-- The bin that a flag names. -/
def pick {Value : Type} (flag : Bool) (values : Value × Value) : Value := if flag = true then values.2 else values.1

theorem pick_eq {Value : Type} (flag : Bool) (f : Bool → Value) : pick flag (f false, f true) = f flag := by
  cases flag <;> rfl

/-- The difference of the scores of two cells. -/
def differenceCell (winner rival : Cell) (v : Bool) : Fraction :=
  (Fraction.ofRat (pick v winner.1)).sub (Fraction.ofRat (pick v rival.1))

/-- The guaranteed score of two cells. -/
def guaranteedCell (weight : ℚ) (winner rival : Cell) (v : Bool) : Fraction :=
  (differenceCell winner rival v).sub
    ((Fraction.ofRat weight).mul ((Fraction.ofRat (pick v winner.2)).add (Fraction.ofRat (pick v rival.2))))

/-- The least guaranteed score of two cells over the plausible bins. -/
def leastCell (weight : ℚ) (bins : Bool × Bool) (winner rival : Cell) : Fraction :=
  if bins.1 = true then
    if bins.2 = true then (guaranteedCell weight winner rival false).smaller (guaranteedCell weight winner rival true)
    else guaranteedCell weight winner rival false
  else guaranteedCell weight winner rival true

/-- The cells of a class in the word of a classifier. -/
def cellOf {features margins : ℕ} (T : ClassifierTable features margins) (j : Option (Fin margins)) (i : Fin features) :
    Cell := ((T.score j i false, T.score j i true), T.deviation j i false, T.deviation j i true)

theorem differenceCell_spec {features margins : ℕ} (T : ClassifierTable features margins) (margin : Fin margins)
    (i : Fin features) (v : Bool) : (differenceCell (cellOf T none i) (cellOf T (some margin) i) v).Proper ∧
      (differenceCell (cellOf T none i) (cellOf T (some margin) i) v).value =
        T.score none i v - T.score (some margin) i v := by
  simp only [differenceCell, cellOf, pick_eq]
  refine ⟨(Fraction.proper_ofRat _).sub (Fraction.proper_ofRat _), ?_⟩
  rw [Fraction.value_sub (Fraction.proper_ofRat _) (Fraction.proper_ofRat _), Fraction.value_ofRat,
      Fraction.value_ofRat]

theorem guaranteedCell_spec {features margins : ℕ} (T : ClassifierTable features margins) (margin : Fin margins)
    (i : Fin features) (v : Bool) :
    (guaranteedCell T.deviationWeight (cellOf T none i) (cellOf T (some margin) i) v).Proper ∧
      (guaranteedCell T.deviationWeight (cellOf T none i) (cellOf T (some margin) i) v).value =
        guaranteed T margin i v := by
  obtain ⟨hproper, hvalue⟩ := differenceCell_spec T margin i v
  have hsum := (Fraction.proper_ofRat (T.deviation none i v)).add
      (Fraction.proper_ofRat (T.deviation (some margin) i v))
  have hmul := (Fraction.proper_ofRat T.deviationWeight).mul hsum
  simp only [guaranteedCell]
  simp only [cellOf, pick_eq] at hproper hvalue ⊢
  refine ⟨hproper.sub hmul, ?_⟩
  rw [Fraction.value_sub hproper hmul, hvalue, Fraction.value_mul (Fraction.proper_ofRat _) hsum,
    Fraction.value_add (Fraction.proper_ofRat _) (Fraction.proper_ofRat _)]
  simp only [Fraction.value_ofRat, guaranteed]

theorem leastCell_spec {features margins : ℕ} (T : ClassifierTable features margins) (margin : Fin margins)
    (i : Fin features) :
    (leastCell T.deviationWeight (featureBins T i).1 (cellOf T none i) (cellOf T (some margin) i)).Proper ∧
      (leastCell T.deviationWeight (featureBins T i).1 (cellOf T none i) (cellOf T (some margin) i)).value =
        leastGuaranteed T margin i := by
  have h := guaranteedCell_spec T margin i
  simp only [leastCell, featureBins, decide_eq_true_eq, leastGuaranteed]
  split_ifs
  · exact ⟨(h false).1.smaller (h true).1, by rw [Fraction.value_smaller (h false).1 (h true).1, (h _).2, (h _).2]⟩
  · exact h false
  · exact h true

/-- The features of a margin: the bins, the cell of the class `none` and the cell of the rival. -/
def marginCells (bins : List ((Bool × Bool) × Bool)) (winner rival : List Cell) :
    List (((Bool × Bool) × Bool) × Cell × Cell) := bins.zip (winner.zip rival)

/-- The difference of two intercepts. -/
def baseOf (winner rival : ℚ) : Fraction := (Fraction.ofRat winner).sub (Fraction.ofRat rival)

/-- The rows of a classifier: one row for each rival that asks for a sufficient set, and one row for each rival that
asks that the class `none` wins. -/
def classifierRows (raw : (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell)) : List Row :=
  (raw.2.2.map fun rival => (baseOf raw.2.1.1 rival.1, (marginCells raw.1.2 raw.2.1.2 rival.2).map fun cell =>
    (guaranteedCell raw.1.1 cell.2.1 cell.2.2 cell.1.2, leastCell raw.1.1 cell.1.1 cell.2.1 cell.2.2))) ++
  raw.2.2.map fun rival => (baseOf raw.2.1.1 rival.1, (marginCells raw.1.2 raw.2.1.2 rival.2).map fun cell =>
    (differenceCell cell.2.1 cell.2.2 cell.1.2, differenceCell cell.2.1 cell.2.2 cell.1.2))

theorem value_baseOf (winner rival : ℚ) : (baseOf winner rival).Proper ∧ (baseOf winner rival).value = winner - rival :=
  ⟨(Fraction.proper_ofRat _).sub (Fraction.proper_ofRat _), by
    rw [baseOf, Fraction.value_sub (Fraction.proper_ofRat _) (Fraction.proper_ofRat _), Fraction.value_ofRat,
      Fraction.value_ofRat]⟩

theorem classifier_choice (x : ClassifierInstance × ℕ) :
    (∃ F, F.card ≤ x.2 ∧ x.1.2.2.Reason F) ↔ ∃ picked : Finset (Fin x.1.1), picked.card ≤ x.2 ∧
      ∀ row ∈ classifierRows (classifierRaw x.1),
        Fraction.less (0, 0, 1) (total row (List.ofFn fun i => decide (i ∈ picked))) = true := by
  refine exists_congr fun F => and_congr_right fun _ => ?_
  obtain ⟨⟨features, margins, T⟩, limit⟩ := x
  simp only [reason_iff, wins_iff, classifierRows, classifierRaw, marginCells, classRow, List.forall_mem_append,
    List.map_ofFn, zip_ofFn, forall_mem_ofFn, Function.comp_apply]
  rw [and_comm]
  refine and_congr (forall_congr' fun margin => ?_) (forall_congr' fun margin => ?_)
  · rw [less_total (value_baseOf _ _).1 fun i => ⟨(guaranteedCell_spec T margin i _).1, (leastCell_spec T margin i).1⟩]
    simp only [(value_baseOf _ _).2, decide_eq_true_eq]
    refine iff_of_eq (congrArg (fun sum => 0 < _ + sum) (Finset.sum_congr rfl fun i _ => ?_))
    split_ifs
    · exact (guaranteedCell_spec T margin i _).2.symm
    · exact (leastCell_spec T margin i).2.symm
  · rw [less_total (value_baseOf _ _).1 fun i => ⟨(differenceCell_spec T margin i _).1,
      (differenceCell_spec T margin i _).1⟩]
    simp only [(value_baseOf _ _).2]
    refine iff_of_eq (congrArg (fun sum => 0 < _ + sum) (Finset.sum_congr rfl fun i _ => ?_))
    split_ifs <;> exact (differenceCell_spec T margin i _).2.symm

section Time

variable {Input : Type} [Data Input]

@[fun_prop]
theorem polyTime_pick {Value : Type} [Data Value] {flag : Input → Bool} {values : Input → Value × Value}
    (hflag : PolyTime flag) (hvalues : PolyTime values) : PolyTime fun x => pick (flag x) (values x) :=
  hflag.ite hvalues.snd hvalues.fst

@[fun_prop]
theorem polyTime_differenceCell {winner rival : Input → Cell} {v : Input → Bool} (hwinner : PolyTime winner)
    (hrival : PolyTime rival) (hv : PolyTime v) : PolyTime fun x => differenceCell (winner x) (rival x) (v x) := by
  unfold differenceCell
  fun_prop

@[fun_prop]
theorem polyTime_guaranteedCell {weight : Input → ℚ} {winner rival : Input → Cell} {v : Input → Bool}
    (hweight : PolyTime weight) (hwinner : PolyTime winner) (hrival : PolyTime rival) (hv : PolyTime v) :
    PolyTime fun x => guaranteedCell (weight x) (winner x) (rival x) (v x) := by
  unfold guaranteedCell
  fun_prop

@[fun_prop]
theorem polyTime_leastCell {weight : Input → ℚ} {winner rival : Input → Cell} {bins : Input → Bool × Bool}
    (hweight : PolyTime weight) (hbins : PolyTime bins) (hwinner : PolyTime winner) (hrival : PolyTime rival) :
    PolyTime fun x => leastCell (weight x) (bins x) (winner x) (rival x) := by
  unfold leastCell
  fun_prop

@[fun_prop]
theorem polyTime_baseOf {winner rival : Input → ℚ} (hwinner : PolyTime winner) (hrival : PolyTime rival) :
    PolyTime fun x => baseOf (winner x) (rival x) := by
  unfold baseOf
  fun_prop

/-- The row that a cell function gives for a rival. -/
def marginRow (cell : ℚ → ((Bool × Bool) × Bool) × Cell × Cell → Fraction × Fraction)
    (raw : (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell)) (rival : ℚ × List Cell) : Row :=
  (baseOf raw.2.1.1 rival.1, (marginCells raw.1.2 raw.2.1.2 rival.2).map (cell raw.1.1))

theorem polyTime_marginRow {cell : ℚ → ((Bool × Bool) × Bool) × Cell × Cell → Fraction × Fraction}
    (hcell : PolyTime fun x : ℚ × ((Bool × Bool) × Bool) × Cell × Cell => cell x.1 x.2) :
    PolyTime fun x : ((ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell)) × ℚ × List Cell =>
      marginRow cell x.1 x.2 := by
  have hraw := PolyTime.fst' (First := (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell))
    (Second := ℚ × List Cell)
  have hrival := PolyTime.snd' (First := (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell))
    (Second := ℚ × List Cell)
  have hcells := hraw.fst.snd.zip (hraw.snd.fst.snd.zip hrival.snd)
  have hbase := polyTime_baseOf hraw.snd.fst.fst hrival.fst
  have hentry := hcell.comp ((hraw.fst.fst.comp PolyTime.fst').prodMk PolyTime.snd')
  exact hbase.prodMk (hcells.map (f := fun x => cell x.1.1.1) hentry)

theorem polyTime_classifierRows : PolyTime classifierRows := by
  have hguaranteed := polyTime_marginRow (cell := fun weight cell =>
    (guaranteedCell weight cell.2.1 cell.2.2 cell.1.2, leastCell weight cell.1.1 cell.2.1 cell.2.2)) (by fun_prop)
  have hdifference := polyTime_marginRow (cell := fun _ cell =>
    (differenceCell cell.2.1 cell.2.2 cell.1.2, differenceCell cell.2.1 cell.2.2 cell.1.2)) (by fun_prop)
  have hrows := PolyTime.id (First := (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell))
  exact (hrows.snd.snd.map hguaranteed).append (hrows.snd.snd.map hdifference)

end Time

/-- One item for each feature of a classifier. -/
theorem classifier_units_polyTime : PolyTime fun x : ClassifierInstance => List.replicate x.1 () :=
  (classifierRaw_polyTime.fst.snd.map (f := fun _ _ => ()) (by fun_prop)).congr_tree fun x => congrArg toTree <| by
    simp [classifierRaw, List.map_ofFn, Function.comp_def, List.ofFn_const]

/-- Each question that a function with a polynomial running time turns into a classifier is in NP. -/
theorem classifier_mem_NP_of {Instance : Type} [Data Instance] {f : Instance → ClassifierInstance × ℕ}
    (hf : PolyTime f) :
    (⟨Instance, treeCode Instance, fun x => ∃ F, F.card ≤ (f x).2 ∧ (f x).1.2.2.Reason F⟩ : Question) ∈ NP :=
  mem_NP_of_choice (count := fun x => (f x).1.1) (limit := fun x => (f x).2)
    (((classifier_units_polyTime.comp hf.fst).prodMk
      (polyTime_classifierRows.comp (classifierRaw_polyTime.comp hf.fst))).prodMk hf.snd)
    fun x => classifier_choice (f x)

theorem classifier_mem_NP : classifierQuestion (treeCode _) ∈ NP := classifier_mem_NP_of PolyTime.id

/-- A classifier with a fixed number of rival classes is a classifier. -/
theorem fixed_classifier_mem_NP (margins : ℕ) : fixedClassifierQuestion margins (treeCode _) ∈ NP :=
  classifier_mem_NP_of (f := fun x : (Σ features : ℕ, ClassifierTable features margins) × ℕ =>
    (⟨x.1.1, margins, x.1.2⟩, x.2)) (.of_tree fun _ => rfl)

/-! ### Corollaries 3 and 11: the complete problems -/

/-- Corollary 3 for covering problems. The question is NP-complete. The only premise is the theorem of Karp for Set
Cover. -/
theorem covering_complete (karp_set_cover : polynomialTime.Hard NP (coverQuestion (treeCode _))) :
    coveringQuestion (treeCode _) ∈ NP ∧ polynomialTime.Hard NP (coveringQuestion (treeCode _)) :=
  ⟨covering_mem_NP, covering_hard karp_set_cover (polyTime_map_id coverToCovering_polyTime).efficient⟩

/-- Corollary 3 for classifiers. -/
theorem classifier_complete (karp_set_cover : polynomialTime.Hard NP (coverQuestion (treeCode _))) :
    classifierQuestion (treeCode _) ∈ NP ∧ polynomialTime.Hard NP (classifierQuestion (treeCode _)) :=
  ⟨classifier_mem_NP, classifier_hard karp_set_cover (polyTime_map_id coverToCovering_polyTime).efficient
    (polyTime_map_id coveringToClassifier_polyTime).efficient⟩

/-- Corollary 11 for covering problems with `others + 2` margins. The only premise is the theorem of Karp for the
partition problem. -/
theorem fixed_covering_complete (others : ℕ)
    (karp_partition : polynomialTime.Hard NP (partitionQuestion (treeCode _))) :
    fixedCoveringQuestion (others + 2) (treeCode _) ∈ NP ∧
      polynomialTime.Hard NP (fixedCoveringQuestion (others + 2) (treeCode _)) :=
  ⟨fixed_covering_mem_NP _, fixed_covering_hard others karp_partition (partitionToCovering_polyTime others).efficient⟩

/-- Corollary 11 for classifiers with `others + 3` classes. -/
theorem fixed_classifier_complete (others : ℕ)
    (karp_partition : polynomialTime.Hard NP (partitionQuestion (treeCode _))) :
    fixedClassifierQuestion (others + 2) (treeCode _) ∈ NP ∧
      polynomialTime.Hard NP (fixedClassifierQuestion (others + 2) (treeCode _)) :=
  ⟨fixed_classifier_mem_NP _, fixed_classifier_hard others karp_partition
      (partitionToCovering_polyTime others).efficient
    (polyTime_map_id (fixedToClassifier_polyTime _)).efficient⟩

/-! ### Corollary 4: the size of an instance in the published result -/

/-- Set Cover as a search problem, with another size for the ratio. -/
def coverSearchOf (size : CoverInstance → ℕ) : SearchProblem where
  Instance := CoverInstance
  size := size
  Answer x := onNumbers x.2.2.IsCover

theorem logRatio_mono {loss : ℝ} {small large : ℕ} (h : small ≤ large) : logRatio loss small ≤ logRatio loss large := by
  rcases le_or_gt loss 1 with hloss | hloss
  · refine max_le_max le_rfl (mul_le_mul_of_nonneg_left ?_ (sub_nonneg.2 hloss))
    rcases Nat.eq_zero_or_pos small with rfl | hpos
    · simpa using Real.log_natCast_nonneg large
    · exact Real.log_le_log (by exact_mod_cast hpos) (by exact_mod_cast h)
  · have hone : logRatio loss small = 1 := max_eq_left <|
      (mul_nonpos_of_nonpos_of_nonneg (by linarith) (Real.log_natCast_nonneg small)).trans zero_le_one
    exact hone.trans_le (le_max_left _ _)

/-- Hardness within a ratio for a larger size is hardness within the ratio for the number of elements. A guarantee for a
smaller size is a stronger guarantee, because the ratio grows with the size. -/
theorem hard_to_approximate_of_le {C : EfficientFunctions} {source : Set Question} {bool : Code Bool}
    {answers : Code (Finset ℕ)} {code : Code CoverInstance} {size : CoverInstance → ℕ} (hsize : ∀ x, x.2.1 ≤ size x)
    {loss : ℝ} (h : C.HardToApproximate source bool (coverSearchOf size) code answers (logRatio loss)) :
    C.HardToApproximate source bool coverSearch code answers (logRatio loss) := by
  rintro ⟨algorithm, hefficient, halgorithm⟩
  refine h ⟨algorithm, hefficient, fun x opt hopt => ?_⟩
  obtain ⟨hanswer, hcard⟩ := halgorithm x opt hopt
  exact ⟨hanswer, hcard.trans (mul_le_mul_of_nonneg_right (logRatio_mono (hsize x)) (Nat.cast_nonneg _))⟩

/-- The length of the word of an instance is a size that is at least the number of elements. -/
theorem elements_le_length (x : CoverInstance) : x.2.1 ≤ ((treeCode CoverInstance).encoding.encode x).length := by
  rw [length_treeCode]
  have h : dataSize x = 1 + dataSize (coverRaw x).1 + dataSize (coverRaw x).2 := rfl
  have h' := length_le_dataSize (coverRaw x).2
  simp only [coverRaw, List.length_ofFn] at h h'
  omega

section Ratio

variable {size : CoverInstance → ℕ} (hsize : ∀ x, x.2.1 ≤ size x)
  (dinur_steurer : ∀ loss > 0, polynomialTime.HardToApproximate NP (treeCode Bool) (coverSearchOf size)
    (treeCode CoverInstance) (treeCode (Finset ℕ)) (logRatio loss))

include hsize dinur_steurer

/-- Corollary 4, part 2, for covering problems. The only premise is the result of Dinur and Steurer. It can mean the
number of elements, the length of the word, or any other size that is at least the number of elements. -/
theorem covering_ratio : ∀ loss > 0, polynomialTime.HardToApproximate NP (treeCode Bool) coveringSearch
    (treeCode CoveringInstance) (treeCode (Finset ℕ)) (logRatio loss) :=
  covering_hard_to_approximate (fun loss hloss => hard_to_approximate_of_le hsize (dinur_steurer loss hloss))
    coverToCovering_polyTime.efficient

/-- Corollary 4, part 2, for classifiers. -/
theorem classifier_ratio : ∀ loss > 0, polynomialTime.HardToApproximate NP (treeCode Bool) classifierSearch
    (treeCode ClassifierInstance) (treeCode (Finset ℕ)) (logRatio loss) :=
  classifier_hard_to_approximate (fun loss hloss => hard_to_approximate_of_le hsize (dinur_steurer loss hloss))
    coverToCovering_polyTime.efficient coveringToClassifier_polyTime.efficient

end Ratio

end EBaMlProofs.LocalExplanations.Hardness
