import EBaMlProofs.LocalExplanations.HardnessPremises
import EBaMlProofs.PolynomialTime.Choice

/-!
# The reductions run in polynomial time

This file gives the words of the instances of `HardnessPremises.lean`, and it proves that each reduction of that file
has a polynomial running time on a Turing machine.

* The word of an instance is the word of a tree (`treeCode`). The tree of a table is a list with one row for each
  margin, and a row is a list with one entry for each feature. So the word has at least one symbol for each feature and
  for each margin, and each rational number has its sign, its numerator and its denominator in binary.
* `coverToCovering_polyTime`, `coveringToClassifier_polyTime`, `partitionToCovering_polyTime` and
  `fixedToClassifier_polyTime` are the running times.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Hardness

open PolynomialTime Data

/-! ### The trees of the instances -/

/-- One item for each feature. -/
def units (count : ℕ) : List Unit := List.replicate count ()

/-- An instance of Set Cover as lists: one item for each set, and one row for each element that says which sets hold
it. -/
def coverRaw (x : CoverInstance) : List Unit × List (List Bool) :=
  (units x.1, List.ofFn fun element => List.ofFn fun set => decide (element ∈ x.2.2.sets set))

instance : Data CoverInstance where
  toTree x := toTree (coverRaw x)
  injective := by
    rintro ⟨sets, elements, cover⟩ ⟨sets', elements', cover'⟩ h
    obtain ⟨h₁, h₂⟩ := Prod.mk.inj (injective h)
    obtain rfl : sets = sets' := by simpa [units] using congrArg List.length h₁
    obtain rfl : elements = elements' := by simpa using congrArg List.length h₂
    have h₃ := List.ofFn_injective h₂
    obtain ⟨members⟩ := cover
    obtain ⟨members'⟩ := cover'
    obtain rfl : members = members' := by
      funext set
      ext element
      simpa using congrFun (List.ofFn_injective (congrFun h₃ element)) set
    rfl

/-- A covering problem as lists: one item for each feature, and one row for each margin. -/
def coveringRaw (x : CoveringInstance) : List Unit × List (ℚ × List ℚ) :=
  (units x.1, List.ofFn fun margin => (x.2.2.worst margin, List.ofFn (x.2.2.gain margin)))

instance : Data CoveringInstance where
  toTree x := toTree (coveringRaw x)
  injective := by
    rintro ⟨features, margins, worst, gain, _⟩ ⟨features', margins', worst', gain', _⟩ h
    obtain ⟨h₁, h₂⟩ := Prod.mk.inj (injective h)
    obtain rfl : features = features' := by simpa [units] using congrArg List.length h₁
    obtain rfl : margins = margins' := by simpa using congrArg List.length h₂
    have h₃ := fun margin => Prod.mk.inj (congrFun (List.ofFn_injective h₂) margin)
    obtain rfl : worst = worst' := funext fun margin => (h₃ margin).1
    obtain rfl : gain = gain' := funext fun margin => List.ofFn_injective (h₃ margin).2
    rfl

/-- The scores and the deviations of the two bins of a feature for one class. -/
abbrev Cell : Type := (ℚ × ℚ) × ℚ × ℚ

/-- One class of a classifier as lists: the intercept, and a cell for each feature. -/
def classRow {features margins : ℕ} (T : ClassifierTable features margins) (j : Option (Fin margins)) :
    ℚ × List Cell :=
  (T.intercept j, List.ofFn fun i =>
    ((T.score j i false, T.score j i true), T.deviation j i false, T.deviation j i true))

/-- What a classifier says about a feature for all classes: which bins are plausible, and the bin of the instance. -/
def featureBins {features margins : ℕ} (T : ClassifierTable features margins) (i : Fin features) :
    (Bool × Bool) × Bool :=
  ((decide (false ∈ T.plausible i), decide (true ∈ T.plausible i)), T.bin i)

/-- A classifier as lists: the bins of the features, the class `none`, and one row for each rival class. -/
def classifierRaw (x : ClassifierInstance) :
    (ℚ × List ((Bool × Bool) × Bool)) × (ℚ × List Cell) × List (ℚ × List Cell) :=
  ((x.2.2.deviationWeight, List.ofFn (featureBins x.2.2)), classRow x.2.2 none,
    List.ofFn fun margin => classRow x.2.2 (some margin))

theorem classRow_injective {features margins : ℕ} {T T' : ClassifierTable features margins}
    {j : Option (Fin margins)} (h : classRow T j = classRow T' j) :
    T.intercept j = T'.intercept j ∧ T.score j = T'.score j ∧ T.deviation j = T'.deviation j := by
  obtain ⟨h₁, h₂⟩ := Prod.mk.inj h
  have h₃ := congrFun (List.ofFn_injective h₂)
  simp only [Prod.mk.injEq] at h₃
  refine ⟨h₁, funext fun i => funext fun v => ?_, funext fun i => funext fun v => ?_⟩ <;> cases v
  exacts [(h₃ i).1.1, (h₃ i).1.2, (h₃ i).2.1, (h₃ i).2.2]

instance : Data ClassifierInstance where
  toTree x := toTree (classifierRaw x)
  injective := by
    rintro ⟨features, margins, T⟩ ⟨features', margins', T'⟩ h
    obtain ⟨h₁, h₂⟩ := Prod.mk.inj (injective h)
    obtain ⟨h₃, h₄⟩ := Prod.mk.inj h₁
    obtain ⟨h₅, h₆⟩ := Prod.mk.inj h₂
    obtain rfl : features = features' := by simpa using congrArg List.length h₄
    obtain rfl : margins = margins' := by simpa using congrArg List.length h₆
    have hrow : ∀ j, classRow T j = classRow T' j := by
      intro j
      cases j with
      | none => exact h₅
      | some margin => exact congrFun (List.ofFn_injective h₆) margin
    have hbins := congrFun (List.ofFn_injective h₄)
    obtain ⟨intercept, weight, score, deviation, plausible, bin, _, _, _⟩ := T
    obtain ⟨intercept', weight', score', deviation', plausible', bin', _, _, _⟩ := T'
    obtain rfl : weight = weight' := h₃
    obtain rfl : intercept = intercept' := funext fun j => (classRow_injective (hrow j)).1
    obtain rfl : score = score' := funext fun j => (classRow_injective (hrow j)).2.1
    obtain rfl : deviation = deviation' := funext fun j => (classRow_injective (hrow j)).2.2
    obtain rfl : bin = bin' := funext fun i => (Prod.mk.inj (hbins i)).2
    obtain rfl : plausible = plausible' := by
      funext i
      obtain ⟨hfalse, htrue⟩ := Prod.mk.inj (Prod.mk.inj (hbins i)).1
      ext v
      cases v
      · simpa using hfalse
      · simpa using htrue
    rfl

/-- A covering problem with a fixed number of margins has the tree of the covering problem. -/
instance (margins : ℕ) : Data (Σ features : ℕ, CoveringTable features margins) where
  toTree x := toTree (⟨x.1, margins, x.2⟩ : CoveringInstance)
  injective := by
    rintro ⟨features, T⟩ ⟨features', T'⟩ h
    cases injective h
    rfl

/-- A classifier with a fixed number of rival classes has the tree of the classifier. -/
instance (margins : ℕ) : Data (Σ features : ℕ, ClassifierTable features margins) where
  toTree x := toTree (⟨x.1, margins, x.2⟩ : ClassifierInstance)
  injective := by
    rintro ⟨features, T⟩ ⟨features', T'⟩ h
    cases injective h
    rfl

/-- A list of numbers has the tree of the list. -/
instance : Data (Σ count : ℕ, Fin count → ℕ) where
  toTree x := toTree (List.ofFn x.2)
  injective := by
    rintro ⟨count, numbers⟩ ⟨count', numbers'⟩ h
    have h := injective h
    obtain rfl : count = count' := by simpa using congrArg List.length h
    obtain rfl : numbers = numbers' := List.ofFn_injective h
    rfl

/-- A set of numbers has the tree of its sorted list. -/
instance : Data (Finset ℕ) where
  toTree numbers := toTree (numbers.sort (· ≤ ·))
  injective := by
    intro numbers numbers' h
    have h : numbers.sort (· ≤ ·) = numbers'.sort (· ≤ ·) := injective h
    rw [← numbers.sort_toFinset (r := (· ≤ ·)), h, Finset.sort_toFinset]

theorem coverRaw_polyTime : PolyTime coverRaw := .of_tree fun _ => rfl

theorem coveringRaw_polyTime : PolyTime coveringRaw := .of_tree fun _ => rfl

theorem classifierRaw_polyTime : PolyTime classifierRaw := .of_tree fun _ => rfl

/-! ### The reductions -/

/-- The reduction from Set Cover to the covering problem. -/
theorem coverToCovering_polyTime : PolyTime coverToCovering := by
  refine (coverRaw_polyTime.fst.prodMk (coverRaw_polyTime.snd.map
    (f := fun _ row => ((-1 / 2 : ℚ), row.map fun flag => if flag = true then (1 : ℚ) else 0))
      ((PolyTime.const _).prodMk
      (PolyTime.snd'.map (f := fun _ flag => if flag = true then (1 : ℚ) else 0) (by fun_prop))))).congr_tree
        fun x => ?_
  change toTree (coveringRaw (coverToCovering x)) = _
  refine congrArg toTree ?_
  simp [coveringRaw, coverRaw, coverToCovering, coverTable, List.map_ofFn, Function.comp_def]

/-- The reduction from the covering problem to the classifier. -/
theorem coveringToClassifier_polyTime : PolyTime coveringToClassifier := by
  have hfeatures := coveringRaw_polyTime.fst
  have hrow : PolyTime fun x : CoveringInstance × ℚ × List ℚ =>
      (-x.2.1, x.2.2.map fun gain => (((0, -gain), 0, 0) : Cell)) :=
    PolyTime.snd'.fst.rat_neg.prodMk (PolyTime.snd'.snd.map (f := fun _ gain => (((0, -gain), 0, 0) : Cell))
      (by fun_prop))
  refine ((((PolyTime.const (0 : ℚ)).prodMk (hfeatures.map (f := fun _ _ => ((true, true), true)) (by fun_prop))).prodMk
    (((PolyTime.const (0 : ℚ)).prodMk (hfeatures.map (f := fun _ _ => (((0, 0), 0, 0) : Cell)) (by fun_prop))).prodMk
      (coveringRaw_polyTime.snd.map (f := fun _ row => (-row.1, row.2.map fun gain => (((0, -gain), 0, 0) : Cell)))
        hrow)))).congr_tree fun x => ?_
  change toTree (classifierRaw (coveringToClassifier x)) = _
  refine congrArg toTree ?_
  have hbins : featureBins (coveringToClassifier x).2.2 = fun _ => ((true, true), true) := by
    funext i
    simp [featureBins, coveringToClassifier, CoveringTable.classifier]
  simp only [classifierRaw, hbins]
  simp [coveringRaw, coveringToClassifier, CoveringTable.classifier, classRow, units, List.map_ofFn, Function.comp_def,
    List.ofFn_const]

/-- The limit stays the same. -/
theorem polyTime_map_id {First Second : Type} [Data First] [Data Second] {f : First → Second} (h : PolyTime f) :
    PolyTime (Prod.map f (id : ℕ → ℕ)) := (h.comp PolyTime.fst').prodMk PolyTime.snd'

/-- The worst case of a margin of the reduction from the partition problem, for a list of numbers. -/
def partitionWorst (side : Bool) (numbers : List ℕ) : ℚ :=
  1 / 2 - (((numbers.map fun _ => 1).sum : ℕ) * (numbers.sum + 1 : ℕ) +
    (if side then 1 else -1) * ((numbers.sum : ℕ) / 2 : ℚ))

/-- The gain of a feature with the number `number`. -/
def partitionGain (side : Bool) (numbers : List ℕ) (number : ℕ) : ℚ :=
  (numbers.sum + 1 : ℕ) + (if side then 1 else -1) * number

/-- The row of a margin. -/
def partitionRow (side : Bool) (numbers : List ℕ) : ℚ × List ℚ :=
  (partitionWorst side numbers,
    numbers.map (partitionGain side numbers) ++ numbers.map fun _ => partitionGain side numbers 0)

theorem count_polyTime : PolyTime fun numbers : List ℕ => (numbers.map fun _ => 1).sum :=
  (PolyTime.id.map (f := fun _ _ => 1) (PolyTime.const 1)).nat_sum

theorem partitionWorst_polyTime (side : Bool) : PolyTime (partitionWorst side) := by
  have hsum : PolyTime fun numbers : List ℕ => numbers.sum := PolyTime.id.nat_sum
  have hlarge : PolyTime fun numbers : List ℕ => 2 * ((numbers.map fun _ => 1).sum * (numbers.sum + 1)) :=
    (PolyTime.const 2).nat_mul (count_polyTime.nat_mul (hsum.nat_add (.const 1)))
  cases side
  · refine PolyTime.half_difference ((PolyTime.const 1).nat_add hsum) hlarge fun numbers => ?_
    simp only [partitionWorst, Bool.false_eq_true, ite_false]
    generalize (numbers.map fun _ => 1).sum = count
    generalize numbers.sum = total
    push_cast
    ring
  · refine PolyTime.half_difference (PolyTime.const 1) (hlarge.nat_add hsum) fun numbers => ?_
    simp only [partitionWorst, ite_true]
    generalize (numbers.map fun _ => 1).sum = count
    generalize numbers.sum = total
    push_cast
    ring

theorem partitionGain_polyTime (side : Bool) : PolyTime fun x : List ℕ × ℕ => partitionGain side x.1 x.2 := by
  have hbound : PolyTime fun x : List ℕ × ℕ => 2 * (x.1.sum + 1) :=
    (PolyTime.const 2).nat_mul (PolyTime.fst'.nat_sum.nat_add (.const 1))
  have hnumber : PolyTime fun x : List ℕ × ℕ => 2 * x.2 := (PolyTime.const 2).nat_mul PolyTime.snd'
  cases side
  · refine PolyTime.half_difference hbound hnumber fun x => ?_
    simp only [partitionGain, Bool.false_eq_true, ite_false]
    push_cast
    ring
  · refine PolyTime.half_difference (hbound.nat_add hnumber) (.const 0) fun x => ?_
    simp only [partitionGain, ite_true]
    push_cast
    ring

theorem partitionRow_polyTime (side : Bool) : PolyTime (partitionRow side) := by
  have hzero : PolyTime fun x : List ℕ × ℕ => partitionGain side x.1 0 :=
    (partitionGain_polyTime side).comp (f := fun x : List ℕ × ℕ => (x.1, 0)) (PolyTime.fst'.prodMk (.const 0))
  exact (partitionWorst_polyTime side).prodMk
    ((PolyTime.id.map (f := partitionGain side) (partitionGain_polyTime side)).append
    (PolyTime.id.map (f := fun numbers _ => partitionGain side numbers 0) hzero))

/-- A constant number of copies of a value. -/
theorem polyTime_replicate {Input Output : Type} [Data Input] [Data Output] {f : Input → Output} (h : PolyTime f)
    (count : ℕ) : PolyTime fun x => List.replicate count (f x) := by
  induction count with
  | zero => exact .const _
  | succ count ih => exact h.cons ih

theorem partitionTable_row (others : ℕ) {count : ℕ} (numbers : Fin count → ℕ) (margin : Fin (others + 2)) :
    ((partitionTable others numbers).worst margin, List.ofFn ((partitionTable others numbers).gain margin)) =
      partitionRow (firstSide others margin) (List.ofFn numbers) := by
  refine Prod.ext ?_ ?_
  · simp [partitionTable, partitionRow, partitionWorst, partitionOf, List.sum_ofFn, List.map_ofFn, Function.comp_def]
  · have hfirst : ∀ i : Fin count, finSumFinEquiv.symm (Fin.castLE (Nat.le_add_right count count) i) = Sum.inl i :=
      fun i => finSumFinEquiv_symm_apply_castAdd i
    have hsecond : ∀ i : Fin count, finSumFinEquiv.symm (i.addNat count) = Sum.inr i := by
      intro i
      rw [Equiv.symm_apply_eq]
      ext
      simp [Nat.add_comm]
    simp only [partitionRow, List.map_ofFn]
    rw [List.ofFn_add]
    simp [partitionTable, partitionGain, partitionOf, Partition.padded, List.sum_ofFn, Function.comp_def, hfirst,
      hsecond, List.ofFn_const]

/-- The reduction from the partition problem to the covering problem with `others + 2` margins. -/
theorem partitionToCovering_polyTime (others : ℕ) : PolyTime (partitionToCovering others) := by
  have hnumbers : PolyTime fun x : Σ count : ℕ, Fin count → ℕ => List.ofFn x.2 := .of_tree fun _ => rfl
  have hunits := hnumbers.map (f := fun _ _ => ()) (by fun_prop)
  refine (((hunits.append hunits).prodMk (((partitionRow_polyTime true).comp hnumbers).cons
    (polyTime_replicate ((partitionRow_polyTime false).comp hnumbers) (others + 1)))).prodMk
      (hnumbers.map (f := fun _ _ => 1) (by fun_prop)).nat_sum).congr_tree fun x => ?_
  change toTree (coveringRaw ⟨_, _, (partitionToCovering others x).1.2⟩, (partitionToCovering others x).2) = _
  refine congrArg toTree ?_
  refine Prod.ext (Prod.ext ?_ ?_) ?_
  · simp [coveringRaw, units, partitionToCovering, List.map_ofFn, Function.comp_def, List.ofFn_const]
  · simp only [coveringRaw, partitionToCovering, partitionTable_row]
    rw [List.ofFn_succ]
    simp [firstSide, List.ofFn_const, List.replicate_succ]
  · simp [partitionToCovering, List.map_ofFn, Function.comp_def]

/-- The reduction from the covering problem to the classifier, for a fixed number of margins. -/
theorem fixedToClassifier_polyTime (margins : ℕ) : PolyTime (fixedToClassifier margins) := by
  have h : PolyTime fun x : Σ features : ℕ, CoveringTable features margins =>
      (⟨x.1, margins, x.2⟩ : CoveringInstance) :=
    .of_tree fun _ => rfl
  exact (coveringToClassifier_polyTime.comp h).congr_tree fun _ => rfl

end EBaMlProofs.LocalExplanations.Hardness
