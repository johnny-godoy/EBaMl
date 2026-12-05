import Mathlib
import EBaMlKernels.GroupStarts
import EBaMlProofs.GraphSimplification.Greedy
import EBaMlProofs.GraphSimplification.FloatOrder

/-!
# Kernel K1 at `ℝ` and at `Float`

The closeness test `rowsClose` of kernel K1 is generic over the number type. At `ℝ` it says that every score of the
row is within the threshold of the score of the anchor in the same column. At `Float` it computes two rounded
subtractions and two comparisons in each column. This file proves:

* the meaning of the test at `ℝ` (`rowsClose_real_iff`);
* that the `Float` test accepts every pair of rows that the test at `ℝ` accepts (`rowsClose_float_of_real`), when the
  threshold is the value of the `Float` threshold;
* that a pair of rows that the `Float` test accepts differs in each column by at most the threshold plus half a unit
  in the last place of the difference (`rowsClose_float_bound`);
* the theorem on the groups that the export computes (`float_groups`).

All the theorems assume finite scores and differences below the overflow threshold of binary64.
-/

noncomputable section

namespace EBaMlProofs.GraphSimplification.Model

open EBaMlKernels.GroupStarts
open EBaMlProofs.GraphSimplification.Greedy
open EBaMlProofs.GraphSimplification.FloatOrder
open FP.Native

/-- The binary64 format of the bridge. -/
abbrev binary64 : FP.IEEE.Format := FP.IEEE.binary64

/-! ## The test at `ℝ` -/

/-- At `ℝ`, a row is close to the anchor exactly when each pair of scores of one column is within the threshold. -/
theorem rowsClose_real_iff (threshold : ℝ) (anchor row : List ℝ) :
    rowsClose threshold anchor row = true ↔ ∀ pair ∈ List.zip anchor row, |pair.1 - pair.2| ≤ threshold := by
  simp [rowsClose, List.all_eq_true, abs_sub_le_iff]

/-- At `ℝ`, a row is close to the anchor exactly when each score is within the threshold of the score of the anchor
in the same column, for each column of both lists. -/
theorem rowsClose_real_iff_columns (threshold : ℝ) (anchor row : List ℝ) :
    rowsClose threshold anchor row = true ↔
      ∀ (column : ℕ) (hanchor : column < anchor.length) (hrow : column < row.length),
        |anchor[column] - row[column]| ≤ threshold := by
  rw [rowsClose_real_iff]
  constructor
  · intro h column hanchor hrow
    exact h (anchor[column], row[column]) (List.mem_iff_getElem.mpr
      ⟨column, by simp [hanchor, hrow], by simp⟩)
  · intro h pair hpair
    obtain ⟨column, hcolumn, rfl⟩ := List.mem_iff_getElem.mp hpair
    simp only [List.length_zip, lt_min_iff] at hcolumn
    simpa using h column hcolumn.1 hcolumn.2

/-! ## One column at `Float` -/

/-- Nearest rounding cannot cross a representable upper bound. -/
theorem roundFinite_le_of_le {bound value : ℝ} (hbound : binary64.Representable bound) (hle : value ≤ bound) :
    binary64.roundFinite value ≤ bound := by
  have hnearest := binary64.roundFinite_nearest value bound hbound
  by_contra hcon
  rw [abs_of_nonneg (by linarith : 0 ≤ binary64.roundFinite value - value),
    abs_of_nonneg (by linarith : 0 ≤ bound - value)] at hnearest
  linarith

/-- The value of a rounded difference of two finite `Float` values, when the exact difference does not overflow. -/
theorem sub_value {first second : Float} {x y : ℝ} (hfirst : floatValue first = some x)
    (hsecond : floatValue second = some y) (hover : |x - y| < binary64.overflowThreshold) :
    floatValue (first - second) = some (binary64.roundFinite (x - y)) := by
  rw [float_sub_equiv first second x y hfirst hsecond hover]
  simp [FP.IEEE.Format.round?, hover]

/-- The two differences of one column have the same unit in the last place. -/
theorem quantum_sub_comm (x y : ℝ) : binary64.quantum (y - x) = binary64.quantum (x - y) := by
  simp [FP.IEEE.Format.quantum, FP.IEEE.Format.quantumExponent, abs_sub_comm]

/-- The `Float` test of one column accepts every pair that is within the threshold at `ℝ`. -/
theorem column_float_of_real {first second limit : Float} {x y bound : ℝ} (hfirst : floatValue first = some x)
    (hsecond : floatValue second = some y) (hlimit : floatValue limit = some bound)
    (hover : |x - y| < binary64.overflowThreshold) (hclose : |x - y| ≤ bound) :
    first - second ≤ limit ∧ second - first ≤ limit := by
  have hrepresentable := representable_of_floatValue hlimit
  have hover' : |y - x| < binary64.overflowThreshold := by rwa [abs_sub_comm]
  obtain ⟨hforward, hbackward⟩ := abs_sub_le_iff.mp hclose
  refine ⟨(float_le_iff (sub_value hfirst hsecond hover) hlimit).mpr ?_,
    (float_le_iff (sub_value hsecond hfirst hover') hlimit).mpr ?_⟩
  · exact roundFinite_le_of_le hrepresentable hforward
  · exact roundFinite_le_of_le hrepresentable hbackward

/-- A pair that the `Float` test of one column accepts differs by at most the threshold plus half a unit in the last
place of the difference. -/
theorem column_bound_of_float {first second limit : Float} {x y bound : ℝ} (hfirst : floatValue first = some x)
    (hsecond : floatValue second = some y) (hlimit : floatValue limit = some bound)
    (hover : |x - y| < binary64.overflowThreshold) (hclose : first - second ≤ limit ∧ second - first ≤ limit) :
    |x - y| ≤ bound + binary64.quantum (x - y) / 2 := by
  have hover' : |y - x| < binary64.overflowThreshold := by rwa [abs_sub_comm]
  have hforward := (float_le_iff (sub_value hfirst hsecond hover) hlimit).mp hclose.1
  have hbackward := (float_le_iff (sub_value hsecond hfirst hover') hlimit).mp hclose.2
  have herror := binary64.roundFinite_abs_error (x - y)
  have herror' := binary64.roundFinite_abs_error (y - x)
  rw [quantum_sub_comm] at herror'
  rw [abs_le] at herror herror'
  rw [abs_le]
  constructor <;> linarith [herror.1, herror.2, herror'.1, herror'.2]

/-! ## Rows at `Float` -/

/-- `floats` holds finite values, and `reals` holds their values in order. -/
def Values (floats : List Float) (reals : List ℝ) : Prop :=
  List.Forall₂ (fun float real => floatValue float = some real) floats reals

/-- The `Float` test accepts every pair of rows that the test at `ℝ` accepts with the value of the threshold. -/
theorem rowsClose_float_of_real {limit : Float} {bound : ℝ} (hlimit : floatValue limit = some bound) :
    ∀ {anchorFloats rowFloats : List Float} {anchorReals rowReals : List ℝ},
      Values anchorFloats anchorReals → Values rowFloats rowReals →
      (∀ pair ∈ List.zip anchorReals rowReals, |pair.1 - pair.2| < binary64.overflowThreshold) →
      rowsClose bound anchorReals rowReals = true → rowsClose limit anchorFloats rowFloats = true
  | [], _, [], _, .nil, _, _, _ => by simp [rowsClose]
  | _ :: _, [], _ :: _, [], .cons _ _, .nil, _, _ => by simp [rowsClose]
  | _ :: anchorRest, _ :: rowRest, _ :: anchorRealRest, _ :: rowRealRest,
      .cons hhead htail, .cons hrowHead hrowTail, hover, hclose => by
    simp only [rowsClose, List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hclose ⊢
    have hover_head := hover _ List.mem_cons_self
    refine ⟨column_float_of_real hhead hrowHead hlimit hover_head (abs_sub_le_iff.mpr hclose.1), ?_⟩
    exact rowsClose_float_of_real hlimit htail hrowTail (fun pair h => hover pair (List.mem_cons_of_mem _ h))
      hclose.2

/-- A pair of rows that the `Float` test accepts differs in each column by at most the threshold plus half a unit in
the last place of the difference. -/
theorem rowsClose_float_bound {limit : Float} {bound : ℝ} (hlimit : floatValue limit = some bound) :
    ∀ {anchorFloats rowFloats : List Float} {anchorReals rowReals : List ℝ},
      Values anchorFloats anchorReals → Values rowFloats rowReals →
      (∀ pair ∈ List.zip anchorReals rowReals, |pair.1 - pair.2| < binary64.overflowThreshold) →
      rowsClose limit anchorFloats rowFloats = true →
      ∀ pair ∈ List.zip anchorReals rowReals, |pair.1 - pair.2| ≤ bound + binary64.quantum (pair.1 - pair.2) / 2
  | [], _, [], _, .nil, _, _, _ => by simp
  | _ :: _, [], _ :: _, [], .cons _ _, .nil, _, _ => by simp
  | _ :: anchorRest, _ :: rowRest, _ :: anchorRealRest, _ :: rowRealRest,
      .cons hhead htail, .cons hrowHead hrowTail, hover, hclose => by
    simp only [rowsClose, List.zip_cons_cons, List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hclose
    intro pair hpair
    rcases List.mem_cons.mp hpair with rfl | hpair
    · exact column_bound_of_float hhead hrowHead hlimit (hover _ List.mem_cons_self) hclose.1
    · exact rowsClose_float_bound hlimit htail hrowTail (fun pair h => hover pair (List.mem_cons_of_mem _ h))
        hclose.2 pair hpair

/-! ## The groups that the export computes -/

/-- The groups of the `Float` merge are the greedy groups of the `Float` test (`IsGreedy`). Each bin inside a group
differs from its anchor in each column by at most the threshold plus half a unit in the last place. Each bin that
opens a group, after the first, is not close to its anchor at `ℝ`: some column differs by more than the threshold. -/
theorem float_groups {limit : Float} {bound : ℝ} (hlimit : floatValue limit = some bound)
    (rowFloats : List (List Float)) (rowReals : List (List ℝ)) (hrows : List.Forall₂ Values rowFloats rowReals)
    (hover : ∀ (first second : ℕ) (hfirst : first < rowReals.length) (hsecond : second < rowReals.length),
      ∀ pair ∈ List.zip rowReals[first] rowReals[second], |pair.1 - pair.2| < binary64.overflowThreshold) :
    IsGreedy (rowsClose limit) rowFloats (groupStarts (rowsClose limit) rowFloats) ∧
      ∀ (index anchor : ℕ) (hindex : index < rowReals.length) (hanchor : anchor < rowReals.length),
        IsAnchor (groupStarts (rowsClose limit) rowFloats) index anchor →
          (index ∉ groupStarts (rowsClose limit) rowFloats →
            ∀ pair ∈ List.zip rowReals[anchor] rowReals[index],
              |pair.1 - pair.2| ≤ bound + binary64.quantum (pair.1 - pair.2) / 2) ∧
          (index ∈ groupStarts (rowsClose limit) rowFloats → rowsClose bound rowReals[anchor] rowReals[index] = false) := by
  have hlength := hrows.length_eq
  have hvalues : ∀ (position : ℕ) (hreal : position < rowReals.length),
      Values (rowFloats[position]'(by omega)) rowReals[position] :=
    fun position hreal => List.forall₂_iff_get.mp hrows |>.2 position (by omega) hreal
  refine ⟨groupStarts_isGreedy _ _, ?_⟩
  intro index anchor hindex hanchor hisanchor
  have hrule := (groupStarts_isGreedy (rowsClose limit) rowFloats).rule index anchor (by omega) (by omega) hisanchor
  constructor
  · intro hnot
    have hclose : rowsClose limit (rowFloats[anchor]'(by omega)) (rowFloats[index]'(by omega)) = true := by
      by_contra hcon
      exact hnot (hrule.mpr (by simpa using hcon))
    exact rowsClose_float_bound hlimit (hvalues anchor hanchor) (hvalues index hindex)
      (hover anchor index hanchor hindex) hclose
  · intro hmem
    have hfloat := hrule.mp hmem
    by_contra hcon
    have hreal : rowsClose bound rowReals[anchor] rowReals[index] = true := by simpa using hcon
    have := rowsClose_float_of_real hlimit (hvalues anchor hanchor) (hvalues index hindex)
      (hover anchor index hanchor hindex) hreal
    simp [this] at hfloat

/-- The export reads the rows of the flat array and returns the starts of `groupStarts` when the array holds every
score. -/
theorem groupStartsFloat_eq (flat : FloatArray) (binCount width : USize) (threshold : Float)
    (fits : binCount.toNat * width.toNat ≤ flat.size) :
    groupStartsFloat flat binCount width threshold =
      ((groupStarts (rowsClose threshold) (rowsOfFlat flat binCount.toNat width.toNat fits)).map Nat.toUSize).toArray :=
  by simp [groupStartsFloat, fits]

/-- The row `bin` of the flat array holds the scores from position `bin * width` on, one for each column. -/
theorem rowsOfFlat_getElem (flat : FloatArray) (binCount width : ℕ) (fits : binCount * width ≤ flat.size)
    (bin column : ℕ) (hbin : bin < binCount) (hcolumn : column < width) :
    ((rowsOfFlat flat binCount width fits)[bin]'(by simp [rowsOfFlat, hbin]))[column]'(by
      simp [rowsOfFlat, hcolumn]) =
      flat[bin * width + column]'(by
        have hstep : bin * width + column < (bin + 1) * width := by rw [Nat.succ_mul]; omega
        have hmono : (bin + 1) * width ≤ binCount * width := Nat.mul_le_mul_right width hbin
        omega) := by
  simp [rowsOfFlat]

end EBaMlProofs.GraphSimplification.Model
