import Mathlib

/-!
# The cell variables of a pair term

The integer programs of `ebaml.local.pair_programs` give each feature one binary variable for each atom, and each pair
term one binary variable for each cell of its table. Two families of equations tie them: the cells of a row bin add up
to the atoms of that bin, and the cells of a column bin add up to the atoms of that bin. This file proves that these
equations make the cell variables the indicator of the cell of the chosen atoms. The sum of the scores of the cells
then equals the score of that one cell.

The proof covers the structural constraints of one pair term (`Layout.build`). It does not cover the solver, the
margin constraints or the pruning of atoms.
-/

namespace EBaMlProofs.PairPrograms

open Finset

variable {A B R C : Type*} [Fintype A] [Fintype B] [Fintype R] [Fintype C]
variable [DecidableEq A] [DecidableEq B] [DecidableEq R] [DecidableEq C]

/-- The atom variables of a feature are binary and add up to one, so they pick one atom. -/
theorem one_hot_of_sum_one (atomVar : A → ℕ) (binary : ∀ atom, atomVar atom ≤ 1) (total : ∑ atom, atomVar atom = 1) :
    ∃ chosen, ∀ atom, atomVar atom = if atom = chosen then 1 else 0 := by
  have nonzero : ∃ chosen ∈ (univ : Finset A), atomVar chosen ≠ 0 := by
    apply Finset.exists_ne_zero_of_sum_ne_zero
    omega
  obtain ⟨chosen, -, chosen_ne⟩ := nonzero
  have chosen_one : atomVar chosen = 1 := by
    have := binary chosen
    omega
  refine ⟨chosen, fun atom => ?_⟩
  by_cases same : atom = chosen
  · simp [same, chosen_one]
  · have rest : ∑ other ∈ univ.erase chosen, atomVar other = 0 := by
      have split := Finset.add_sum_erase univ atomVar (Finset.mem_univ chosen)
      omega
    have := (Finset.sum_eq_zero_iff.mp rest) atom (Finset.mem_erase.mpr ⟨same, Finset.mem_univ atom⟩)
    simp [same, this]

/-- The structural constraints of one pair term: the atom variables of the two features pick one atom each, and the
cells of each row bin and of each column bin add up to the atoms of that bin. `rowOf` and `columnOf` give the bin of
each atom. -/
structure Feasible (rowOf : A → R) (columnOf : B → C) (firstVar : A → ℕ) (secondVar : B → ℕ)
    (cellVar : R → C → ℕ) : Prop where
  first_binary : ∀ atom, firstVar atom ≤ 1
  first_total : ∑ atom, firstVar atom = 1
  second_binary : ∀ atom, secondVar atom ≤ 1
  second_total : ∑ atom, secondVar atom = 1
  rows : ∀ row, ∑ column, cellVar row column = ∑ atom ∈ univ.filter (fun atom => rowOf atom = row), firstVar atom
  columns : ∀ column,
    ∑ row, cellVar row column = ∑ atom ∈ univ.filter (fun atom => columnOf atom = column), secondVar atom

/-- The variables of an assignment: one atom for each feature, and its cell. -/
def assignmentVars (rowOf : A → R) (columnOf : B → C) (first : A) (second : B) :
    (A → ℕ) × (B → ℕ) × (R → C → ℕ) :=
  (fun atom => if atom = first then 1 else 0, fun atom => if atom = second then 1 else 0,
    fun row column => if row = rowOf first ∧ column = columnOf second then 1 else 0)

/-- Every assignment of an atom to each feature, with the indicator of its cell, satisfies the constraints. -/
theorem feasible_assignment (rowOf : A → R) (columnOf : B → C) (first : A) (second : B) :
    Feasible rowOf columnOf (assignmentVars rowOf columnOf first second).1
      (assignmentVars rowOf columnOf first second).2.1 (assignmentVars rowOf columnOf first second).2.2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro atom
    simp only [assignmentVars]
    split_ifs <;> omega
  · simp [assignmentVars]
  · intro atom
    simp only [assignmentVars]
    split_ifs <;> omega
  · simp [assignmentVars]
  · intro row
    simp only [assignmentVars]
    by_cases same : row = rowOf first
    · simp [same, Finset.sum_ite_eq']
    · simp only [same, false_and, ite_false, Finset.sum_const_zero]
      symm
      apply Finset.sum_eq_zero
      intro atom atom_mem
      have atom_ne : atom ≠ first := fun is_first => same (is_first ▸ (Finset.mem_filter.mp atom_mem).2.symm)
      simp [atom_ne]
  · intro column
    simp only [assignmentVars]
    by_cases same : column = columnOf second
    · simp [same, Finset.sum_ite_eq']
    · simp only [same, and_false, ite_false, Finset.sum_const_zero]
      symm
      apply Finset.sum_eq_zero
      intro atom atom_mem
      have atom_ne : atom ≠ second := fun is_second => same (is_second ▸ (Finset.mem_filter.mp atom_mem).2.symm)
      simp [atom_ne]

/-- The constraints make the cell variables the indicator of the cell of the chosen atoms. -/
theorem cell_indicator {rowOf : A → R} {columnOf : B → C} {firstVar : A → ℕ} {secondVar : B → ℕ}
    {cellVar : R → C → ℕ} (feasible : Feasible rowOf columnOf firstVar secondVar cellVar) :
    ∃ first second,
      (∀ atom, firstVar atom = if atom = first then 1 else 0) ∧
      (∀ atom, secondVar atom = if atom = second then 1 else 0) ∧
      ∀ row column, cellVar row column = if row = rowOf first ∧ column = columnOf second then 1 else 0 := by
  obtain ⟨first, first_eq⟩ := one_hot_of_sum_one firstVar feasible.first_binary feasible.first_total
  obtain ⟨second, second_eq⟩ := one_hot_of_sum_one secondVar feasible.second_binary feasible.second_total
  have other_row : ∀ row, row ≠ rowOf first → ∀ column, cellVar row column = 0 := by
    intro row row_ne
    have rows_zero : ∑ column, cellVar row column = 0 := by
      rw [feasible.rows row]
      apply Finset.sum_eq_zero
      intro atom atom_mem
      have row_eq := (Finset.mem_filter.mp atom_mem).2
      rw [first_eq atom]
      have : atom ≠ first := fun is_first => row_ne (is_first ▸ row_eq.symm)
      simp [this]
    exact fun column => (Finset.sum_eq_zero_iff.mp rows_zero) column (Finset.mem_univ column)
  have other_column : ∀ column, column ≠ columnOf second → ∀ row, cellVar row column = 0 := by
    intro column column_ne
    have columns_zero : ∑ row, cellVar row column = 0 := by
      rw [feasible.columns column]
      apply Finset.sum_eq_zero
      intro atom atom_mem
      have column_eq := (Finset.mem_filter.mp atom_mem).2
      rw [second_eq atom]
      have : atom ≠ second := fun is_second => column_ne (is_second ▸ column_eq.symm)
      simp [this]
    exact fun row => (Finset.sum_eq_zero_iff.mp columns_zero) row (Finset.mem_univ row)
  refine ⟨first, second, first_eq, second_eq, fun row column => ?_⟩
  by_cases row_same : row = rowOf first
  · by_cases column_same : column = columnOf second
    · have total : ∑ other, cellVar row other = 1 := by
        rw [feasible.rows row, Finset.sum_congr rfl (fun atom _ => first_eq atom)]
        simp [Finset.sum_ite_eq', row_same]
      rw [Finset.sum_eq_single (columnOf second)
        (fun other _ other_ne => other_column other other_ne row)
        (fun absent => absurd (Finset.mem_univ _) absent)] at total
      subst row_same column_same
      simpa using total
    · simp [column_same, other_column column column_same row]
  · simp [row_same, other_row row row_same column]

/-- The scores of the cells add up to the score of the cell of the chosen atoms. -/
theorem cell_score_sum {rowOf : A → R} {columnOf : B → C} {firstVar : A → ℕ} {secondVar : B → ℕ}
    {cellVar : R → C → ℕ} (feasible : Feasible rowOf columnOf firstVar secondVar cellVar) (score : R → C → ℝ) :
    ∃ first second, (∀ atom, firstVar atom = if atom = first then 1 else 0) ∧
      (∀ atom, secondVar atom = if atom = second then 1 else 0) ∧
      ∑ row, ∑ column, (cellVar row column : ℝ) * score row column = score (rowOf first) (columnOf second) := by
  obtain ⟨first, second, first_eq, second_eq, cell_eq⟩ := cell_indicator feasible
  refine ⟨first, second, first_eq, second_eq, ?_⟩
  simp only [cell_eq]
  simp [ite_and, Finset.sum_ite_eq']

end EBaMlProofs.PairPrograms
