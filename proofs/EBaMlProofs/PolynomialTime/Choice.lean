import EBaMlProofs.PolynomialTime.Fractions
import EBaMlProofs.PolynomialTime.Machines
import Mathlib.Algebra.BigOperators.Fin

/-!
# A question in NP that holds many others

The question of this file picks at most `limit` of some features. Each feature has two fractions for each row, one for a
picked feature and one for another feature. The answer is yes if the sum of each row is positive. The questions about
sufficient reasons and about counterfactuals are of this form, so `mem_NP_of_choice` proves that each one is in NP.

* `mask` reads a certificate: one symbol for each feature, and the symbol `false` for a feature that the certificate
  does not reach.
* `accepts` is the check. `PolyTime.accepts` is its running time.
* `mem_NP_of_choice` is the result: a question is in NP if a function with a polynomial running time maps each instance
  to an instance of this form with the same answer.
-/

open Finset

namespace EBaMlProofs.PolynomialTime

open Data

/-! ### Lists of a function on `Fin` -/

theorem zip_ofFn {First Second : Type} {count : ℕ} (first : Fin count → First) (second : Fin count → Second) :
    (List.ofFn first).zip (List.ofFn second) = List.ofFn fun i => (first i, second i) :=
  List.ext_getElem (by simp) fun _ _ _ => by simp

theorem forall_mem_ofFn {Item : Type} {count : ℕ} {item : Fin count → Item} {property : Item → Prop} :
    (∀ x ∈ List.ofFn item, property x) ↔ ∀ i, property (item i) := by
  simp [List.mem_ofFn]

theorem replicate_eq_ofFn {Item : Type} (count : ℕ) (item : Item) :
    List.replicate count item = List.ofFn fun _ : Fin count => item := (List.ofFn_const _ _).symm

/-! ### The check -/

/-- A row: a fraction, and for each feature the fraction of a picked one and the fraction of another one. -/
abbrev Row : Type := Fraction × List (Fraction × Fraction)

/-- An instance: one item for each feature, the rows and the limit. -/
abbrev Choice : Type := (List Unit × List Row) × ℕ

/-- The symbols that a certificate gives to the features. -/
def mask (features : List Unit) (certificate : List Bool) : List Bool :=
  (features.zip (certificate ++ features.map fun _ => false)).map fun pair => pair.2

theorem mask_replicate (count : ℕ) (certificate : List Bool) :
    mask (List.replicate count ()) certificate = List.ofFn fun i : Fin count => certificate.getD i false := by
  refine List.ext_getElem (by simp [mask]) fun position h h' => ?_
  simp only [mask, List.getElem_map, List.getElem_zip, List.getElem_ofFn, List.getElem_append,
      List.getD_eq_getElem?_getD]
  split_ifs with hlt
  · simp [hlt]
  · simp [List.getElem?_eq_none (not_lt.1 hlt)]

/-- The sum of a row for the picked features. -/
def total (row : Row) (picked : List Bool) : Fraction :=
  row.1.add (Fraction.sum ((picked.zip row.2).map fun cell => if cell.1 = true then cell.2.1 else cell.2.2))

/-- The check of a certificate. -/
def accepts (x : Choice × List Bool) : Bool :=
  (!decide (x.1.2 < ((mask x.1.1.1 x.2).map fun flag => if flag = true then 1 else 0).sum)) &&
    x.1.1.2.all fun row => Fraction.less (0, 0, 1) (total row (mask x.1.1.1 x.2))

theorem less_total {count : ℕ} {base : Fraction} (hbase : base.Proper) {cells : Fin count → Fraction × Fraction}
    (hcells : ∀ i, (cells i).1.Proper ∧ (cells i).2.Proper) (picked : Fin count → Bool) :
    Fraction.less (0, 0, 1) (total (base, List.ofFn cells) (List.ofFn picked)) = true ↔
      0 < base.value + ∑ i, if picked i = true then (cells i).1.value else (cells i).2.value := by
  rw [total, zip_ofFn, List.map_ofFn]
  have hsum := Fraction.sum_spec (fractions := List.ofFn ((fun cell : Bool × Fraction × Fraction =>
    if cell.1 = true then cell.2.1 else cell.2.2) ∘ fun i => (picked i, cells i))) (forall_mem_ofFn.2 fun i => by
      simp only [Function.comp_apply]
      split_ifs
      exacts [(hcells i).1, (hcells i).2])
  have hzero : Fraction.Proper (0, 0, 1) := Nat.one_pos
  rw [Fraction.less_iff hzero (hbase.add hsum.1), Fraction.value_add hbase hsum.1, hsum.2, List.map_ofFn, List.sum_ofFn]
  have : Fraction.value (0, 0, 1) = 0 := by simp [Fraction.value]
  rw [this]
  refine iff_of_eq (congrArg (fun sum => 0 < base.value + sum) (Finset.sum_congr rfl fun i _ => ?_))
  simp only [Function.comp_apply]
  split_ifs <;> rfl

theorem accepts_iff (count : ℕ) (rows : List Row) (limit : ℕ) (certificate : List Bool) :
    accepts (((List.replicate count (), rows), limit), certificate) = true ↔
      (univ.filter fun i : Fin count => certificate.getD i false = true).card ≤ limit ∧ ∀ row ∈ rows,
        Fraction.less (0, 0, 1) (total row (List.ofFn fun i : Fin count => certificate.getD i false)) = true := by
  simp only [accepts, mask_replicate, List.map_ofFn, List.sum_ofFn, Bool.and_eq_true, Bool.not_eq_true',
    decide_eq_false_iff_not, not_lt, List.all_eq_true]
  refine and_congr_left fun _ => ?_
  rw [Finset.card_filter]
  rfl

/-! ### The running time -/

section Time

variable {Input : Type} [Data Input]

@[fun_prop]
theorem PolyTime.total {row : Input → Row} {picked : Input → List Bool} (hrow : PolyTime row)
    (hpicked : PolyTime picked) :
    PolyTime fun x => total (row x) (picked x) :=
  hrow.fst.fraction_add ((hpicked.zip hrow.snd).map (f := fun _ cell => if cell.1 = true then cell.2.1 else cell.2.2)
    (by fun_prop)).fraction_sum

theorem PolyTime.accepts : PolyTime accepts := by
  have hmask : PolyTime fun x : Choice × List Bool => mask x.1.1.1 x.2 :=
    ((by fun_prop : PolyTime fun x : Choice × List Bool => x.1.1.1).zip
        ((by fun_prop : PolyTime fun x : Choice × List Bool =>
      x.2).append ((by fun_prop : PolyTime fun x : Choice × List Bool => x.1.1.1).map (f := fun _ _ => false)
        (by fun_prop)))).map (f := fun _ pair => pair.2) (by fun_prop)
  refine PolyTime.and (PolyTime.not (PolyTime.nat_lt (by fun_prop)
    (hmask.map (f := fun _ flag => if flag = true then 1 else 0) (by fun_prop)).nat_sum)) ?_
  refine PolyTime.all (list := fun x : Choice × List Bool => x.1.1.2) (by fun_prop)
    (test := fun x row => Fraction.less (0, 0, 1) (PolynomialTime.total row (mask x.1.1.1 x.2))) ?_
  exact (PolyTime.const _).fraction_less (PolyTime.snd'.total (hmask.comp PolyTime.fst'))

end Time

/-- A question is in NP if a function with a polynomial running time maps each instance to an instance of the question
of this file with the same answer. -/
theorem mem_NP_of_choice {Instance : Type} [Data Instance] {Yes : Instance → Prop} {count limit : Instance → ℕ}
    {rows : Instance → List Row} (h : PolyTime fun x => ((List.replicate (count x) (), rows x), limit x))
    (hyes : ∀ x, Yes x ↔ ∃ picked : Finset (Fin (count x)), picked.card ≤ limit x ∧ ∀ row ∈ rows x,
      Fraction.less (0, 0, 1) (total row (List.ofFn fun i => decide (i ∈ picked))) = true) :
    (⟨Instance, treeCode Instance, Yes⟩ : LocalExplanations.Hardness.Question) ∈ NP := by
  refine mem_NP (check := fun x => accepts (((List.replicate (count x.1) (), rows x.1), limit x.1), x.2))
    (PolyTime.accepts.comp ((h.comp PolyTime.fst').prodMk PolyTime.snd')) h.size ?_ ?_
  · intro x certificate haccepts
    obtain ⟨hcard, hrows⟩ := (accepts_iff _ _ _ _).1 haccepts
    refine (hyes x).2 ⟨_, hcard, ?_⟩
    simpa using hrows
  · intro x hx
    obtain ⟨picked, hcard, hrows⟩ := (hyes x).1 hx
    refine ⟨List.ofFn fun i => decide (i ∈ picked), ?_, (accepts_iff _ _ _ _).2 ?_⟩
    · have := length_le_dataSize (List.replicate (count x) ())
      rw [List.length_replicate] at this
      rw [List.length_ofFn]
      change _ ≤ 1 + (1 + dataSize (List.replicate (count x) ()) + dataSize (rows x)) + dataSize (limit x)
      omega
    · have hget : ∀ i : Fin (count x), (List.ofFn fun i => decide (i ∈ picked)).getD i false = decide (i ∈ picked) := by
        intro i
        simp [List.getD_eq_getElem?_getD]
      simp only [hget, decide_eq_true_eq, Finset.filter_univ_mem]
      exact ⟨hcard, hrows⟩

end EBaMlProofs.PolynomialTime
