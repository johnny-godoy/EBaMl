import EBaMlProofs.PolynomialTime.Numbers
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp

/-!
# Arithmetic on fractions with a polynomial running time

The tree of a rational number holds its sign, its numerator and its denominator in lowest terms. A sum in lowest terms
needs a greatest common divisor. The checks of this development need only the sign of a sum, so they compute with
fractions that are not in lowest terms: `Fraction` is `(positive - negative) / denominator` with three natural numbers.

* `Fraction.value` is the rational number, and `Fraction.Proper` says that the denominator is positive.
* `PolyTime.ofRat`, `PolyTime.fraction_add`, `PolyTime.fraction_sub`, `PolyTime.fraction_mul`, `PolyTime.fraction_lt`
  and `PolyTime.fraction_sum` are the operations.
* `PolyTime.half_difference` is the one function whose result is in lowest terms: `(first - second) / 2`.
-/

namespace EBaMlProofs.PolynomialTime

open Data

variable {Input : Type} [Data Input]

instance : Data ℚ where
  toTree number := toTree (decide (number.num < 0), number.num.natAbs, number.den)
  injective := by
    intro first second h
    have h := injective h
    simp only [Prod.mk.injEq, decide_eq_decide] at h
    refine Rat.ext ?_ h.2.2
    omega

/-- A fraction: a positive part, a negative part and a denominator. -/
abbrev Fraction : Type := ℕ × ℕ × ℕ

namespace Fraction

/-- The rational number of a fraction. -/
def value (fraction : Fraction) : ℚ := ((fraction.1 : ℚ) - fraction.2.1) / fraction.2.2

/-- The denominator is positive. -/
def Proper (fraction : Fraction) : Prop := 0 < fraction.2.2

/-- The fraction of a rational number. -/
def ofRat (number : ℚ) : Fraction :=
  if decide (number.num < 0) = true then (0, number.num.natAbs, number.den) else (number.num.natAbs, 0, number.den)

/-- The sum of two fractions. -/
def add (first second : Fraction) : Fraction :=
  (first.1 * second.2.2 + second.1 * first.2.2, first.2.1 * second.2.2 + second.2.1 * first.2.2,
    first.2.2 * second.2.2)

/-- The difference of two fractions. -/
def sub (first second : Fraction) : Fraction := add first (second.2.1, second.1, second.2.2)

/-- The product of two fractions. -/
def mul (first second : Fraction) : Fraction :=
  (first.1 * second.1 + first.2.1 * second.2.1, first.1 * second.2.1 + first.2.1 * second.1, first.2.2 * second.2.2)

/-- The comparison of two fractions. -/
def less (first second : Fraction) : Bool :=
  decide ((sub first second).1 < (sub first second).2.1)

/-- The smaller one of two fractions. -/
def smaller (first second : Fraction) : Fraction := if less second first = true then second else first

/-- The sum of a list of fractions. -/
def sum (fractions : List Fraction) : Fraction := fractions.foldr add (0, 0, 1)

theorem proper_ofRat (number : ℚ) : (ofRat number).Proper := by
  unfold ofRat Proper
  split_ifs <;> exact number.den_pos

theorem value_ofRat (number : ℚ) : (ofRat number).value = number := by
  have h := Rat.num_div_den number
  unfold ofRat value
  by_cases hneg : number.num < 0
  · simp only [hneg, decide_true, ite_true, Nat.cast_zero, zero_sub]
    rw [show ((number.num.natAbs : ℕ) : ℚ) = -(number.num : ℚ) by
      rw [← Int.cast_natCast, Int.ofNat_natAbs_of_nonpos hneg.le]; push_cast; ring]
    rw [neg_neg, h]
  · simp only [hneg, decide_false, Bool.false_eq_true, ite_false, Nat.cast_zero, sub_zero]
    rw [show ((number.num.natAbs : ℕ) : ℚ) = (number.num : ℚ) by
      rw [← Int.cast_natCast, Int.natAbs_of_nonneg (not_lt.1 hneg)]]
    exact h

variable {first second : Fraction}

theorem Proper.add (h : first.Proper) (h' : second.Proper) : (first.add second).Proper := Nat.mul_pos h h'

theorem Proper.sub (h : first.Proper) (h' : second.Proper) : (first.sub second).Proper := Nat.mul_pos h h'

theorem Proper.mul (h : first.Proper) (h' : second.Proper) : (first.mul second).Proper := Nat.mul_pos h h'

theorem Proper.ne_zero (h : first.Proper) : (first.2.2 : ℚ) ≠ 0 := by exact_mod_cast (Nat.pos_iff_ne_zero.1 h)

theorem value_add (h : first.Proper) (h' : second.Proper) : (first.add second).value = first.value + second.value := by
  have := h.ne_zero
  have := h'.ne_zero
  simp only [value, Fraction.add]
  push_cast
  field_simp
  ring

theorem value_sub (h : first.Proper) (h' : second.Proper) : (first.sub second).value = first.value - second.value := by
  rw [Fraction.sub, value_add h (show Proper (second.2.1, second.1, second.2.2) from h')]
  simp only [value]
  ring

theorem value_mul (h : first.Proper) (h' : second.Proper) : (first.mul second).value = first.value * second.value := by
  have := h.ne_zero
  have := h'.ne_zero
  simp only [value, Fraction.mul]
  push_cast
  field_simp
  ring

theorem value_neg_iff (h : first.Proper) : first.1 < first.2.1 ↔ first.value < 0 := by
  have hpos : (0 : ℚ) < first.2.2 := by exact_mod_cast h
  rw [value, div_lt_iff₀ hpos, zero_mul, sub_neg]
  exact Nat.cast_lt.symm

theorem less_iff (h : first.Proper) (h' : second.Proper) : first.less second = true ↔ first.value < second.value := by
  rw [less, decide_eq_true_iff, value_neg_iff (h.sub h'), value_sub h h', sub_neg]

theorem Proper.smaller (h : first.Proper) (h' : second.Proper) : (first.smaller second).Proper := by
  unfold Fraction.smaller
  split_ifs <;> assumption

theorem value_smaller (h : first.Proper) (h' : second.Proper) :
    (first.smaller second).value = min first.value second.value := by
  unfold Fraction.smaller
  split_ifs with hless
  · exact (min_eq_right ((less_iff h' h).1 hless).le).symm
  · exact (min_eq_left (not_lt.1 fun hlt => hless ((less_iff h' h).2 hlt))).symm

theorem sum_spec {fractions : List Fraction} (h : ∀ fraction ∈ fractions, fraction.Proper) :
    (sum fractions).Proper ∧ (sum fractions).value = (fractions.map value).sum := by
  induction fractions with
  | nil => exact ⟨Nat.one_pos, by simp [sum, value]⟩
  | cons head tail ih =>
    obtain ⟨hproper, hvalue⟩ := ih fun fraction hfraction => h fraction (List.mem_cons_of_mem _ hfraction)
    have hhead := h head List.mem_cons_self
    refine ⟨hhead.add hproper, ?_⟩
    rw [List.map_cons, List.sum_cons, ← hvalue]
    exact value_add hhead hproper

/-- The largest number of digits of the three numbers. -/
def digits (fraction : Fraction) : ℕ := max fraction.1.size (max fraction.2.1.size fraction.2.2.size)

theorem digits_le_dataSize (fraction : Fraction) : fraction.digits ≤ dataSize fraction := by
  have h₁ := size_le_dataSize fraction.1
  have h₂ := size_le_dataSize fraction.2.1
  have h₃ := size_le_dataSize fraction.2.2
  rw [dataSize_prod, dataSize_prod, digits]
  omega

theorem dataSize_le_digits (fraction : Fraction) : dataSize fraction ≤ 5 + fraction.digits * 12 := by
  have h₁ := dataSize_le_size fraction.1
  have h₂ := dataSize_le_size fraction.2.1
  have h₃ := dataSize_le_size fraction.2.2
  rw [dataSize_prod, dataSize_prod, digits]
  omega

theorem digits_add (first second : Fraction) : (first.add second).digits ≤ first.digits + second.digits + 1 := by
  have h₁ := size_add_le (first.1 * second.2.2) (second.1 * first.2.2)
  have h₂ := size_add_le (first.2.1 * second.2.2) (second.2.1 * first.2.2)
  have h₃ := size_mul_le first.1 second.2.2
  have h₄ := size_mul_le second.1 first.2.2
  have h₅ := size_mul_le first.2.1 second.2.2
  have h₆ := size_mul_le second.2.1 first.2.2
  have h₇ := size_mul_le first.2.2 second.2.2
  simp only [digits, Fraction.add]
  omega

theorem digits_sum (fractions : List Fraction) : (sum fractions).digits ≤ dataSize fractions := by
  induction fractions with
  | nil => simp [sum, digits]
  | cons head tail ih =>
    have h₁ := digits_add head (sum tail)
    have h₂ := digits_le_dataSize head
    rw [dataSize_cons]
    change (head.add (sum tail)).digits ≤ _
    omega

end Fraction

/-! ### The running time -/

@[fun_prop]
theorem PolyTime.ofRat {number : Input → ℚ} (h : PolyTime number) : PolyTime fun x => Fraction.ofRat (number x) := by
  have hparts : PolyTime fun x => (decide ((number x).num < 0), (number x).num.natAbs, (number x).den) :=
    h.congr_tree fun _ => rfl
  exact PolyTime.ite hparts.fst ((PolyTime.const 0).prodMk hparts.snd)
    (hparts.snd.fst.prodMk ((PolyTime.const 0).prodMk hparts.snd.snd))

@[fun_prop]
theorem PolyTime.fraction_add {first second : Input → Fraction} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => (first x).add (second x) := by
  unfold Fraction.add
  fun_prop

@[fun_prop]
theorem PolyTime.fraction_sub {first second : Input → Fraction} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => (first x).sub (second x) := by
  unfold Fraction.sub
  fun_prop

@[fun_prop]
theorem PolyTime.fraction_mul {first second : Input → Fraction} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => (first x).mul (second x) := by
  unfold Fraction.mul
  fun_prop

@[fun_prop]
theorem PolyTime.fraction_less {first second : Input → Fraction} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => (first x).less (second x) := by
  unfold Fraction.less
  fun_prop

@[fun_prop]
theorem PolyTime.fraction_smaller {first second : Input → Fraction} (hfirst : PolyTime first)
    (hsecond : PolyTime second) : PolyTime fun x => (first x).smaller (second x) := by
  unfold Fraction.smaller
  fun_prop

@[fun_prop]
theorem PolyTime.fraction_sum {fractions : Input → List Fraction} (h : PolyTime fractions) :
    PolyTime fun x => Fraction.sum (fractions x) :=
  PolyTime.foldr (step := fun _ (fraction done : Fraction) => fraction.add done) h (PolyTime.const (0, 0, 1))
    (by fun_prop) ⟨fun x => 5 + dataSize (fractions x) * 12, (Bounded.const 5).add (h.size.mul (.const 12)),
      fun x done hdone => by
      change dataSize (Fraction.sum done) ≤ _
      have h₁ := Fraction.dataSize_le_digits (Fraction.sum done)
      have h₂ := Fraction.digits_sum done
      obtain ⟨before, hbefore⟩ := hdone
      have h₃ := dataSize_append before done
      have h₄ := dataSize_pos before
      rw [hbefore] at h₃
      beta_reduce
      omega⟩

@[fun_prop]
theorem PolyTime.rat_neg {number : Input → ℚ} (h : PolyTime number) : PolyTime fun x => -number x := by
  have hparts : PolyTime fun x => (decide ((number x).num < 0), (number x).num.natAbs, (number x).den) :=
    h.congr_tree fun _ => rfl
  refine ((PolyTime.ite hparts.fst (.const false) ((PolyTime.const 0).nat_lt hparts.snd.fst)).prodMk
    hparts.snd).congr_tree fun x => ?_
  have hsign : decide ((-number x).num < 0) = if decide ((number x).num < 0) = true then false
      else decide (0 < (number x).num.natAbs) := by
    rw [Rat.num_neg_eq_neg_num]
    by_cases hneg : (number x).num < 0
    · simp only [hneg, decide_true, ite_true, decide_eq_false_iff_not]
      omega
    · simp only [hneg, decide_false, Bool.false_eq_true, ite_false, decide_eq_decide]
      omega
  refine congrArg toTree
    (Prod.ext hsign ?_ : (decide ((-number x).num < 0), (-number x).num.natAbs, (-number x).den) = _)
  simp

/-! ### Half of a difference, in lowest terms -/

/-- The sign, the numerator and the denominator of half of a natural number, with the sign as an input. -/
def halfParts (negative : Bool) (number : ℕ) : Bool × ℕ × ℕ :=
  match number.bits with
  | [] => (false, 0, 1)
  | digit :: digits => if digit = true then (negative, number, 2) else (negative, digitsValue digits, 1)

theorem halfParts_spec (negative : Bool) (number : ℕ) (half : ℚ)
    (hhalf : half = (if negative = true then -1 else 1) * (number : ℚ) / 2) :
    (decide (half.num < 0), half.num.natAbs, half.den) = halfParts negative number := by
  have hvalue := digitsValue_bits number
  unfold halfParts
  cases hbits : number.bits with
  | nil =>
    rw [hbits] at hvalue
    simp only [digitsValue_nil] at hvalue
    subst hhalf
    simp [← hvalue]
  | cons digit digits =>
    rw [hbits, digitsValue_cons] at hvalue
    cases digit with
    | false =>
      simp only [Bool.toNat_false, add_zero] at hvalue
      have hpos : digitsValue digits ≠ 0 := by
        intro hzero
        rw [hzero] at hvalue
        rw [← hvalue] at hbits
        simp at hbits
      have h : half = (((if negative = true then -1 else 1) * (digitsValue digits : ℤ) : ℤ) : ℚ) := by
        rw [hhalf, ← hvalue]
        push_cast
        split_ifs <;> ring
      rw [h]
      cases negative with
      | false => simp
      | true => simp; omega
    | true =>
      simp only [Bool.toNat_true] at hvalue
      have hcoprime : Nat.Coprime ((if negative = true then -1 else 1) * (number : ℤ)).natAbs 2 := by
        have : ((if negative = true then -1 else 1) * (number : ℤ)).natAbs = number := by
          split_ifs <;> simp
        rw [this, ← hvalue, Nat.coprime_comm, Nat.Coprime, Nat.gcd_rec, Nat.mul_add_mod]
        rfl
      have h : half = Rat.divInt ((if negative = true then -1 else 1) * (number : ℤ)) (2 : ℕ) := by
        rw [hhalf, Rat.divInt_eq_div]
        push_cast
        split_ifs <;> ring
      have hmk : half = ⟨(if negative = true then -1 else 1) * (number : ℤ), 2, two_ne_zero, hcoprime⟩ := by
        rw [h, ← Rat.mk_eq_divInt]
      rw [hmk]
      cases negative with
      | false => simp
      | true => simp; omega

theorem PolyTime.half_difference {first second : Input → ℕ} (hfirst : PolyTime first) (hsecond : PolyTime second)
    {half : Input → ℚ} (h : ∀ x, half x = ((first x : ℚ) - second x) / 2) : PolyTime half := by
  have hparts : PolyTime fun x : Bool × ℕ => halfParts x.1 x.2 := by
    refine (PolyTime.list_cases (list := fun x : Bool × ℕ => x.2.bits) (by fun_prop) (f := fun _ => (false, 0, 1))
      (g := fun x digit digits => if digit = true then (x.1, x.2, 2) else (x.1, PolynomialTime.digitsValue digits, 1))
          (by fun_prop)
      (by fun_prop)).congr_tree fun x => ?_
    unfold halfParts
    cases x.2.bits <;> rfl
  have hnegative : PolyTime fun x => decide (first x < second x) := by fun_prop
  have hdistance : PolyTime fun x => first x - second x + (second x - first x) := by fun_prop
  refine (hparts.comp (hnegative.prodMk hdistance)).congr_tree fun x => congrArg toTree
    (halfParts_spec (decide (first x < second x)) (first x - second x + (second x - first x)) (half x) ?_)
  rw [h]
  rcases lt_or_ge (first x) (second x) with hlt | hge
  · rw [Nat.sub_eq_zero_of_le hlt.le]
    push_cast [hlt.le, hlt]
    simp
  · rw [Nat.sub_eq_zero_of_le hge]
    push_cast [hge]
    simp [hge]

end EBaMlProofs.PolynomialTime
