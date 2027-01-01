import EBaMlProofs.PolynomialTime.Lists
import Mathlib.Data.Nat.Size

/-!
# Arithmetic on binary numbers with a polynomial running time

The tree of a natural number is the list of its binary digits, the lowest digit first. So the size of a number is linear
in the number of its digits, and a polynomial running time has its usual meaning.

* `digitsValue` is the number of a list of digits, and `PolyTime.digitsValue` removes the zeros at the top.
* `PolyTime.nat_add`, `PolyTime.nat_sub`, `PolyTime.nat_lt`, `PolyTime.nat_mul` and `PolyTime.nat_sum` are the
  operations.
-/

namespace EBaMlProofs.PolynomialTime

open Data

variable {Input : Type} [Data Input]

/-! ### Digits -/

/-- The number with the given binary digits, the lowest digit first. -/
def digitsValue (digits : List Bool) : ℕ := digits.foldr Nat.bit 0

@[simp] theorem digitsValue_nil : digitsValue [] = 0 := rfl

@[simp] theorem digitsValue_cons (digit : Bool) (digits : List Bool) :
    digitsValue (digit :: digits) = 2 * digitsValue digits + digit.toNat := Nat.bit_val _ _

theorem digitsValue_bits (number : ℕ) : digitsValue number.bits = number := by
  induction number using Nat.binaryRec' with
  | zero => simp
  | bit digit number h ih => rw [Nat.bits_append_bit _ _ h, digitsValue_cons, ih, Nat.bit_val]

instance : Data ℕ where
  toTree number := toTree number.bits
  injective := by
    intro first second h
    rw [← digitsValue_bits first, ← digitsValue_bits second, injective h]

theorem dataSize_nat (number : ℕ) : dataSize number = dataSize number.bits := rfl

theorem size_le_dataSize (number : ℕ) : number.size ≤ dataSize number := by
  rw [← Nat.size_eq_bits_len]
  exact length_le_dataSize _

theorem dataSize_le_size (number : ℕ) : dataSize number ≤ 1 + number.size * 4 := by
  rw [← Nat.size_eq_bits_len]
  exact dataSize_le_of_forall fun flag _ => dataSize_bool flag

@[fun_prop]
theorem PolyTime.bits {number : Input → ℕ} (h : PolyTime number) : PolyTime fun x => (number x).bits :=
  h.congr_tree fun _ => rfl

/-- Put a digit below the others, and keep zero as the empty list. -/
def consDigit (digit : Bool) (digits : List Bool) : List Bool :=
  if digit then digit :: digits else match digits with
    | [] => []
    | head :: tail => digit :: head :: tail

theorem foldr_consDigit (digits : List Bool) : digits.foldr consDigit [] = (digitsValue digits).bits := by
  induction digits with
  | nil => simp
  | cons digit digits ih =>
    rw [List.foldr_cons, ih, digitsValue_cons]
    cases digit with
    | true => simp [consDigit, Nat.bit1_bits]
    | false =>
      by_cases h : digitsValue digits = 0
      · simp [consDigit, h]
      · rw [show 2 * digitsValue digits + false.toNat = 2 * digitsValue digits by simp, Nat.bit0_bits _ h]
        cases hbits : (digitsValue digits).bits with
        | nil => exact absurd (by rw [← digitsValue_bits (digitsValue digits), hbits]; rfl) h
        | cons head tail => simp [consDigit]

theorem digitsValue_lt (digits : List Bool) : digitsValue digits < 2 ^ digits.length := by
  induction digits with
  | nil => simp
  | cons digit digits ih =>
    rw [digitsValue_cons, List.length_cons, pow_succ]
    have := digit.toNat_le
    omega

theorem size_digitsValue (digits : List Bool) : (digitsValue digits).size ≤ digits.length :=
  Nat.size_le.2 (digitsValue_lt digits)

@[fun_prop]
theorem PolyTime.digitsValue {digits : Input → List Bool} (h : PolyTime digits) :
    PolyTime fun x => digitsValue (digits x) := by
  have hstep : PolyTime fun x : Input × Bool × List Bool => consDigit x.2.1 x.2.2 := by
    refine (PolyTime.ite (test := fun x : Input × Bool × List Bool => x.2.1) (f := fun x => x.2.1 :: x.2.2)
      (by fun_prop) (by fun_prop) (PolyTime.list_cases
        (list := fun x : Input × Bool × List Bool => x.2.2) (by fun_prop) (f := fun _ => [])
        (g := fun x head tail => x.2.1 :: head :: tail) (by fun_prop) (by fun_prop))).congr_tree fun x => ?_
    obtain ⟨-, digit, digits⟩ := x
    cases digits <;> rfl
  refine (PolyTime.foldr (step := fun _ => consDigit) h (PolyTime.const ([] : List Bool)) hstep
    ⟨fun x => 1 + dataSize (digits x) * 4, (Bounded.const 1).add (h.size.mul (.const 4)),
      fun x done hdone => ?_⟩).congr_tree
      fun x => ?_
  · have h₁ := size_digitsValue done
    have h₂ := hdone.length_le.trans (length_le_dataSize _)
    have h₃ := dataSize_le_size (EBaMlProofs.PolynomialTime.digitsValue done)
    rw [foldr_consDigit, ← dataSize_nat]
    beta_reduce
    omega
  · rw [foldr_consDigit]
    rfl

/-! ### Two numbers, digit by digit -/

/-- One step of the alignment of two numbers: a missing digit is a zero. -/
def alignStep (state : List Bool × List (Bool × Bool)) (digit : Bool) : List Bool × List (Bool × Bool) :=
  match state.1 with
  | [] => ([], (digit, false) :: state.2)
  | head :: tail => (tail, (digit, head) :: state.2)

/-- The digits of two numbers in pairs. -/
def align : List Bool → List Bool → List (Bool × Bool)
  | [], second => second.map fun digit => (false, digit)
  | digit :: first, [] => (digit, false) :: align first []
  | digit :: first, digit' :: second => (digit, digit') :: align first second

theorem foldl_alignStep (first : List Bool) : ∀ second done,
    (first.foldl alignStep (second, done)).2.reverse ++
      (first.foldl alignStep (second, done)).1.map (fun digit => (false, digit)) =
        done.reverse ++ align first second := by
  induction first with
  | nil => intro second done; rfl
  | cons digit first ih =>
    intro second done
    cases second <;> simp [alignStep, align, ih]

theorem length_foldl_alignStep (first : List Bool) : ∀ second done,
    (first.foldl alignStep (second, done)).1.length ≤ second.length ∧
      (first.foldl alignStep (second, done)).2.length = done.length + first.length := by
  induction first with
  | nil => intro second done; simp
  | cons digit first ih =>
    intro second done
    cases second with
    | nil =>
      have := ih [] ((digit, false) :: done)
      simp only [List.foldl_cons, alignStep, List.length_cons] at this ⊢
      omega
    | cons head tail =>
      have := ih tail ((digit, head) :: done)
      simp only [List.foldl_cons, alignStep, List.length_cons] at this ⊢
      omega

theorem align_fst (first : List Bool) : ∀ second,
    digitsValue ((align first second).map Prod.fst) = digitsValue first := by
  induction first with
  | nil =>
    intro second
    induction second with
    | nil => rfl
    | cons head tail ih => simpa [align] using ih
  | cons digit first ih => intro second; cases second <;> simp [align, ih]

theorem align_snd (first : List Bool) : ∀ second,
    digitsValue ((align first second).map Prod.snd) = digitsValue second := by
  induction first with
  | nil => intro second; simp [align, Function.comp_def]
  | cons digit first ih => intro second; cases second <;> simp [align, ih]

theorem PolyTime.align {first second : Input → List Bool} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => align (first x) (second x) := by
  have hstep : PolyTime fun x : Input × (List Bool × List (Bool × Bool)) × Bool => alignStep x.2.1 x.2.2 := by
    refine (PolyTime.list_cases (list := fun x : Input × (List Bool × List (Bool × Bool)) × Bool => x.2.1.1)
        (by fun_prop)
      (f := fun x => ([], (x.2.2, false) :: x.2.1.2)) (g := fun x head tail => (tail, (x.2.2, head) :: x.2.1.2))
      (by fun_prop) (by fun_prop)).congr_tree fun x => ?_
    obtain ⟨-, ⟨digits, done⟩, digit⟩ := x
    cases digits <;> rfl
  have hpair : ∀ pair : Bool × Bool, dataSize pair ≤ 7 := by decide
  have hfold := PolyTime.foldl (step := fun _ => alignStep) hfirst
    (hsecond.prodMk (PolyTime.const ([] : List (Bool × Bool)))) hstep
    ⟨fun x => 1 + (1 + dataSize (second x) * 4) + (1 + dataSize (first x) * 8),
      ((Bounded.const 1).add ((Bounded.const 1).add (hsecond.size.mul (.const 4)))).add
        ((Bounded.const 1).add (hfirst.size.mul (.const 8))), fun x done hdone => by
      have h₁ := length_foldl_alignStep done (second x) []
      have h₂ := hdone.length_le.trans (length_le_dataSize _)
      have h₃ := length_le_dataSize (second x)
      have h₄ := dataSize_le_of_forall (list := (done.foldl alignStep (second x, [])).1)
        fun flag _ => dataSize_bool flag
      have h₅ := dataSize_le_of_forall (list := (done.foldl alignStep (second x, [])).2) fun pair _ => hpair pair
      rw [dataSize_prod]
      simp only [List.length_nil] at h₁
      beta_reduce
      omega⟩
  have := hfold.snd.reverse.append (hfold.fst.map (f := fun _ digit => (false, digit)) (by fun_prop))
  simpa only [foldl_alignStep, List.reverse_nil, List.nil_append] using this

/-! ### The operations -/

/-- The next carry and the digit of a sum. -/
def addStep (carry : Bool) (digits : Bool × Bool) : Bool × Bool :=
  ((digits.1 && digits.2) || (carry && (digits.1 || digits.2)), (digits.1 ^^ digits.2) ^^ carry)

theorem digitsValue_add (digits : List (Bool × Bool)) : ∀ carry,
    digitsValue (transduce addStep carry digits ++ [stateAfter addStep carry digits]) =
      digitsValue (digits.map Prod.fst) + digitsValue (digits.map Prod.snd) + carry.toNat := by
  induction digits with
  | nil => intro carry; simp [transduce, stateAfter]
  | cons head tail ih =>
    intro carry
    have h := ih (addStep carry head).1
    simp only [stateAfter, transduce, List.cons_append, digitsValue_cons, List.foldl_cons, List.map_cons] at h ⊢
    rw [h]
    obtain ⟨first, second⟩ := head
    cases first <;> cases second <;> cases carry <;> simp [addStep] <;> ring

@[fun_prop]
theorem PolyTime.nat_add {first second : Input → ℕ} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => first x + second x := by
  have hstep : PolyTime fun x : Bool × Bool × Bool => addStep x.1 x.2 := by
    refine .bool_cases (.bool_cases ?_ ?_) (.bool_cases ?_ ?_) <;>
    · refine (PolyTime.bool_cases (f := fun x : Bool × Unit => addStep _ (_, x.1)) ?_ ?_).comp (f := fun x => (x, ()))
        (by fun_prop) <;>
      · dsimp only
        exact .const _
  have h := PolyTime.transduce (hfirst.bits.align hsecond.bits) hstep false
  refine (h.snd.append (h.fst.cons (PolyTime.const []))).digitsValue.congr_tree fun x => ?_
  rw [digitsValue_add, align_fst, align_snd, digitsValue_bits, digitsValue_bits]
  rfl

/-- The next borrow and the digit of a difference. -/
def subStep (borrow : Bool) (digits : Bool × Bool) : Bool × Bool :=
  ((!digits.1 && (digits.2 || borrow)) || (digits.2 && borrow), (digits.1 ^^ digits.2) ^^ borrow)

theorem digitsValue_sub (digits : List (Bool × Bool)) : ∀ borrow,
    digitsValue (transduce subStep borrow digits) + digitsValue (digits.map Prod.snd) + borrow.toNat =
      digitsValue (digits.map Prod.fst) + 2 ^ digits.length * (stateAfter subStep borrow digits).toNat := by
  induction digits with
  | nil => intro borrow; simp [transduce, stateAfter]
  | cons head tail ih =>
    intro borrow
    have h := ih (subStep borrow head).1
    simp only [stateAfter, transduce, digitsValue_cons, List.foldl_cons, List.map_cons, List.length_cons,
      pow_succ] at h ⊢
    obtain ⟨first, second⟩ := head
    have h' := congrArg (2 * ·) h
    beta_reduce at h'
    rw [mul_right_comm, mul_comm _ 2]
    cases first <;> cases second <;> cases borrow <;> simp [subStep] at h' ⊢ <;> omega

/-- The comparison of two numbers, from the lowest digit: a higher digit that differs decides. -/
def lessStep (less : Bool) (digits : Bool × Bool) : Bool := if digits.1 == digits.2 then less else digits.2

theorem foldl_lessStep (digits : List (Bool × Bool)) : ∀ less, digits.foldl lessStep less = true ↔
    digitsValue (digits.map Prod.fst) < digitsValue (digits.map Prod.snd) ∨
      (digitsValue (digits.map Prod.fst) = digitsValue (digits.map Prod.snd) ∧ less = true) := by
  induction digits with
  | nil => intro less; simp
  | cons head tail ih =>
    intro less
    rw [List.foldl_cons, ih]
    obtain ⟨first, second⟩ := head
    cases first <;> cases second <;> cases less <;> simp [lessStep] <;> omega

@[fun_prop]
theorem PolyTime.nat_lt {first second : Input → ℕ} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => decide (first x < second x) := by
  have hstep : PolyTime fun x : Input × Bool × Bool × Bool => lessStep x.2.1 x.2.2 := by
    refine (PolyTime.bool_cases (f := fun x : Bool × Bool × Bool => lessStep x.2.2 (x.1, x.2.1)) (.bool_cases ?_ ?_)
      (.bool_cases ?_ ?_)).comp (f := fun x : Input × Bool × Bool × Bool => (x.2.2.1, x.2.2.2, x.2.1)) (by fun_prop)
      <;> simp only [lessStep] <;> fun_prop
  refine (PolyTime.foldl (step := fun _ => lessStep) (hfirst.bits.align hsecond.bits) (PolyTime.const false) hstep
    ⟨fun _ => 3, .const 3, fun _ _ _ => dataSize_bool _⟩).congr_tree fun x => congrArg toTree ?_
  rw [Bool.eq_iff_iff, foldl_lessStep, align_fst, align_snd, digitsValue_bits, digitsValue_bits]
  simp

@[fun_prop]
theorem PolyTime.nat_sub {first second : Input → ℕ} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => first x - second x := by
  have hstep : PolyTime fun x : Bool × Bool × Bool => subStep x.1 x.2 := by
    refine .bool_cases (.bool_cases ?_ ?_) (.bool_cases ?_ ?_) <;>
    · refine (PolyTime.bool_cases (f := fun x : Bool × Unit => subStep _ (_, x.1)) ?_ ?_).comp (f := fun x => (x, ()))
        (by fun_prop) <;>
      · dsimp only
        exact .const _
  have h := PolyTime.transduce (hfirst.bits.align hsecond.bits) hstep false
  refine (PolyTime.ite (hfirst.nat_lt hsecond) (PolyTime.const 0) h.snd.digitsValue).congr_tree fun x =>
    congrArg toTree ?_
  have hsub := digitsValue_sub (PolynomialTime.align (first x).bits (second x).bits) false
  have hlt := digitsValue_lt (PolynomialTime.transduce subStep false
      (PolynomialTime.align (first x).bits (second x).bits))
  rw [length_transduce] at hlt
  rw [align_fst, align_snd, digitsValue_bits, digitsValue_bits] at hsub
  by_cases hless : first x < second x
  · simp [hless, hless.le]
  · simp only [hless, decide_false, Bool.false_eq_true, ite_false]
    cases hstate : stateAfter subStep false (PolynomialTime.align (first x).bits (second x).bits) <;>
      simp [hstate] at hsub <;> omega

theorem size_add_le (first second : ℕ) : (first + second).size ≤ max first.size second.size + 1 := by
  rw [Nat.size_le, pow_succ]
  have h₁ := first.lt_size_self.trans_le (Nat.pow_le_pow_right two_pos (le_max_left first.size second.size))
  have h₂ := second.lt_size_self.trans_le (Nat.pow_le_pow_right two_pos (le_max_right first.size second.size))
  omega

theorem size_mul_le (first second : ℕ) : (first * second).size ≤ first.size + second.size := by
  rw [Nat.size_le, pow_add]
  exact Nat.mul_lt_mul'' first.lt_size_self second.lt_size_self

@[fun_prop]
theorem PolyTime.nat_mul {first second : Input → ℕ} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => first x * second x := by
  have hfold : ∀ (factor : ℕ) (digits : List Bool), digits.foldr (fun digit done =>
      if digit = true then done + done + factor else done + done) 0 = PolynomialTime.digitsValue digits * factor := by
    intro factor digits
    induction digits with
    | nil => simp
    | cons digit digits ih =>
      rw [List.foldr_cons, ih, digitsValue_cons]
      cases digit <;> simp <;> ring
  have := PolyTime.foldr (step := fun x digit done => if digit = true then done + done + second x else done + done)
    hfirst.bits (PolyTime.const 0)
    (PolyTime.ite (by fun_prop) ((by fun_prop : PolyTime fun x : Input × Bool × ℕ => x.2.2 + x.2.2).nat_add
      (hsecond.comp PolyTime.fst')) (by fun_prop))
    ⟨fun x => 1 + (dataSize (first x) + dataSize (second x)) * 4,
      (Bounded.const 1).add ((hfirst.size.add hsecond.size).mul (.const 4)), fun x done hdone => by
      rw [hfold]
      have h₁ := dataSize_le_size (PolynomialTime.digitsValue done * second x)
      have h₂ := size_mul_le (PolynomialTime.digitsValue done) (second x)
      have h₃ := size_digitsValue done
      have h₄ := hdone.length_le.trans (length_le_dataSize _)
      have h₅ := size_le_dataSize (second x)
      rw [← dataSize_nat] at h₄
      beta_reduce
      omega⟩
  simpa only [hfold, digitsValue_bits] using this

theorem size_sum_le (numbers : List ℕ) : numbers.sum.size ≤ dataSize numbers := by
  induction numbers with
  | nil => simp
  | cons head tail ih =>
    have h₁ := size_add_le head tail.sum
    have h₂ := size_le_dataSize head
    rw [List.sum_cons, dataSize_cons]
    omega

@[fun_prop]
theorem PolyTime.nat_sum {numbers : Input → List ℕ} (h : PolyTime numbers) : PolyTime fun x => (numbers x).sum := by
  have := PolyTime.foldr (step := fun _ (number done : ℕ) => number + done) h (PolyTime.const 0) (by fun_prop)
    ⟨fun x => 1 + dataSize (numbers x) * 4, (Bounded.const 1).add (h.size.mul (.const 4)), fun x done hdone => by
      change dataSize done.sum ≤ _
      have h₁ := dataSize_le_size done.sum
      have h₂ := size_sum_le done
      obtain ⟨before, hbefore⟩ := hdone
      have h₃ := dataSize_append before done
      have h₄ := dataSize_pos before
      rw [hbefore] at h₃
      beta_reduce
      omega⟩
  exact this

end EBaMlProofs.PolynomialTime
