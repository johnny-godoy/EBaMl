import Mathlib.Algebra.Order.Ring.Nat
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Polynomial bounds

A function is bounded by a polynomial of a size iff it is at most a power of the size plus two. This form needs one
number only, the exponent, so the closure under sums, products and composition is short.
-/

namespace EBaMlProofs.PolynomialTime

/-- The function is at most a power of the size plus `2`. -/
def Bounded {Value : Type*} (size bounded : Value → ℕ) : Prop := ∃ power, ∀ x, bounded x ≤ (size x + 2) ^ power

namespace Bounded

variable {Value Other : Type*} {size first second : Value → ℕ}

theorem mono (h : Bounded size second) (hle : ∀ x, first x ≤ second x) : Bounded size first :=
  h.imp fun _ h x => (hle x).trans (h x)

theorem const (number : ℕ) : Bounded size fun _ => number :=
  ⟨number, fun _ => Nat.lt_two_pow_self.le.trans (Nat.pow_le_pow_left (by omega) _)⟩

theorem self : Bounded size size := ⟨1, fun x => by rw [pow_one]; omega⟩

theorem mul (h : Bounded size first) (h' : Bounded size second) : Bounded size fun x => first x * second x := by
  obtain ⟨power, h⟩ := h
  obtain ⟨power', h'⟩ := h'
  exact ⟨power + power', fun x => (Nat.mul_le_mul (h x) (h' x)).trans_eq (pow_add _ _ _).symm⟩

theorem add (h : Bounded size first) (h' : Bounded size second) : Bounded size fun x => first x + second x := by
  obtain ⟨power, h⟩ := h
  obtain ⟨power', h'⟩ := h'
  refine ⟨power + power' + 1, fun x => ?_⟩
  have h₁ : first x ≤ (size x + 2) ^ (power + power') := (h x).trans (Nat.pow_le_pow_right (by omega) (by omega))
  have h₂ : second x ≤ (size x + 2) ^ (power + power') := (h' x).trans (Nat.pow_le_pow_right (by omega) (by omega))
  calc first x + second x ≤ (size x + 2) ^ (power + power') * 2 := by omega
    _ ≤ (size x + 2) ^ (power + power') * (size x + 2) := Nat.mul_le_mul_left _ (by omega)
    _ = _ := (pow_succ _ _).symm

theorem pow (h : Bounded size first) (exponent : ℕ) : Bounded size fun x => first x ^ exponent := by
  obtain ⟨power, h⟩ := h
  exact ⟨power * exponent, fun x => (Nat.pow_le_pow_left (h x) _).trans_eq (pow_mul _ _ _).symm⟩

/-- A bound of another function after a map whose size is bounded. -/
theorem comp {size' bounded : Other → ℕ} (h : Bounded size' bounded) {f : Value → Other}
    (hf : Bounded size fun x => size' (f x)) : Bounded size fun x => bounded (f x) := by
  obtain ⟨power, h⟩ := h
  exact ((hf.add (const 2)).pow power).mono fun x => h (f x)

end Bounded

end EBaMlProofs.PolynomialTime
