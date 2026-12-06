import FP.Native.Subtraction
import FP.IEEE.Encoding

/-!
# The order of `Float` on finite values

Core Lean defines `Float.le` through the comparison `UnpackedFloat.compare` of the logical model: lexicographic on
the exponent, then on the mantissa, with the sign first. This file proves that on finite values the comparison is the
order of the real numbers, so that a `Float` test `a ≤ b` decides `x ≤ y` for the values `x` and `y` of `a` and `b`.
It also proves that the value of a finite `Float` is representable in binary64.
-/

noncomputable section

namespace EBaMlProofs.GraphSimplification.FloatOrder

open Float.Model
open Float.Model.UnpackedFloat
open FP.Native

/-- A finite canonical value with a larger exponent has a larger size: the mantissa of a canonical value with an
exponent above the minimum has its leading bit set. -/
theorem size_lt_of_exponent_lt {S : Float.Model.Format} {s₁ s₂ : Sign} {m₁ m₂ : ℕ} {e₁ e₂ : ℤ}
    {h₁ : 0 < m₁} {h₂ : 0 < m₂}
    (hc₁ : Canonical S (.finite s₁ m₁ e₁ h₁)) (hc₂ : Canonical S (.finite s₂ m₂ e₂ h₂)) (he : e₁ < e₂) :
    (m₁ : ℝ) * (2 : ℝ) ^ e₁ < (m₂ : ℝ) * (2 : ℝ) ^ e₂ := by
  obtain ⟨hm₁, hmin₁, _⟩ := hc₁
  obtain ⟨_, _, hlead₂⟩ := hc₂
  have hlead : 2 ^ S.mantissaBitsWithoutImplicit ≤ m₂ := by
    rcases hlead₂ with h | h
    · exact h
    · omega
  have hm₁' : (m₁ : ℝ) < (2 : ℝ) ^ (S.mantissaBitsWithoutImplicit + 1) := by
    have : m₁ < 2 ^ (S.mantissaBitsWithoutImplicit + 1) := by
      simpa [Float.Model.Format.mantissaBits, Nat.add_comm] using hm₁
    exact_mod_cast this
  have hlead' : (2 : ℝ) ^ S.mantissaBitsWithoutImplicit ≤ (m₂ : ℝ) := by exact_mod_cast hlead
  have hstep : (2 : ℝ) ^ (e₁ + 1) ≤ (2 : ℝ) ^ e₂ := zpow_le_zpow_right₀ (by norm_num) (by omega)
  calc (m₁ : ℝ) * (2 : ℝ) ^ e₁
      < (2 : ℝ) ^ (S.mantissaBitsWithoutImplicit + 1) * (2 : ℝ) ^ e₁ :=
        mul_lt_mul_of_pos_right hm₁' (by positivity)
    _ = (2 : ℝ) ^ S.mantissaBitsWithoutImplicit * (2 : ℝ) ^ (e₁ + 1) := by
        rw [zpow_add_one₀ (by norm_num : (2 : ℝ) ≠ 0), pow_succ]; ring
    _ ≤ (2 : ℝ) ^ S.mantissaBitsWithoutImplicit * (2 : ℝ) ^ e₂ :=
        mul_le_mul_of_nonneg_left hstep (by positivity)
    _ ≤ (m₂ : ℝ) * (2 : ℝ) ^ e₂ := mul_le_mul_of_nonneg_right hlead' (by positivity)

/-- On two positive canonical values, the lexicographic comparison of the model says `≤` exactly when the real
values are in that order. -/
theorem lexicographic_isLE_iff {S : Float.Model.Format} {s₁ s₂ : Sign} {m₁ m₂ : ℕ} {e₁ e₂ : ℤ}
    {h₁ : 0 < m₁} {h₂ : 0 < m₂}
    (hc₁ : Canonical S (.finite s₁ m₁ e₁ h₁)) (hc₂ : Canonical S (.finite s₂ m₂ e₂ h₂)) :
    ((compare e₁ e₂).then (compare m₁ m₂)).isLE = true ↔
      (m₁ : ℝ) * (2 : ℝ) ^ e₁ ≤ (m₂ : ℝ) * (2 : ℝ) ^ e₂ := by
  rcases lt_trichotomy e₁ e₂ with he | rfl | he
  · rw [compare_lt_iff_lt.mpr he, Ordering.lt_then]
    exact iff_of_true rfl (size_lt_of_exponent_lt hc₁ hc₂ he).le
  · rw [compare_eq_iff_eq.mpr rfl, Ordering.eq_then, Ordering.isLE_iff_ne_gt, compare_gt_iff_gt, not_lt]
    constructor
    · intro hm
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast hm) (by positivity)
    · intro hm
      exact_mod_cast le_of_mul_le_mul_right hm (by positivity)
  · rw [compare_gt_iff_gt.mpr he, Ordering.gt_then]
    exact iff_of_false Bool.false_ne_true (not_le.mpr (size_lt_of_exponent_lt hc₂ hc₁ he))

/-- On canonical finite values, the comparison of the model says `≤` exactly when the real values are in that
order. -/
theorem unpacked_le_iff {S : Float.Model.Format} {a b : UnpackedFloat} {x y : ℝ}
    (ha : Canonical S a) (hb : Canonical S b)
    (hx : unpackedValue a = some x) (hy : unpackedValue b = some y) :
    a.le b = true ↔ x ≤ y := by
  have hpos : ∀ (m : ℕ) (e : ℤ), 0 < m → (0 : ℝ) < (m : ℝ) * (2 : ℝ) ^ e := fun m e hm => by positivity
  cases a with
  | infinity _ => simp [unpackedValue] at hx
  | notANumber => simp [unpackedValue] at hx
  | zero s₁ =>
    have hx0 : x = 0 := by simpa [unpackedValue] using hx.symm
    subst hx0
    cases b with
    | infinity _ => simp [unpackedValue] at hy
    | notANumber => simp [unpackedValue] at hy
    | zero s₂ =>
      have hy0 : y = 0 := by simpa [unpackedValue] using hy.symm
      subst hy0
      simp [UnpackedFloat.le, UnpackedFloat.compare]
    | finite s₂ m₂ e₂ h₂ =>
      have hyv : y = (s₂.apply (m₂ : ℤ) : ℝ) * (2 : ℝ) ^ e₂ := by simpa [unpackedValue] using hy.symm
      have := hpos m₂ e₂ h₂
      cases s₂ <;> simp_all [UnpackedFloat.le, UnpackedFloat.compare, Sign.apply]
      positivity
  | finite s₁ m₁ e₁ h₁ =>
    have hxv : x = (s₁.apply (m₁ : ℤ) : ℝ) * (2 : ℝ) ^ e₁ := by simpa [unpackedValue] using hx.symm
    have h₁pos := hpos m₁ e₁ h₁
    cases b with
    | infinity _ => simp [unpackedValue] at hy
    | notANumber => simp [unpackedValue] at hy
    | zero s₂ =>
      have hy0 : y = 0 := by simpa [unpackedValue] using hy.symm
      subst hy0
      cases s₁ <;> simp_all [UnpackedFloat.le, UnpackedFloat.compare, Sign.apply]
      positivity
    | finite s₂ m₂ e₂ h₂ =>
      have hyv : y = (s₂.apply (m₂ : ℤ) : ℝ) * (2 : ℝ) ^ e₂ := by simpa [unpackedValue] using hy.symm
      have h₂pos := hpos m₂ e₂ h₂
      subst hxv hyv
      have hlex := lexicographic_isLE_iff ha hb
      have hlex' := lexicographic_isLE_iff hb ha
      cases s₁ <;> cases s₂
      · have hswap : ∀ (first second : Ordering), (first.then second).swap.isLE = (first.swap.then second.swap).isLE :=
          fun first second => by rw [Ordering.swap_then]
        simp only [UnpackedFloat.le, UnpackedFloat.compare, Option.any_some, hswap,
          ← Std.OrientedCmp.eq_swap, Sign.apply, Int.cast_neg, Int.cast_natCast, neg_mul, neg_le_neg_iff]
        exact hlex'
      · simp only [UnpackedFloat.le, UnpackedFloat.compare, Option.any_some, Ordering.isLE_lt, Sign.apply,
          Int.cast_neg, Int.cast_natCast, neg_mul, true_iff, Int.cast_natCast]
        linarith
      · simp only [UnpackedFloat.le, UnpackedFloat.compare, Option.any_some, Ordering.isLE_gt, Sign.apply,
          Int.cast_neg, Int.cast_natCast, neg_mul, Bool.false_eq_true, false_iff, not_le]
        linarith
      · simpa [UnpackedFloat.le, UnpackedFloat.compare, Sign.apply] using hlex

/-- On finite values, the test `a ≤ b` of `Float` decides the order of the real values. -/
theorem float_le_iff {a b : Float} {x y : ℝ} (ha : floatValue a = some x) (hb : floatValue b = some y) :
    a ≤ b ↔ x ≤ y := by
  have hca := unpack_canonical _ _ x ha
  have hcb := unpack_canonical _ _ y hb
  exact unpacked_le_iff hca hcb ha hb

/-- The value of a finite `Float` is representable in binary64. -/
theorem representable_of_floatValue {a : Float} {x : ℝ} (ha : floatValue a = some x) :
    FP.IEEE.binary64.Representable x := by
  rw [floatValue_decode] at ha
  unfold FP.IEEE.Interchange.decode? at ha
  split_ifs at ha with hfinite
  cases ha
  exact FP.IEEE.Interchange.value_representable _ _ hfinite

end EBaMlProofs.GraphSimplification.FloatOrder
