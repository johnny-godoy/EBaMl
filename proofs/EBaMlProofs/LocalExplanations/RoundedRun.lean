import Mathlib
import EBaMlKernels.ThresholdSearch
import EBaMlProofs.GraphSimplification.FloatOrder

/-!
# The run of the threshold search on rounded real numbers

The kernel of K3 and K4 (`EBaMlKernels.ThresholdSearch.thresholdSearch`) is generic over the number type. This file
gives it a third instance next to `ℝ` and `Float`: `Rounded`, the real numbers whose sum, difference and product round
to binary64 with `FP.IEEE.binary64.roundFinite`. The run at `Rounded` is a function of real numbers, so the error
analysis of the run works on it with the tools of `ℝ`.

This file holds the step lemmas: each operation of `Float` agrees with the operation of `Rounded` when it does not
overflow (`agrees_add`, `agrees_sub`, `agrees_mul`, `agrees_le`), and each rounding whose result is at most `largest`
in size has an error of at most `2 u largest + η` (`round_error_of_le`).
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedRun

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.GraphSimplification.FloatOrder
open FP.Native

/-- The binary64 format of the bridge. -/
abbrev binary64 : FP.IEEE.Format := FP.IEEE.binary64

/-- Rounding to binary64. -/
abbrev round (value : ℝ) : ℝ := binary64.roundFinite value

/-- The real numbers with the rounded arithmetic of binary64. -/
def Rounded : Type := ℝ

namespace Rounded

/-- The real number of a rounded number. -/
def val (value : Rounded) : ℝ := value

/-- The rounded number of a real number. -/
def mk (value : ℝ) : Rounded := value

@[simp] theorem val_mk (value : ℝ) : (mk value).val = value := rfl
@[simp] theorem mk_val (value : Rounded) : mk value.val = value := rfl

instance : Add Rounded := ⟨fun first second => mk (round (first.val + second.val))⟩
instance : Sub Rounded := ⟨fun first second => mk (round (first.val - second.val))⟩
instance : Mul Rounded := ⟨fun first second => mk (round (first.val * second.val))⟩
instance : LE Rounded := ⟨fun first second => first.val ≤ second.val⟩
instance : DecidableRel (α := Rounded) (· ≤ ·) := fun first second => Classical.dec (first.val ≤ second.val)
instance : Inhabited Rounded := ⟨mk 0⟩

@[simp] theorem val_add (first second : Rounded) : (first + second).val = round (first.val + second.val) := rfl
@[simp] theorem val_sub (first second : Rounded) : (first - second).val = round (first.val - second.val) := rfl
@[simp] theorem val_mul (first second : Rounded) : (first * second).val = round (first.val * second.val) := rfl
@[simp] theorem le_iff (first second : Rounded) : first ≤ second ↔ first.val ≤ second.val := Iff.rfl
@[simp] theorem val_default : (default : Rounded).val = 0 := rfl

end Rounded

open Rounded

/-! ## One step at a time -/

/-- The `Float` value `a` has the real value of the rounded number `x`. -/
def Agrees (a : Float) (x : Rounded) : Prop := floatValue a = some x.val

theorem agrees_add {a b : Float} {x y : Rounded} (ha : Agrees a x) (hb : Agrees b y)
    (hover : |x.val + y.val| < binary64.overflowThreshold) : Agrees (a + b) (x + y) :=
  add_value ha hb hover

theorem agrees_sub {a b : Float} {x y : Rounded} (ha : Agrees a x) (hb : Agrees b y)
    (hover : |x.val - y.val| < binary64.overflowThreshold) : Agrees (a - b) (x - y) :=
  sub_value ha hb hover

theorem agrees_mul {a b : Float} {x y : Rounded} (ha : Agrees a x) (hb : Agrees b y)
    (hover : |x.val * y.val| < binary64.overflowThreshold) : Agrees (a * b) (x * y) :=
  mul_value ha hb hover

theorem agrees_le {a b : Float} {x y : Rounded} (ha : Agrees a x) (hb : Agrees b y) :
    decide (a ≤ b) = decide (x ≤ y) := by
  simp only [Rounded.le_iff, decide_eq_decide]
  exact float_le_iff ha hb

theorem agrees_zero : Agrees (Float.ofBits 0) (mk 0) := floatValue_zero

/-- The value of a finite `Float` is a rounded value: rounding does not change it. -/
theorem round_of_agrees {a : Float} {x : Rounded} (ha : Agrees a x) : round x.val = x.val :=
  binary64.roundFinite_exact (representable_of_floatValue ha)

theorem abs_lt_of_agrees {a : Float} {x : Rounded} (ha : Agrees a x) : |x.val| < binary64.overflowThreshold :=
  abs_lt_overflow_of_representable (representable_of_floatValue ha)

/-! ## Rounding errors -/

theorem unitRoundoff_eq : binary64.unitRoundoff = 2 ^ (-53 : ℤ) := by
  simp [FP.IEEE.Format.unitRoundoff, FP.IEEE.binary64]

theorem minSubnormal_eq : binary64.minSubnormal = 2 ^ (-1074 : ℤ) := by
  simp [FP.IEEE.Format.minSubnormal, FP.IEEE.binary64]

theorem unitRoundoff_le : binary64.unitRoundoff ≤ 1 / 4 := by
  rw [unitRoundoff_eq]; norm_num

theorem unitRoundoff_nonneg : 0 ≤ binary64.unitRoundoff := by
  rw [unitRoundoff_eq]; positivity

theorem minSubnormal_nonneg : 0 ≤ binary64.minSubnormal := by
  rw [minSubnormal_eq]; positivity

theorem minSubnormal_le : binary64.minSubnormal ≤ 1 := by
  rw [minSubnormal_eq]
  exact zpow_le_one_of_nonpos₀ (by norm_num) (by norm_num)

/-- The overflow threshold of binary64 is above `2 ^ 1002`. -/
theorem overflow_gt : (2 : ℝ) ^ 1002 < binary64.overflowThreshold := by
  simp only [FP.IEEE.Format.overflowThreshold, FP.IEEE.binary64]
  have hsplit : (2 : ℝ) ^ 1002 = 2 ^ 31 * 2 ^ (1023 - 52 : ℤ) := by
    rw [show (1023 - 52 : ℤ) = ((971 : ℕ) : ℤ) by norm_num, zpow_natCast, ← pow_add]
  rw [hsplit]
  apply mul_lt_mul_of_pos_right _ (by positivity)
  norm_num

/-- The error of one rounding is within `u` times the size of the exact value, plus half the smallest subnormal. -/
theorem round_error (value : ℝ) :
    |round value - value| ≤ binary64.unitRoundoff * |value| + binary64.minSubnormal / 2 :=
  binary64.roundFinite_mixed_error value

/-- The error of one rounding whose result is at most `largest` in size is at most `2 u largest + η`, where `η` is
the smallest subnormal. -/
theorem round_error_of_le {value largest : ℝ} (hle : |round value| ≤ largest) :
    |round value - value| ≤ 2 * binary64.unitRoundoff * largest + binary64.minSubnormal := by
  have herror := round_error value
  have hvalue : |value| ≤ |round value| + |round value - value| := by
    calc |value| = |round value - (round value - value)| := by ring_nf
      _ ≤ |round value| + |round value - value| := abs_sub _ _
  have hu := unitRoundoff_le
  have hu0 := unitRoundoff_nonneg
  have hη := minSubnormal_nonneg
  nlinarith [abs_nonneg (round value - value), abs_nonneg value]

/-- A value whose rounding is at most `2 ^ 1000` in size does not overflow. -/
theorem abs_lt_overflow_of_round {value : ℝ} (hle : |round value| ≤ 2 ^ 1000) :
    |value| < binary64.overflowThreshold := by
  have herror := round_error_of_le hle
  have hvalue : |value| ≤ |round value| + |round value - value| := by
    calc |value| = |round value - (round value - value)| := by ring_nf
      _ ≤ |round value| + |round value - value| := abs_sub _ _
  have hu := unitRoundoff_le
  have hη := minSubnormal_le
  have hproduct : 2 * binary64.unitRoundoff * 2 ^ 1000 ≤ 2 * (1 / 4) * 2 ^ 1000 :=
    mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  have hthreshold := overflow_gt
  have hpow : (2 : ℝ) ^ 1002 = 4 * 2 ^ 1000 := by rw [show 1002 = 2 + 1000 from rfl, pow_add]; norm_num
  have hone : (1 : ℝ) ≤ 2 ^ 1000 := one_le_pow₀ (by norm_num)
  generalize (2 : ℝ) ^ 1000 = bound at *
  generalize (2 : ℝ) ^ 1002 = bound' at *
  linarith

/-- A value at most `2 ^ 1001` in size does not overflow. -/
theorem abs_lt_overflow_of_le {value : ℝ} (hle : |value| ≤ 2 ^ 1001) : |value| < binary64.overflowThreshold := by
  have hthreshold := overflow_gt
  have : (2 : ℝ) ^ 1001 < 2 ^ 1002 := pow_lt_pow_right₀ (by norm_num) (by norm_num)
  generalize (2 : ℝ) ^ 1001 = bound at *
  generalize (2 : ℝ) ^ 1002 = bound' at *
  linarith

set_option exponentiation.threshold 1024 in -- the arithmetic tactics evaluate the overflow bound 2 ^ 1000
/-- A rounding whose result is at most `2 ^ 1001` in size does not overflow. -/
theorem abs_lt_overflow_of_round_le {value : ℝ} (hle : |round value| ≤ 2 ^ 1001) :
    |value| < binary64.overflowThreshold := by
  have herror := round_error_of_le hle
  have hvalue : |value| ≤ |round value| + |round value - value| := by
    calc |value| = |round value - (round value - value)| := by ring_nf
      _ ≤ |round value| + |round value - value| := abs_sub _ _
  have hu := unitRoundoff_le
  have hη := minSubnormal_le
  have hproduct : 2 * binary64.unitRoundoff * 2 ^ 1001 ≤ 2 * (1 / 4) * 2 ^ 1001 :=
    mul_le_mul_of_nonneg_right (by linarith) (by positivity)
  have hthreshold := overflow_gt
  have hpow : (2 : ℝ) ^ 1002 = 2 * 2 ^ 1001 := by rw [pow_succ]; ring
  have hone : (4 : ℝ) ≤ 2 ^ 1001 := by
    calc (4 : ℝ) = 2 ^ 2 := by norm_num
      _ ≤ 2 ^ 1001 := pow_le_pow_right₀ (by norm_num) (by norm_num)
  generalize (2 : ℝ) ^ 1001 = bound at *
  generalize (2 : ℝ) ^ 1002 = bound' at *
  linarith

/-! ## Values that rounding keeps -/

/-- A rounded number that rounding does not change: the value of a finite `Float`, or a rounded result that does not
overflow. -/
def Fixed (value : Rounded) : Prop := round value.val = value.val

theorem fixed_of_agrees {a : Float} {x : Rounded} (ha : Agrees a x) : Fixed x := round_of_agrees ha

/-- A rounded result at most `2 ^ 1001` in size is fixed. -/
theorem fixed_round {value : ℝ} (hle : |round value| ≤ 2 ^ 1001) : Fixed (mk (round value)) :=
  binary64.roundFinite_exact (binary64.roundFinite_representable (abs_lt_overflow_of_round_le hle))

/-- Rounding commutes with the sign. -/
theorem round_neg (value : ℝ) : round (-value) = -round value := FP.Native.roundFinite_neg _ _

/-- The zero of `Rounded`. -/
abbrev zero : Rounded := mk 0

theorem magnitude_val {value : Rounded} (hvalue : Fixed value) : (magnitude zero value).val = |value.val| := by
  unfold magnitude
  split_ifs with hsign
  · exact (abs_of_nonneg hsign).symm
  · have hneg : value.val < 0 := lt_of_not_ge hsign
    simp only [val_sub, val_mk, zero_sub, round_neg, Fixed] at hvalue ⊢
    rw [hvalue, abs_of_neg hneg]

theorem le_widen (largest value : Rounded) : largest.val ≤ (widen zero largest value).val := by
  unfold widen
  split_ifs with hle
  · exact le_rfl
  · exact (lt_of_not_ge hle).le

theorem magnitude_le_widen (largest value : Rounded) :
    (magnitude zero value).val ≤ (widen zero largest value).val := by
  unfold widen
  split_ifs with hle
  · exact hle
  · exact le_rfl

theorem abs_le_widen {largest value : Rounded} (hvalue : Fixed value) :
    |value.val| ≤ (widen zero largest value).val :=
  (magnitude_val hvalue).symm.le.trans (magnitude_le_widen largest value)

set_option exponentiation.threshold 1024 in -- the arithmetic tactics evaluate the overflow bound 2 ^ 1000
/-- A rounded result whose size, as `magnitude` computes it, is at most `2 ^ 1000` is fixed. -/
theorem fixed_of_magnitude_le {value : ℝ} (hle : (magnitude zero (mk (round value))).val ≤ 2 ^ 1000) :
    Fixed (mk (round value)) := by
  apply fixed_round
  have hpow : (2 : ℝ) ^ 1000 ≤ 2 ^ 1001 := pow_le_pow_right₀ (by norm_num) (by norm_num)
  unfold magnitude at hle
  split_ifs at hle with hsign
  · simp only [Rounded.le_iff, val_mk] at hsign hle
    rw [abs_of_nonneg hsign]
    exact hle.trans hpow
  · simp only [Rounded.le_iff, val_mk, not_le] at hsign
    simp only [val_sub, val_mk, zero_sub, round_neg] at hle
    have herror := round_error (round value)
    rw [abs_of_neg hsign] at herror ⊢
    have hu := unitRoundoff_le
    have hu0 := unitRoundoff_nonneg
    have hη := minSubnormal_le
    have hupper := (abs_le.1 herror).2
    have hone : (4 : ℝ) ≤ 2 ^ 1000 := by
      calc (4 : ℝ) = 2 ^ 2 := by norm_num
        _ ≤ 2 ^ 1000 := pow_le_pow_right₀ (by norm_num) (by norm_num)
    have htwice : (2 : ℝ) ^ 1001 = 2 * 2 ^ 1000 := by rw [pow_succ]; ring
    generalize (2 : ℝ) ^ 1000 = bound at *
    generalize (2 : ℝ) ^ 1001 = bound' at *
    nlinarith

/-- A rounded result whose size, as `magnitude` computes it, is at most `largest ≤ 2 ^ 1000` is fixed and at most
`largest` in size. -/
theorem bounded_of_magnitude_le {value largest : ℝ} (hle : (magnitude zero (mk (round value))).val ≤ largest)
    (hlargest : largest ≤ 2 ^ 1000) : Fixed (mk (round value)) ∧ |round value| ≤ largest := by
  have hfixed := fixed_of_magnitude_le (hle.trans hlargest)
  refine ⟨hfixed, ?_⟩
  have := magnitude_val hfixed
  simp only [val_mk] at this
  rw [← this]
  exact hle

/-- The error unit of a run whose values are at most `largest` in size: `2 u largest + η`. -/
def errorUnit (largest : ℝ) : ℝ := 2 * binary64.unitRoundoff * largest + binary64.minSubnormal

theorem errorUnit_nonneg {largest : ℝ} (hlargest : 0 ≤ largest) : 0 ≤ errorUnit largest := by
  have := unitRoundoff_nonneg
  have := minSubnormal_nonneg
  unfold errorUnit
  positivity

theorem errorUnit_mono {first second : ℝ} (hle : first ≤ second) : errorUnit first ≤ errorUnit second := by
  have := unitRoundoff_nonneg
  unfold errorUnit
  nlinarith

end EBaMlProofs.LocalExplanations.RoundedRun
