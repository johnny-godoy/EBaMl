import FP.Native.Bridge
import FP.Native.Residuals

/-! Native division for finite operands, a nonzero divisor and a quotient that is zero or at least the
smallest subnormal number. This file is part of EBaMl, not of lean-ieee754 (`README.md`). -/
noncomputable section
namespace FP.Native
open Float.Model
open Float.Model.UnpackedFloat

/-- The shifted dividend of `divCore` holds at least `2 ^ k` times the divisor. -/
private theorem pow_le_quotient (dividend divisor shift k : ℕ) (hdividend : 0 < dividend)
    (hdivisor : 0 < divisor) (hk : divisor.log2 + 1 + k ≤ dividend.log2 + shift) :
    2 ^ k ≤ (dividend <<< shift) / divisor := by
  rw [Nat.le_div_iff_mul_le hdivisor, Nat.shiftLeft_eq]
  have hlt : divisor < 2 ^ (divisor.log2 + 1) := Nat.lt_log2_self
  have hle : 2 ^ dividend.log2 ≤ dividend := Nat.log2_self_le (by omega)
  calc 2 ^ k * divisor ≤ 2 ^ k * 2 ^ (divisor.log2 + 1) := Nat.mul_le_mul_left _ hlt.le
    _ = 2 ^ (divisor.log2 + 1 + k) := by rw [← Nat.pow_add, Nat.add_comm]
    _ ≤ 2 ^ (dividend.log2 + shift) := Nat.pow_le_pow_right (by norm_num) hk
    _ = 2 ^ dividend.log2 * 2 ^ shift := Nat.pow_add _ _ _
    _ ≤ dividend * 2 ^ shift := Nat.mul_le_mul_right _ hle

/-- The exponent of `divCore` is the exponent of the real quotient, or the smallest exponent. -/
theorem div_exponent_le (S : Float.Model.Format) (m₁ m₂ : ℕ) (e₁ e₂ : ℤ) (hm₁ : 0 < m₁)
    (hm₂ : 0 < m₂) :
    let t := min (e₁ - e₂) (S.targetExponent (totalExponent m₁ e₁ - totalExponent m₂ e₂))
    t ≤ S.minExponent ∨ 2 ^ S.mantissaBitsWithoutImplicit ≤ (m₁ <<< (e₁ - e₂ - t).toNat) / m₂ := by
  intro t
  by_cases hmin : t ≤ S.minExponent
  · exact Or.inl hmin
  · right
    apply pow_le_quotient m₁ m₂ _ _ hm₁ hm₂
    have ht : t ≤ totalExponent m₁ e₁ - totalExponent m₂ e₂ - S.mantissaBits := by
      simp only [t, Float.Model.Format.targetExponent] at hmin ⊢
      omega
    unfold totalExponent Float.Model.Format.mantissaBits at ht
    have hshift : ((e₁ - e₂ - t).toNat : ℤ) = e₁ - e₂ - t := Int.toNat_of_nonneg (by omega)
    omega

/-- The exponent of `divCore` meets the hypothesis of the rounding theorems. -/
private theorem div_target_le (S : Float.Model.Format) (q : ℕ) (t : ℤ) (hq : 0 < q)
    (h : t ≤ S.minExponent ∨ 2 ^ S.mantissaBitsWithoutImplicit ≤ q) :
    t ≤ S.targetExponent (totalExponent q t) := by
  unfold Float.Model.Format.targetExponent totalExponent Float.Model.Format.mantissaBits
  rcases h with h | h
  · omega
  · have := (Nat.le_log2 hq.ne').mpr h
    omega

/-- The quotient of two signed values of `unpackedValue`, as the sign of `div` and a positive part. -/
private theorem div_sign_value (s₁ s₂ : Sign) (m₁ m₂ : ℕ) (e₁ e₂ : ℤ) (hm₂ : 0 < m₂) :
    ((s₁.apply (m₁ : ℤ) : ℝ) * (2 : ℝ) ^ e₁) / ((s₂.apply (m₂ : ℤ) : ℝ) * (2 : ℝ) ^ e₂) =
      (match s₁ / s₂ with
        | .positive => (m₁ : ℝ) / m₂ * (2 : ℝ) ^ (e₁ - e₂)
        | .negative => -((m₁ : ℝ) / m₂ * (2 : ℝ) ^ (e₁ - e₂))) := by
  have hpow : (2 : ℝ) ^ (e₁ - e₂) = (2 : ℝ) ^ e₁ / (2 : ℝ) ^ e₂ :=
    zpow_sub₀ (by norm_num) e₁ e₂
  have hm : (m₂ : ℝ) ≠ 0 := by exact_mod_cast hm₂.ne'
  have h2 : (2 : ℝ) ^ e₂ ≠ 0 := by positivity
  cases s₁ <;> cases s₂ <;>
    simp only [Sign.apply, show Sign.negative / Sign.negative = Sign.positive from rfl,
      show Sign.negative / Sign.positive = Sign.negative from rfl,
      show Sign.positive / Sign.negative = Sign.negative from rfl,
      show Sign.positive / Sign.positive = Sign.positive from rfl] <;>
    push_cast <;> rw [hpow] <;> field_simp

/-- Correctness of native unpacked division for canonical finite operands. -/
theorem div_unpacked {S : Float.Model.Format} {F : FP.IEEE.Format}
    (hSF : FormatAgreement S F) (a b : UnpackedFloat) (x y : ℝ)
    (ha : Canonical S a) (hb : Canonical S b)
    (hax : unpackedValue a = some x) (hby : unpackedValue b = some y) (hy : y ≠ 0)
    (hsmall : x = 0 ∨ F.minSubnormal ≤ |x / y|) :
    Canonical S (UnpackedFloat.div S a b) ∧
      unpackedValue (UnpackedFloat.div S a b) = some (F.roundFinite (x / y)) := by
  cases a with
  | infinity s => simp [unpackedValue] at hax
  | notANumber => simp [unpackedValue] at hax
  | zero s =>
    have hx : x = 0 := by simpa [unpackedValue] using hax.symm
    subst x
    cases b with
    | infinity s' => simp [unpackedValue] at hby
    | notANumber => simp [unpackedValue] at hby
    | zero s' => exact absurd (by simpa [unpackedValue] using hby.symm) hy
    | finite s' m e hm => simp [UnpackedFloat.div, Canonical, unpackedValue]
  | finite s₁ m₁ e₁ hm₁ =>
    have hx : x = (s₁.apply (m₁ : ℤ) : ℝ) * (2 : ℝ) ^ e₁ := by
      simpa [unpackedValue] using hax.symm
    cases b with
    | infinity s' => simp [unpackedValue] at hby
    | notANumber => simp [unpackedValue] at hby
    | zero s' => exact absurd (by simpa [unpackedValue] using hby.symm) hy
    | finite s₂ m₂ e₂ hm₂ =>
      have hyv : y = (s₂.apply (m₂ : ℤ) : ℝ) * (2 : ℝ) ^ e₂ := by
        simpa [unpackedValue] using hby.symm
      have hdiv := div_sign_value s₁ s₂ m₁ m₂ e₁ e₂ hm₂
      have hexp := div_exponent_le S m₁ m₂ e₁ e₂ hm₁ hm₂
      set t := min (e₁ - e₂) (S.targetExponent (totalExponent m₁ e₁ - totalExponent m₂ e₂)) with ht
      set shift := (e₁ - e₂ - t).toNat with hshift_def
      have hshift : (shift : ℤ) = e₁ - e₂ - t := Int.toNat_of_nonneg (by omega)
      have hrep := quotient_represents (m₁ <<< shift) m₂ hm₂
      have hm₂R : (0 : ℝ) < m₂ := by exact_mod_cast hm₂
      have hvalue : ((m₁ <<< shift : ℕ) : ℝ) / m₂ * (2 : ℝ) ^ t =
          (m₁ : ℝ) / m₂ * (2 : ℝ) ^ (e₁ - e₂) := by
        rw [Nat.shiftLeft_eq]
        push_cast
        rw [← zpow_natCast, hshift, show e₁ - e₂ = (e₁ - e₂ - t) + t by ring,
          zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
        ring_nf
      have habs : |x / y| = (m₁ : ℝ) / m₂ * (2 : ℝ) ^ (e₁ - e₂) := by
        rw [hx, hyv, hdiv]
        cases s₁ / s₂ <;> simp only [abs_neg] <;> exact abs_of_nonneg (by positivity)
      have hq : 0 < (m₁ <<< shift) / m₂ := by
        rcases hexp with hle | hge
        · have hsub : F.minSubnormal ≤ |x / y| := by
            refine hsmall.resolve_left ?_
            rw [hx]
            have : (s₁.apply (m₁ : ℤ) : ℝ) ≠ 0 := by
              cases s₁ <;> simp [Sign.apply] <;> omega
            positivity
          rw [habs, ← hvalue] at hsub
          have hmin : F.minSubnormal = (2 : ℝ) ^ S.minExponent := by
            rw [FP.IEEE.Format.minSubnormal, hSF.minExponent]
          have hpow : (2 : ℝ) ^ t ≤ (2 : ℝ) ^ S.minExponent :=
            zpow_le_zpow_right₀ (by norm_num) hle
          have hone : (1 : ℝ) ≤ ((m₁ <<< shift : ℕ) : ℝ) / m₂ := by
            by_contra hle'
            have hlt := not_le.mp hle'
            have : ((m₁ <<< shift : ℕ) : ℝ) / m₂ * (2 : ℝ) ^ t < (2 : ℝ) ^ t := by
              have h2 : (0 : ℝ) < (2 : ℝ) ^ t := by positivity
              nlinarith
            linarith
          rw [one_le_div hm₂R] at hone
          exact Nat.div_pos (by exact_mod_cast hone) hm₂
        · exact lt_of_lt_of_le (by positivity) hge
      have he := div_target_le S _ t hq hexp
      simp only [UnpackedFloat.div, divCore]
      refine ⟨roundWithAccuracy_canonical_of_represents hSF _ _ hq t _ _ hrep he, ?_⟩
      rw [roundWithAccuracy_value_of_represents hSF _ _ hq t _ _ hrep he, hx, hyv, hdiv]
      congr 2
      cases s₁ / s₂ <;> simp [hvalue, neg_mul]

/-- Native packed division agrees with the specification when the divisor is not zero, the quotient is zero or
at least the smallest subnormal number, and the quotient is below the nearest-even overflow threshold. -/
theorem div_words {S : Float.Model.Format} {F : FP.IEEE.Format}
    (hSF : FormatAgreement S F) (hmax : F.emax = (S.exponentBias : ℤ))
    (a b : BitVec S.numBits) (x y : ℝ)
    (hax : wordValue S a = some x) (hby : wordValue S b = some y) (hy : y ≠ 0)
    (hsmall : x = 0 ∨ F.minSubnormal ≤ |x / y|) (hr : |x / y| < F.overflowThreshold) :
    wordValue S (pack S (UnpackedFloat.div S (unpack S a) (unpack S b))) = F.round? (x / y) := by
  obtain ⟨hc, hv⟩ := div_unpacked hSF (unpack S a) (unpack S b) x y
    (unpack_canonical S a x hax) (unpack_canonical S b y hby) hax hby hy hsmall
  rw [pack_value hSF hmax _ _ hc hv (F.roundFinite_representable hr)]
  simp [FP.IEEE.Format.round?, hr]

theorem float_div_equiv (a b : Float) (x y : ℝ)
    (ha : floatValue a = some x) (hb : floatValue b = some y) (hy : y ≠ 0)
    (hsmall : x = 0 ∨ FP.IEEE.binary64.minSubnormal ≤ |x / y|)
    (hr : |x / y| < FP.IEEE.binary64.overflowThreshold) :
    floatValue (a / b) = FP.IEEE.binary64.round? (x / y) := by
  exact div_words binary64_agreement (by norm_num [FP.IEEE.binary64,
    Float.Model.Format.binary64, Float.Model.Format.exponentBias])
    a.toBits.toBitVec b.toBits.toBitVec x y ha hb hy hsmall hr

end FP.Native
