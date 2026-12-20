import FP.Native.Bridge
import FP.Native.Residuals

/-! Native division for finite operands and a nonzero divisor. This file is part of EBaMl, not of lean-ieee754
(`README.md`).

A nonzero quotient below the smallest subnormal number makes the integer quotient of `divCore` zero. Then the shifted
dividend is the remainder, and `accuracyOfFraction` sets the round bit and the sticky bit from it: the extended
mantissa is `0` with the bits of the fraction. `roundWithAccuracy` shifts it to `minExponent`, and each shift turns
the round bit into a sticky bit. So the rounded mantissa is `roundEven` of the quotient over the smallest subnormal
number, `0` or `1`, which is the nearest-even rounding (`roundWithAccuracy_zero_eq`). -/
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

/-- Below the smallest normal number, the quantum is the smallest subnormal number. -/
private theorem quantum_of_abs_lt_minNormal (F : FP.IEEE.Format) {v : ℝ} (hv0 : v ≠ 0)
    (hv : |v| < F.minNormal) : F.quantum v = F.minSubnormal := by
  have hlog : Int.log 2 |v| < F.emin :=
    (Int.lt_zpow_iff_log_lt (by norm_num) (abs_pos.mpr hv0)).mp (by exact_mod_cast hv)
  unfold FP.IEEE.Format.quantum FP.IEEE.Format.quantumExponent FP.IEEE.Format.minSubnormal
  rw [max_eq_left hlog.le]

/-- Below the smallest normal number, `roundFinite` rounds to a multiple of the smallest subnormal number. -/
theorem roundFinite_of_abs_lt_minNormal (F : FP.IEEE.Format) {v : ℝ} (hv : |v| < F.minNormal) :
    F.roundFinite v = (FP.IEEE.roundEven (v / F.minSubnormal) : ℝ) * F.minSubnormal := by
  by_cases hv0 : v = 0
  · simp [hv0]
  · unfold FP.IEEE.Format.roundFinite
    rw [quantum_of_abs_lt_minNormal F hv0 hv]

/-- The smallest subnormal number is positive and at most the smallest normal number. -/
private theorem minSubnormal_pos_le (F : FP.IEEE.Format) : 0 < F.minSubnormal ∧ F.minSubnormal ≤ F.minNormal :=
  ⟨by unfold FP.IEEE.Format.minSubnormal; positivity, by
    unfold FP.IEEE.Format.minSubnormal FP.IEEE.Format.minNormal
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)⟩

/-- Rounding to the nearest even integer of a number below one in size gives zero up to one half in size, and the
sign of the number above it. At one half, the even integer zero wins. -/
private theorem roundEven_of_abs_lt_one {w : ℝ} (hw : |w| < 1) :
    FP.IEEE.roundEven w = if |w| ≤ 1 / 2 then 0 else if 0 < w then 1 else -1 := by
  obtain ⟨hlo, hhi⟩ := abs_lt.mp hw
  unfold FP.IEEE.roundEven
  by_cases hnn : 0 ≤ w
  · have hf : ⌊w⌋ = 0 := Int.floor_eq_iff.mpr ⟨by simpa using hnn, by simpa using hhi⟩
    rw [abs_of_nonneg hnn]
    simp only [hf, Int.cast_zero, sub_zero]
    split_ifs <;> first | rfl | linarith
  · have hneg : w < 0 := not_le.mp hnn
    have hf : ⌊w⌋ = -1 := Int.floor_eq_iff.mpr ⟨by push_cast; linarith, by push_cast; linarith⟩
    rw [abs_of_neg hneg]
    simp only [hf, Int.cast_neg, Int.cast_one, sub_neg_eq_add]
    split_ifs <;> first | rfl | linarith

/-- A nonzero number below the smallest subnormal number in size rounds to zero up to half of the smallest subnormal
number, and to the smallest subnormal number with its sign above it. At exactly half, ties to even give zero. -/
theorem roundFinite_of_abs_lt_minSubnormal (F : FP.IEEE.Format) {v : ℝ} (hv : |v| < F.minSubnormal) :
    F.roundFinite v =
      if |v| ≤ F.minSubnormal / 2 then 0 else if 0 < v then F.minSubnormal else -F.minSubnormal := by
  obtain ⟨hpos, hle⟩ := minSubnormal_pos_le F
  rw [roundFinite_of_abs_lt_minNormal F (hv.trans_le hle)]
  have hw : |v / F.minSubnormal| < 1 := by
    rw [abs_div, abs_of_pos hpos, div_lt_one hpos]
    exact hv
  have hhalf : |v / F.minSubnormal| ≤ 1 / 2 ↔ |v| ≤ F.minSubnormal / 2 := by
    rw [abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
    constructor <;> intro h <;> linarith
  have hsign : 0 < v / F.minSubnormal ↔ 0 < v := div_pos_iff_of_pos_right hpos
  rw [roundEven_of_abs_lt_one hw]
  simp only [hhalf, hsign]
  split_ifs <;> simp

/-- At an exponent of at most `minExponent`, the rounding of a zero mantissa keeps one bit at most: the rounded value
of the remainder, `0` or `1`, at the exponent `minExponent`. -/
private theorem roundWithAccuracy_zero_eq {S : Float.Model.Format} (s : Sign) (e : ℤ) (he : e ≤ S.minExponent)
    (accuracy : Accuracy) (x : ℝ) (hx : Represents (ExtendedMantissa.ofMantissaAndAccuracy 0 accuracy) x) :
    ∃ r : ℕ, r ≤ 1 ∧ (r : ℤ) = FP.IEEE.roundEven (x * (2 : ℝ) ^ e / (2 : ℝ) ^ S.minExponent) ∧
      roundWithAccuracy S s 0 e accuracy =
        if h : r = 0 then .zero s else .finite s r S.minExponent (Nat.pos_of_ne_zero h) := by
  have hbits := S.hm
  have htarget : S.targetExponent (totalExponent 0 e) = S.minExponent := by
    unfold Float.Model.Format.targetExponent totalExponent Float.Model.Format.mantissaBits
    simp only [Nat.log2_zero, Nat.cast_zero, zero_add]
    omega
  let first := shiftToTargetExponent S 0 e accuracy
  have hfirst : first = shiftToExponent 0 e accuracy S.minExponent := by
    simp only [first, shiftToTargetExponent, htarget]
  have hfe : first.2 = S.minExponent := by
    rw [hfirst]
    exact shiftToExponent_exponent_of_accuracy 0 e S.minExponent accuracy he
  have hround : (first.1.roundedMantissa : ℤ) =
      FP.IEEE.roundEven (x * (2 : ℝ) ^ e / (2 : ℝ) ^ S.minExponent) := by
    rw [hfirst]
    exact shiftToExponent_round_of_represents 0 e S.minExponent accuracy x hx he
  set r := first.1.roundedMantissa with hr_def
  have hx0 : (0 : ℝ) ≤ x := by simpa using hx.mantissa_le
  have hx1 : x < 1 := by
    have hf : ⌊x⌋ = 0 := by simpa using hx.floor
    have := Int.lt_floor_add_one x
    rw [hf] at this
    simpa using this
  have hscale : (2 : ℝ) ^ e / (2 : ℝ) ^ S.minExponent ≤ 1 := by
    rw [div_le_one (by positivity)]
    exact zpow_le_zpow_right₀ (by norm_num) he
  have hw0 : 0 ≤ x * (2 : ℝ) ^ e / (2 : ℝ) ^ S.minExponent := by positivity
  have hw1 : x * (2 : ℝ) ^ e / (2 : ℝ) ^ S.minExponent < 1 := by
    rw [mul_div_assoc]
    calc x * ((2 : ℝ) ^ e / (2 : ℝ) ^ S.minExponent) ≤ x * 1 := mul_le_mul_of_nonneg_left hscale hx0
      _ < 1 := by linarith
  have hr1 : r ≤ 1 := by
    have herr := FP.IEEE.roundEven_error (x * (2 : ℝ) ^ e / (2 : ℝ) ^ S.minExponent)
    rw [← hround] at herr
    have hup := (abs_le.mp herr).2
    have hrR : (r : ℝ) < 2 := by push_cast at hup; linarith
    exact Nat.lt_succ_iff.mp (by exact_mod_cast hrR)
  have hlog : r.log2 = 0 := by interval_cases r <;> rfl
  have hfinal : shiftToTargetExponent S r first.2 .exact = (⟨r, false, false⟩, S.minExponent) := by
    have htarget' : S.targetExponent (totalExponent r S.minExponent) = S.minExponent := by
      unfold Float.Model.Format.targetExponent totalExponent Float.Model.Format.mantissaBits
      rw [hlog]
      omega
    rw [hfe]
    simp only [shiftToTargetExponent, htarget', shiftToExponent, sub_self, Int.toNat_zero, Nat.cast_zero, add_zero]
    rfl
  refine ⟨r, hr1, hround, ?_⟩
  unfold roundWithAccuracy
  change (if h : (shiftToTargetExponent S r first.2 .exact).1.mantissa = 0 then UnpackedFloat.zero s
    else .finite s (shiftToTargetExponent S r first.2 .exact).1.mantissa
      (shiftToTargetExponent S r first.2 .exact).2 (Nat.pos_of_ne_zero h)) = _
  simp only [hfinal]

/-- The rounding of a zero mantissa at an exponent of at most `minExponent` is canonical and rounds the represented
value to the nearest number, as `roundWithAccuracy_value_of_represents` does for a positive mantissa. -/
private theorem roundWithAccuracy_zero_of_represents {S : Float.Model.Format} {F : FP.IEEE.Format}
    (hSF : FormatAgreement S F) (s : Sign) (e : ℤ) (he : e ≤ S.minExponent) (accuracy : Accuracy) (x : ℝ)
    (hx : Represents (ExtendedMantissa.ofMantissaAndAccuracy 0 accuracy) x) :
    Canonical S (roundWithAccuracy S s 0 e accuracy) ∧
      unpackedValue (roundWithAccuracy S s 0 e accuracy) =
        some (F.roundFinite ((match s with | .positive => x | .negative => -x) * (2 : ℝ) ^ e)) := by
  obtain ⟨r, hr1, hround, heq⟩ := roundWithAccuracy_zero_eq s e he accuracy x hx
  have hmin : F.minSubnormal = (2 : ℝ) ^ S.minExponent := by
    rw [FP.IEEE.Format.minSubnormal, hSF.minExponent]
  have hx0 : (0 : ℝ) ≤ x := by simpa using hx.mantissa_le
  have hx1 : x < 1 := by
    have hf : ⌊x⌋ = 0 := by simpa using hx.floor
    have := Int.lt_floor_add_one x
    rw [hf] at this
    simpa using this
  have hbelow : |x * (2 : ℝ) ^ e| < F.minNormal := by
    rw [abs_of_nonneg (by positivity)]
    calc x * (2 : ℝ) ^ e < 1 * (2 : ℝ) ^ S.minExponent := by
          exact mul_lt_mul hx1 (zpow_le_zpow_right₀ (by norm_num) he) (by positivity) zero_le_one
      _ = F.minSubnormal := by rw [one_mul, hmin]
      _ ≤ F.minNormal := (minSubnormal_pos_le F).2
  have hvalue : F.roundFinite (x * (2 : ℝ) ^ e) = (r : ℝ) * (2 : ℝ) ^ S.minExponent := by
    rw [roundFinite_of_abs_lt_minNormal F hbelow, hmin, ← hround]
    push_cast
    rfl
  have hbits : r < 2 ^ S.mantissaBits := lt_of_le_of_lt hr1 (Nat.one_lt_two_pow (by
    unfold Float.Model.Format.mantissaBits; omega))
  rw [heq]
  split_ifs with hr0
  · refine ⟨trivial, ?_⟩
    rw [hr0] at hvalue
    cases s <;> simp [unpackedValue, neg_mul, hvalue]
  · refine ⟨⟨hbits, le_rfl, Or.inr rfl⟩, ?_⟩
    cases s <;> simp [unpackedValue, Sign.apply, neg_mul, hvalue]

/-- The rounding of the quotient of `divCore` is canonical and rounds the represented value to the nearest number,
for a positive integer quotient and for a zero integer quotient alike. -/
private theorem round_quotient {S : Float.Model.Format} {F : FP.IEEE.Format} (hSF : FormatAgreement S F) (s : Sign)
    (q : ℕ) (t : ℤ) (accuracy : Accuracy) (x : ℝ)
    (hx : Represents (ExtendedMantissa.ofMantissaAndAccuracy q accuracy) x)
    (h : t ≤ S.minExponent ∨ 2 ^ S.mantissaBitsWithoutImplicit ≤ q) :
    Canonical S (roundWithAccuracy S s q t accuracy) ∧
      unpackedValue (roundWithAccuracy S s q t accuracy) =
        some (F.roundFinite ((match s with | .positive => x | .negative => -x) * (2 : ℝ) ^ t)) := by
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · have ht : t ≤ S.minExponent := h.resolve_right (by simp)
    exact roundWithAccuracy_zero_of_represents hSF s t ht accuracy x hx
  · have he := div_target_le S q t hq h
    exact ⟨roundWithAccuracy_canonical_of_represents hSF s q hq t accuracy x hx he,
      roundWithAccuracy_value_of_represents hSF s q hq t accuracy x hx he⟩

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
    (hax : unpackedValue a = some x) (hby : unpackedValue b = some y) (hy : y ≠ 0) :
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
      have hvalue : ((m₁ <<< shift : ℕ) : ℝ) / m₂ * (2 : ℝ) ^ t =
          (m₁ : ℝ) / m₂ * (2 : ℝ) ^ (e₁ - e₂) := by
        rw [Nat.shiftLeft_eq]
        push_cast
        rw [← zpow_natCast, hshift, show e₁ - e₂ = (e₁ - e₂ - t) + t by ring,
          zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
        ring_nf
      simp only [UnpackedFloat.div, divCore]
      obtain ⟨hc, hv⟩ := round_quotient hSF (s₁ / s₂) _ t _ _ hrep hexp
      refine ⟨hc, ?_⟩
      rw [hv, hx, hyv, hdiv]
      congr 2
      cases s₁ / s₂ <;> simp [hvalue, neg_mul]

/-- Native packed division agrees with the specification when the divisor is not zero and the quotient is below the
nearest-even overflow threshold. -/
theorem div_words {S : Float.Model.Format} {F : FP.IEEE.Format}
    (hSF : FormatAgreement S F) (hmax : F.emax = (S.exponentBias : ℤ))
    (a b : BitVec S.numBits) (x y : ℝ)
    (hax : wordValue S a = some x) (hby : wordValue S b = some y) (hy : y ≠ 0)
    (hr : |x / y| < F.overflowThreshold) :
    wordValue S (pack S (UnpackedFloat.div S (unpack S a) (unpack S b))) = F.round? (x / y) := by
  obtain ⟨hc, hv⟩ := div_unpacked hSF (unpack S a) (unpack S b) x y
    (unpack_canonical S a x hax) (unpack_canonical S b y hby) hax hby hy
  rw [pack_value hSF hmax _ _ hc hv (F.roundFinite_representable hr)]
  simp [FP.IEEE.Format.round?, hr]

/-- The division of Lean's `Float` rounds the exact quotient to the nearest binary64 number, ties to even, when the
divisor is not zero and the quotient is below the overflow threshold. -/
theorem float_div_equiv (a b : Float) (x y : ℝ)
    (ha : floatValue a = some x) (hb : floatValue b = some y) (hy : y ≠ 0)
    (hr : |x / y| < FP.IEEE.binary64.overflowThreshold) :
    floatValue (a / b) = FP.IEEE.binary64.round? (x / y) := by
  exact div_words binary64_agreement (by norm_num [FP.IEEE.binary64,
    Float.Model.Format.binary64, Float.Model.Format.exponentBias])
    a.toBits.toBitVec b.toBits.toBitVec x y ha hb hy hr

/-- The division of Lean's `Float` for a quotient below the smallest subnormal number in size: the result is zero up to
half of the smallest subnormal number, and the smallest subnormal number with the sign of the quotient above it. At
exactly half, ties to even give zero. -/
theorem float_div_tiny (a b : Float) (x y : ℝ)
    (ha : floatValue a = some x) (hb : floatValue b = some y) (hy : y ≠ 0)
    (htiny : |x / y| < FP.IEEE.binary64.minSubnormal) :
    floatValue (a / b) = some (if |x / y| ≤ FP.IEEE.binary64.minSubnormal / 2 then 0
      else if 0 < x / y then FP.IEEE.binary64.minSubnormal else -FP.IEEE.binary64.minSubnormal) := by
  have hsubnormal : FP.IEEE.binary64.minSubnormal ≤ 1 := by
    unfold FP.IEEE.Format.minSubnormal
    exact zpow_le_one_of_nonpos₀ (by norm_num) (by norm_num [FP.IEEE.binary64])
  have hthreshold : 1 < FP.IEEE.binary64.overflowThreshold := by
    unfold FP.IEEE.Format.overflowThreshold
    exact one_lt_mul_of_lt_of_le (by norm_num [FP.IEEE.binary64])
      (one_le_zpow₀ (by norm_num) (by norm_num [FP.IEEE.binary64]))
  have hover : |x / y| < FP.IEEE.binary64.overflowThreshold := by linarith
  rw [float_div_equiv a b x y ha hb hy hover, ← roundFinite_of_abs_lt_minSubnormal _ htiny]
  simp only [FP.IEEE.Format.round?, hover, ite_true]

end FP.Native
