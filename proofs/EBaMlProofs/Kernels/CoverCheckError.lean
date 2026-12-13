import Mathlib
import EBaMlProofs.Kernels.CoverCheck
import EBaMlProofs.LocalExplanations.FloatSearch
import EBaMlProofs.LocalExplanations.RoundedOrder

/-!
# The certificate of the Rust kernel K7

`rust_cover_check_certified` says that a certified check of the Rust function `cover_check` gives the exact answer.
Let the inputs at `Float` agree with inputs at `Rounded`, and let the largest size of the rounded run be at most
`2 ^ 1000`. If the Rust function returns `certified`, then it returns `sufficient` exactly when the exact sum of each
margin, the worst case plus the gains of the picks over `ℝ`, is above zero.

The proof has three parts.

* One margin at `Rounded` (`fold_error`): each partial sum is one rounding of the partial sum before it plus a gain,
  so the total is within `k` error units of the exact sum, where `k` is the number of picks and a unit is
  `errorUnit L` of the largest size `L` of the run.
* The run at `Float` agrees with the run at `Rounded` (`agrees_fold`, `agrees_totals`), so the two tests take the same
  values (`agrees_check`).
* A total that is clear of zero by the tolerance has the sign of its exact sum (`sign_of_clear`). The tolerance covers
  `k + 2` units by `RoundedOrder.tolerance_ge`.
-/

open EBaMlKernels.ThresholdSearch EBaMlKernels.CoverCheck
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedRun.Rounded
open EBaMlProofs.LocalExplanations.FloatLowest
open EBaMlProofs.LocalExplanations.FloatSearch
open EBaMlProofs.LocalExplanations FP.Native
open Aeneas Aeneas.Std Result ebaml_kernels
open EBaMlProofs.Kernels.CoverCheck (Fits cover_check_spec)

namespace EBaMlProofs.Kernels.CoverCheckError

noncomputable section

/-! ## One margin at `Rounded` -/

/-- The gains of the picks for one margin, as real numbers. -/
def terms (gains : List Rounded) (marginCount margin : Nat) (choices : List Nat) : List ℝ :=
  choices.map fun choice => (gains[choice * marginCount + margin]!).val

/-- The largest size never shrinks along the picks of a margin. -/
theorem fold_largest_ge (gains : List Rounded) (marginCount margin : Nat) (choices : List Nat)
    (state : Total Rounded) :
    state.largest.val ≤ (choices.foldl (addStep zero gains marginCount margin) state).largest.val := by
  induction choices generalizing state with
  | nil => exact le_rfl
  | cons choice rest ih =>
    rw [List.foldl_cons]
    exact (le_widen _ _).trans (ih (addStep zero gains marginCount margin state choice))

/-- The error of one margin at `Rounded`. Let the largest size of the run be at most `L ≤ 2 ^ 1000`, let the total
of the state be a binary64 number within `error` of `exact`, and let each gain be a binary64 number. Then the total of
the margin is a binary64 number at most `L` in size, and it is within `error + k · errorUnit L` of `exact` plus the
gains, where `k` is the number of picks. -/
theorem fold_error (gains : List Rounded) (marginCount margin : Nat) (choices : List Nat) (state : Total Rounded)
    {exact error largest : ℝ}
    (hfinal : (choices.foldl (addStep zero gains marginCount margin) state).largest.val ≤ largest)
    (hlargest : largest ≤ 2 ^ 1000) (hstate : Fixed state.total) (hstate_le : |state.total.val| ≤ largest)
    (hclose : |state.total.val - exact| ≤ error)
    (hgains : ∀ choice ∈ choices, Fixed gains[choice * marginCount + margin]!) :
    let total := (choices.foldl (addStep zero gains marginCount margin) state).total
    Fixed total ∧ |total.val| ≤ largest ∧
      |total.val - (exact + (terms gains marginCount margin choices).sum)| ≤
        error + choices.length * errorUnit largest := by
  induction choices generalizing state exact error with
  | nil => simpa [terms] using ⟨hstate, hstate_le, hclose⟩
  | cons choice rest ih =>
    simp only [List.foldl_cons] at hfinal ⊢
    set gain := gains[choice * marginCount + margin]!
    set next : Total Rounded := addStep zero gains marginCount margin state choice
    have hnext_le : (magnitude zero (mk (RoundedRun.round (state.total.val + gain.val)))).val ≤ largest := by
      have hwiden := magnitude_le_widen state.largest (state.total + gain)
      have hmono := fold_largest_ge gains marginCount margin rest next
      exact hwiden.trans (hmono.trans hfinal)
    obtain ⟨hfixed, hbound⟩ := bounded_of_magnitude_le hnext_le hlargest
    have hround := round_error_of_le hbound
    have hstep := ih next hfinal hfixed hbound (exact := exact + gain.val)
      (error := error + errorUnit largest) (by
        simp only [next, addStep, val_add]
        have := abs_sub_le (RoundedRun.round (state.total.val + gain.val)) (state.total.val + gain.val)
            (exact + gain.val)
        have hsame : |state.total.val + gain.val - (exact + gain.val)| = |state.total.val - exact| := by ring_nf
        unfold errorUnit
        linarith)
      (fun other hother => hgains other (List.mem_cons_of_mem _ hother))
    obtain ⟨hfixed', hbound', hclose'⟩ := hstep
    refine ⟨hfixed', hbound', ?_⟩
    have hsum : exact + (terms gains marginCount margin (choice :: rest)).sum =
        exact + gain.val + (terms gains marginCount margin rest).sum := by
      simp only [terms, List.map_cons, List.sum_cons, gain]
      ring
    rw [hsum]
    simp only [List.length_cons, Nat.cast_add, Nat.cast_one]
    linarith

/-! ## The run at `Float` agrees with the run at `Rounded` -/

/-- One state of a margin at `Float` agrees with one state at `Rounded`. -/
structure TotalAgrees (floatState : Total Float) (state : Total Rounded) : Prop where
  total : Agrees floatState.total state.total
  largest : Agrees floatState.largest state.largest

/-- The picks of one margin keep the two runs in agreement, if the rounded run stays at most `2 ^ 1000` in size. -/
theorem agrees_fold (floatGains : List Float) (gains : List Rounded) (marginCount margin : Nat) (choices : List Nat)
    (floatState : Total Float) (state : Total Rounded) (hstate : TotalAgrees floatState state)
    (hgains : ∀ choice ∈ choices,
        Agrees floatGains[choice * marginCount + margin]! gains[choice * marginCount + margin]!)
    (hfinal : (choices.foldl (addStep zero gains marginCount margin) state).largest.val ≤ 2 ^ 1000) :
    TotalAgrees (choices.foldl (addStep FeatureValues.zero floatGains marginCount margin) floatState)
      (choices.foldl (addStep zero gains marginCount margin) state) := by
  induction choices generalizing floatState state with
  | nil => exact hstate
  | cons choice rest ih =>
    simp only [List.foldl_cons] at hfinal ⊢
    apply ih _ _ _ (fun other hother => hgains other (List.mem_cons_of_mem _ hother)) hfinal
    have hgain := hgains choice List.mem_cons_self
    have hnext_le : (magnitude zero (mk (RoundedRun.round (state.total.val +
        (gains[choice * marginCount + margin]!).val)))).val ≤
        2 ^ 1000 :=
      (magnitude_le_widen state.largest _).trans
        ((fold_largest_ge gains marginCount margin rest _).trans hfinal)
    have hbound := (bounded_of_magnitude_le hnext_le le_rfl).2
    have htotal := agrees_add hstate.total hgain (abs_lt_overflow_of_round hbound)
    exact ⟨htotal, agrees_widen hstate.largest htotal⟩

/-! ## All margins at `Rounded` -/

/-- The exact sum of the margin `margin`: its worst case plus the gains of the picks, over `ℝ`. -/
def exactSum (worst gains : List Rounded) (marginCount : Nat) (choices : List Nat) (margin : Nat) : ℝ :=
  (worst[margin]!).val + (terms gains marginCount margin choices).sum

/-- A total of the margin `margin` is a binary64 number at most `largest` in size, and it is within
`k · errorUnit largest` of the exact sum, where `k` is the number of picks. -/
def Close (worst gains : List Rounded) (marginCount : Nat) (choices : List Nat) (largest : ℝ) (total : Rounded)
    (margin : Nat) : Prop :=
  Fixed total ∧ |total.val| ≤ largest ∧
    |total.val - exactSum worst gains marginCount choices margin| ≤ choices.length * errorUnit largest

theorem totals_largest_ge (worst gains : List Rounded) (marginCount : Nat) (choices margins : List Nat)
    (state : Totals Rounded) :
    state.largest.val ≤ (margins.foldl (totalsStep zero worst gains marginCount choices) state).largest.val := by
  induction margins generalizing state with
  | nil => exact le_rfl
  | cons margin rest ih =>
    rw [List.foldl_cons]
    exact ((le_widen state.largest worst[margin]!).trans (fold_largest_ge gains marginCount margin choices
      (⟨worst[margin]!, widen zero state.largest worst[margin]!⟩ : Total Rounded))).trans
      (ih (totalsStep zero worst gains marginCount choices state margin))

/-- Each total of the run is close to its exact sum, if the largest size of the run is at most `largest`. -/
theorem totals_close (worst gains : List Rounded) (marginCount : Nat) (choices margins : List Nat)
    (state : Totals Rounded) (done : List Nat) {largest : ℝ}
    (hstate : List.Forall₂ (Close worst gains marginCount choices largest) state.margins done)
    (hfinal : (margins.foldl (totalsStep zero worst gains marginCount choices) state).largest.val ≤ largest)
    (hlargest : largest ≤ 2 ^ 1000) (hworst : ∀ margin ∈ margins, Fixed worst[margin]!)
    (hgains : ∀ margin ∈ margins, ∀ choice ∈ choices, Fixed gains[choice * marginCount + margin]!) :
    List.Forall₂ (Close worst gains marginCount choices largest)
      (margins.foldl (totalsStep zero worst gains marginCount choices) state).margins (done ++ margins) := by
  induction margins generalizing state done with
  | nil => simpa using hstate
  | cons margin rest ih =>
    rw [List.foldl_cons] at hfinal ⊢
    rw [show done ++ margin :: rest = (done ++ [margin]) ++ rest by simp]
    refine ih _ _ ?_ hfinal (fun other hother => hworst other (List.mem_cons_of_mem _ hother))
      (fun other hother => hgains other (List.mem_cons_of_mem _ hother))
    set first : Total Rounded := ⟨worst[margin]!, widen zero state.largest worst[margin]!⟩
    have hmargin_final : (marginTotal zero worst gains marginCount choices margin state.largest).largest.val ≤
        largest := (totals_largest_ge worst gains marginCount choices rest _).trans hfinal
    have hfirst_fixed := hworst margin List.mem_cons_self
    have hfirst_le : |first.total.val| ≤ largest := by
      rw [← magnitude_val hfirst_fixed]
      exact (magnitude_le_widen _ _).trans ((fold_largest_ge gains marginCount margin choices first).trans
        hmargin_final)
    obtain ⟨hfixed, hbound, hclose⟩ := fold_error gains marginCount margin choices first (exact := first.total.val)
      (error := 0) hmargin_final hlargest hfirst_fixed hfirst_le (by simp)
      (hgains margin List.mem_cons_self)
    refine List.rel_append hstate (List.Forall₂.cons ⟨hfixed, hbound, ?_⟩ List.Forall₂.nil)
    simpa [exactSum, marginTotal, first] using hclose

/-- A total that is clear of zero by `k` error units has the sign of its exact sum. -/
theorem sign_of_clear {worst gains : List Rounded} {marginCount : Nat} {choices : List Nat} {largest : ℝ}
    {total tolerance : Rounded} {margin : Nat} (hclose : Close worst gains marginCount choices largest total margin)
    (hunits : choices.length * errorUnit largest ≤ tolerance.val)
    (hclear : (!decide (magnitude zero total ≤ tolerance)) = true) :
    (!decide (total ≤ zero)) = true ↔ 0 < exactSum worst gains marginCount choices margin := by
  obtain ⟨hfixed, _, herror⟩ := hclose
  simp only [Bool.not_eq_true', decide_eq_false_iff_not, le_iff, magnitude_val hfixed, not_le] at hclear ⊢
  have hzero : (zero : Rounded).val = 0 := rfl
  rw [hzero]
  have hgap := herror.trans_lt (hunits.trans_lt hclear)
  rw [abs_sub_lt_iff] at hgap
  constructor
  · intro hpositive
    rw [abs_of_pos hpositive] at hgap
    linarith [hgap.1]
  · intro hpositive
    rcases le_or_gt 0 total.val with hsign | hsign
    · rcases hsign.lt_or_eq with hsign | hsign
      · exact hsign
      · rw [← hsign, abs_zero] at hclear
        exact absurd hclear (not_lt.mpr (le_trans (mul_nonneg (Nat.cast_nonneg _)
          (errorUnit_nonneg (le_trans (abs_nonneg _) ‹|total.val| ≤ largest›))) hunits))
    · rw [abs_of_neg hsign] at hgap
      linarith [hgap.2]

/-- `all` over two related lists, when the test of each pair has the same answer. -/
theorem all_iff_of_forall₂ {item : Type} {related : item → Nat → Prop} {test : item → Bool} {holds : Nat → Prop} :
    ∀ {items : List item} {margins : List Nat}, List.Forall₂ related items margins →
      (∀ entry ∈ items, ∀ margin, related entry margin → (test entry = true ↔ holds margin)) →
      (items.all test = true ↔ ∀ margin ∈ margins, holds margin)
  | _, _, .nil, _ => by simp
  | _, _, .cons hfirst hrest, hsame => by
    simp only [List.all_cons, Bool.and_eq_true, List.mem_cons, forall_eq_or_imp]
    rw [hsame _ List.mem_cons_self _ hfirst,
      all_iff_of_forall₂ hrest fun entry hentry margin hm => hsame entry (List.mem_cons_of_mem _ hentry) margin hm]

/-- The certificate at `Rounded`. Let each input be a binary64 number, let the slack and the floor cover `k + 2`
error units, and let the largest size of the run be at most `2 ^ 1000`. If the check is certified, then it is
sufficient exactly when each exact sum is above zero. -/
theorem rounded_certified (worst gains : List Rounded) (marginCount : Nat) (choices : List Nat)
    (slack floor : Rounded) (hworst : ∀ margin < marginCount, Fixed worst[margin]!)
    (hgains : ∀ margin < marginCount, ∀ choice ∈ choices, Fixed gains[choice * marginCount + margin]!)
    (hslack : 4 * (choices.length + 2) * binary64.unitRoundoff ≤ slack.val)
    (hfloor : 2 * (choices.length + 2) * binary64.minSubnormal ≤ floor.val)
    (hlargest : (coverCheck zero worst gains marginCount choices slack floor).largest.val ≤ 2 ^ 1000)
    (hcertified : (coverCheck zero worst gains marginCount choices slack floor).certified = true) :
    (coverCheck zero worst gains marginCount choices slack floor).sufficient = true ↔
      ∀ margin < marginCount, 0 < exactSum worst gains marginCount choices margin := by
  simp only [coverCheck] at hlargest hcertified ⊢
  set run := totals zero worst gains marginCount choices
  have hclose := totals_close worst gains marginCount choices (List.range marginCount) ⟨[], zero⟩ []
    List.Forall₂.nil le_rfl hlargest (fun margin hmargin => hworst margin (List.mem_range.mp hmargin))
    (fun margin hmargin => hgains margin (List.mem_range.mp hmargin))
  simp only [List.nil_append] at hclose
  change List.Forall₂ (Close worst gains marginCount choices run.largest.val) run.margins (List.range marginCount)
    at hclose
  have hnonneg : 0 ≤ run.largest.val :=
    totals_largest_ge worst gains marginCount choices (List.range marginCount) ⟨[], zero⟩
  have hunits : (choices.length : ℝ) * errorUnit run.largest.val ≤ (slack * run.largest + floor).val := by
    have hlength : (0 : ℝ) ≤ choices.length := Nat.cast_nonneg _
    have hge := RoundedOrder.tolerance_ge (count := choices.length + 2) (by linarith) hnonneg hslack hfloor
    have hunit := errorUnit_nonneg hnonneg
    simp only [val_add, val_mul]
    nlinarith
  have hclear := List.all_eq_true.mp hcertified
  rw [all_iff_of_forall₂ hclose fun entry hentry margin hm => sign_of_clear hm hunits (hclear entry hentry)]
  simp only [List.mem_range]

/-! ## The check at `Float` agrees with the check at `Rounded` -/

/-- The totals of the margins so far at `Float` agree with the totals at `Rounded`. -/
structure TotalsAgrees (floatState : Totals Float) (state : Totals Rounded) : Prop where
  margins : List.Forall₂ Agrees floatState.margins state.margins
  largest : Agrees floatState.largest state.largest

/-- The margins keep the two runs in agreement, if the rounded run stays at most `2 ^ 1000` in size. -/
theorem agrees_totals (floatWorst floatGains : List Float) (worst gains : List Rounded) (marginCount : Nat)
    (choices margins : List Nat) (floatState : Totals Float) (state : Totals Rounded)
    (hstate : TotalsAgrees floatState state) (hworst : ∀ margin ∈ margins, Agrees floatWorst[margin]! worst[margin]!)
    (hgains : ∀ margin ∈ margins, ∀ choice ∈ choices,
      Agrees floatGains[choice * marginCount + margin]! gains[choice * marginCount + margin]!)
    (hfinal : (margins.foldl (totalsStep zero worst gains marginCount choices) state).largest.val ≤ 2 ^ 1000) :
    TotalsAgrees (margins.foldl (totalsStep FeatureValues.zero floatWorst floatGains marginCount choices) floatState)
      (margins.foldl (totalsStep zero worst gains marginCount choices) state) := by
  induction margins generalizing floatState state with
  | nil => exact hstate
  | cons margin rest ih =>
    rw [List.foldl_cons, List.foldl_cons] at *
    refine ih _ _ ?_ (fun other hother => hworst other (List.mem_cons_of_mem _ hother))
      (fun other hother => hgains other (List.mem_cons_of_mem _ hother)) hfinal
    have hmargin_final : (marginTotal zero worst gains marginCount choices margin state.largest).largest.val ≤
        2 ^ 1000 := (totals_largest_ge worst gains marginCount choices rest _).trans hfinal
    have hfirst_agrees := hworst margin List.mem_cons_self
    have hfirst : TotalAgrees ⟨floatWorst[margin]!, widen floatZero floatState.largest floatWorst[margin]!⟩
        ⟨worst[margin]!, widen zero state.largest worst[margin]!⟩ :=
      ⟨hfirst_agrees, agrees_widen hstate.largest hfirst_agrees⟩
    have hrun := agrees_fold floatGains gains marginCount margin choices _ _ hfirst (hgains margin List.mem_cons_self)
      hmargin_final
    exact ⟨List.rel_append hstate.margins (List.Forall₂.cons hrun.total List.Forall₂.nil), hrun.largest⟩

set_option exponentiation.threshold 1024 in -- the arithmetic tactics evaluate the overflow bound 2 ^ 1000
/-- The tolerance `slack * largest + floor` at `Float` agrees with the tolerance at `Rounded`, if the slack and the
floor are in `[0, 1]` and the largest size is at most `2 ^ 1000`. -/
theorem agrees_cover_tolerance {floatSlack floatFloor floatLargest : Float} {slack floor largest : Rounded}
    (hslack : Agrees floatSlack slack) (hfloor : Agrees floatFloor floor) (hlargest : Agrees floatLargest largest)
    (hslack_nonneg : 0 ≤ slack.val) (hslack_le : slack.val ≤ 1) (hfloor_nonneg : 0 ≤ floor.val)
    (hfloor_le : floor.val ≤ 1) (hlargest_nonneg : 0 ≤ largest.val) (hlargest_le : largest.val ≤ 2 ^ 1000) :
    Agrees (floatSlack * floatLargest + floatFloor) (slack * largest + floor) := by
  have hproduct_le : |slack.val * largest.val| ≤ 2 ^ 1000 := by
    rw [abs_of_nonneg (mul_nonneg hslack_nonneg hlargest_nonneg)]
    have := mul_le_mul_of_nonneg_right hslack_le hlargest_nonneg
    linarith
  have hproduct := agrees_mul hslack hlargest (abs_lt_of_le_bound hproduct_le)
  refine agrees_add hproduct hfloor (abs_lt_overflow_of_le ?_)
  have herror := round_error (slack.val * largest.val)
  have hu := unitRoundoff_le
  have hu0 := unitRoundoff_nonneg
  have hη := minSubnormal_le
  have hη0 := minSubnormal_nonneg
  have hround : |RoundedRun.round (slack.val * largest.val)| ≤
      2 ^ 1000 + binary64.unitRoundoff * 2 ^ 1000 + binary64.minSubnormal / 2 := by
    have := abs_sub_abs_le_abs_sub (RoundedRun.round (slack.val * largest.val)) (slack.val * largest.val)
    nlinarith [mul_le_mul_of_nonneg_left hproduct_le hu0]
  simp only [val_mul]
  calc |RoundedRun.round (slack.val * largest.val) + floor.val|
      ≤ |RoundedRun.round (slack.val * largest.val)| + |floor.val| := abs_add_le _ _
    _ ≤ 2 ^ 1000 + binary64.unitRoundoff * 2 ^ 1000 + binary64.minSubnormal / 2 + 1 := by
      rw [abs_of_nonneg hfloor_nonneg]
      linarith
    _ ≤ 2 ^ 1001 := by
      have hbig : (4 : ℝ) ≤ 2 ^ 1000 := by
        calc (4 : ℝ) = 2 ^ 2 := by norm_num
          _ ≤ 2 ^ 1000 := pow_le_pow_right₀ (by norm_num) (by norm_num)
      have hscaled := mul_le_mul_of_nonneg_right hu (le_trans (by norm_num) hbig : (0 : ℝ) ≤ 2 ^ 1000)
      rw [show (2 : ℝ) ^ 1001 = 2 * 2 ^ 1000 from pow_succ' 2 1000]
      generalize (2 : ℝ) ^ 1000 = bound at *
      linarith

/-- `all` over two agreeing lists, when the tests agree on agreeing values. -/
theorem all_eq_of_agrees {first : Float → Bool} {second : Rounded → Bool} :
    ∀ {floats : List Float} {values : List Rounded}, List.Forall₂ Agrees floats values →
      (∀ float value, Agrees float value → first float = second value) → floats.all first = values.all second
  | _, _, .nil, _ => rfl
  | _, _, .cons hfirst hrest, hsame => by
    simp only [List.all_cons, hsame _ _ hfirst, all_eq_of_agrees hrest hsame]

/-- The two tests of the check have the same answers at `Float` and at `Rounded`. -/
theorem agrees_check (floatWorst floatGains : List Float) (worst gains : List Rounded) (marginCount : Nat)
    (choices : List Nat) {floatSlack floatFloor : Float} {slack floor : Rounded}
    (hworst : ∀ margin < marginCount, Agrees floatWorst[margin]! worst[margin]!)
    (hgains : ∀ margin < marginCount, ∀ choice ∈ choices,
      Agrees floatGains[choice * marginCount + margin]! gains[choice * marginCount + margin]!)
    (hslack : Agrees floatSlack slack) (hfloor : Agrees floatFloor floor) (hslack_nonneg : 0 ≤ slack.val)
    (hslack_le : slack.val ≤ 1) (hfloor_nonneg : 0 ≤ floor.val) (hfloor_le : floor.val ≤ 1)
    (hlargest : (coverCheck zero worst gains marginCount choices slack floor).largest.val ≤ 2 ^ 1000) :
    let floatCheck := coverCheck FeatureValues.zero floatWorst floatGains marginCount choices floatSlack floatFloor
    let check := coverCheck zero worst gains marginCount choices slack floor
    floatCheck.sufficient = check.sufficient ∧ floatCheck.certified = check.certified := by
  simp only [coverCheck] at hlargest ⊢
  have hrun := agrees_totals floatWorst floatGains worst gains marginCount choices (List.range marginCount)
    ⟨[], FeatureValues.zero⟩ ⟨[], zero⟩ ⟨List.Forall₂.nil, agrees_zero⟩
    (fun margin hmargin => hworst margin (List.mem_range.mp hmargin))
    (fun margin hmargin => hgains margin (List.mem_range.mp hmargin)) hlargest
  have hnonneg := totals_largest_ge worst gains marginCount choices (List.range marginCount) ⟨[], zero⟩
  have htolerance := agrees_cover_tolerance hslack hfloor hrun.largest hslack_nonneg hslack_le hfloor_nonneg
    hfloor_le hnonneg hlargest
  constructor
  · exact all_eq_of_agrees hrun.margins fun _ _ hvalue => congrArg (!·) (agrees_le hvalue agrees_zero)
  · exact all_eq_of_agrees hrun.margins fun _ _ hvalue =>
      congrArg (!·) (agrees_le (agrees_magnitude hvalue) htolerance)

/-! ## The certificate of the Rust function -/

/-- The certificate of the Rust kernel K7. Let the inputs at `Float` agree with inputs at `Rounded`, let the slack
and the floor cover `k + 2` error units and be at most one, and let the largest size of the rounded run be at most
`2 ^ 1000`. If `cover_check` returns `certified`, then it returns `sufficient` exactly when the exact sum of each
margin is above zero. -/
theorem rust_cover_check_certified (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (slack floor : Float) (roundedWorst roundedGains : List Rounded) (roundedSlack roundedFloor : Rounded)
    (hfits : Fits gains margin_count choices) (hworst : margin_count.val ≤ worst.length)
    (hworst_agree : ListAgrees worst.val roundedWorst) (hgains_agree : ListAgrees gains.val roundedGains)
    (hslack : Agrees slack roundedSlack) (hfloor : Agrees floor roundedFloor)
    (hslack_ge : 4 * (choices.val.length + 2) * binary64.unitRoundoff ≤ roundedSlack.val)
    (hslack_le : roundedSlack.val ≤ 1)
    (hfloor_ge : 2 * (choices.val.length + 2) * binary64.minSubnormal ≤ roundedFloor.val)
    (hfloor_le : roundedFloor.val ≤ 1)
    (hlargest : (coverCheck zero roundedWorst roundedGains margin_count.val (choices.val.map (·.val)) roundedSlack
      roundedFloor).largest.val ≤ 2 ^ 1000) :
    cover_check worst gains margin_count choices slack floor ⦃ result =>
      result.certified = true → (result.sufficient = true ↔ ∀ margin < margin_count.val,
        0 < exactSum roundedWorst roundedGains margin_count.val (choices.val.map (·.val)) margin) ⦄ :=
  WP.spec_mono (cover_check_spec worst gains margin_count choices slack floor hfits hworst) fun result hresult => by
    obtain ⟨_, hsufficient, hcertified, _⟩ := hresult
    have hworst_each : ∀ margin < margin_count.val, Agrees worst.val[margin]! roundedWorst[margin]! :=
      fun margin hmargin => hworst_agree.get margin (by simp only [Slice.length] at hworst; omega)
    have hgains_each : ∀ margin < margin_count.val, ∀ choice ∈ choices.val.map (·.val),
        Agrees gains.val[choice * margin_count.val + margin]! roundedGains[choice * margin_count.val + margin]! := by
      intro margin hmargin choice hchoice
      obtain ⟨index, hindex, rfl⟩ := List.mem_map.mp hchoice
      have hfit := hfits index hindex
      exact hgains_agree.get _ (by simp only [Slice.length] at hfit; omega)
    have hlength : ((choices.val.map (·.val)).length : ℝ) = choices.val.length := by simp
    have hu0 := unitRoundoff_nonneg
    have hη0 := minSubnormal_nonneg
    have hcount : (0 : ℝ) ≤ choices.val.length + 2 := by positivity
    obtain ⟨hsame_sufficient, hsame_certified⟩ := agrees_check worst.val gains.val roundedWorst roundedGains
      margin_count.val (choices.val.map (·.val)) hworst_each hgains_each hslack hfloor (by nlinarith) hslack_le
      (by nlinarith) hfloor_le hlargest
    intro hresult_certified
    rw [hsufficient, hsame_sufficient]
    rw [hcertified, hsame_certified] at hresult_certified
    exact rounded_certified roundedWorst roundedGains margin_count.val (choices.val.map (·.val)) roundedSlack
      roundedFloor (fun margin hmargin => fixed_of_agrees (hworst_each margin hmargin))
      (fun margin hmargin choice hchoice => fixed_of_agrees (hgains_each margin hmargin choice hchoice))
      (by rw [hlength]; exact hslack_ge) (by rw [hlength]; exact hfloor_ge) hlargest hresult_certified

end

end EBaMlProofs.Kernels.CoverCheckError
