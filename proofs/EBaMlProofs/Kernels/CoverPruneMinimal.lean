import Mathlib
import EBaMlProofs.Kernels.CoverPrune
import EBaMlProofs.Kernels.CoverCheckError

/-!
# The minimality of the Rust kernel K8

`rust_prune_cover_minimal` says what the removal pass of the Rust function `prune_cover` returns. The result is a
sublist of the picks. If the picks pass the test `coverSufficient`, the result passes it too. Let the inputs at `Float`
agree with inputs at `Rounded`, let each gain of the picks be at least zero, and let the rounded run of each sublist
stay at most `2 ^ 1000` in size. Then no pick of the result can be removed: the result without any one of its picks
fails the test. This is Theorem 4 of the paper (`prune_minimal` of `Covering.lean`) for the test of the code.

The proof has three parts.

* The removal pass with any test (`pruneWith`): the result is a sublist, it passes the test, and, if the test is
  monotone on the sublists of the picks, no pick of the result can be removed (`pruneWith_minimal`).
* Rounding to binary64 is monotone below the overflow threshold (`round_mono`), so the rounded total of a margin
  grows from a sublist to a longer one when the gains are at least zero (`total_mono`).
* The test at `Float` agrees with the test at `Rounded` (`agrees_sufficient`), so it is monotone too.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.ThresholdSearch EBaMlKernels.CoverCheck EBaMlKernels.CoverPrune
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedRun.Rounded
open EBaMlProofs.LocalExplanations.FloatLowest EBaMlProofs.LocalExplanations FP.Native
open EBaMlProofs.Kernels.CoverCheckError
open EBaMlProofs.Kernels.CoverCheck (Fits)
open EBaMlProofs.Kernels.CoverPrune (prune_cover_spec)
open ebaml_kernels

namespace EBaMlProofs.Kernels.CoverPruneMinimal

noncomputable section

/-! ## The removal pass with any test -/

/-- One step of the removal pass with the test `passes`. -/
def pruneStepWith (passes : List Nat → Bool) (kept : List Nat) (pick : Nat) : List Nat :=
  if passes (kept.filter (· != pick)) then kept.filter (· != pick) else kept

/-- The removal pass with the test `passes`, from the last pick to the first. -/
def pruneWith (passes : List Nat → Bool) (choices : List Nat) : List Nat :=
  choices.reverse.foldl (pruneStepWith passes) choices

/-- Kernel K8 is the removal pass with the test `coverSufficient`. -/
theorem pruneCover_eq {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)] [Inhabited α]
    (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat) :
    pruneCover zero worst gains marginCount choices =
      pruneWith (coverSufficient zero worst gains marginCount) choices := rfl

/-- The invariant of the removal pass, with the picks `rest` still to try. -/
structure Invariant (passes : List Nat → Bool) (choices rest kept : List Nat) : Prop where
  sublist : kept.Sublist choices
  passing : passes kept = true
  needed : ∀ pick ∈ kept, pick ∉ rest → passes (kept.filter (· != pick)) = false

theorem invariant_fold (passes : List Nat → Bool) (choices : List Nat)
    (hmono : ∀ first second : List Nat, first.Sublist second → second.Sublist choices →
      passes first = true → passes second = true) :
    ∀ (rest kept : List Nat), Invariant passes choices rest kept →
      Invariant passes choices [] (rest.foldl (pruneStepWith passes) kept)
  | [], kept, hkept => hkept
  | pick :: rest, kept, hkept => by
    rw [List.foldl_cons]
    apply invariant_fold passes choices hmono rest
    unfold pruneStepWith
    split
    · rename_i hwithout
      refine ⟨List.filter_sublist.trans hkept.sublist, hwithout, ?_⟩
      intro other hother hrest
      have hother_kept := (List.mem_filter.mp hother).1
      have hne : other ≠ pick := by simpa using (List.mem_filter.mp hother).2
      have hold := hkept.needed other hother_kept (by simp [hne, hrest])
      cases hcase : passes ((kept.filter (· != pick)).filter (· != other)) with
      | false => rfl
      | true =>
        have hsub : ((kept.filter (· != pick)).filter (· != other)).Sublist (kept.filter (· != other)) :=
          (List.filter_sublist).filter _
        rw [← hold]
        exact (hmono _ _ hsub (List.filter_sublist.trans hkept.sublist) hcase).symm
    · rename_i hwithout
      refine ⟨hkept.sublist, hkept.passing, ?_⟩
      intro other hother hrest
      by_cases hsame : other = pick
      · subst hsame
        simpa using hwithout
      · exact hkept.needed other hother (by simp [hsame, hrest])

/-- The removal pass returns a sublist of the picks. -/
theorem pruneWith_sublist (passes : List Nat → Bool) (choices : List Nat) :
    (pruneWith passes choices).Sublist choices := by
  have : ∀ (rest kept : List Nat), kept.Sublist choices → (rest.foldl (pruneStepWith passes) kept).Sublist choices := by
    intro rest
    induction rest with
    | nil => exact fun _ hkept => hkept
    | cons pick rest ih =>
      intro kept hkept
      rw [List.foldl_cons]
      apply ih
      unfold pruneStepWith
      split
      · exact List.filter_sublist.trans hkept
      · exact hkept
  exact this _ _ (List.Sublist.refl _)

/-- The removal pass keeps a set that passes the test. -/
theorem pruneWith_passes (passes : List Nat → Bool) (choices : List Nat) (hpasses : passes choices = true) :
    passes (pruneWith passes choices) = true := by
  have : ∀ (rest kept : List Nat), passes kept = true → passes (rest.foldl (pruneStepWith passes) kept) = true := by
    intro rest
    induction rest with
    | nil => exact fun _ hkept => hkept
    | cons pick rest ih =>
      intro kept hkept
      rw [List.foldl_cons]
      apply ih
      unfold pruneStepWith
      split
      · assumption
      · exact hkept
  exact this _ _ hpasses

/-- Theorem 4 for any test that is monotone on the sublists of the picks: if the picks pass the test, no pick of the
result of the removal pass can be removed. -/
theorem pruneWith_minimal (passes : List Nat → Bool) (choices : List Nat) (hpasses : passes choices = true)
    (hmono : ∀ first second : List Nat, first.Sublist second → second.Sublist choices →
      passes first = true → passes second = true) :
    ∀ pick ∈ pruneWith passes choices, passes ((pruneWith passes choices).filter (· != pick)) = false := by
  have hinv := invariant_fold passes choices hmono choices.reverse choices
    ⟨List.Sublist.refl _, hpasses, fun pick hpick hrest => absurd (List.mem_reverse.mpr hpick) hrest⟩
  exact fun pick hpick => hinv.needed pick hpick (List.not_mem_nil)

/-! ## The test of K8 is the test of K7 -/

theorem fold_total_congr {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)] [Inhabited α]
    (zero : α) (gains : List α) (marginCount margin : Nat) (picks : List Nat) (first second : Total α)
    (hsame : first.total = second.total) :
    (picks.foldl (addStep zero gains marginCount margin) first).total =
      (picks.foldl (addStep zero gains marginCount margin) second).total := by
  induction picks generalizing first second with
  | nil => exact hsame
  | cons pick rest ih =>
    rw [List.foldl_cons, List.foldl_cons]
    exact ih _ _ (by simp only [addStep, hsame])

theorem totals_margins {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)] [Inhabited α]
    (zero : α) (worst gains : List α) (marginCount : Nat) (choices margins : List Nat) (state : Totals α) :
    (margins.foldl (totalsStep zero worst gains marginCount choices) state).margins =
      state.margins ++ margins.map fun margin =>
          (marginTotal zero worst gains marginCount choices margin zero).total := by
  induction margins generalizing state with
  | nil => simp
  | cons margin rest ih =>
    rw [List.foldl_cons, ih]
    simp only [totalsStep, List.map_cons, List.append_assoc, List.singleton_append]
    congr 2
    exact fold_total_congr zero gains marginCount margin choices _ _ rfl

/-- The test `sufficient` of kernel K7 is the test `coverSufficient` of kernel K8. -/
theorem coverCheck_sufficient {α : Type} [Add α] [Sub α] [Mul α] [LE α] [DecidableRel (α := α) (· ≤ ·)]
    [Inhabited α] (zero : α) (worst gains : List α) (marginCount : Nat) (choices : List Nat) (slack floor : α) :
    (coverCheck zero worst gains marginCount choices slack floor).sufficient =
      coverSufficient zero worst gains marginCount choices := by
  simp only [coverCheck, totals, totals_margins, List.nil_append, List.all_map, coverSufficient]
  rfl

/-! ## Rounding is monotone -/

/-- Rounding to binary64 is monotone below the overflow threshold. -/
theorem round_mono {first second : ℝ} (hle : first ≤ second) (hfirst : |first| < binary64.overflowThreshold)
    (hsecond : |second| < binary64.overflowThreshold) : RoundedRun.round first ≤ RoundedRun.round second := by
  by_contra hgt
  rw [not_le] at hgt
  have hnear_first := binary64.roundFinite_nearest first (RoundedRun.round second)
    (binary64.roundFinite_representable hsecond)
  have hnear_second := binary64.roundFinite_nearest second (RoundedRun.round first)
    (binary64.roundFinite_representable hfirst)
  change |RoundedRun.round first - first| ≤ |RoundedRun.round second - first| at hnear_first
  change |RoundedRun.round second - second| ≤ |RoundedRun.round first - second| at hnear_second
  set high := RoundedRun.round first
  set low := RoundedRun.round second
  have hlow_first : low < first := by
    by_contra hge
    rw [not_lt] at hge
    rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)] at hnear_first
    linarith
  have hsecond_high : second < high := by
    by_contra hge
    rw [not_lt] at hge
    rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)] at hnear_second
    linarith
  rw [abs_of_pos (by linarith), abs_of_neg (by linarith)] at hnear_first
  rw [abs_of_neg (by linarith), abs_of_pos (by linarith)] at hnear_second
  have hequal : first = second := by linarith
  subst hequal
  exact lt_irrefl _ hgt

/-! ## The rounded totals grow along a sublist -/

/-- A state of a margin whose total is a binary64 number at most its largest size. -/
structure Good (state : Total Rounded) : Prop where
  fixed : Fixed state.total
  size : (magnitude zero state.total).val ≤ state.largest.val

/-- One pick keeps a state good, if the size of the run stays at most `2 ^ 1000`. -/
theorem good_step (gains : List Rounded) (marginCount margin : Nat) (state : Total Rounded) (pick : Nat)
    (hlargest : (addStep zero gains marginCount margin state pick).largest.val ≤ 2 ^ 1000) :
    Good (addStep zero gains marginCount margin state pick) ∧
      |state.total.val + (gains[pick * marginCount + margin]!).val| < binary64.overflowThreshold := by
  have hsize := magnitude_le_widen state.largest (state.total + gains[pick * marginCount + margin]!)
  obtain ⟨hfixed, hbound⟩ := bounded_of_magnitude_le (hsize.trans hlargest) le_rfl
  exact ⟨⟨hfixed, hsize⟩, abs_lt_overflow_of_round hbound⟩

theorem total_lt_overflow {state : Total Rounded} (hgood : Good state) (hlargest : state.largest.val ≤ 2 ^ 1000) :
    |state.total.val| < binary64.overflowThreshold := by
  have hbound : |state.total.val| ≤ 2 ^ 1000 := by
    rw [← magnitude_val hgood.fixed]
    exact hgood.size.trans hlargest
  exact FloatSearch.abs_lt_of_le_bound hbound

/-- The total of a margin grows from a sublist of picks to a longer list, if each gain of the longer list is at least
zero and each run stays at most `2 ^ 1000` in size. -/
theorem fold_total_mono (gains : List Rounded) (marginCount margin : Nat) {short long : List Nat}
    (hsublist : short.Sublist long) :
    ∀ (shortState longState : Total Rounded), Good shortState → Good longState →
      shortState.total.val ≤ longState.total.val →
      (∀ pick ∈ long, 0 ≤ (gains[pick * marginCount + margin]!).val) →
      (short.foldl (addStep zero gains marginCount margin) shortState).largest.val ≤ 2 ^ 1000 →
      (long.foldl (addStep zero gains marginCount margin) longState).largest.val ≤ 2 ^ 1000 →
      (short.foldl (addStep zero gains marginCount margin) shortState).total.val ≤
        (long.foldl (addStep zero gains marginCount margin) longState).total.val := by
  induction hsublist with
  | slnil => exact fun _ _ _ _ hle _ _ _ => hle
  | @cons short long pick _ ih =>
    intro shortState longState hshort hlong hle hgains hshort_final hlong_final
    rw [List.foldl_cons] at hlong_final ⊢
    have hnext_largest := (fold_largest_ge gains marginCount margin long _).trans hlong_final
    obtain ⟨hnext, hover⟩ := good_step gains marginCount margin longState pick hnext_largest
    have hshort_largest := (fold_largest_ge gains marginCount margin short _).trans hshort_final
    apply ih _ _ hshort hnext _ (fun other hother => hgains other (List.mem_cons_of_mem _ hother)) hshort_final
      hlong_final
    have hgain := hgains pick List.mem_cons_self
    have hmono := round_mono (show shortState.total.val ≤ longState.total.val +
      (gains[pick * marginCount + margin]!).val by linarith) (total_lt_overflow hshort hshort_largest) hover
    rw [hshort.fixed] at hmono
    simpa [addStep, val_add] using hmono
  | @cons_cons short long pick _ ih =>
    intro shortState longState hshort hlong hle hgains hshort_final hlong_final
    rw [List.foldl_cons] at hshort_final hlong_final ⊢
    obtain ⟨hshort_next, hshort_over⟩ := good_step gains marginCount margin shortState pick
      ((fold_largest_ge gains marginCount margin short _).trans hshort_final)
    obtain ⟨hlong_next, hlong_over⟩ := good_step gains marginCount margin longState pick
      ((fold_largest_ge gains marginCount margin long _).trans hlong_final)
    apply ih _ _ hshort_next hlong_next _ (fun other hother => hgains other (List.mem_cons_of_mem _ hother))
      hshort_final hlong_final
    have hmono := round_mono (show shortState.total.val + (gains[pick * marginCount + margin]!).val ≤
      longState.total.val + (gains[pick * marginCount + margin]!).val by linarith) hshort_over hlong_over
    simpa [addStep, val_add] using hmono

/-- The test at `Rounded` is monotone on the sublists of the picks, if each gain of the picks is at least zero, each
worst case is a binary64 number, and each run stays at most `2 ^ 1000` in size. -/
theorem rounded_sufficient_mono (worst gains : List Rounded) (marginCount : Nat) (choices : List Nat)
    (hworst : ∀ margin < marginCount, Fixed worst[margin]!)
    (hgains : ∀ pick ∈ choices, ∀ margin < marginCount, 0 ≤ (gains[pick * marginCount + margin]!).val)
    (hlargest : ∀ picks : List Nat, picks.Sublist choices → ∀ margin < marginCount,
      (marginTotal zero worst gains marginCount picks margin zero).largest.val ≤ 2 ^ 1000)
    (short long : List Nat) (hsublist : short.Sublist long) (hlong : long.Sublist choices)
    (hshort : coverSufficient zero worst gains marginCount short = true) :
    coverSufficient zero worst gains marginCount long = true := by
  simp only [coverSufficient, List.all_eq_true, List.mem_range] at hshort ⊢
  intro margin hmargin
  have habove := hshort margin hmargin
  simp only [Bool.not_eq_true', decide_eq_false_iff_not, le_iff, not_le] at habove ⊢
  have hstart : Good ⟨worst[margin]!, widen zero zero worst[margin]!⟩ :=
    ⟨hworst margin hmargin, magnitude_le_widen _ _⟩
  have hmono := fold_total_mono gains marginCount margin hsublist _ _ hstart hstart le_rfl
    (fun pick hpick => hgains pick (hlong.subset hpick) margin hmargin)
    (hlargest short (hsublist.trans hlong) margin hmargin) (hlargest long hlong margin hmargin)
  exact lt_of_lt_of_le habove hmono

/-! ## The test at `Float` agrees with the test at `Rounded` -/

theorem agrees_sufficient (floatWorst floatGains : List Float) (worst gains : List Rounded) (marginCount : Nat)
    (picks : List Nat) (hworst : ∀ margin < marginCount, Agrees floatWorst[margin]! worst[margin]!)
    (hgains : ∀ margin < marginCount, ∀ pick ∈ picks,
      Agrees floatGains[pick * marginCount + margin]! gains[pick * marginCount + margin]!)
    (hlargest : ∀ margin < marginCount, (marginTotal zero worst gains marginCount picks margin zero).largest.val ≤
      2 ^ 1000) :
    coverSufficient FeatureValues.zero floatWorst floatGains marginCount picks =
      coverSufficient zero worst gains marginCount picks := by
  simp only [coverSufficient]
  apply FloatSearch.all_congr
  intro margin hmargin
  have hmargin' := List.mem_range.mp hmargin
  have hfirst := hworst margin hmargin'
  have hrun := agrees_fold floatGains gains marginCount margin picks
    ⟨floatWorst[margin]!, widen floatZero FeatureValues.zero floatWorst[margin]!⟩
    ⟨worst[margin]!, widen zero zero worst[margin]!⟩ ⟨hfirst, agrees_widen agrees_zero hfirst⟩
    (hgains margin hmargin') (hlargest margin hmargin')
  exact congrArg (!·) (agrees_le hrun.total agrees_zero)

/-! ## The minimality of the Rust function -/

/-- The minimality of the Rust kernel K8. The result of `prune_cover` is a sublist of the picks. If the picks pass the
test `coverSufficient` at `Float`, which is the test `sufficient` of kernel K7 (`coverCheck_sufficient`), the result
passes it. Let the inputs at `Float` agree with inputs at `Rounded`, let each gain of the picks be at least zero, and
let the rounded run of each sublist of the picks stay at most `2 ^ 1000` in size. Then the result without any one of
its picks fails the test. -/
theorem rust_prune_cover_minimal (worst gains : Slice Float) (margin_count : Usize) (choices : Slice Usize)
    (roundedWorst roundedGains : List Rounded) (hfits : Fits gains margin_count choices)
    (hworst : margin_count.val ≤ worst.length) (hworst_agree : ListAgrees worst.val roundedWorst)
    (hgains_agree : ListAgrees gains.val roundedGains)
    (hnonneg : ∀ pick ∈ choices.val.map (·.val), ∀ margin < margin_count.val,
      0 ≤ (roundedGains[pick * margin_count.val + margin]!).val)
    (hlargest : ∀ picks : List Nat, picks.Sublist (choices.val.map (·.val)) → ∀ margin < margin_count.val,
      (marginTotal zero roundedWorst roundedGains margin_count.val picks margin zero).largest.val ≤ 2 ^ 1000) :
    prune_cover worst gains margin_count choices ⦃ result =>
      (result.val.map (·.val)).Sublist (choices.val.map (·.val)) ∧
        (coverSufficient FeatureValues.zero worst.val gains.val margin_count.val (choices.val.map (·.val)) = true →
          coverSufficient FeatureValues.zero worst.val gains.val margin_count.val (result.val.map (·.val)) = true ∧
          ∀ pick ∈ result.val.map (·.val), coverSufficient FeatureValues.zero worst.val gains.val margin_count.val
            ((result.val.map (·.val)).filter (· != pick)) = false) ⦄ :=
  WP.spec_mono (prune_cover_spec worst gains margin_count choices hfits hworst) fun result hresult => by
    rw [hresult, pruneCover_eq]
    have hworst_each : ∀ margin < margin_count.val, Agrees worst.val[margin]! roundedWorst[margin]! :=
      fun margin hmargin => hworst_agree.get margin (by simp only [Slice.length] at hworst; omega)
    have hgains_each : ∀ margin < margin_count.val, ∀ pick ∈ choices.val.map (·.val),
        Agrees gains.val[pick * margin_count.val + margin]! roundedGains[pick * margin_count.val + margin]! := by
      intro margin hmargin pick hpick
      obtain ⟨index, hindex, rfl⟩ := List.mem_map.mp hpick
      have hfit := hfits index hindex
      exact hgains_agree.get _ (by simp only [Slice.length] at hfit; omega)
    have hagree : ∀ picks : List Nat, picks.Sublist (choices.val.map (·.val)) →
        coverSufficient FeatureValues.zero worst.val gains.val margin_count.val picks =
          coverSufficient zero roundedWorst roundedGains margin_count.val picks := fun picks hpicks =>
      agrees_sufficient worst.val gains.val roundedWorst roundedGains margin_count.val picks hworst_each
        (fun margin hmargin pick hpick => hgains_each margin hmargin pick (hpicks.subset hpick))
        (hlargest picks hpicks)
    have hmono : ∀ first second : List Nat, first.Sublist second → second.Sublist (choices.val.map (·.val)) →
        coverSufficient FeatureValues.zero worst.val gains.val margin_count.val first = true →
        coverSufficient FeatureValues.zero worst.val gains.val margin_count.val second = true := by
      intro first second hsub hsecond hfirst
      rw [hagree second hsecond]
      rw [hagree first (hsub.trans hsecond)] at hfirst
      exact rounded_sufficient_mono roundedWorst roundedGains margin_count.val (choices.val.map (·.val))
        (fun margin hmargin => fixed_of_agrees (hworst_each margin hmargin)) hnonneg hlargest first second hsub hsecond
        hfirst
    exact ⟨pruneWith_sublist _ _, fun hpasses => ⟨pruneWith_passes _ _ hpasses, pruneWith_minimal _ _ hpasses hmono⟩⟩

end

end EBaMlProofs.Kernels.CoverPruneMinimal
