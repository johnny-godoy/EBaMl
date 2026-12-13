import EBaMlProofs.LocalExplanations.RoundedLowest

/-!
# The search for the lowest bin at `Float` follows the run at `Rounded`

Each operation of `Float` agrees with the operation of `Rounded` when it does not overflow (`RoundedRun.agrees_add`).
This file applies that to the first steps of the threshold search: if the inputs agree and the run at `Rounded` stays at
most `2 ^ 1000` in size, the run at `Float` finds the same bins and flags, and its numbers agree with the numbers of the
run at `Rounded`.

* `agrees_magnitude`, `agrees_widen` and `agrees_robustScore`: the operations of one value.
* `agrees_lowestBin`: the search for the lowest bin.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.FloatLowest

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.GraphSimplification.FloatOrder
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedLowest Rounded

/-- The zero of `Float`. -/
abbrev floatZero : Float := Float.ofBits 0

/-- The comparison of two agreeing pairs has one answer. -/
theorem le_iff_of_agrees {a b : Float} {x y : Rounded} (ha : Agrees a x) (hb : Agrees b y) : a ≤ b ↔ x ≤ y :=
  (float_le_iff ha hb).trans (le_iff x y).symm

/-- Two lists agree: they have one length, and each entry agrees. -/
structure ListAgrees (floats : List Float) (values : List Rounded) : Prop where
  length : floats.length = values.length
  get : ∀ index < floats.length, Agrees floats[index]! values[index]!

theorem agrees_magnitude {a : Float} {x : Rounded} (ha : Agrees a x) :
    Agrees (magnitude floatZero a) (magnitude zero x) := by
  have hiff := le_iff_of_agrees agrees_zero ha
  unfold magnitude
  by_cases hsign : zero ≤ x
  · simp only [hsign, hiff.2 hsign, ↓reduceIte]
    exact ha
  · have hfloat : ¬floatZero ≤ a := fun hfloat => hsign (hiff.1 hfloat)
    simp only [hsign, hfloat, ↓reduceIte]
    refine agrees_sub agrees_zero ha ?_
    rw [val_mk, zero_sub, abs_neg]
    exact abs_lt_of_agrees ha

theorem agrees_widen {a b : Float} {x y : Rounded} (ha : Agrees a x) (hb : Agrees b y) :
    Agrees (widen floatZero a b) (widen zero x y) := by
  have hmagnitude := agrees_magnitude hb
  have hiff := le_iff_of_agrees hmagnitude ha
  unfold widen
  by_cases hle : magnitude zero y ≤ x
  · simp only [hle, hiff.2 hle, ↓reduceIte]
    exact ha
  · have hfloat : ¬magnitude floatZero b ≤ a := fun hfloat => hle (hiff.1 hfloat)
    simp only [hle, hfloat, ↓reduceIte]
    exact hmagnitude

/-- `sign * score` does not overflow when `sign` is `1` or `-1`. -/
theorem abs_signed_lt {sign score : Rounded} {floatScore : Float} (hsign : sign.val = 1 ∨ sign.val = -1)
    (hscore : Agrees floatScore score) : |sign.val * score.val| < binary64.overflowThreshold := by
  rcases hsign with hsign | hsign <;> rw [hsign]
  · simpa using abs_lt_of_agrees hscore
  · simpa using abs_lt_of_agrees hscore

theorem agrees_signed {floatSign floatScore : Float} {sign score : Rounded} (hsign_agrees : Agrees floatSign sign)
    (hscore : Agrees floatScore score) (hsign : sign.val = 1 ∨ sign.val = -1) :
    Agrees (floatSign * floatScore) (sign * score) :=
  agrees_mul hsign_agrees hscore (abs_signed_lt hsign hscore)

/-- A product whose rounded result is at most `2 ^ 1000` in size agrees. -/
theorem agrees_mul_of_le {a b : Float} {x y : Rounded} (ha : Agrees a x) (hb : Agrees b y)
    (hle : |(x * y).val| ≤ 2 ^ 1000) : Agrees (a * b) (x * y) :=
  agrees_mul ha hb (abs_lt_overflow_of_round hle)

theorem agrees_robustScore {floatSign floatDeviationWeight floatScore floatDeviation : Float}
    {sign deviationWeight score deviation : Rounded}
    (towardsOutcome : Bool) (hsign_agrees : Agrees floatSign sign)
        (hweight : Agrees floatDeviationWeight deviationWeight)
    (hscore : Agrees floatScore score) (hdeviation : Agrees floatDeviation deviation)
    (hsign : sign.val = 1 ∨ sign.val = -1) (hproduct : |(deviationWeight * deviation).val| ≤ 2 ^ 1000)
    (hrobust : |(robustScore sign deviationWeight towardsOutcome score deviation).val| ≤ 2 ^ 1000) :
    Agrees (robustScore floatSign floatDeviationWeight towardsOutcome floatScore floatDeviation)
      (robustScore sign deviationWeight towardsOutcome score deviation) := by
  have hsigned := agrees_signed hsign_agrees hscore hsign
  have hmultiplied := agrees_mul_of_le hweight hdeviation hproduct
  unfold robustScore at hrobust ⊢
  cases towardsOutcome
  · exact agrees_add hsigned hmultiplied (abs_lt_overflow_of_round hrobust)
  · exact agrees_sub hsigned hmultiplied (abs_lt_overflow_of_round hrobust)

/-! ## The search for the lowest bin -/

/-- Two states of the search agree: one bin, one flag, and agreeing numbers. -/
structure LowestAgrees (floatState : Lowest Float) (state : Lowest Rounded) : Prop where
  bin : floatState.bin = state.bin
  found : floatState.found = state.found
  score : Agrees floatState.score state.score
  largest : Agrees floatState.largest state.largest

/-- The inputs of the search at `Float` agree with the inputs at `Rounded`. -/
structure InputsAgree (floatSign floatDeviationWeight : Float) (floatScores floatDeviations : List Float)
    (sign deviationWeight : Rounded)
    (scores deviations : List Rounded) : Prop where
  sign_agrees : Agrees floatSign sign
  deviationWeight_agrees : Agrees floatDeviationWeight deviationWeight
  scores_agree : ListAgrees floatScores scores
  deviations_agree : ListAgrees floatDeviations deviations
  sign_unit : sign.val = 1 ∨ sign.val = -1

variable {floatSign floatDeviationWeight : Float} {floatScores floatDeviations : List Float}
    {sign deviationWeight : Rounded}
  {scores deviations : List Rounded} (towardsOutcome : Bool) (allowed : List Bool)

theorem agrees_robustAt
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    {bin : Nat} (hscores : bin < floatScores.length) (hdeviations : bin < floatDeviations.length)
    (hproduct : |(productAt deviationWeight deviations bin).val| ≤ 2 ^ 1000)
    (hrobust : |(robustAt sign deviationWeight towardsOutcome scores deviations bin).val| ≤ 2 ^ 1000) :
    Agrees (robustScore floatSign floatDeviationWeight towardsOutcome floatScores[bin]! floatDeviations[bin]!)
      (robustAt sign deviationWeight towardsOutcome scores deviations bin) :=
  agrees_robustScore towardsOutcome hinputs.sign_agrees hinputs.deviationWeight_agrees
      (hinputs.scores_agree.get bin hscores)
    (hinputs.deviations_agree.get bin hdeviations) hinputs.sign_unit hproduct hrobust

theorem agrees_lowestStep
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    {floatState : Lowest Float} {state : Lowest Rounded} (hstate : LowestAgrees floatState state)
    {bin : Nat} (hscores : bin < floatScores.length) (hdeviations : bin < floatDeviations.length)
    (hproduct : |(productAt deviationWeight deviations bin).val| ≤ 2 ^ 1000)
    (hrobust : |(robustAt sign deviationWeight towardsOutcome scores deviations bin).val| ≤ 2 ^ 1000) :
    LowestAgrees (lowestStep floatZero floatSign floatDeviationWeight towardsOutcome floatScores floatDeviations allowed
        floatState
        bin)
      (step sign deviationWeight towardsOutcome scores deviations allowed state bin) := by
  have hrobust_agrees := agrees_robustAt towardsOutcome hinputs hscores hdeviations hproduct hrobust
  have hproduct_agrees := agrees_mul_of_le hinputs.deviationWeight_agrees
      (hinputs.deviations_agree.get bin hdeviations) hproduct
  have hlargest := agrees_widen (agrees_widen hstate.largest hproduct_agrees) hrobust_agrees
  have hiff := le_iff_of_agrees hstate.score hrobust_agrees
  unfold step lowestStep
  dsimp only
  rw [hstate.found]
  by_cases hallowed : allowed[bin]! = true
  · by_cases hfound : state.found = true
    · by_cases hle : state.score ≤ robustAt sign deviationWeight towardsOutcome scores deviations bin
      · simp only [hallowed, hfound, ↓reduceIte, hiff.2 hle, hle]
        exact ⟨hstate.bin, rfl, hstate.score, hlargest⟩
      · have hfloat : ¬floatState.score ≤
            robustScore floatSign floatDeviationWeight towardsOutcome floatScores[bin]! floatDeviations[bin]! :=
          fun hfloat => hle (hiff.1 hfloat)
        simp only [hallowed, hfound, ↓reduceIte, hfloat, hle]
        exact ⟨rfl, rfl, hrobust_agrees, hlargest⟩
    · simp only [hallowed, hfound, ↓reduceIte, Bool.false_eq_true]
      exact ⟨rfl, rfl, hrobust_agrees, hlargest⟩
  · simp only [hallowed, ↓reduceIte, Bool.false_eq_true]
    exact ⟨hstate.bin, rfl, hstate.score, hlargest⟩

theorem agrees_lowest_fold
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    (bins : List Nat) {floatState : Lowest Float} {state : Lowest Rounded} (hstate : LowestAgrees floatState state)
    (hranges : ∀ bin ∈ bins, bin < floatScores.length ∧ bin < floatDeviations.length)
    (hlast : (bins.foldl
        (step sign deviationWeight towardsOutcome scores deviations allowed) state).largest.val ≤ 2 ^ 1000) :
    LowestAgrees
      (bins.foldl (lowestStep floatZero floatSign floatDeviationWeight towardsOutcome floatScores floatDeviations
          allowed) floatState)
      (bins.foldl (step sign deviationWeight towardsOutcome scores deviations allowed) state) := by
  have hbounds := lowest_bounds sign deviationWeight towardsOutcome scores deviations allowed bins state hlast
  induction bins generalizing floatState state with
  | nil => exact hstate
  | cons bin rest ih =>
    simp only [List.foldl_cons] at hlast hbounds ⊢
    obtain ⟨⟨_, hproduct⟩, ⟨_, hrobust⟩⟩ := hbounds bin List.mem_cons_self
    have hrange := hranges bin List.mem_cons_self
    refine ih (agrees_lowestStep towardsOutcome allowed hinputs hstate hrange.1 hrange.2 (hproduct.trans hlast)
      (hrobust.trans hlast)) (fun other hother => hranges other (List.mem_cons_of_mem _ hother)) hlast ?_
    intro other hother
    exact hbounds other (List.mem_cons_of_mem _ hother)

/-- The search for the lowest bin at `Float` agrees with the search at `Rounded`. -/
theorem agrees_lowestBin
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations) (start stop : Nat)
    (hscores : stop ≤ floatScores.length) (hdeviations : stop ≤ floatDeviations.length)
    (hlast : (lowestBin zero sign deviationWeight towardsOutcome scores deviations allowed start stop).largest.val ≤ 2 ^
        1000) :
    LowestAgrees (lowestBin floatZero floatSign floatDeviationWeight towardsOutcome floatScores floatDeviations allowed
        start stop)
      (lowestBin zero sign deviationWeight towardsOutcome scores deviations allowed start stop) :=
  agrees_lowest_fold towardsOutcome allowed hinputs _ ⟨rfl, rfl, agrees_zero, agrees_zero⟩
    (fun bin hbin => by
      have := List.mem_range'_1.1 hbin
      exact ⟨by omega, by omega⟩)
    hlast

end EBaMlProofs.LocalExplanations.FloatLowest
