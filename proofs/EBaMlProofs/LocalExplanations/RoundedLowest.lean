import EBaMlProofs.LocalExplanations.RoundedRun

/-!
# The search for the lowest bin on rounded real numbers

This file studies `EBaMlKernels.ThresholdSearch.lowestStep` at `Rounded`, over any list of bins and from any state:

* `lowest_largest_mono`: the largest size never decreases.
* `lowest_bounds`: if the last largest size is at most `2 ^ 1000`, each product `deviationWeight * deviation` and each
robust score of
  the run is fixed and at most that size.
* `lowest_found`, `lowest_le` and `lowest_witness`: the search finds an allowed bin if one exists, its score is at most
  the robust score of each allowed bin, and it is the robust score of an allowed bin of the list or the score of the
  first state.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.RoundedLowest

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun Rounded

variable (sign deviationWeight : Rounded) (towardsOutcome : Bool) (scores deviations : List Rounded)
    (allowed : List Bool)

/-- The robust score of the bin `bin`. -/
abbrev robustAt (bin : Nat) : Rounded := robustScore sign deviationWeight towardsOutcome scores[bin]! deviations[bin]!

/-- The product `deviationWeight * deviation` of the bin `bin`. -/
abbrev productAt (bin : Nat) : Rounded := deviationWeight * deviations[bin]!

/-- The step of the search at `Rounded`. -/
abbrev step : Lowest Rounded → Nat → Lowest Rounded := lowestStep zero sign deviationWeight towardsOutcome scores
    deviations allowed

theorem step_largest (state : Lowest Rounded) (bin : Nat) :
    (step sign deviationWeight towardsOutcome scores deviations allowed state bin).largest =
      widen zero (widen zero state.largest (productAt deviationWeight deviations bin))
        (robustAt sign deviationWeight towardsOutcome scores deviations bin) := by
  unfold step lowestStep
  dsimp only
  split_ifs <;> rfl

theorem lowest_largest_mono (bins : List Nat) (state : Lowest Rounded) :
    state.largest.val ≤ (bins.foldl
        (step sign deviationWeight towardsOutcome scores deviations allowed) state).largest.val := by
  induction bins generalizing state with
  | nil => exact le_rfl
  | cons bin rest ih =>
    refine le_trans ?_ (ih _)
    rw [step_largest]
    exact (le_widen _ _).trans (le_widen _ _)

/-- A robust score is a rounded result. -/
theorem robustScore_eq_round (score deviation : Rounded) :
    robustScore sign deviationWeight towardsOutcome score deviation =
      mk (RoundedRun.round (if towardsOutcome then (sign * score).val - (deviationWeight * deviation).val
        else (sign * score).val + (deviationWeight * deviation).val)) := by
  unfold robustScore
  cases towardsOutcome <;> rfl

theorem lowest_bounds (bins : List Nat) (state : Lowest Rounded)
    (hlast : (bins.foldl
        (step sign deviationWeight towardsOutcome scores deviations allowed) state).largest.val ≤ 2 ^ 1000) :
    ∀ bin ∈ bins,
      let largest := (bins.foldl (step sign deviationWeight towardsOutcome scores deviations allowed) state).largest.val
      (Fixed (productAt deviationWeight deviations bin) ∧ |(productAt deviationWeight deviations bin).val| ≤ largest) ∧
        (Fixed (robustAt sign deviationWeight towardsOutcome scores deviations bin) ∧
          |(robustAt sign deviationWeight towardsOutcome scores deviations bin).val| ≤ largest) := by
  induction bins generalizing state with
  | nil => simp
  | cons bin rest ih =>
    intro other hother
    simp only [List.foldl_cons] at hlast ⊢
    rcases List.mem_cons.1 hother with rfl | hrest
    · have hmono := lowest_largest_mono sign deviationWeight towardsOutcome scores deviations allowed rest
        (step sign deviationWeight towardsOutcome scores deviations allowed state other)
      rw [step_largest] at hmono
      have hrobust := (magnitude_le_widen _ _).trans hmono
      have hproduct := ((magnitude_le_widen _ _).trans (le_widen _ _)).trans hmono
      simp only [robustAt, productAt] at hrobust hproduct ⊢
      rw [robustScore_eq_round] at hrobust ⊢
      exact ⟨bounded_of_magnitude_le (value := deviationWeight.val * deviations[other]!.val) hproduct hlast,
        bounded_of_magnitude_le hrobust hlast⟩
    · exact ih _ hlast other hrest

theorem lowest_found (bins : List Nat) (state : Lowest Rounded)
    (hany : state.found = true ∨ ∃ bin ∈ bins, allowed[bin]! = true) :
    (bins.foldl (step sign deviationWeight towardsOutcome scores deviations allowed) state).found = true := by
  induction bins generalizing state with
  | nil => simpa using hany
  | cons bin rest ih =>
    apply ih
    rcases hany with hfound | ⟨other, hother, hallowed⟩
    · left
      unfold step lowestStep
      dsimp only
      split_ifs <;> simp [hfound]
    · rcases List.mem_cons.1 hother with rfl | hrest
      · left
        unfold step lowestStep
        dsimp only
        split_ifs <;> simp_all
      · exact Or.inr ⟨other, hrest, hallowed⟩

theorem lowest_le (bins : List Nat) (state : Lowest Rounded) :
    let result := bins.foldl (step sign deviationWeight towardsOutcome scores deviations allowed) state
    (state.found = true → result.score.val ≤ state.score.val) ∧
      ∀ bin ∈ bins, allowed[bin]! = true → result.score.val ≤
          (robustAt sign deviationWeight towardsOutcome scores deviations bin).val
  := by
  induction bins generalizing state with
  | nil => simp
  | cons bin rest ih =>
    simp only [List.foldl_cons]
    obtain ⟨hstate, hbins⟩ := ih (step sign deviationWeight towardsOutcome scores deviations allowed state bin)
    have hstep_found : (allowed[bin]! = true ∨ state.found = true) →
        (step sign deviationWeight towardsOutcome scores deviations allowed state bin).found = true := by
      intro hany
      unfold step lowestStep
      dsimp only
      split_ifs <;> simp_all
    have hstep_le : state.found = true →
        (step sign deviationWeight towardsOutcome scores deviations allowed state bin).score.val ≤ state.score.val := by
      intro hfound
      unfold step lowestStep
      dsimp only
      split_ifs
      all_goals first
        | exact le_rfl
        | exact (lt_of_not_ge ‹¬_›).le
    have hstep_robust : allowed[bin]! = true →
        (step sign deviationWeight towardsOutcome scores deviations allowed state bin).score.val ≤
          (robustAt sign deviationWeight towardsOutcome scores deviations bin).val := by
      intro hallowed
      unfold step lowestStep
      dsimp only
      split_ifs
      all_goals first
        | exact le_rfl
        | assumption
    refine ⟨fun hfound => (hstate (hstep_found (Or.inr hfound))).trans (hstep_le hfound), ?_⟩
    intro other hother hallowed
    rcases List.mem_cons.1 hother with rfl | hrest
    · exact (hstate (hstep_found (Or.inl hallowed))).trans (hstep_robust hallowed)
    · exact hbins other hrest hallowed

/-- One step keeps the bin, the score and the flag of the state, or takes the allowed bin `bin`. -/
theorem step_cases (state : Lowest Rounded) (bin : Nat) :
    let next := step sign deviationWeight towardsOutcome scores deviations allowed state bin
    (next.bin = state.bin ∧ next.score = state.score ∧ next.found = state.found) ∨
      (allowed[bin]! = true ∧ next.bin = bin ∧ next.score = robustAt sign deviationWeight towardsOutcome scores
          deviations bin ∧
        next.found = true) := by
  unfold step lowestStep
  dsimp only
  split_ifs <;> simp_all [robustAt]

theorem lowest_witness (bins : List Nat) (state : Lowest Rounded) :
    let result := bins.foldl (step sign deviationWeight towardsOutcome scores deviations allowed) state
    result.found = true →
      (state.found = true ∧ result.bin = state.bin ∧ result.score = state.score) ∨
        ∃ bin ∈ bins, allowed[bin]! = true ∧ result.bin = bin ∧
          result.score = robustAt sign deviationWeight towardsOutcome scores deviations bin := by
  induction bins generalizing state with
  | nil => simp
  | cons bin rest ih =>
    simp only [List.foldl_cons]
    intro hfound
    rcases ih (step sign deviationWeight towardsOutcome scores deviations allowed state bin) hfound with
      ⟨hstep_found, hbin, hscore⟩ | ⟨other, hother, hallowed, hbin, hscore⟩
    · rcases step_cases sign deviationWeight towardsOutcome scores deviations allowed state bin with
        ⟨hkept_bin, hkept_score, hkept_found⟩ | ⟨hallowed, hnew_bin, hnew_score, -⟩
      · exact Or.inl ⟨hkept_found ▸ hstep_found, hbin.trans hkept_bin, hscore.trans hkept_score⟩
      · exact Or.inr ⟨bin, List.mem_cons_self, hallowed, hbin.trans hnew_bin, hscore.trans hnew_score⟩
    · exact Or.inr ⟨other, List.mem_cons_of_mem _ hother, hallowed, hbin, hscore⟩

end EBaMlProofs.LocalExplanations.RoundedLowest
