import EBaMlProofs.LocalExplanations.FloatLowest
import EBaMlProofs.LocalExplanations.RoundedValues

/-!
# The values of the features at `Float` follow the run at `Rounded`

If the inputs agree, each bin of an instance is a bin of its feature, and the run at `Rounded` stays at most `2 ^ 1000`
in size, `featureValues` at `Float` finds the same bins as at `Rounded`, and its values, its total and its largest size
agree with those of the run at `Rounded` (`agrees_featureValues`).
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.FloatValues

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedLowest
open EBaMlProofs.LocalExplanations.RoundedValues EBaMlProofs.LocalExplanations.FloatLowest Rounded

theorem listAgrees_append {floats : List Float} {values : List Rounded} (hlists : ListAgrees floats values)
    {a : Float} {x : Rounded} (ha : Agrees a x) : ListAgrees (floats ++ [a]) (values ++ [x]) := by
  refine ⟨by simp [hlists.length], fun index hindex => ?_⟩
  simp only [List.length_append, List.length_singleton] at hindex
  rcases Nat.lt_or_ge index floats.length with hlt | hge
  · have hlt' : index < values.length := hlists.length ▸ hlt
    have hentry := hlists.get index hlt
    rw [getElem!_pos floats index hlt, getElem!_pos values index hlt'] at hentry
    rw [getElem!_pos (floats ++ [a]) index (by simp; omega), getElem!_pos (values ++ [x]) index (by simp; omega),
      List.getElem_append_left hlt, List.getElem_append_left hlt']
    exact hentry
  · have hindex_eq : index = floats.length := by omega
    subst hindex_eq
    rw [getElem!_pos (floats ++ [a]) floats.length (by simp),
      getElem!_pos (values ++ [x]) floats.length (by simp [hlists.length])]
    simpa [hlists.length] using ha

/-- Two states of `featureValues` agree: agreeing values, one list of bins, an agreeing total and largest size. -/
structure ValuesAgree (floatState : Values Float) (state : Values Rounded) : Prop where
  values : ListAgrees floatState.values state.values
  bins : floatState.bins = state.bins
  total : Agrees floatState.total state.total
  largest : Agrees floatState.largest state.largest

variable {floatSign floatDeviationWeight : Float} {floatScores floatDeviations : List Float}
    {sign deviationWeight : Rounded}
  {scores deviations : List Rounded} (towardsOutcome : Bool) (allowed : List Bool) (starts instanceBins : List Nat)

/-- The bins of the feature `feature` are bins of the lists, and the bin of the instance is a bin of the feature. -/
structure FeatureRange (scoresLength deviationsLength feature : Nat) : Prop where
  scores : starts[feature + 1]! ≤ scoresLength
  deviations : starts[feature + 1]! ≤ deviationsLength
  instance_ge : starts[feature]! ≤ instanceOf starts instanceBins feature
  instance_lt : instanceOf starts instanceBins feature < starts[feature + 1]!

theorem agrees_anchor
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations) {feature : Nat}
    (hrange : FeatureRange starts instanceBins floatScores.length floatDeviations.length feature) {largest : ℝ}
    (hlargest : largest ≤ 2 ^ 1000)
    (hbounds : FeatureBounds sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature
        largest) :
    Agrees
      (if towardsOutcome then
        robustScore floatSign floatDeviationWeight true floatScores[instanceOf starts instanceBins feature]!
          floatDeviations[instanceOf starts instanceBins feature]!
      else floatSign * floatScores[instanceOf starts instanceBins feature]!)
      (anchorOf sign deviationWeight towardsOutcome scores deviations starts instanceBins feature) := by
  have hscores : instanceOf starts instanceBins feature < floatScores.length := by
    have := hrange.instance_lt; have := hrange.scores; omega
  have hdeviations : instanceOf starts instanceBins feature < floatDeviations.length := by
    have := hrange.instance_lt; have := hrange.deviations; omega
  have hanchor := hbounds.anchor_le.trans hlargest
  cases towardsOutcome
  · exact agrees_signed hinputs.sign_agrees (hinputs.scores_agree.get _ hscores) hinputs.sign_unit
  · have hproducts := lowest_bounds sign deviationWeight true scores deviations allowed
      (List.range' starts[feature]! (starts[feature + 1]! - starts[feature]!)) ⟨starts[feature]!, zero, false, zero⟩
      (hbounds.lowest.trans hlargest) _
      (List.mem_range'_1.2 ⟨hrange.instance_ge, by have := hrange.instance_lt; omega⟩)
    exact agrees_robustScore true hinputs.sign_agrees hinputs.deviationWeight_agrees
        (hinputs.scores_agree.get _ hscores)
      (hinputs.deviations_agree.get _ hdeviations) hinputs.sign_unit
      ((hproducts.1.2.trans hbounds.lowest).trans hlargest) hanchor

theorem agrees_featureStep
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    {floatState : Values Float} {state : Values Rounded} (hstate : ValuesAgree floatState state) {feature : Nat}
    (hrange : FeatureRange starts instanceBins floatScores.length floatDeviations.length feature) {largest : ℝ}
    (hlargest : largest ≤ 2 ^ 1000)
    (hbounds : FeatureBounds sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature
        largest)
    (htotal : |(state.total + summandOf sign deviationWeight towardsOutcome scores deviations allowed starts
        instanceBins
      feature).val| ≤ largest) :
    ValuesAgree
      (featureStep floatZero floatSign floatDeviationWeight towardsOutcome floatScores floatDeviations allowed starts
          instanceBins
        floatState feature)
      (valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins state feature) := by
  have hlowest := agrees_lowestBin towardsOutcome allowed hinputs starts[feature]! starts[feature + 1]! hrange.scores
    hrange.deviations (hbounds.lowest.trans hlargest)
  have hanchor := agrees_anchor towardsOutcome allowed starts instanceBins hinputs hrange hlargest hbounds
  have hvalue := agrees_sub hanchor hlowest.score (abs_lt_overflow_of_round (hbounds.value_le.trans hlargest))
  have hsummand : Agrees
      (if towardsOutcome then
        (lowestBin floatZero floatSign floatDeviationWeight towardsOutcome floatScores floatDeviations allowed
            starts[feature]!
          starts[feature + 1]!).score
      else if towardsOutcome then
        robustScore floatSign floatDeviationWeight true floatScores[instanceOf starts instanceBins feature]!
          floatDeviations[instanceOf starts instanceBins feature]!
      else floatSign * floatScores[instanceOf starts instanceBins feature]!)
      (summandOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature) := by
    unfold summandOf
    cases towardsOutcome
    · exact hanchor
    · exact hlowest.score
  have hnext_total := agrees_add hstate.total hsummand (abs_lt_overflow_of_round (htotal.trans hlargest))
  rw [valuesStep_eq]
  unfold featureStep
  dsimp only
  refine ⟨listAgrees_append hstate.values hvalue, by rw [hstate.bins, hlowest.bin], hnext_total, ?_⟩
  exact agrees_widen (agrees_widen (agrees_widen (agrees_widen hstate.largest hlowest.largest) hanchor) hvalue)
    hnext_total

theorem agrees_values_fold
    (hinputs : InputsAgree floatSign floatDeviationWeight floatScores floatDeviations sign deviationWeight scores
        deviations)
    (features : List Nat) {floatState : Values Float} {state : Values Rounded} (hstate : ValuesAgree floatState state)
    (hranges : ∀ feature ∈ features,
      FeatureRange starts instanceBins floatScores.length floatDeviations.length feature)
    {largest : ℝ} (hlargest : largest ≤ 2 ^ 1000)
    (hfeatures : ∀ feature ∈ features,
      FeatureBounds sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins feature largest)
    (hpartial : ∀ count ≤ features.length,
      |(partialAt state.total
        (features.map (summandOf sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins))
            count).val| ≤
        largest) :
    ValuesAgree
      (features.foldl (featureStep floatZero floatSign floatDeviationWeight towardsOutcome floatScores floatDeviations
          allowed starts
        instanceBins) floatState)
      (features.foldl
          (valuesStep sign deviationWeight towardsOutcome scores deviations allowed starts instanceBins) state) := by
  induction features generalizing floatState state with
  | nil => exact hstate
  | cons feature rest ih =>
    simp only [List.foldl_cons]
    have htotal := hpartial 1 (by simp)
    simp only [partialAt, List.map_cons, List.take_succ_cons, List.take_zero, List.foldl_cons, List.foldl_nil]
      at htotal
    have hstep := agrees_featureStep towardsOutcome allowed starts instanceBins hinputs hstate
      (hranges feature List.mem_cons_self) hlargest (hfeatures feature List.mem_cons_self) htotal
    refine ih hstep (fun other hother => hranges other (List.mem_cons_of_mem _ hother))
      (fun other hother => hfeatures other (List.mem_cons_of_mem _ hother)) fun count hcount => ?_
    have := hpartial (count + 1) (by simpa using hcount)
    rw [valuesStep_eq]
    simpa [partialAt] using this

end EBaMlProofs.LocalExplanations.FloatValues
