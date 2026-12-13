import EBaMlProofs.LocalExplanations.FloatValues
import EBaMlProofs.LocalExplanations.RoundedCertified

/-!
# The threshold search at `Float` gives the answer of the run at `Rounded`

If the inputs at `Float` agree with valid inputs at `Rounded` (`Matches`), the search at `Float` returns the order,
the bins, the answer and the flag of the run at `Rounded`, and its total agrees (`agrees_thresholdSearch`). So each
theorem about the run at `Rounded` (`RoundedCertified`) is a theorem about the code that runs.
-/

noncomputable section

namespace EBaMlProofs.LocalExplanations.FloatSearch

open EBaMlKernels.RobustScores EBaMlKernels.ThresholdSearch
open EBaMlProofs.LocalExplanations.RoundedRun EBaMlProofs.LocalExplanations.RoundedValues
open EBaMlProofs.LocalExplanations.RoundedOrder EBaMlProofs.LocalExplanations.RoundedSearch
open EBaMlProofs.LocalExplanations.RoundedCertified EBaMlProofs.LocalExplanations.FloatLowest
open EBaMlProofs.LocalExplanations.FloatValues Rounded

theorem abs_lt_of_le_bound {value : ℝ} (hle : |value| ≤ 2 ^ 1000) : |value| < binary64.overflowThreshold :=
  abs_lt_overflow_of_le (hle.trans (pow_le_pow_right₀ (by norm_num) (by norm_num)))

theorem abs_sub_lt {first second : ℝ} (hfirst : |first| ≤ 2 ^ 1000) (hsecond : |second| ≤ 2 ^ 1000) :
    |first - second| < binary64.overflowThreshold := by
  apply abs_lt_overflow_of_le
  calc |first - second| ≤ |first| + |second| := abs_sub _ _
    _ ≤ 2 ^ 1000 + 2 ^ 1000 := add_le_add hfirst hsecond
    _ = 2 ^ 1001 := by rw [← two_mul, ← pow_succ']

theorem abs_add_lt {first second : ℝ} (hfirst : |first| ≤ 2 ^ 1000) (hsecond : |second| ≤ 2 ^ 1000) :
    |first + second| < binary64.overflowThreshold := by
  apply abs_lt_overflow_of_le
  calc |first + second| ≤ |first| + |second| := abs_add_le _ _
    _ ≤ 2 ^ 1000 + 2 ^ 1000 := add_le_add hfirst hsecond
    _ = 2 ^ 1001 := by rw [← two_mul, ← pow_succ']

/-- The `find?` of two predicates that agree on a list. -/
theorem find?_congr {items : List Nat} {first second : Nat → Bool} (hsame : ∀ item ∈ items, first item = second item) :
    items.find? first = items.find? second := by
  induction items with
  | nil => rfl
  | cons item rest ih =>
    rw [List.find?_cons, List.find?_cons, hsame item List.mem_cons_self,
      ih fun other hother => hsame other (List.mem_cons_of_mem _ hother)]

/-- The `all` of two predicates that agree on a list. -/
theorem all_congr {items : List Nat} {first second : Nat → Bool} (hsame : ∀ item ∈ items, first item = second item) :
    items.all first = items.all second := by
  induction items with
  | nil => rfl
  | cons item rest ih =>
    rw [List.all_cons, List.all_cons, hsame item List.mem_cons_self,
      ih fun other hother => hsame other (List.mem_cons_of_mem _ hother)]

/-! ## The order -/

variable {floatValues : List Float} {values : List Rounded}

theorem insertByValue_agree (hlists : ListAgrees floatValues values) {index : Nat}
    (hindex : index < floatValues.length) :
    ∀ sorted : List Nat, (∀ other ∈ sorted, other < floatValues.length) →
      insertByValue floatValues index sorted = insertByValue values index sorted
  | [] => fun _ => rfl
  | other :: rest => fun hsorted => by
    have hiff := le_iff_of_agrees (hlists.get other (hsorted other List.mem_cons_self)) (hlists.get index hindex)
    have hrest := insertByValue_agree hlists hindex rest fun item hitem => hsorted item (List.mem_cons_of_mem _ hitem)
    simp only [insertByValue]
    by_cases hle : values[other]! ≤ values[index]!
    · simp only [hle, hiff.2 hle, ↓reduceIte]
    · have hfloat : ¬floatValues[other]! ≤ floatValues[index]! := fun hfloat => hle (hiff.1 hfloat)
      simp only [hle, hfloat, ↓reduceIte, hrest]

theorem foldr_insert_perm (indices : List Nat) :
    (indices.foldr (insertByValue values) []).Perm indices := by
  have heq : indices.foldr (insertByValue values) [] = indices.insertionSort (valueLE values) := by
    unfold List.insertionSort
    congr
    funext index sorted
    exact RoundedOrder.insertByValue_eq values index sorted
  rw [heq]
  exact List.perm_insertionSort _ _

theorem foldr_insert_agree (hlists : ListAgrees floatValues values) :
    ∀ indices : List Nat, (∀ index ∈ indices, index < floatValues.length) →
      indices.foldr (insertByValue floatValues) [] = indices.foldr (insertByValue values) []
  | [] => fun _ => rfl
  | index :: rest => fun hindices => by
    simp only [List.foldr_cons]
    rw [foldr_insert_agree hlists rest fun item hitem => hindices item (List.mem_cons_of_mem _ hitem)]
    exact insertByValue_agree hlists (hindices index List.mem_cons_self) _ fun item hitem =>
      hindices item (List.mem_cons_of_mem _ ((foldr_insert_perm rest).mem_iff.1 hitem))

theorem sortByValue_agree (hlists : ListAgrees floatValues values) {count : Nat}
    (hcount : count ≤ floatValues.length) : sortByValue floatValues count = sortByValue values count :=
  foldr_insert_agree hlists _ fun index hindex => by
    have := List.mem_range.1 hindex
    omega

/-! ## The partial sums -/

/-- Two states of `prefixSums` agree. -/
structure SumsAgree (floatState : Sums Float) (state : Sums Rounded) : Prop where
  sums : ListAgrees floatState.sums state.sums
  sum : Agrees floatState.sum state.sum
  largest : Agrees floatState.largest state.largest

theorem agrees_sums_fold (hlists : ListAgrees floatValues values) (order : List Nat)
    (horder : ∀ index ∈ order, index < floatValues.length) {floatState : Sums Float} {state : Sums Rounded}
    (hstate : SumsAgree floatState state)
    (hpartial : ∀ count ≤ order.length, |(partialAt state.sum (order.map (values[·]!)) count).val| ≤ 2 ^ 1000) :
    SumsAgree (order.foldl (sumStep floatZero floatValues) floatState) (order.foldl (sumsStep values) state) := by
  induction order generalizing floatState state with
  | nil => exact hstate
  | cons index rest ih =>
    simp only [List.foldl_cons]
    have hnext := hpartial 1 (by simp)
    simp only [partialAt, List.map_cons, List.take_succ_cons, List.take_zero, List.foldl_cons, List.foldl_nil]
      at hnext
    have hsum := agrees_add hstate.sum (hlists.get index (horder index List.mem_cons_self))
      (abs_lt_overflow_of_round hnext)
    refine ih (fun item hitem => horder item (List.mem_cons_of_mem _ hitem))
      ⟨listAgrees_append hstate.sums hsum, hsum, agrees_widen hstate.largest hsum⟩ fun count hcount => ?_
    have := hpartial (count + 1) (by simpa using hcount)
    simpa [partialAt, sumsStep, sumStep] using this

/-! ## The search -/

/-- The inputs of the search at `Float` that are numbers. -/
structure FloatInputs where
  scores : List Float
  deviations : List Float
  sign : Float
  deviationWeight : Float
  offset : Float
  slack : Float
  floor : Float

/-- The numbers of the inputs at `Float` agree with the inputs at `Rounded`, and the bins of each feature are bins of
the lists. -/
structure ValuesMatch (floats : FloatInputs) (input : Inputs) : Prop where
  inputs_agree : InputsAgree floats.sign floats.deviationWeight floats.scores floats.deviations input.sign
      input.deviationWeight input.scores
    input.deviations
  offset_agrees : Agrees floats.offset input.offset
  ranges : ∀ feature < input.featureCount,
    FeatureRange input.starts input.instanceBins floats.scores.length floats.deviations.length feature

/-- The inputs at `Float` agree with the inputs at `Rounded`, the tolerance factors are in `[0, 1]`, and the bins of
each feature are bins of the lists. -/
structure Matches (floats : FloatInputs) (input : Inputs) (slack floor : Rounded) : Prop extends
    ValuesMatch floats input where
  slack_agrees : Agrees floats.slack slack
  floor_agrees : Agrees floats.floor floor
  slack_nonneg : 0 ≤ slack.val
  slack_le : slack.val ≤ 1
  floor_nonneg : 0 ≤ floor.val
  floor_le : floor.val ≤ 1

variable (floats : FloatInputs) (input : Inputs) (slack floor : Rounded)

/-- The values of the features at `Float`. -/
abbrev floatFeatures : Values Float :=
  featureValues floatZero floats.sign floats.deviationWeight input.towardsOutcome floats.scores floats.deviations
      input.allowed
    input.starts input.instanceBins input.featureCount

variable {floats input slack floor}

theorem agrees_features_of {bound : ℝ} (hcovers : input.Covers bound) (hmatch : ValuesMatch floats input) :
    ValuesAgree (floatFeatures floats input) input.features := by
  have hbounds := input.feature_bounds hcovers
  exact agrees_values_fold input.towardsOutcome input.allowed input.starts input.instanceBins hmatch.inputs_agree
    (List.range input.featureCount) ⟨⟨rfl, by simp⟩, rfl, agrees_zero, agrees_zero⟩
    (fun feature hfeature => hmatch.ranges feature (List.mem_range.1 hfeature))
    (hcovers.features_le.trans hcovers.small)
    (fun feature hfeature => hbounds.1 feature (List.mem_range.1 hfeature))
    fun count hcount => hbounds.2 count (by simpa using hcount)

theorem agrees_features (hvalid : input.Valid) (hmatch : Matches floats input slack floor) :
    ValuesAgree (floatFeatures floats input) input.features :=
  agrees_features_of (input.covers_largest hvalid) hmatch.toValuesMatch

set_option exponentiation.threshold 1024 in -- the arithmetic tactics evaluate the overflow bound 2 ^ 1000
theorem agrees_tolerance (hvalid : input.Valid) (hmatch : Matches floats input slack floor) {floatLargest : Float}
    (hlargest : Agrees floatLargest input.largest) :
    Agrees (floats.slack * floatLargest + floats.floor) (tolerance input slack floor) := by
  have hL0 := input.largest_nonneg
  have hL := hvalid.largest
  have hproduct_le : |slack.val * input.largest.val| ≤ 2 ^ 1000 := by
    rw [abs_of_nonneg (mul_nonneg hmatch.slack_nonneg hL0)]
    nlinarith [hmatch.slack_le, hmatch.slack_nonneg]
  have hproduct := agrees_mul hmatch.slack_agrees hlargest (abs_lt_of_le_bound hproduct_le)
  refine agrees_add hproduct hmatch.floor_agrees (abs_lt_overflow_of_le ?_)
  have herror := round_error (slack.val * input.largest.val)
  have hu := unitRoundoff_le
  have hu0 := unitRoundoff_nonneg
  have hη := minSubnormal_le
  have hη0 := minSubnormal_nonneg
  have hround : |RoundedRun.round (slack.val * input.largest.val)| ≤
      2 ^ 1000 + binary64.unitRoundoff * 2 ^ 1000 + binary64.minSubnormal / 2 := by
    have := abs_sub_abs_le_abs_sub (RoundedRun.round (slack.val * input.largest.val)) (slack.val * input.largest.val)
    nlinarith [mul_le_mul_of_nonneg_left hproduct_le hu0]
  simp only [val_mul]
  calc |RoundedRun.round (slack.val * input.largest.val) + floor.val|
      ≤ |RoundedRun.round (slack.val * input.largest.val)| + |floor.val| := abs_add_le _ _
    _ ≤ 2 ^ 1000 + binary64.unitRoundoff * 2 ^ 1000 + binary64.minSubnormal / 2 + 1 := by
      rw [abs_of_nonneg hmatch.floor_nonneg]
      linarith [hmatch.floor_le]
    _ ≤ 2 ^ 1001 := by
      have hbig : (4 : ℝ) ≤ 2 ^ 1000 := by
        calc (4 : ℝ) = 2 ^ 2 := by norm_num
          _ ≤ 2 ^ 1000 := pow_le_pow_right₀ (by norm_num) (by norm_num)
      have hscaled := mul_le_mul_of_nonneg_right hu (le_trans (by norm_num) hbig : (0 : ℝ) ≤ 2 ^ 1000)
      rw [show (2 : ℝ) ^ 1001 = 2 * 2 ^ 1000 from pow_succ' 2 1000]
      generalize (2 : ℝ) ^ 1000 = bound at *
      linarith

variable (floats input) in
/-- The order of the features at `Float`. -/
abbrev floatOrder : List Nat := sortByValue (floatFeatures floats input).values input.featureCount

variable (floats input) in
/-- The partial sums at `Float`. -/
abbrev floatSums : Sums Float := prefixSums floatZero (floatFeatures floats input).values (floatOrder floats input)

variable (floats input) in
/-- The base of the threshold at `Float`. -/
abbrev floatBase : Float := floats.sign * floats.offset + (floatFeatures floats input).total

variable (floats input) in
/-- The threshold at `Float`. -/
abbrev floatThreshold : Float := if input.towardsOutcome then floatZero - floatBase floats input else floatBase floats
    input

variable (floats input) in
/-- The largest size of a value of the run at `Float`. -/
abbrev floatLargest : Float :=
  widen floatZero (widen floatZero (widen floatZero (floatFeatures floats input).largest
      (floatSums floats input).largest)
    (floats.sign * floats.offset)) (floatBase floats input)

theorem agrees_order (hvalid : input.Valid) (hmatch : Matches floats input slack floor) :
    floatOrder floats input = input.order := by
  have hfeatures := agrees_features hvalid hmatch
  exact sortByValue_agree hfeatures.values (by rw [hfeatures.values.length, input.values_length])

theorem agrees_sums (hvalid : input.Valid) (hmatch : Matches floats input slack floor) :
    SumsAgree (floatSums floats input) input.sums := by
  have hfeatures := agrees_features hvalid hmatch
  have hbounds := sums_bounds input.features.values input.order ⟨[zero], zero, zero⟩ (by simp)
    (input.sums_le.trans hvalid.largest)
  have hinitial : ListAgrees [floatZero] [zero] := by
    simpa using listAgrees_append (⟨rfl, by simp⟩ : ListAgrees [] []) agrees_zero
  unfold floatSums
  rw [agrees_order hvalid hmatch]
  refine agrees_sums_fold hfeatures.values input.order (fun index hindex => ?_) ⟨hinitial, agrees_zero, agrees_zero⟩
    fun count hcount => (hbounds count hcount).trans (input.sums_le.trans hvalid.largest)
  rw [hfeatures.values.length, input.values_length]
  exact List.mem_range.1 ((sortByValue_perm input.features.values input.featureCount).mem_iff.1 hindex)

theorem agrees_base_of {bound : ℝ} (hcovers : input.Covers bound) (hmatch : ValuesMatch floats input) :
    Agrees (floatBase floats input) input.base :=
  agrees_add (agrees_signed hmatch.inputs_agree.sign_agrees hmatch.offset_agrees hmatch.inputs_agree.sign_unit)
    (agrees_features_of hcovers hmatch).total
    (abs_lt_overflow_of_round (hcovers.base_bounds.2.trans hcovers.small))

theorem agrees_base (hvalid : input.Valid) (hmatch : Matches floats input slack floor) :
    Agrees (floatBase floats input) input.base :=
  agrees_base_of (input.covers_largest hvalid) hmatch.toValuesMatch

theorem agrees_threshold (hvalid : input.Valid) (hmatch : Matches floats input slack floor) :
    Agrees (floatThreshold floats input) input.threshold := by
  have hbase := agrees_base hvalid hmatch
  by_cases htowards : input.towardsOutcome = true
  · simp only [floatThreshold, Inputs.threshold, htowards, ↓reduceIte]
    refine agrees_sub agrees_zero hbase (abs_lt_of_le_bound ?_)
    rw [val_mk, zero_sub, abs_neg]
    exact (input.base_bounds hvalid).2.trans hvalid.largest
  · simp only [floatThreshold, Inputs.threshold, htowards, Bool.false_eq_true, ↓reduceIte]
    exact hbase

theorem agrees_largest (hvalid : input.Valid) (hmatch : Matches floats input slack floor) :
    Agrees (floatLargest floats input) input.largest :=
  agrees_widen (agrees_widen (agrees_widen (agrees_features hvalid hmatch).largest (agrees_sums hvalid hmatch).largest)
    (agrees_signed hmatch.inputs_agree.sign_agrees hmatch.offset_agrees hmatch.inputs_agree.sign_unit))
    (agrees_base hvalid hmatch)

theorem agrees_passing (hvalid : input.Valid) (hmatch : Matches floats input slack floor) (first : Nat) :
    firstPassing (floatSums floats input).sums (floatThreshold floats input) first =
      firstPassing input.sums.sums input.threshold first := by
  have hsums := (agrees_sums hvalid hmatch).sums
  have hthreshold := agrees_threshold hvalid hmatch
  unfold firstPassing
  rw [hsums.length]
  refine find?_congr fun position hposition => ?_
  rw [agrees_le (hsums.get position (by rw [hsums.length]; exact List.mem_range.1 hposition)) hthreshold]

theorem passing_le (first : Nat) :
    (firstPassing input.sums.sums input.threshold first).getD 0 ≤ input.featureCount := by
  cases hpassing : firstPassing input.sums.sums input.threshold first with
  | none => simp
  | some count =>
    have hmem := List.mem_of_find?_eq_some hpassing
    rw [List.mem_range, sums_length] at hmem
    simp only [Option.getD_some]
    omega

theorem agrees_certified (hvalid : input.Valid) (hmatch : Matches floats input slack floor) (first : Nat) :
    clearOfThreshold (floatSums floats input).sums (floatThreshold floats input)
        (firstPassing (floatSums floats input).sums (floatThreshold floats input) first)
        (floats.slack * floatLargest floats input + floats.floor) =
      clearOfThreshold input.sums.sums input.threshold (firstPassing input.sums.sums input.threshold first)
        (tolerance input slack floor) := by
  have hsums := (agrees_sums hvalid hmatch).sums
  have hthreshold := agrees_threshold hvalid hmatch
  have htolerance := agrees_tolerance hvalid hmatch (agrees_largest hvalid hmatch)
  have hthreshold_le := (threshold_le input hvalid).trans hvalid.largest
  rw [agrees_passing hvalid hmatch first]
  unfold clearOfThreshold
  rw [hsums.length]
  refine all_congr fun position hposition => ?_
  have hlt := List.mem_range.1 hposition
  have hentry := hsums.get position (by rw [hsums.length]; exact hlt)
  have hsum_le := (sum_le hvalid (show position ≤ input.featureCount by rw [sums_length] at hlt; omega)).trans
    hvalid.largest
  have hbelow := agrees_le (agrees_sub hthreshold hentry (abs_sub_lt hthreshold_le hsum_le)) htolerance
  have habove := agrees_le (agrees_sub hentry hthreshold (abs_sub_lt hsum_le hthreshold_le)) htolerance
  unfold clearAt
  split
  · rw [hbelow]
  · split_ifs
    · rw [hbelow]
    · rw [habove]
    · rfl

theorem agrees_total (hvalid : input.Valid) (hmatch : Matches floats input slack floor) (first : Nat) :
    Agrees
      (floatBase floats input +
        (floatSums floats input).sums[(firstPassing (floatSums floats input).sums (floatThreshold floats input)
          first).getD 0]!)
      (input.base + input.sums.sums[(firstPassing input.sums.sums input.threshold first).getD 0]!) := by
  have hsums := (agrees_sums hvalid hmatch).sums
  have hle := passing_le first (input := input)
  rw [agrees_passing hvalid hmatch first]
  have hentry := hsums.get ((firstPassing input.sums.sums input.threshold first).getD 0)
    (by rw [hsums.length, sums_length]; omega)
  exact agrees_add (agrees_base hvalid hmatch) hentry
    (abs_add_lt ((input.base_bounds hvalid).2.trans hvalid.largest) ((sum_le hvalid hle).trans hvalid.largest))

/-- The threshold search at `Float` returns the order, the bins, the answer and the flag of the run at `Rounded`, and
its total agrees with the total of the run at `Rounded`. -/
theorem agrees_thresholdSearch (hvalid : input.Valid) (hmatch : Matches floats input slack floor) (first : Nat) :
    let answer := thresholdSearch floatZero floats.scores floats.deviations input.allowed input.starts
      input.instanceBins input.featureCount floats.sign floats.deviationWeight floats.offset input.towardsOutcome first
          floats.slack
      floats.floor
    answer.order = input.order ∧ answer.bins = input.features.bins ∧
      answer.passing = firstPassing input.sums.sums input.threshold first ∧
      answer.certified = clearOfThreshold input.sums.sums input.threshold
        (firstPassing input.sums.sums input.threshold first) (tolerance input slack floor) ∧
      Agrees answer.total (input.base + input.sums.sums[(firstPassing input.sums.sums input.threshold first).getD 0]!)
  := ⟨agrees_order hvalid hmatch, (agrees_features hvalid hmatch).bins, agrees_passing hvalid hmatch first,
    agrees_certified hvalid hmatch first, agrees_total hvalid hmatch first⟩

end EBaMlProofs.LocalExplanations.FloatSearch
