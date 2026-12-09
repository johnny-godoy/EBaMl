import Mathlib
import EBaMlProofs.Kernels.CoverReduce
import EBaMlProofs.Recourse.Reduction
import EBaMlProofs.GraphSimplification.FloatOrder

/-!
# The Rust kernel K9 keeps the alternatives of Corollary 5

`Recourse/Reduction.lean` proves Corollary 5 for the rules `Useful`, `Dominates` and `Kept` of a problem at `ℝ`. This
file builds that problem from the slice of the gains of kernel K9: `reductionProblem` has one group for each pair of
consecutive bounds, one alternative for each row of the group, and the real value of each gain. A comparison of two
finite `Float` values decides the order of their real values (`float_le_iff`), so the kernel decides the rules exactly.
`reduceCover_eq_kept` says that `reduceCover` at `Float` lists, group after group, the rows of the alternatives that
`Kept` holds for. `rust_reduce_cover_kept` says the same of the Rust function. With Corollary 5, the rows that the
kernel returns keep the existence of a sufficient set and its smallest size.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.CoverReduce
open EBaMlProofs.Kernels.FeatureValues
open EBaMlProofs.GraphSimplification.FloatOrder FP.Native
open EBaMlProofs.Kernels.CoverReduce (Sorted BoundsFit reduce_cover_spec)

namespace EBaMlProofs.Kernels.CoverReduceKept

open ebaml_kernels

/-! ## The problem of the slice -/

/-- The number of rows of the group `group`. -/
def groupSize (bounds : List Nat) (group : Nat) : Nat := bounds[group + 1]! - bounds[group]!

/-- The problem of the gains: the group `group` holds the rows from `bounds[group]` to `bounds[group + 1]`, and the
gain of an alternative is the real value of its gain in the slice. The costs are `1`. -/
noncomputable def reductionProblem (value : Nat → ℝ) (marginCount : Nat) (worst : Fin marginCount → ℝ)
    (bounds : List Nat) :
    Recourse.Problem (Fin (bounds.length - 1)) (fun group => Fin (groupSize bounds group.val)) (Fin marginCount) where
  worst := worst
  gain group alternative margin := value ((bounds[group.val]! + alternative.val) * marginCount + margin.val)
  cost _ _ := 1
  cost_pos _ _ := one_pos

/-- The position of an alternative in its group. -/
def position (bounds : List Nat) : ∀ group : Fin (bounds.length - 1), Fin (groupSize bounds group.val) → ℕ :=
  fun _ alternative => alternative.val

variable {gains : List Float} {marginCount : Nat} {bounds : List Nat} {value : Nat → ℝ}

/-! ## One test at a time -/

/-- The kernel reads a finite gain: a test of the kernel decides the order of the real values. -/
theorem gain_le_iff (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    {first second : Nat} (hfirst : first < gains.length) (hsecond : second < gains.length) :
    gains[first]! ≤ gains[second]! ↔ value first ≤ value second :=
  float_le_iff (hvalue first hfirst) (hvalue second hsecond)

theorem gain_le_zero_iff (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    {index : Nat} (hindex : index < gains.length) :
    gains[index]! ≤ FeatureValues.zero ↔ value index ≤ 0 :=
  float_le_iff (hvalue index hindex) floatValue_zero

theorem gainAt_le_iff (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    {first second margin : Nat} (hfirst : first * marginCount + margin < gains.length)
    (hsecond : second * marginCount + margin < gains.length) :
    gainAt gains marginCount first margin ≤ gainAt gains marginCount second margin ↔
      value (first * marginCount + margin) ≤ value (second * marginCount + margin) :=
  gain_le_iff hvalue hfirst hsecond

theorem gainAt_le_zero_iff (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    {row margin : Nat} (hindex : row * marginCount + margin < gains.length) :
    gainAt gains marginCount row margin ≤ FeatureValues.zero ↔ value (row * marginCount + margin) ≤ 0 :=
  gain_le_zero_iff hvalue hindex

theorem index_lt {row margin : Nat} (hrow : row * marginCount + marginCount ≤ gains.length)
    (hmargin : margin < marginCount) : row * marginCount + margin < gains.length := by
  omega

/-- `rowUseful` decides `Useful`. -/
theorem rowUseful_iff (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    {row : Nat} (hrow : row * marginCount + marginCount ≤ gains.length) :
    rowUseful FeatureValues.zero gains marginCount row = true ↔
      ∃ margin : Fin marginCount, 0 < value (row * marginCount + margin.val) := by
  simp only [rowUseful, List.any_eq_true, List.mem_range, Bool.not_eq_eq_eq_not, Bool.not_true,
    decide_eq_false_iff_not]
  constructor
  · rintro ⟨margin, hmargin, hnot⟩
    rw [gainAt_le_zero_iff hvalue (index_lt hrow hmargin), not_le] at hnot
    exact ⟨⟨margin, hmargin⟩, hnot⟩
  · rintro ⟨margin, hpos⟩
    refine ⟨margin.val, margin.isLt, ?_⟩
    rw [gainAt_le_zero_iff hvalue (index_lt hrow margin.isLt), not_le]
    exact hpos

/-- `rowDominates` decides `Dominates`. -/
theorem rowDominates_iff (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    {stronger weaker : Nat} (hstronger : stronger * marginCount + marginCount ≤ gains.length)
    (hweaker : weaker * marginCount + marginCount ≤ gains.length) :
    rowDominates gains marginCount stronger weaker = true ↔
      (∀ margin : Fin marginCount,
        value (weaker * marginCount + margin.val) ≤ value (stronger * marginCount + margin.val)) ∧
      ((∃ margin : Fin marginCount,
        value (weaker * marginCount + margin.val) < value (stronger * marginCount + margin.val)) ∨
        stronger < weaker) := by
  simp only [rowDominates, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true, List.any_eq_true, List.mem_range,
    decide_eq_true_eq, Bool.not_eq_eq_eq_not, Bool.not_true, decide_eq_false_iff_not]
  constructor
  · rintro ⟨hall, hsome⟩
    refine ⟨fun margin => ?_, ?_⟩
    · exact (gainAt_le_iff hvalue (index_lt hweaker margin.isLt) (index_lt hstronger margin.isLt)).mp
        (hall margin.val margin.isLt)
    · rcases hsome with hlt | ⟨margin, hmargin, hnot⟩
      · exact Or.inr hlt
      · rw [gainAt_le_iff hvalue (index_lt hstronger hmargin) (index_lt hweaker hmargin), not_le] at hnot
        exact Or.inl ⟨⟨margin, hmargin⟩, hnot⟩
  · rintro ⟨hall, hsome⟩
    refine ⟨fun margin hmargin => ?_, ?_⟩
    · exact (gainAt_le_iff hvalue (index_lt hweaker hmargin) (index_lt hstronger hmargin)).mpr
        (hall ⟨margin, hmargin⟩)
    · rcases hsome with ⟨margin, hlt⟩ | hlt
      · refine Or.inr ⟨margin.val, margin.isLt, ?_⟩
        rw [gainAt_le_iff hvalue (index_lt hstronger margin.isLt) (index_lt hweaker margin.isLt), not_le]
        exact hlt
      · exact Or.inl hlt

/-! ## The kept rows of one group -/

/-- A row of a group has its gains inside the slice. -/
theorem row_fits (hfit : ∀ bound ∈ bounds, bound * marginCount ≤ gains.length) (group : Fin (bounds.length - 1))
    (alternative : Fin (groupSize bounds group.val)) :
    (bounds[group.val]! + alternative.val) * marginCount + marginCount ≤ gains.length := by
  have hgroup : group.val + 1 < bounds.length := by omega
  have hstop := hfit bounds[group.val + 1]! (by rw [getElem!_pos bounds _ hgroup]; exact List.getElem_mem _)
  have hlt : bounds[group.val]! + alternative.val < bounds[group.val + 1]! := by
    have := alternative.isLt
    simp only [groupSize] at this
    omega
  have := Nat.mul_le_mul_right marginCount (Nat.succ_le_of_lt hlt)
  rw [Nat.succ_mul] at this
  omega

variable (worst : Fin marginCount → ℝ)

/-- `rowKept` decides `Kept`. -/
theorem rowKept_iff (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    (hfit : ∀ bound ∈ bounds, bound * marginCount ≤ gains.length) (group : Fin (bounds.length - 1))
    (alternative : Fin (groupSize bounds group.val)) :
    rowKept FeatureValues.zero gains marginCount bounds[group.val]! bounds[group.val + 1]!
        (bounds[group.val]! + alternative.val) = true ↔
      (reductionProblem value marginCount worst bounds).Kept (position bounds) group alternative := by
  have hrow := row_fits hfit group alternative
  simp only [rowKept, Bool.and_eq_true, Bool.not_eq_eq_eq_not, Bool.not_true, List.any_eq_false,
    List.mem_range'_1, Recourse.Problem.Kept, Recourse.Problem.Useful,
    Recourse.Problem.Dominates, reductionProblem, position, rowUseful_iff hvalue hrow]
  apply and_congr_right
  intro _
  constructor
  · rintro hnone ⟨other, huseful, hdominates⟩
    have hother := row_fits hfit group other
    have hsize := other.isLt
    simp only [groupSize] at hsize
    apply hnone (bounds[group.val]! + other.val) ⟨by omega, by omega⟩
    refine ⟨(rowUseful_iff hvalue hother).mpr huseful, (rowDominates_iff hvalue hother hrow).mpr
      ⟨hdominates.1, ?_⟩⟩
    rcases hdominates.2 with hlt | hlt
    · exact Or.inl hlt
    · exact Or.inr (by omega)
  · intro hnone candidate hcandidate hboth
    obtain ⟨hlow, hhigh⟩ := hcandidate
    have hsize : candidate - bounds[group.val]! < groupSize bounds group.val := by
      simp only [groupSize]
      omega
    have hcandidate_eq : candidate = bounds[group.val]! + (⟨candidate - bounds[group.val]!, hsize⟩ :
        Fin (groupSize bounds group.val)).val := by
      simp only
      omega
    have hother := row_fits hfit group ⟨candidate - bounds[group.val]!, hsize⟩
    rw [hcandidate_eq] at hboth
    obtain ⟨huseful, hdominates⟩ := hboth
    rw [rowUseful_iff hvalue hother] at huseful
    rw [rowDominates_iff hvalue hother hrow] at hdominates
    refine hnone ⟨⟨candidate - bounds[group.val]!, hsize⟩, huseful, hdominates.1, ?_⟩
    rcases hdominates.2 with hlt | hlt
    · exact Or.inl hlt
    · exact Or.inr (by omega)

open Classical in
/-- `keptRows` lists the rows of the kept alternatives of one group, in order. -/
theorem keptRows_eq_kept (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    (hfit : ∀ bound ∈ bounds, bound * marginCount ≤ gains.length) (group : Fin (bounds.length - 1)) :
    keptRows FeatureValues.zero gains marginCount bounds[group.val]! bounds[group.val + 1]! =
      ((List.finRange (groupSize bounds group.val)).filter fun alternative =>
        decide ((reductionProblem value marginCount worst bounds).Kept (position bounds) group alternative)).map
          fun alternative => bounds[group.val]! + alternative.val := by
  have hrange : List.range' bounds[group.val]! (bounds[group.val + 1]! - bounds[group.val]!) =
      (List.finRange (groupSize bounds group.val)).map fun alternative => bounds[group.val]! + alternative.val := by
    rw [List.range'_eq_map_range, ← List.map_coe_finRange_eq_range, List.map_map]
    rfl
  rw [keptRows, hrange, List.filter_map]
  congr 1
  apply List.filter_congr
  intro alternative _
  simp only [Function.comp_apply]
  rw [Bool.eq_iff_iff, decide_eq_true_iff]
  exact rowKept_iff worst hvalue hfit group alternative

/-! ## The groups -/

theorem foldl_append_eq_flatMap (step : Nat → List Nat) (kept : List Nat) (groups : List Nat) :
    groups.foldl (fun kept group => kept ++ step group) kept = kept ++ groups.flatMap step := by
  induction groups generalizing kept with
  | nil => simp
  | cons group rest ih => simp [ih, List.append_assoc]

open Classical in
/-- Kernel K9 at `Float` lists, group after group, the rows of the alternatives that `Kept` holds for. -/
theorem reduceCover_eq_kept (hvalue : ∀ index < gains.length, floatValue gains[index]! = some (value index))
    (hfit : ∀ bound ∈ bounds, bound * marginCount ≤ gains.length) :
    reduceCover FeatureValues.zero gains marginCount bounds =
      (List.finRange (bounds.length - 1)).flatMap fun group =>
        ((List.finRange (groupSize bounds group.val)).filter fun alternative =>
          decide ((reductionProblem value marginCount worst bounds).Kept (position bounds) group alternative)).map
            fun alternative => bounds[group.val]! + alternative.val := by
  rw [reduceCover, foldl_append_eq_flatMap, List.nil_append, ← List.map_coe_finRange_eq_range, List.flatMap_map]
  congr 1
  funext group
  exact keptRows_eq_kept worst hvalue hfit group

open Classical in
/-- The Rust kernel K9 returns, group after group, the rows of the alternatives that `Kept` holds for. With
`smallest_plan_iff_kept` and `exists_plan_iff_kept` of Corollary 5, these rows keep the existence of a sufficient set
and its smallest size. -/
theorem rust_reduce_cover_kept (gains : Slice Float) (margin_count : Usize) (bounds : Slice Usize)
    (worst : Fin margin_count.val → ℝ)
    (hvalue : ∀ index < gains.length, floatValue gains.val[index]! = some (value index))
    (hsorted : Sorted bounds) (hfit : BoundsFit gains margin_count bounds) :
    reduce_cover gains margin_count bounds ⦃ result =>
      result.val.map (·.val) =
        (List.finRange ((bounds.val.map (·.val)).length - 1)).flatMap fun group =>
          ((List.finRange (groupSize (bounds.val.map (·.val)) group.val)).filter fun alternative =>
            decide ((reductionProblem value margin_count.val worst (bounds.val.map (·.val))).Kept
              (position (bounds.val.map (·.val))) group alternative)).map
              fun alternative => (bounds.val.map (·.val))[group.val]! + alternative.val ⦄ := by
  apply WP.spec_mono (reduce_cover_spec gains margin_count bounds hsorted hfit)
  intro result hresult
  rw [hresult]
  apply reduceCover_eq_kept worst hvalue
  intro bound hbound
  obtain ⟨original, horiginal, rfl⟩ := List.mem_map.mp hbound
  exact hfit original horiginal

end EBaMlProofs.Kernels.CoverReduceKept
