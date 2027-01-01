import EBaMlProofs.LocalExplanations.Covering
import Mathlib.Analysis.Convex.KreinMilman
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# The vertex of the linear program for a fixed number of margins

This file describes no function of the code. It proves that an optimal vertex of the linear program of the covering
problem gives a sufficient set with at most `m - 1` features more than a smallest set, for `m` margins.

* `relaxation` is the feasible set of the linear program: each feature has a value from `0` to `1`, and each margin
  reaches its need. `need` is positive, so a set that meets each need is sufficient.
* A vertex is an extreme point of this set. `card_fractional_le` says that at most `m` of its values are not integers.
* `support_card_le` is Theorem 35 (a), and `exists_optimal_vertex` says that an optimal vertex exists.
* `meets_of_integers` gives the need for a problem with rational numbers: `1 / q` for the common denominator `q`.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Covering.Problem

variable {ι κ : Type*} [Fintype ι] (P : Problem ι κ) (need : κ → ℝ)

/-- The feasible set of the linear program. -/
def relaxation : Set (ι → ℝ) :=
  {x | (∀ i, 0 ≤ x i) ∧ (∀ i, x i ≤ 1) ∧ ∀ k, need k ≤ P.worst k + ∑ i, P.gain k i * x i}

/-- The features whose value is not an integer. -/
noncomputable def fractional (x : ι → ℝ) : Finset ι := by
  classical exact univ.filter fun i => 0 < x i ∧ x i < 1

/-- The features with a positive value: the set that the vertex gives. -/
noncomputable def support (x : ι → ℝ) : Finset ι := by classical exact univ.filter fun i => 0 < x i

theorem mem_fractional {x : ι → ℝ} {i : ι} : i ∈ fractional x ↔ 0 < x i ∧ x i < 1 := by simp [fractional]

theorem mem_support {x : ι → ℝ} {i : ι} : i ∈ support x ↔ 0 < x i := by simp [support]

variable {P need}

/-- A direction that changes only values that are not integers, and that changes no margin, is zero at a vertex. -/
theorem direction_eq_zero {x : ι → ℝ} (hx : x ∈ (P.relaxation need).extremePoints ℝ) {direction : ι → ℝ}
    (hzero : ∀ i ∉ fractional x, direction i = 0) (hmargins : ∀ k, ∑ i, P.gain k i * direction i = 0) :
    direction = 0 := by
  obtain ⟨⟨hnonneg, hone, hneeds⟩, hextreme⟩ := hx
  -- a step that is small for each feature
  have hstep : ∃ step > 0, ∀ i, step * |direction i| ≤ x i ∧ step * |direction i| ≤ 1 - x i := by
    have hlocal : ∀ i, ∃ step > 0, step * |direction i| ≤ x i ∧ step * |direction i| ≤ 1 - x i := by
      intro i
      by_cases hi : i ∈ fractional x
      · obtain ⟨hpos, hlt⟩ := mem_fractional.1 hi
        have hroom : 0 < min (x i) (1 - x i) := lt_min hpos (sub_pos.2 hlt)
        have hsize : 0 < |direction i| + 1 := by positivity
        have hle : min (x i) (1 - x i) / (|direction i| + 1) * |direction i| ≤ min (x i) (1 - x i) := by
          rw [div_mul_eq_mul_div, div_le_iff₀ hsize]
          exact mul_le_mul_of_nonneg_left (by linarith) hroom.le
        exact ⟨_, div_pos hroom hsize, hle.trans (min_le_left _ _), hle.trans (min_le_right _ _)⟩
      · refine ⟨1, one_pos, ?_⟩
        rw [hzero i hi, abs_zero, mul_zero]
        exact ⟨hnonneg i, sub_nonneg.2 (hone i)⟩
    choose step hpos hleft hright using hlocal
    rcases isEmpty_or_nonempty ι with hempty | hnonempty
    · exact ⟨1, one_pos, fun i => isEmptyElim i⟩
    obtain ⟨least, -, hleast⟩ := exists_min_image univ step univ_nonempty
    exact ⟨step least, hpos least, fun i =>
      ⟨(mul_le_mul_of_nonneg_right (hleast i (mem_univ i)) (abs_nonneg _)).trans (hleft i),
        (mul_le_mul_of_nonneg_right (hleast i (mem_univ i)) (abs_nonneg _)).trans (hright i)⟩⟩
  obtain ⟨step, hpos, hroom⟩ := hstep
  have hmember : ∀ sign : ℝ, |sign| = step → (fun i => x i + sign * direction i) ∈ P.relaxation need := by
    intro sign hsign
    have hbound : ∀ i, |sign * direction i| = step * |direction i| := fun i => by rw [abs_mul, hsign]
    refine ⟨fun i => ?_, fun i => ?_, fun k => ?_⟩
    · have := neg_abs_le (sign * direction i)
      rw [hbound] at this
      linarith [(hroom i).1]
    · have := le_abs_self (sign * direction i)
      rw [hbound] at this
      linarith [(hroom i).2]
    · have hsum : ∑ i, P.gain k i * (x i + sign * direction i) = ∑ i, P.gain k i * x i := by
        have : ∀ i, P.gain k i * (x i + sign * direction i) =
            P.gain k i * x i + sign * (P.gain k i * direction i) := fun i => by ring
        simp only [this]
        rw [sum_add_distrib, ← mul_sum, hmargins k, mul_zero, add_zero]
      rw [hsum]
      exact hneeds k
  have hsame := hextreme (hmember step (abs_of_pos hpos)) (hmember (-step) (by rw [abs_neg, abs_of_pos hpos]))
    ⟨1 / 2, 1 / 2, by norm_num, by norm_num, by norm_num, by
      funext i
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      ring⟩
  funext i
  have hi := congrFun hsame i
  have : step * direction i = 0 := by simpa using hi
  exact (mul_eq_zero.1 this).resolve_left hpos.ne'

/-- At most `m` values of a vertex are not integers, for `m` margins. -/
theorem card_fractional_le [Fintype κ] {x : ι → ℝ} (hx : x ∈ (P.relaxation need).extremePoints ℝ) :
    (fractional x).card ≤ Fintype.card κ := by
  classical
  by_contra hlarge
  push Not at hlarge
  let margins : (fractional x → ℝ) →ₗ[ℝ] (κ → ℝ) :=
    { toFun := fun values k => ∑ i : fractional x, P.gain k i * values i
      map_add' := fun _ _ => funext fun k => by simp [mul_add, sum_add_distrib]
      map_smul' := fun _ _ => funext fun k => by
        simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, mul_sum]
        exact sum_congr rfl fun i _ => by ring }
  have hkernel := LinearMap.ker_ne_bot_of_finrank_lt (f := margins) (by simpa using hlarge)
  obtain ⟨values, hvalues, hne⟩ := Submodule.exists_mem_ne_zero_of_ne_bot hkernel
  refine hne (funext fun i => ?_)
  have hall := direction_eq_zero hx (direction := fun i => if h : i ∈ fractional x then values ⟨i, h⟩ else 0)
    (fun i hi => dite_eq_right hi) fun k => ?_
  · simpa using congrFun hall i
  · have hk : ∑ i : fractional x, P.gain k i * values i = 0 := congrFun (LinearMap.mem_ker.1 hvalues) k
    refine Eq.trans ?_ hk
    rw [← sum_subset (subset_univ (fractional x)) fun i _ hi => by simp [hi], ← sum_attach, univ_eq_attach]
    exact sum_congr rfl fun i _ => by simp

/-- The set of a feasible point is sufficient: its features have at least the gains of the point. -/
theorem support_sufficient (hneed : ∀ k, 0 < need k) {x : ι → ℝ} (hx : x ∈ P.relaxation need) :
    P.Sufficient (support x) := by
  classical
  obtain ⟨hnonneg, hone, hneeds⟩ := hx
  intro k
  refine (hneed k).trans_le ((hneeds k).trans ?_)
  rw [← sum_subset (subset_univ (support x)) fun i _ hi => by
    rw [le_antisymm (not_lt.1 fun h => hi (mem_support.2 h)) (hnonneg i), mul_zero]]
  gcongr with i hi
  exact mul_le_of_le_one_right (P.gain_nonneg k i) (hone i)

/-- A set that meets each need is a feasible point, and its size is the value of the linear program. -/
theorem indicator_mem {G : Finset ι} (hG : ∀ k, need k ≤ P.worst k + ∑ i ∈ G, P.gain k i) :
    ∃ x ∈ P.relaxation need, ∑ i, x i = G.card := by
  classical
  refine ⟨fun i => if i ∈ G then 1 else 0, ⟨fun i => ?_, fun i => ?_, fun k => ?_⟩, by simp⟩
  · dsimp only
    split_ifs <;> norm_num
  · dsimp only
    split_ifs <;> norm_num
  · simpa using hG k

/-- Theorem 35 (a) (the vertex). Let `x` be a vertex of the linear program with the smallest sum. The features with a
positive value form a sufficient set. It has at most `m - 1` features more than each set that meets the needs, for `m`
margins. -/
theorem support_card_le [Fintype κ] (hneed : ∀ k, 0 < need k) {x : ι → ℝ}
    (hx : x ∈ (P.relaxation need).extremePoints ℝ) (hoptimal : ∀ y ∈ P.relaxation need, ∑ i, x i ≤ ∑ i, y i)
    {G : Finset ι} (hG : ∀ k, need k ≤ P.worst k + ∑ i ∈ G, P.gain k i) :
    P.Sufficient (support x) ∧ (support x).card ≤ G.card + (Fintype.card κ - 1) := by
  classical
  refine ⟨support_sufficient hneed hx.1, ?_⟩
  obtain ⟨y, hy, hsum⟩ := indicator_mem hG
  have hvalue : ∑ i, x i ≤ G.card := (hoptimal y hy).trans_eq hsum
  have hsub : fractional x ⊆ support x := fun i hi => mem_support.2 (mem_fractional.1 hi).1
  have hsplit : ∑ i, x i = ∑ i ∈ fractional x, x i + ((support x).card - (fractional x).card : ℕ) := by
    rw [← sum_subset (subset_univ (support x)) fun i _ hi =>
      le_antisymm (not_lt.1 fun h => hi (mem_support.2 h)) (hx.1.1 i), ← sum_sdiff hsub, add_comm]
    congr 1
    rw [← card_sdiff_of_subset hsub, ← nsmul_one, ← sum_const]
    refine sum_congr rfl fun i hi => ?_
    obtain ⟨hpos, hnot⟩ := mem_sdiff.1 hi
    exact le_antisymm (hx.1.2.1 i)
      (not_lt.1 fun h => hnot (mem_fractional.2 ⟨mem_support.1 hpos, h⟩))
  have hcard := card_le_card hsub
  have hfractional := card_fractional_le hx
  rcases (fractional x).eq_empty_or_nonempty with hempty | hnonempty
  · rw [hempty, sum_empty, zero_add, card_empty, Nat.sub_zero] at hsplit
    have : (support x).card ≤ G.card := by exact_mod_cast hsplit ▸ hvalue
    omega
  · have hpos : 0 < ∑ i ∈ fractional x, x i := sum_pos (fun i hi => (mem_fractional.1 hi).1) hnonempty
    have hlt : (support x).card - (fractional x).card < G.card := by
      have : (((support x).card - (fractional x).card : ℕ) : ℝ) < G.card := by linarith
      exact_mod_cast this
    have := card_pos.2 hnonempty
    omega

theorem isCompact_relaxation : IsCompact (P.relaxation need) := by
  refine (isCompact_univ_pi fun _ : ι => isCompact_Icc (a := (0 : ℝ)) (b := 1)).of_isClosed_subset ?_
    fun x hx i _ => ⟨hx.1 i, hx.2.1 i⟩
  simp only [relaxation, Set.ofPred_and, Set.ofPred_forall]
  refine (isClosed_iInter fun i => ?_).inter ((isClosed_iInter fun i => ?_).inter (isClosed_iInter fun k => ?_))
  · exact isClosed_le continuous_const (continuous_apply i)
  · exact isClosed_le (continuous_apply i) continuous_const
  · exact isClosed_le continuous_const (by fun_prop)

/-- An optimal vertex exists if some set meets each need. -/
theorem exists_optimal_vertex {G : Finset ι} (hG : ∀ k, need k ≤ P.worst k + ∑ i ∈ G, P.gain k i) :
    ∃ x ∈ (P.relaxation need).extremePoints ℝ, ∀ y ∈ P.relaxation need, ∑ i, x i ≤ ∑ i, y i := by
  obtain ⟨start, hstart, -⟩ := indicator_mem hG
  have hcontinuous : Continuous fun x : ι → ℝ => ∑ i, x i := by fun_prop
  obtain ⟨best, hbest, hleast⟩ := isCompact_relaxation.exists_isMinOn ⟨start, hstart⟩ hcontinuous.continuousOn
  set face : Set (ι → ℝ) := P.relaxation need ∩ {x | ∑ i, x i = ∑ i, best i} with hface
  have hcompact : IsCompact face := isCompact_relaxation.inter_right (isClosed_eq hcontinuous continuous_const)
  obtain ⟨x, hx⟩ := hcompact.extremePoints_nonempty ⟨best, hbest, rfl⟩
  have hextreme : IsExtreme ℝ (P.relaxation need) face := by
    refine ⟨Set.inter_subset_left, fun first hfirst second hsecond z hz hsegment => ⟨hfirst, ?_⟩⟩
    obtain ⟨weight, other, hweight, hother, hsum, rfl⟩ := hsegment
    have hvalue : ∑ i, (weight • first + other • second) i = weight * ∑ i, first i + other * ∑ i, second i := by
      simp [sum_add_distrib, mul_sum]
    have hz' := hz.2
    rw [Set.mem_ofPred_eq, hvalue] at hz'
    have h₁ : ∑ i, best i ≤ ∑ i, first i := hleast hfirst
    have h₂ : ∑ i, best i ≤ ∑ i, second i := hleast hsecond
    refine le_antisymm ?_ h₁
    have h₃ := mul_le_mul_of_nonneg_left h₂ hother.le
    have h₄ : weight * ∑ i, first i ≤ weight * ∑ i, best i := by
      have : ∑ i, best i = weight * ∑ i, best i + other * ∑ i, best i := by rw [← add_mul, hsum, one_mul]
      linarith
    exact le_of_mul_le_mul_left h₄ hweight
  refine ⟨x, hextreme.extremePoints_subset_extremePoints hx, fun y hy => ?_⟩
  have hsame : ∑ i, x i = ∑ i, best i := hx.1.2
  exact hsame.trans_le (hleast hy)

omit [Fintype ι] in
/-- For rational numbers with the common denominator `q`, a sufficient set meets the need `1 / q`. So Theorem 35 (a)
compares the vertex with each sufficient set. -/
theorem meets_of_integers {denominator : ℕ} (hdenominator : 0 < denominator) {worst : κ → ℤ} {gain : κ → ι → ℤ}
    (hworst : ∀ k, P.worst k = worst k / denominator) (hgain : ∀ k i, P.gain k i = gain k i / denominator)
    {G : Finset ι} (hG : P.Sufficient G) (k : κ) : 1 / (denominator : ℝ) ≤ P.worst k + ∑ i ∈ G, P.gain k i := by
  have hpos : (0 : ℝ) < denominator := by exact_mod_cast hdenominator
  have hsum : P.worst k + ∑ i ∈ G, P.gain k i = ((worst k + ∑ i ∈ G, gain k i : ℤ) : ℝ) / denominator := by
    rw [hworst, sum_congr rfl fun i _ => hgain k i]
    push_cast
    simp only [div_eq_mul_inv, ← sum_mul]
    ring
  have hk := hG k
  rw [hsum] at hk ⊢
  have hinteger : (1 : ℤ) ≤ worst k + ∑ i ∈ G, gain k i := by
    have := (div_pos_iff_of_pos_right hpos).1 hk
    exact_mod_cast this
  exact div_le_div_of_nonneg_right (by exact_mod_cast hinteger) hpos.le

end EBaMlProofs.LocalExplanations.Covering.Problem
