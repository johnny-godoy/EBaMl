import EBaMlProofs.LocalExplanations.Covering
import EBaMlProofs.LocalExplanations.Hardness
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# The ratio of the greedy for several margins

This file is the model of `greedy_cover` in `src/ebaml/local/covering_greedy.py` for a problem with one alternative in
each group and with gains that are not negative. This is the problem of the sufficient reason.

* `need` is a positive number for each margin. The code takes `MARGIN_EPSILON` times the size of the numbers of the
  margin. `deficit` and `missing` are what a margin and a set lack, and `rise` is the gain of `_coverage_gain`.
* `rise_antitone` says that the gain of a feature never grows when the set grows. The lazy evaluation relies on it.
* `Reached` describes the sets that the search reaches: each pick has the largest gain, and the search stops at a
  sufficient set. `exists_reached_sufficient` says that the search finds a sufficient set.
* `missing_le` is the step of Chvátal and of Wolsey: each pick closes a part `1 / g` of what the set lacks, for each
  set of `g` features that meets every need.
* `reached_card_le`, `greedy_ratio`, `greedy_ratio_scale` and `greedy_ratio_cover` are Theorem 34.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Covering.Problem

variable {ι κ : Type*} (P : Problem ι κ) (need : κ → ℝ)

/-- What a margin lacks to reach its need when no feature is fixed. -/
def deficit (k : κ) : ℝ := need k - P.worst k

/-- The sum of the gains of a set for a margin. -/
def covered (F : Finset ι) (k : κ) : ℝ := ∑ i ∈ F, P.gain k i

/-- The set brings each margin to its need. -/
def Meets (F : Finset ι) : Prop := ∀ k, need k ≤ P.worst k + P.covered F k

/-- The part of the deficit of a margin that the set does not cover. A margin with no deficit lacks nothing. -/
noncomputable def missingPart (F : Finset ι) (k : κ) : ℝ :=
  if 0 < P.deficit need k then max (P.deficit need k - P.covered F k) 0 / P.deficit need k else 0

/-- The gain of a feature for a margin, as a part of the deficit. -/
noncomputable def risePart (F : Finset ι) (i : ι) (k : κ) : ℝ :=
  if 0 < P.deficit need k then min (P.gain k i) (max (P.deficit need k - P.covered F k) 0) / P.deficit need k else 0

/-- What a set lacks: the sum of the missing parts of the margins. -/
noncomputable def missing [Fintype κ] (F : Finset ι) : ℝ := ∑ k, P.missingPart need F k

/-- The gain of coverage of a feature. -/
noncomputable def rise [Fintype κ] (F : Finset ι) (i : ι) : ℝ := ∑ k, P.risePart need F i k

theorem covered_nonneg (F : Finset ι) (k : κ) : 0 ≤ P.covered F k := sum_nonneg fun i _ => P.gain_nonneg k i

theorem covered_mono {F G : Finset ι} (h : F ⊆ G) (k : κ) : P.covered F k ≤ P.covered G k :=
  sum_le_sum_of_subset_of_nonneg h fun i _ _ => P.gain_nonneg k i

theorem missingPart_nonneg (F : Finset ι) (k : κ) : 0 ≤ P.missingPart need F k := by
  unfold missingPart
  split_ifs with h
  · exact div_nonneg (le_max_right _ _) h.le
  · exact le_rfl

theorem missingPart_le_one (F : Finset ι) (k : κ) : P.missingPart need F k ≤ 1 := by
  unfold missingPart
  split_ifs with h
  · exact (div_le_one h).2 (max_le (sub_le_self _ (P.covered_nonneg F k)) h.le)
  · exact zero_le_one

/-- The gain of a feature is the amount by which what the set lacks falls. -/
theorem missingPart_insert [DecidableEq ι] {F : Finset ι} {i : ι} (hi : i ∉ F) (k : κ) :
    P.missingPart need (insert i F) k = P.missingPart need F k - P.risePart need F i k := by
  unfold missingPart risePart
  split_ifs with h
  · rw [← sub_div, covered, sum_insert hi, ← covered]
    congr 1
    have hgain := P.gain_nonneg k i
    rcases le_total (P.deficit need k - P.covered F k) 0 with hle | hle
    · rw [max_eq_right hle, max_eq_right (by linarith), min_eq_right hgain, sub_zero]
    · rw [max_eq_left hle]
      rcases le_total (P.gain k i) (P.deficit need k - P.covered F k) with hle' | hle'
      · rw [min_eq_left hle', max_eq_left (by linarith)]
        ring
      · rw [min_eq_right hle', max_eq_right (by linarith), sub_self]
  · simp

/-- The gain of a feature never grows when the set grows. So the last gain of a feature is an upper bound of its gain,
and the lazy search picks what the plain search picks. -/
theorem rise_antitone [Fintype κ] {F G : Finset ι} (h : F ⊆ G) (i : ι) : P.rise need G i ≤ P.rise need F i := by
  refine sum_le_sum fun k _ => ?_
  unfold risePart
  split_ifs with hdeficit
  · have := P.covered_mono h k
    gcongr
  · exact le_rfl

/-- The features of a set close together at least what one amount asks for, if their sum is that large. -/
theorem le_sum_min (G : Finset ι) (gain : ι → ℝ) (hgain : ∀ i, 0 ≤ gain i) {amount : ℝ} (hamount : 0 ≤ amount)
    (h : amount ≤ ∑ i ∈ G, gain i) : amount ≤ ∑ i ∈ G, min (gain i) amount := by
  by_cases hlarge : ∃ i ∈ G, amount ≤ gain i
  · obtain ⟨i, hi, hle⟩ := hlarge
    exact (min_eq_right hle).ge.trans
      (single_le_sum (f := fun i => min (gain i) amount) (fun j _ => le_min (hgain j) hamount) hi)
  · push Not at hlarge
    exact h.trans_eq (sum_congr rfl fun i hi => (min_eq_left (hlarge i hi).le).symm)

/-- The features of a set that meets every need close together everything that another set lacks. -/
theorem missing_le_sum_rise [Fintype κ] [DecidableEq ι] {G : Finset ι} (hG : P.Meets need G) (F : Finset ι) :
    P.missing need F ≤ ∑ i ∈ G \ F, P.rise need F i := by
  unfold missing rise
  rw [sum_comm]
  refine sum_le_sum fun k _ => ?_
  unfold missingPart risePart
  split_ifs with h
  · simp only [div_eq_mul_inv]
    rw [← sum_mul]
    refine mul_le_mul_of_nonneg_right ?_ (inv_nonneg.2 h.le)
    refine le_sum_min _ _ (P.gain_nonneg k) (le_max_right _ _) (max_le ?_ (sum_nonneg fun i _ => P.gain_nonneg k i))
    have hunion : P.covered G k ≤ P.covered F k + ∑ i ∈ G \ F, P.gain k i := by
      rw [covered, covered, ← sum_union disjoint_sdiff]
      exact P.covered_mono (by rw [union_sdiff_self_eq_union]; exact subset_union_right) k
    have := hG k
    unfold deficit
    linarith
  · simp

/-- The sets that the search reaches. It starts with no feature. While the set is not sufficient, it adds a feature with
the largest gain, and this gain is positive. -/
inductive Reached [Fintype κ] [DecidableEq ι] : Finset ι → Prop
  | start : Reached ∅
  | pick {F : Finset ι} {i : ι} (before : Reached F) (insufficient : ¬ P.Sufficient F) (unused : i ∉ F)
      (positive : 0 < P.rise need F i) (largest : ∀ j ∉ F, P.rise need F j ≤ P.rise need F i) : Reached (insert i F)

variable {P need}

/-- A pick closes at least a part `1 / g` of what the set lacks. -/
theorem missing_pick [Fintype κ] [DecidableEq ι] {G F : Finset ι} (hG : P.Meets need G) (hcard : 0 < G.card) {i : ι}
    (unused : i ∉ F) (positive : 0 < P.rise need F i) (largest : ∀ j ∉ F, P.rise need F j ≤ P.rise need F i) :
    P.missing need (insert i F) ≤ P.missing need F * (1 - 1 / G.card) := by
  have hsum : P.missing need F ≤ G.card * P.rise need F i :=
    calc P.missing need F ≤ ∑ j ∈ G \ F, P.rise need F j := P.missing_le_sum_rise need hG F
      _ ≤ ∑ _j ∈ G \ F, P.rise need F i := sum_le_sum fun j hj => largest j (mem_sdiff.1 hj).2
      _ = (G \ F).card * P.rise need F i := by rw [sum_const, nsmul_eq_mul]
      _ ≤ G.card * P.rise need F i := by gcongr; exact sdiff_subset
  have hinsert : P.missing need (insert i F) = P.missing need F - P.rise need F i := by
    unfold missing rise
    rw [← sum_sub_distrib]
    exact sum_congr rfl fun k _ => P.missingPart_insert need unused k
  have hpos : (0 : ℝ) < G.card := by exact_mod_cast hcard
  have hle : P.missing need F / G.card ≤ P.rise need F i := (div_le_iff₀' hpos).2 hsum
  rw [hinsert, mul_sub, mul_one, mul_one_div]
  linarith

/-- What the set lacks falls by the same factor at each pick. -/
theorem missing_le [Fintype κ] [DecidableEq ι] {G F : Finset ι} (hG : P.Meets need G) (hcard : 0 < G.card)
    (hF : P.Reached need F) : P.missing need F ≤ Fintype.card κ * (1 - 1 / G.card : ℝ) ^ F.card := by
  have hone : (1 : ℝ) / G.card ≤ 1 := (div_le_one (by exact_mod_cast hcard)).2 (by exact_mod_cast hcard)
  induction hF with
  | start =>
    rw [card_empty, pow_zero, mul_one]
    exact (sum_le_sum fun k _ => P.missingPart_le_one need ∅ k).trans_eq (by simp)
  | pick before insufficient unused positive largest ih =>
    rw [card_insert_of_notMem unused, pow_succ, ← mul_assoc]
    exact (missing_pick hG hcard unused positive largest).trans (mul_le_mul_of_nonneg_right ih (sub_nonneg.2 hone))

/-- A set that meets every need is sufficient, because each need is positive. -/
theorem Meets.sufficient {G : Finset ι} (hneed : ∀ k, 0 < need k) (hG : P.Meets need G) : P.Sufficient G :=
  fun k => (hneed k).trans_le (hG k)

/-- While the set is not sufficient, it lacks at least the smallest quotient of a need and its deficit. -/
theorem least_le_missing [Fintype κ] (hneed : ∀ k, 0 < need k) {least : ℝ}
    (hleast : ∀ k, P.worst k ≤ 0 → least ≤ need k / P.deficit need k) {F : Finset ι} (hF : ¬ P.Sufficient F) :
    least ≤ P.missing need F := by
  simp only [Sufficient, not_forall, not_lt] at hF
  obtain ⟨k, hk⟩ := hF
  have hcovered := P.covered_nonneg F k
  rw [← covered] at hk
  have hdeficit : 0 < P.deficit need k := by unfold deficit; linarith [hneed k]
  refine (hleast k (by linarith)).trans (le_trans ?_
    (single_le_sum (f := P.missingPart need F) (fun j _ => P.missingPart_nonneg need F j) (mem_univ k)))
  rw [missingPart, ite_eq_left hdeficit]
  refine div_le_div_of_nonneg_right (le_max_of_le_left ?_) hdeficit.le
  unfold deficit
  linarith

/-- While the set is not sufficient, some unused feature has a positive gain. So the search does not stop too early. -/
theorem exists_pick [Fintype κ] (hneed : ∀ k, 0 < need k) {G : Finset ι} (hG : P.Meets need G)
    {F : Finset ι} (hF : ¬ P.Sufficient F) : ∃ i ∈ G, i ∉ F ∧ 0 < P.rise need F i := by
  classical
  by_contra hnone
  push Not at hnone
  simp only [Sufficient, not_forall, not_lt] at hF
  obtain ⟨k, hk⟩ := hF
  have hlacks : P.missing need F ≤ 0 := (P.missing_le_sum_rise need hG F).trans
    (sum_nonpos fun i hi => hnone i (mem_sdiff.1 hi).1 (mem_sdiff.1 hi).2)
  have hk' : P.covered F k ≤ -P.worst k := by unfold covered; linarith
  have hcovered := P.covered_nonneg F k
  have hdeficit : 0 < P.deficit need k := by unfold deficit; linarith [hneed k]
  have hpart : 0 < P.missingPart need F k := by
    rw [missingPart, ite_eq_left hdeficit]
    exact div_pos (lt_max_of_lt_left (by unfold deficit; linarith [hneed k])) hdeficit
  have hle : P.missingPart need F k ≤ P.missing need F :=
    single_le_sum (f := P.missingPart need F) (fun j _ => P.missingPart_nonneg need F j) (mem_univ k)
  exact absurd (hpart.trans_le hle) (not_lt.2 hlacks)

/-- The search finds a sufficient set if some set meets every need. -/
theorem exists_reached_sufficient [Fintype κ] [Finite ι] [DecidableEq ι] (hneed : ∀ k, 0 < need k) {G : Finset ι}
    (hG : P.Meets need G) : ∃ F, P.Reached need F ∧ P.Sufficient F := by
  have := Fintype.ofFinite ι
  by_contra hnone
  push Not at hnone
  have hall : ∀ count : ℕ, ∃ F, P.Reached need F ∧ F.card = count := by
    intro count
    induction count with
    | zero => exact ⟨∅, .start, card_empty⟩
    | succ count ih =>
      obtain ⟨F, hF, rfl⟩ := ih
      obtain ⟨i, -, hi, hpositive⟩ := exists_pick hneed hG (hnone F hF)
      obtain ⟨best, hbest, hlargest⟩ := exists_max_image (univ \ F) (P.rise need F) ⟨i, by simpa using hi⟩
      have hunused : best ∉ F := (mem_sdiff.1 hbest).2
      exact ⟨insert best F, .pick hF (hnone F hF) hunused (hpositive.trans_le (hlargest i (by simpa using hi)))
        fun j hj => hlargest j (by simpa using hj), card_insert_of_notMem hunused⟩
  obtain ⟨F, -, hcard⟩ := hall (Fintype.card ι + 1)
  have := F.card_le_univ
  omega

/-- Theorem 34 (a) (the size of the greedy set). Let the empty set not be sufficient, and let `least` be a positive
number that each set lacks that is not sufficient. The search reaches only sets with at most `1 + g * ln (m / least)`
features, for the number `m` of margins and for each set of `g` features that meets every need. -/
theorem reached_card_le [Fintype κ] [DecidableEq ι] (hneed : ∀ k, 0 < need k) (hempty : ¬ P.Sufficient ∅) {least : ℝ}
    (hleast : 0 < least) (hlacks : ∀ F : Finset ι, ¬ P.Sufficient F → least ≤ P.missing need F) {G F : Finset ι}
    (hG : P.Meets need G) (hF : P.Reached need F) :
    (F.card : ℝ) ≤ 1 + G.card * Real.log (Fintype.card κ / least) := by
  have hcard : 0 < G.card := card_pos.2 (nonempty_iff_ne_empty.2 fun h => hempty (h ▸ hG.sufficient hneed))
  have hpos : (0 : ℝ) < G.card := by exact_mod_cast hcard
  have hmargins : least ≤ Fintype.card κ := (hlacks _ hempty).trans
    ((sum_le_sum fun k _ => P.missingPart_le_one need _ k).trans_eq (by simp))
  cases hF with
  | start =>
    have := mul_nonneg hpos.le (Real.log_nonneg ((one_le_div hleast).2 hmargins))
    rw [card_empty, Nat.cast_zero]
    linarith
  | @pick before i hbefore insufficient unused positive largest =>
    have hfactor : (1 - 1 / G.card : ℝ) ^ before.card ≤ Real.exp (-(before.card / G.card)) := by
      have hone : (1 : ℝ) / G.card ≤ 1 := (div_le_one hpos).2 (by exact_mod_cast hcard)
      refine (pow_le_pow_left₀ (sub_nonneg.2 hone) (Real.one_sub_le_exp_neg (1 / G.card)) _).trans_eq ?_
      rw [← Real.exp_nat_mul]
      congr 1
      ring
    have hchain : least ≤ Fintype.card κ * Real.exp (-(before.card / G.card)) :=
      (hlacks _ insufficient).trans ((missing_le hG hcard hbefore).trans
        (mul_le_mul_of_nonneg_left hfactor (Nat.cast_nonneg _)))
    have hlog := Real.log_le_log hleast hchain
    rw [Real.log_mul (hleast.trans_le hmargins).ne' (Real.exp_ne_zero _), Real.log_exp] at hlog
    have hsteps : (before.card : ℝ) / G.card ≤ Real.log (Fintype.card κ / least) := by
      rw [Real.log_div (hleast.trans_le hmargins).ne' hleast.ne']
      linarith
    rw [card_insert_of_notMem unused, Nat.cast_succ]
    linarith [(div_le_iff₀' hpos).1 hsteps]

/-- Theorem 34 (b) (the result of the code). The search ends at a sufficient set, and the removal pass makes it minimal.
If the empty set is not sufficient, the result has at most `1 + g * ln (m / least)` features. The number `least` is at
most the quotient of the need and the deficit of each margin whose worst case is not positive. -/
theorem greedy_ratio [Fintype κ] [DecidableEq ι] (hneed : ∀ k, 0 < need k) (hempty : ¬ P.Sufficient ∅) {least : ℝ}
    (hpositive : 0 < least) (hleast : ∀ k, P.worst k ≤ 0 → least ≤ need k / P.deficit need k) {G F : Finset ι}
    (hG : P.Meets need G) (hF : P.Reached need F) (hsufficient : P.Sufficient F) {order : List ι}
    (horder : ∀ i ∈ F, i ∈ order) :
    P.Sufficient (P.prune order F) ∧
      ((P.prune order F).card : ℝ) ≤ 1 + G.card * Real.log (Fintype.card κ / least) := by
  obtain ⟨hresult, hsub, -⟩ := P.prune_minimal hsufficient horder
  refine ⟨hresult, le_trans (by exact_mod_cast card_le_card hsub)
    (reached_card_le hneed hempty hpositive (fun _ => least_le_missing hneed hleast) hG hF)⟩

/-- Theorem 34 (c) (the needs of the code). The need of a margin is `epsilon` times a size that is at least the size of
its worst case. Then `epsilon / (1 + epsilon)` is a positive number that each insufficient set lacks. -/
theorem greedy_ratio_scale [Fintype κ] [DecidableEq ι] {epsilon : ℝ} (hepsilon : 0 < epsilon) {scale : κ → ℝ}
    (hscale : ∀ k, 0 < scale k) (hworst : ∀ k, -P.worst k ≤ scale k) (hempty : ¬ P.Sufficient ∅) {G F : Finset ι}
    (hG : P.Meets (fun k => epsilon * scale k) G) (hF : P.Reached (fun k => epsilon * scale k) F)
    (hsufficient : P.Sufficient F) {order : List ι} (horder : ∀ i ∈ F, i ∈ order) :
    P.Sufficient (P.prune order F) ∧ ((P.prune order F).card : ℝ) ≤
      1 + G.card * Real.log (Fintype.card κ * ((1 + epsilon) / epsilon)) := by
  have h := greedy_ratio (fun k => mul_pos hepsilon (hscale k)) hempty (least := epsilon / (1 + epsilon))
    (by positivity) (fun k hk => ?_) hG hF hsufficient horder
  · rwa [div_div_eq_mul_div, mul_div_assoc] at h
  · have hdeficit : 0 < P.deficit (fun k => epsilon * scale k) k := by
      unfold deficit
      linarith [mul_pos hepsilon (hscale k)]
    rw [div_le_div_iff₀ (by positivity) hdeficit]
    unfold deficit
    nlinarith [mul_le_mul_of_nonneg_left (hworst k) hepsilon.le]

end EBaMlProofs.LocalExplanations.Covering.Problem

namespace EBaMlProofs.LocalExplanations.Hardness.SetCover

variable {ι κ : Type} [DecidableEq κ]

/-- Theorem 34 (d) (the greedy on Set Cover). For the problem of the reduction, each need `t` with `0 < t ≤ 1 / 2` makes
the search the greedy of Chvátal: a set lacks the number of elements that it does not cover. The result is a cover with
at most `1 + ln m` times the smallest number of sets, for `m` elements. -/
theorem greedy_ratio_cover [Fintype κ] [Nonempty κ] [DecidableEq ι] (I : SetCover ι κ) {need : κ → ℝ}
    (hneed : ∀ k, 0 < need k) (hsmall : ∀ k, need k ≤ 1 / 2) {opt : ℕ} (hopt : IsOptimum I.IsCover opt) {F : Finset ι}
    (hF : I.problem.Reached need F) (hsufficient : I.problem.Sufficient F) {order : List ι}
    (horder : ∀ i ∈ F, i ∈ order) :
    IsApprox I.IsCover (1 + Real.log (Fintype.card κ)) opt (I.problem.prune order F) := by
  obtain ⟨⟨G, hcover, rfl⟩, -⟩ := hopt
  have hempty : ¬ I.problem.Sufficient ∅ := by
    rw [sufficient_iff_cover]
    intro h
    obtain ⟨i, hi, -⟩ := h (Classical.arbitrary κ)
    exact notMem_empty i hi
  have hmeets : I.problem.Meets need G := by
    intro k
    have hhalf := (I.half_lt_sum_iff k G).2 (hcover k)
    obtain ⟨i, hi, hk⟩ := hcover k
    have hone : (1 : ℝ) ≤ ∑ i ∈ G, I.gain k i := by
      refine le_trans ?_ (single_le_sum (f := I.gain k) (fun j _ => I.gain_nonneg k j) hi)
      simp [gain, hk]
    change need k ≤ -1 / 2 + ∑ i ∈ G, I.gain k i
    linarith [hsmall k]
  have hlacks : ∀ F : Finset ι, ¬ I.problem.Sufficient F → (1 : ℝ) ≤ I.problem.missing need F := by
    intro F hF
    rw [sufficient_iff_cover, IsCover] at hF
    push Not at hF
    obtain ⟨k, hk⟩ := hF
    refine le_trans ?_ (single_le_sum (f := I.problem.missingPart need F)
      (fun j _ => I.problem.missingPart_nonneg need F j) (mem_univ k))
    have hzero : I.problem.covered F k = 0 := sum_eq_zero fun i hi => by simp [problem, gain, hk i hi]
    have hdeficit : 0 < I.problem.deficit need k := by
      change 0 < need k - -1 / 2
      linarith [hneed k]
    rw [Covering.Problem.missingPart, ite_eq_left hdeficit, hzero, sub_zero, max_eq_left hdeficit.le,
      div_self hdeficit.ne']
  obtain ⟨hresult, hsub, -⟩ := I.problem.prune_minimal hsufficient horder
  refine ⟨(I.sufficient_iff_cover _).1 hresult, ?_⟩
  have hsize := Covering.Problem.reached_card_le hneed hempty one_pos hlacks hmeets hF
  rw [div_one] at hsize
  have hcard : (1 : ℝ) ≤ G.card := by
    have : 0 < G.card := card_pos.2 (nonempty_iff_ne_empty.2 fun h => hempty (h ▸ hmeets.sufficient hneed))
    exact_mod_cast this
  have hpruned : ((I.problem.prune order F).card : ℝ) ≤ F.card := by exact_mod_cast card_le_card hsub
  linarith

end EBaMlProofs.LocalExplanations.Hardness.SetCover
