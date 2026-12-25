import EBaMlProofs.Recourse.Reduction

/-!
# The reduction for costs

This file checks the rules of `reduce_weighted` in `cost_reduction.py`, which removes alternatives from the integer
program of a cheapest plan.

* `withCost` is the problem that `_undominated` gives to kernel K9: the negative cost is one more margin.
  `exists_kept_cost` shows that each useful alternative has a kept alternative of its group that gains no less and
  costs no more, and `exists_kept_cheaper` that each valid plan has a valid plan of kept alternatives that costs no
  more.
* `price_bound` is the bound of the price: a plan that picks an alternative costs at least the lower bound of all plans
  plus the distance of the alternative to the best one of its group.
* `exists_cheapest_offered` joins the two rules: if a cheapest plan exists, a cheapest plan exists among the
  alternatives that `reduce_weighted` offers. `offered_cheapest` is the use in the code: a cheapest plan of the smaller
  program is a cheapest plan.
-/

open Finset

namespace EBaMlProofs.Recourse

variable {ι : Type} [Fintype ι] {α : ι → Type} [∀ i, Finite (α i)] {κ : Type}

namespace Problem

variable (P : Problem ι α κ) (pos : ∀ i, α i → ℕ)

/-! ### The first rule: an alternative that another one beats -/

/-- The problem with the negative cost as one more margin (`none`). -/
def withCost : Problem ι α (Option κ) where
  worst k := k.elim 0 P.worst
  gain i a k := k.elim (-P.cost i a) (P.gain i a)
  cost := P.cost
  cost_pos := P.cost_pos

omit [Fintype ι] [∀ i, Finite (α i)] in
/-- The cost of an alternative is positive, so the extra margin makes no alternative useful. -/
theorem useful_withCost_iff (i : ι) (a : α i) : P.withCost.Useful i a ↔ P.Useful i a := by
  constructor
  · rintro ⟨k, hk⟩
    cases k with
    | none =>
      have := P.cost_pos i a
      simp only [withCost, Option.elim_none] at hk
      linarith
    | some k => exact ⟨k, hk⟩
  · rintro ⟨k, hk⟩
    exact ⟨some k, hk⟩

omit [Fintype ι] in
/-- Each useful alternative has a kept one in its group that gains no less for every margin and costs no more. -/
theorem exists_kept_cost (i : ι) (a : α i) (ha : P.Useful i a) :
    ∃ b, P.withCost.Kept pos i b ∧ (∀ k, P.gain i a k ≤ P.gain i b k) ∧ P.cost i b ≤ P.cost i a := by
  have := fun i => Fintype.ofFinite (α i)
  obtain ⟨b, hb, hgain⟩ := P.withCost.exists_kept pos i a ((P.useful_withCost_iff i a).2 ha)
  exact ⟨b, hb, fun k => hgain (some k), neg_le_neg_iff.1 (hgain none)⟩

/-- Each valid plan has a valid plan of kept alternatives that costs no more and changes no more groups. -/
theorem exists_kept_cheaper (cap : Option ℕ) {p : Plan ι α} (hp : P.Valid ⟨cap, fun _ _ => False⟩ p) :
    ∃ q, P.Valid ⟨cap, fun _ _ => False⟩ q ∧ (∀ i b, q i = some b → P.withCost.Kept pos i b) ∧
      P.cost' q ≤ P.cost' p := by
  classical
  have step : ∀ i, ∃ o : Option (α i), (∀ b, o = some b → P.withCost.Kept pos i b) ∧
      (∀ k, P.pickGain p i k ≤ (o.map fun a => P.gain i a k).getD 0) ∧
      (o.map fun a => P.cost i a).getD 0 ≤ P.pickCost p i ∧ (o.isSome → (p i).isSome) := by
    intro i
    cases hpi : p i with
    | none => exact ⟨none, by simp, by simp [pickGain, hpi], by simp [pickCost, hpi], by simp⟩
    | some a =>
      by_cases ha : P.Useful i a
      · obtain ⟨b, hb, hgain, hcost⟩ := P.exists_kept_cost pos i a ha
        refine ⟨some b, ?_, by simpa [pickGain, hpi] using hgain, by simpa [pickCost, hpi] using hcost, by simp⟩
        rintro c hc
        exact Option.some.inj hc ▸ hb
      · refine ⟨none, by simp, fun k => ?_, ?_, by simp⟩
        · simpa [pickGain, hpi] using not_lt.1 fun hk => ha ⟨k, hk⟩
        · simpa [pickCost, hpi] using (P.cost_pos i a).le
  choose q hkept hgain hcost hsome using step
  have hsub : changed q ⊆ changed p := fun i hi => by
    simp only [changed, mem_filter, mem_univ, true_and] at hi ⊢
    exact hsome i hi
  refine ⟨q, ⟨fun k => ?_, fun n hn => (card_le_card hsub).trans (hp.2.1 n hn), fun _ _ _ h => h⟩, hkept, ?_⟩
  · exact (hp.1 k).trans_le (add_le_add le_rfl (sum_le_sum fun i _ => hgain i k))
  · exact sum_le_sum fun i _ => hcost i

/-! ### The second rule: the bound of a price -/

/-- The cost of an alternative minus the value of its gain at a price for the margin `k`. -/
def reducedCost (k : κ) (price : ℝ) (i : ι) (a : α i) : ℝ := P.cost i a - price * P.gain i a k

omit [∀ i, Finite (α i)] in
/-- Let `least i` be at most zero and at most the reduced cost of the pick of `p` in group `i`. A valid plan `p` that
picks `a` in group `i` costs at least the lower bound `price * -W + Σ least` plus the distance of the reduced cost of
`a` to `least i`. -/
theorem price_bound {L : Limits ι α} {p : Plan ι α} (hp : P.Valid L p) (k : κ) {price : ℝ} (hprice : 0 ≤ price)
    {least : ι → ℝ} (hzero : ∀ j, least j ≤ 0) (hleast : ∀ j b, p j = some b → least j ≤ P.reducedCost k price j b)
    {i : ι} {a : α i} (hpi : p i = some a) :
    price * -P.worst k + ∑ j, least j - least i + P.reducedCost k price i a ≤ P.cost' p := by
  classical
  have hterm : ∀ j, least j ≤ P.pickCost p j - price * P.pickGain p j k := by
    intro j
    cases hpj : p j with
    | none => simpa [pickCost, pickGain, hpj] using hzero j
    | some b => simpa [pickCost, pickGain, hpj, reducedCost] using hleast j b hpj
  have hi : P.pickCost p i - price * P.pickGain p i k = P.reducedCost k price i a := by
    simp [pickCost, pickGain, hpi, reducedCost]
  have hrest : ∑ j ∈ univ.erase i, least j ≤ ∑ j ∈ univ.erase i, (P.pickCost p j - price * P.pickGain p j k) :=
    sum_le_sum fun j _ => hterm j
  have hsplit := add_sum_erase univ least (mem_univ i)
  have hsplit' := add_sum_erase univ (fun j => P.pickCost p j - price * P.pickGain p j k) (mem_univ i)
  have htotal : ∑ j, (P.pickCost p j - price * P.pickGain p j k) = P.cost' p - price * ∑ j, P.pickGain p j k := by
    rw [sum_sub_distrib, mul_sum, cost']
  have hmargin : price * -P.worst k ≤ price * ∑ j, P.pickGain p j k := by
    have := hp.1 k
    simp only [margin] at this
    exact mul_le_mul_of_nonneg_left (by linarith) hprice
  simp only [hi] at hsplit'
  linarith

/-! ### The two rules together -/

/-- The alternatives that `reduce_weighted` offers for a problem with one margin: the kept ones whose bound is at most
the cost `known` of a known plan. -/
def Offered (k : κ) (price known : ℝ) (least : ι → ℝ) (i : ι) (a : α i) : Prop :=
  P.withCost.Kept pos i a ∧ price * -P.worst k + ∑ j, least j - least i + P.reducedCost k price i a ≤ known

/-- If `known` is the cost of a valid plan and a cheapest plan exists, a cheapest plan of offered alternatives exists.
`least i` is the least reduced cost of the kept alternatives of group `i`, or `0`. -/
theorem exists_cheapest_offered (cap : Option ℕ) (k : κ) {price known : ℝ} (hprice : 0 ≤ price) {least : ι → ℝ}
    (hzero : ∀ j, least j ≤ 0) (hleast : ∀ j b, P.withCost.Kept pos j b → least j ≤ P.reducedCost k price j b)
    {r : Plan ι α} (hr : P.Valid ⟨cap, fun _ _ => False⟩ r) (hknown : P.cost' r ≤ known)
    {p : Plan ι α} (hp : P.Cheapest ⟨cap, fun _ _ => False⟩ p) :
    ∃ q, P.Cheapest ⟨cap, fun _ _ => False⟩ q ∧ ∀ i a, q i = some a → P.Offered pos k price known least i a := by
  obtain ⟨q, hq, hkept, hcost⟩ := P.exists_kept_cheaper pos cap hp.1
  refine ⟨q, ⟨hq, fun s hs => hcost.trans (hp.2 s hs)⟩, fun i a hqi => ⟨hkept i a hqi, ?_⟩⟩
  have hbound := P.price_bound hq k hprice hzero (fun j b hj => hleast j b (hkept j b hj)) hqi
  exact hbound.trans (hcost.trans ((hp.2 r hr).trans hknown))

omit [∀ i, Finite (α i)] in
/-- The use in the code: a plan that is cheapest among the plans of offered alternatives is a cheapest plan. -/
theorem offered_cheapest (cap : Option ℕ) {offered : ∀ i, α i → Prop} {p q : Plan ι α}
    (hp : P.Cheapest ⟨cap, fun _ _ => False⟩ p) (hpo : ∀ i a, p i = some a → offered i a)
    (hq : P.Cheapest ⟨cap, fun i a => ¬ offered i a⟩ q) : P.Cheapest ⟨cap, fun _ _ => False⟩ q := by
  refine ⟨⟨hq.1.1, hq.1.2.1, fun _ _ _ h => h⟩, fun s hs => ?_⟩
  exact (hq.2 p ⟨hp.1.1, hp.1.2.1, fun i a h hn => hn (hpo i a h)⟩).trans (hp.2 s hs)

end Problem

end EBaMlProofs.Recourse
