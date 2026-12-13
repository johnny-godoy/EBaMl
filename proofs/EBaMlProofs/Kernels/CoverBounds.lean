import Mathlib
import EBaMlKernels.CoverBounds
import EBaMlProofs.Kernels.FeatureValues
import EBaMlProofs.Recourse.Bounds
import EBaMlProofs.LocalExplanations.RoundedRun

/-!
# The Rust kernel K10 of the status of a cover and the bound of the cost

`cover_status_spec` and `cost_bound_spec` say that the Aeneas translations of the Rust functions `cover_status` and
`cost_bound` of `rust/kernels` compute the Lean kernels `coverStatus` and `costBound`.

* `smallest_of_status` applies the status at `ℝ`: if every valid plan has at least the lower bound of changes, a valid
  plan with the status `0` has the fewest changes. `certified_of_status` says that the status `0` or `1` needs a
  certified check.
* `rust_cost_bound_error` says that the Rust bound is the product of the two numbers, rounded once. Its error is at
  most `u` times the size of the exact product, plus half the smallest subnormal.
* `rust_cost_bound_exact` says that, if the exact product is a binary64 number, the Rust bound is at most the cost of
  every valid plan (`cost_lower_bound` of `Recourse/Bounds.lean`). `rust_cost_bound_one` gives the case of a
  cheapest cost of `1`, the case of unit costs, where the product is the count.
-/

open Aeneas Aeneas.Std Result
open EBaMlKernels.CoverBounds
open EBaMlProofs.LocalExplanations EBaMlProofs.LocalExplanations.RoundedRun
open EBaMlProofs.LocalExplanations.RoundedRun.Rounded FP.Native

namespace EBaMlProofs.Kernels.CoverBounds

open ebaml_kernels

/-! ## The status -/

/-- The Rust status refines the Lean status. -/
theorem cover_status_spec (size lower_bound : Usize) (by_size proved certified : Bool) :
    cover_status size lower_bound by_size proved certified ⦃ result =>
      result.val = coverStatus size.val lower_bound.val by_size proved certified ⦄ := by
  unfold cover_status coverStatus
  cases certified <;> cases by_size <;> cases proved <;> simp <;> split <;> simp_all

/-- The status `0` or `1` needs a certified check. -/
theorem certified_of_status {size lowerBound : Nat} {bySize proved certified : Bool}
    (hstatus : coverStatus size lowerBound bySize proved certified ≤ 1) : certified = true := by
  cases certified <;> simp_all [coverStatus]

/-- The status `0` means a search by size, a certified check, and a size at most the lower bound. -/
theorem at_lower_bound_of_status {size lowerBound : Nat} {bySize proved certified : Bool}
    (hstatus : coverStatus size lowerBound bySize proved certified = 0) :
    bySize = true ∧ certified = true ∧ size ≤ lowerBound := by
  unfold coverStatus at hstatus
  cases certified <;> cases bySize <;> cases proved <;> simp at hstatus <;> simp_all

variable {ι : Type} [Fintype ι] {α : ι → Type} {κ : Type}

/-- The status `0` at `ℝ`: if every valid plan changes at least `lowerBound` groups, a valid plan whose number of
changes has the status `0` has the fewest changes. -/
theorem smallest_of_status (P : Recourse.Problem ι α κ) {L : Recourse.Limits ι α} {lowerBound : Nat}
    (hbound : ∀ q, P.Valid L q → lowerBound ≤ (Recourse.Problem.changed q).card) {p : Recourse.Plan ι α}
    {bySize proved certified : Bool}
    (hstatus : coverStatus (Recourse.Problem.changed p).card lowerBound bySize proved certified = 0) :
    ∀ q, P.Valid L q → (Recourse.Problem.changed p).card ≤ (Recourse.Problem.changed q).card :=
  fun q hq => (at_lower_bound_of_status hstatus).2.2.trans (hbound q hq)

/-! ## The bound of the cost -/

/-- The Rust bound refines the Lean bound. -/
theorem cost_bound_spec (count cheapest : Float) :
    cost_bound count cheapest ⦃ result => result = costBound count cheapest ⦄ := by
  unfold cost_bound costBound
  simp

/-- The Rust bound is the exact product, rounded once. -/
theorem rust_cost_bound_error {count cheapest : Float} {countValue cheapestValue : Rounded}
    (hcount : Agrees count countValue) (hcheapest : Agrees cheapest cheapestValue)
    (hsize : |countValue.val * cheapestValue.val| ≤ 2 ^ 1000) :
    cost_bound count cheapest ⦃ result =>
      Agrees result (mk (RoundedRun.round (countValue.val * cheapestValue.val))) ∧
      |RoundedRun.round (countValue.val * cheapestValue.val) - countValue.val * cheapestValue.val| ≤
        binary64.unitRoundoff * |countValue.val * cheapestValue.val| + binary64.minSubnormal / 2 ⦄ := by
  apply WP.spec_mono (cost_bound_spec count cheapest)
  intro result hresult
  rw [hresult]
  exact ⟨agrees_mul hcount hcheapest (abs_lt_overflow_of_le (hsize.trans (pow_le_pow_right₀ (by norm_num)
      (by norm_num)))),
    round_error _⟩

/-- If the exact product is a binary64 number, the Rust bound is at most the cost of every valid plan. -/
theorem rust_cost_bound_exact (P : Recourse.Problem ι α κ) {L : Recourse.Limits ι α} {bound : Nat}
    (hbound : ∀ q, P.Valid L q → bound ≤ (Recourse.Problem.changed q).card) {count cheapest : Float}
    {countValue cheapestValue : Rounded} (hcount : Agrees count countValue)
    (hcheapest : Agrees cheapest cheapestValue) (hvalue : countValue.val = bound)
    (hnonneg : 0 ≤ cheapestValue.val) (hcheap : ∀ i a, cheapestValue.val ≤ P.cost i a)
    (hsize : |countValue.val * cheapestValue.val| ≤ 2 ^ 1000)
    (hexact : RoundedRun.round (countValue.val * cheapestValue.val) = countValue.val * cheapestValue.val)
    {p : Recourse.Plan ι α} (hp : P.Valid L p) :
    cost_bound count cheapest ⦃ result =>
      ∃ resultValue : ℝ, floatValue result = some resultValue ∧ resultValue ≤ P.cost' p ⦄ := by
  apply WP.spec_mono (rust_cost_bound_error hcount hcheapest hsize)
  rintro result ⟨hagrees, _⟩
  refine ⟨_, hagrees, ?_⟩
  change RoundedRun.round (countValue.val * cheapestValue.val) ≤ P.cost' p
  rw [hexact, hvalue]
  exact P.cost_lower_bound hbound hnonneg hcheap hp

/-- With a cheapest cost of `1`, the case of unit costs, the exact product is the count, a binary64 number. -/
theorem rust_cost_bound_one {count : Float} {countValue cheapestValue : Rounded}
    (hcount : Agrees count countValue) (hone : cheapestValue.val = 1) :
    RoundedRun.round (countValue.val * cheapestValue.val) = countValue.val * cheapestValue.val := by
  rw [hone, mul_one]
  exact round_of_agrees hcount

end EBaMlProofs.Kernels.CoverBounds
