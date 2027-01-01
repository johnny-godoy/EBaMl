---
title: Proof of the recourse plans
description: What the Lean proof shows about the cheapest recourse plans of a local explanation.
---

# Proof of the recourse plans

A recourse plan is a counterfactual that a person can carry out. Each change has a cost, and the search looks for the
cheapest plan under the limits of the person. This page states what a proof shows about these plans, and where to
read it. The limits themselves (immutable features and allowed values) are in [Recourse
limits](local-explanations.md#recourse-limits).

<p><a href="proofs/recourse.pdf">Read the paper (PDF)</a></p>

## What is proved

The proof covers a binary EBM without interaction terms, and a decision with one margin. The abstract results hold for
any number of margins.

- **The integer program.** The integer program has one 0/1 variable for each bin that a feature may move to, at most
  one bin for each feature, the margin constraints, a cap on the number of changes and the excluded bins. Its feasible
  points are exactly the valid plans, and its objective is the cost of the plan. So its optimum is a cheapest plan.
- **Unit costs.** When every change costs 1, the sorting search returns a cheapest plan. This is the fewest changes.
- **The smaller program.** The solver sees only the bins that a cheapest plan can need. A cheapest plan of this smaller
  program is a cheapest plan of the full one.
- **Other costs.** With other costs, the bin with the largest drop is not always part of a cheapest plan, so sorting
  does not apply. The problem with one margin is NP-hard: every instance of the knapsack problem is the counterfactual
  of a binary EBM.
- **Stricter settings.** A higher confidence level, a smaller allowed set, a new immutable feature, a lower cap and
  more excluded bins never give a cheaper plan, and never make an impossible plan possible.
- **A chosen class.** The counterfactual of a chosen class of a multiclass classifier is a plan problem with one margin
  for each rival class. Its valid plans are exactly the changes after which the chosen class beats every rival, so the
  statements above hold for it. Every instance of Set Cover is such a counterfactual, with any positive costs, so it
  is NP-hard for the fewest changes and for the cheapest plan, and it has the hardness of approximation of Set Cover.
- **Every bin of a feature counts.** For a chosen class, the bin with the largest sum of gains over the rival classes
  can need two changes where another bin needs one. The paper has an example with its numbers, so the search keeps
  every bin of a feature.
- **The lower bound of the cost.** `Counterfactual.cost_lower_bound` is at most the cost of every valid plan. It is a
  number of changes that every valid plan needs, times the cheapest cost of a change. The Rust function `cost_bound`
  (kernel K10) computes the product in floating point. A Lean proof shows that the result is within one rounding of
  the exact product, and that it is exact when every change costs 1.
- **Diverse plans.** Each plan after the first uses no pair (feature, bin) of an earlier plan, as in the code of GAM
  Coach. Each plan is valid, and the costs of the plans do not go down. The Rust function `exclude_bins` (kernel
  K12) removes the bins of each plan from the reachable bins. A Lean proof shows that the reachable bins after each
  plan are the limits of this statement.

## What is not proved

- Floating point and the tolerances of the MIP solver. A proved optimum rests on the certificate of the solver. With
  costs other than 1, the bound of the cost can be one rounding above the exact product, so it is not a guaranteed
  floor of the cost in floating point.
- The bound of `MipCover.extra_cost`. It rests on the certificate of the MIP solver, as the optimum does. The paper has the
  argument for the smaller program, and no Lean proof covers it. Tests compare each plan with an exhaustive search.
- The search for one margin. With one margin and no cap on the number of changes, `margin_knapsack` finds the cheapest
  plan with no solver. It drops a partial plan when another one is as good, or when the bound of a price rules it out.
  Lean covers the bound for whole plans, and not the search. Tests compare the search with an exhaustive search and with
  the solver.
- The prices of several margins. With many bins and several margins, `margin_prices` gives each margin a price and adds
  the margins up. The Lean lemma on the bound of a price then holds for the sum. The paper has the step from the margins
  to their sum, and no Lean proof covers it. Tests compare the bound with an exhaustive search.
- That a plan with `accepted_by_bags` outlives a new fit. The bags are a sample, so no theorem can say it. The option
  adds one margin for each bag, and the statements on the integer program hold for these margins.
- The rule for ties between plans of the same cost. The proof allows any cheapest plan.
- Models with pair terms. The theorems cover a sum of one table for each feature. For a pair term, the same limits go
  into integer programs, and the solver, not a theorem, finds the cheapest plan. Lean covers the cell variables of
  those programs only ([pair-term programs](pair-programs-proof.md)). Unit tests compare the cost of each plan with an
  exhaustive oracle under immutable features, an allowed range, weighted costs and a cap.
- The link to the code. Unit tests compare the cost of each plan, the diverse plans included, with an exhaustive
  oracle on small models.
- The number of changes in the lower bound of the cost. It comes from the optimum of a linear relaxation that the LP
  solver returns, so it rests on the tolerances of that solver.
- The running time of the reduction from the knapsack problem. The NP-completeness of the knapsack problem and of Set
  Cover is a citation of Karp.

## How the proof is checked

A Lean 4 library checks each statement with the Mathlib library. The paper names the Lean theorem of each statement.
Its appendix gives the commands to repeat the check. A CI job repeats it when the Lean files change.

- [Lean files](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/EBaMlProofs/Recourse)
- [Typst source of the paper](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/papers/recourse)

<p><a href="proofs/recourse.pdf">Open the paper (PDF) in its own page</a></p>

<iframe
  src="proofs/recourse.pdf"
  title="The proof of the recourse plans, as a PDF"
  loading="lazy"
  style="width: 100%; height: 80vh; border: 1px solid var(--md-default-fg-color--lightest, #ccc);"
></iframe>
