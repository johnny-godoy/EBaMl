// Paper: cheapest recourse plans of the local explanations of EBaMl.
// Compile from proofs/ with: typst compile --root papers papers/recourse/paper.typ

#import "/style.typ": *
#show: paper.with(title: "Cheapest Recourse Plans of EBaMl")

#align(center)[
  #text(size: 17pt, weight: "bold")[Cheapest Recourse Plans of EBaMl]
  #v(0.4em)
  #text(size: 11pt)[A proof checked in Lean 4]
]

#v(1em)

*Summary.* A recourse plan is a counterfactual that a person can carry out: a set of feature changes, each with a
positive cost, after which the decision of an Explainable Boosting Machine (EBM) changes. The ideas come from GAM
Coach @wang2023. This paper fixes the model of the plans that EBaMl searches for: costs, a cap on the number of
changes, excluded alternatives and several diverse plans. It proves that an optimum of the integer program is a
cheapest plan, that the sorting search is exact for unit costs, that sorting fails for other costs, that the weighted
problem is NP-hard, that the counterfactual of a chosen class contains Set Cover, that the lower bound of the cost
that the code reports holds, and that a stricter setting never gives a cheaper plan. Lean 4 @lean4 with Mathlib
@mathlib2020 checks every statement. The appendix tells the reader how to repeat the check.

= Claims and scope <sec-claims>

The paper builds on the paper of the local explanations @ebamllocal, whose Section 10 defines the allowed bins
$A_i$ and the end bins $E_i = A_i union {c_i}$. It covers a binary EBM without interaction terms, and a decision with
one margin. A model with pair terms is outside the model of the proofs (see @sec-limits). The abstract results of @sec-plans hold for any number of margins.

*Claim 1 (integer program).* The integer program with one 0/1 variable for each alternative, at most one variable
per group, the margin constraints, the cap and the excluded variables has as its feasible points exactly the valid
plans, and its objective is the cost of the plan. So its optimum is a cheapest plan (Theorem 1, Corollary 1).

*Claim 2 (unit costs).* When every change costs $1$, the sorting search of `_counterfactual` returns a cheapest plan
(Theorem 4). This is why the status `SORTING_PROOF` stays for unit costs.

*Claim 3 (other costs).* With other costs, the alternative with the largest drop is not always part of a cheapest plan
(Lemma 2), and the problem with one margin is NP-hard (Theorem 5). So the code sends a weighted problem to the
MIP solver.

*Claim 4 (contract 7).* A higher confidence level, a smaller allowed set, a new immutable feature, a lower cap and
more excluded alternatives never give a cheaper plan, and never make an impossible plan possible (Theorems 2 and 6).

*Claim 5 (diverse plans).* Plan $k + 1$ is a cheapest plan that uses no pair (feature, bin) of an earlier plan. Each
plan is valid, and the costs of the plans do not go down (Theorem 3).

*Claim 6 (a chosen class).* For a multiclass classifier, the counterfactual of a chosen class `target_class` is a
problem of @sec-plans with one margin for each rival class. Its valid plans are exactly the changes after which the
chosen class beats every rival under the robust scores, and its smallest plan is the fewest such changes (Lemma 3,
Theorem 7). So Claims 1, 4 and 5 hold for it. Every instance of Set Cover is such a counterfactual, with any positive
costs, so it has the same optimum and the same approximate sets as Set Cover (Theorem 8). A search must keep every bin
of a feature: the bin with the largest sum of gains over the margins can need more changes than another bin (Example 1).

*Claim 7 (lower bound).* `Counterfactual.cost_lower_bound` is at most the cost of every valid plan. It is the number
of changes that every valid plan needs, times the cheapest cost of an alternative (Lemma 4). For a weighted problem
the number is $1$ when the plan with no change is not valid (Lemma 5).

= The model <sec-model>

A _problem_ has a finite set $I$ of groups (the features), a finite set $Alpha_i$ of alternatives for each group (the
end bins of feature $i$ other than $c_i$), a set $K$ of margins, the worst case $W_k$ of each margin, the gain
$g_(i,a,k)$ of each alternative for each margin, and the cost $w_(i,a) > 0$ of each alternative. A _plan_ $p$ picks
at most one alternative $p_i$ in each group. Its _margin_ is $W_k + sum_i g_(i,p_i,k)$, where a group with no pick
adds $0$, and its _cost_ is $sum_i w_(i,p_i)$. _Limits_ are a cap $n$ (or none) and a set of _excluded_ alternatives. A
plan is _valid_ when each margin is positive, it changes at most $n$ groups, and it picks no excluded alternative. A
plan is _cheapest_ when it is valid and no valid plan costs less.

#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Meaning*], [*Lean*],
  [$I$, $Alpha_i$], [features, their alternatives], [`ι`, `α`; `Alt m A` in the application],
  [$W_k$, $g_(i,a,k)$, $w_(i,a)$], [worst case, gain, cost], [`Problem.worst`, `.gain`, `.cost`],
  [$p$], [a plan], [`Plan ι α`],
  [$n$, excluded], [cap, exclusions], [`Limits.cap`, `Limits.excluded`],
  [$x_(i,a) in {0, 1}$], [a point of the integer program], [`Problem.Point`],
)

The code builds the alternatives in `_alternatives` of `counterfactuals.py`, from `Feature.reachable`. `build_model` of
`covering_backend.py` writes the margin constraints, the constraint of one pick per group, the cap (`max_picks`) and
the objective: the sum of the costs (`CoveringModel.costs`), or the number of picks without costs. For a problem with
costs, `MipCover` calls `cheapest_of_one_margin`, or it offers the solver the alternatives of `reduce_weighted` or of `margin_prices` (@sec-reduction). The reduction of
`reduce_problem` keeps the smallest size and not the smallest cost. A smaller allowed set and an immutable feature remove alternatives. The diverse plans
exclude the alternatives of the earlier plans, as the code of GAM Coach removes their variables.

= The abstract results <sec-plans>

#theorem("the integer program", [
  Let $x$ be a point with $x_(i,a) in {0,1}$. Call $x$ _feasible_ when each group has at most one variable equal to
  $1$, $W_k + sum_(i,a) x_(i,a) g_(i,a,k) > 0$ for each margin, $sum_(i,a) x_(i,a) <= n$, and $x_(i,a) = 0$ for each
  excluded alternative. Then the point of a plan is feasible iff the plan is valid, the plan of a feasible point is
  valid, and in both directions the objective $sum_(i,a) x_(i,a) w_(i,a)$ equals the cost of the plan.
], lean: ("proofs/EBaMlProofs/Recourse/Plans.lean", "EBaMlProofs.Recourse.Problem.ofPlan_feasible_iff", "EBaMlProofs.Recourse.Problem.objective_ofPlan", "EBaMlProofs.Recourse.Problem.toPlan_valid", "EBaMlProofs.Recourse.Problem.objective_toPlan"))

#proof[
  *ASSUME:* a problem and limits. *PROVE:* the three statements.

  #step(1, "1", [In a group, a sum over the variables of the point of a plan is the value at its pick, or $0$
    (`sum_ofPlan`). So the margins, the number of picks and the objective of the point equal those of the plan.])
  #step(1, "2", [A point with at most one $1$ in each group is the point of its plan (`ofPlan_toPlan`), because two
    picks in one group would give the group two variables equal to $1$.])
  #step(1, "3", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$.])
]

#corollary("an optimum is a cheapest plan", [
  If $x$ is feasible and no feasible point has a smaller objective, the plan of $x$ is a cheapest plan.
], lean: ("proofs/EBaMlProofs/Recourse/Plans.lean", "EBaMlProofs.Recourse.Problem.cheapest_of_optimum"))

#proof[
  A valid plan $q$ has a feasible point with objective equal to its cost (Theorem 1). The objective of $x$ is at most
  that number, and it equals the cost of the plan of $x$.
]

#theorem("a harder problem has no cheaper plan", [
  (a) If each valid plan of a problem $P'$ with limits $L'$ is a valid plan of $P$ with limits $L$, and the costs are
  equal, a cheapest plan of $(P, L)$ costs at most a cheapest plan of $(P', L')$. (b) Smaller gains with the same
  worst cases, (c) a lower cap and more exclusions each give such a pair.
], lean: ("proofs/EBaMlProofs/Recourse/Plans.lean", "EBaMlProofs.Recourse.Problem.cost_le_of_valid_imp", "EBaMlProofs.Recourse.Problem.valid_of_gain_le", "EBaMlProofs.Recourse.Problem.valid_of_limits_le"))

#proof[
  (a) A cheapest plan of $(P', L')$ is valid for $(P, L)$, so a cheapest plan of $(P, L)$ costs at most as much.
  (b) Each margin of a plan is at most its margin in $P$. (c) Each limit of $L'$ is at least as strict.
]

#theorem("diverse plans", [
  Let the limits after the plans $p_1, dots, p_k$ exclude each pick of these plans. Then (a) a valid plan after them
  keeps the original limits and uses no pick of an earlier plan, and (b) if $p$ is a cheapest plan after
  $p_1, dots, p_k$ and $p'$ is a cheapest plan after $p_1, dots, p_k, p$, then $p$ costs at most $p'$.
], lean: ("proofs/EBaMlProofs/Recourse/Plans.lean", "EBaMlProofs.Recourse.Problem.valid_excludeUsed_new", "EBaMlProofs.Recourse.Problem.cost_mono_excludeUsed"))

#proof[
  (a) holds by the definition of the limits. (b) The limits after $p$ exclude more, so Theorem 2 (c) and (a) apply.
]

= Application to the counterfactual <sec-application>

For a binary model, its margin $M$ and the allowed bins $A$, the problem of the counterfactual has one group for
each feature, the alternatives $E_i without {c_i}$, one margin with the worst case $-M$, and the gain
$t_i (c_i) - p_i (v)$ of the change of feature $i$ to bin $v$. The notation is that of @ebamllocal.

#lemma("a valid plan flips the prediction", [
  The margin of a plan is minus the robust margin $R(S, w)$ of its change, where $S$ is the set of changed features
  and $w$ the picked bins. With no cap and no exclusion, a plan is valid iff its change flips the prediction.
], lean: ("proofs/EBaMlProofs/Recourse/Counterfactual.lean", "EBaMlProofs.Recourse.margin_cfProblem", "EBaMlProofs.Recourse.valid_cfProblem_iff"))

#proof[
  Lemma 4 of @ebamllocal gives $R(S, w) = M - sum_(i in S) (t_i (c_i) - p_i (w_i))$, and the margin of the plan is
  $-M$ plus the same sum.
]

#theorem("unit costs", [
  Let every change cost $1$. Let $e$ sort the drops $d_i (A)$ in descending order, and let $k$ be the first position
  at which the sum of the first $k$ drops is above $M$. Then a valid plan changes exactly the first $k$ features, and
  every valid plan costs at least $k$.
], lean: ("proofs/EBaMlProofs/Recourse/Counterfactual.lean", "EBaMlProofs.Recourse.sorting_cheapest", "EBaMlProofs.Recourse.cost_unit"))

#proof[
  *ASSUME:* unit costs and the conditions of the statement. *PROVE:* the two parts.

  #step(1, "1", [With unit costs, the cost of a plan is its number of changes (`cost_unit`).])
  #step(1, "2", [Theorem 10 of @ebamllocal gives lowest bins $w$ whose change of the first $k$ features flips the
    prediction, and each of these bins is in $A_i$ and differs from $c_i$. They form a plan, valid by Lemma 1.])
  #step(1, "3", [A valid plan flips the prediction by Lemma 1 with admissible bins, so it changes at least $k$
    features by Theorem 10 (b) of @ebamllocal.])
  #step(1, "4", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$.])
]

#lemma("sorting fails with costs", [
  Take one feature with two alternatives: the first has the gain $10$ and the cost $5$, the second the gain $2$ and the
  cost $1$, and the worst case is $-1$. No cheapest plan picks the first alternative, although it has the largest
  gain.
], lean: ("proofs/EBaMlProofs/Recourse/Counterfactual.lean", "EBaMlProofs.Recourse.sorting_not_cheapest"))

#proof[
  The second alternative alone is a valid plan of cost $1$, and the first costs $5$.
]

The gain of an alternative is the drop of its bin, so the bin with the
largest drop, which sorting picks, is not in a cheapest plan.

#theorem("NP-hardness", [
  Let $v_i > 0$ be values and $V > 0$ a bound. The binary model whose feature $i$ has the bins `true` (score $v_i$, the
  instance) and `false` (score $0$), with no deviation and the margin $V$, has a change of a set $S$ that flips the
  prediction iff $sum_(i in S) v_i > V$. With the cost $w_i$ for the change of feature $i$, a plan of cost at most
  $W$ exists iff a set has value above $V$ and weight at most $W$.
], lean: ("proofs/EBaMlProofs/Recourse/Counterfactual.lean", "EBaMlProofs.Recourse.knapsack_canFlipOn_iff"))

#proof[
  The margin is $V$, and the drop of feature $i$ is $v_i - min(v_i, 0) = v_i$. Lemma 18 of @ebamllocal gives the
  equivalence. The decision problem of the knapsack is NP-complete @karp1972, and the model has the size of the
  instance, so the weighted counterfactual with one margin is NP-hard.
]

#theorem("confidence and allowed sets", [
  (a) A valid plan at the number of deviations $z' >= z$ is valid at $z$, with the same cost. (b) For allowed sets
  $A' subset.eq A$, a valid plan over $A'$ is a valid plan over $A$, with the same cost when the costs over $A'$ are
  those over $A$. So by Theorem 2 a higher confidence level, a smaller allowed set and a new immutable feature never
  give a cheaper plan.
], lean: ("proofs/EBaMlProofs/Recourse/Counterfactual.lean", "EBaMlProofs.Recourse.valid_of_higher_confidence", "EBaMlProofs.Recourse.valid_embed", "EBaMlProofs.Recourse.cost_embed"))

#proof[
  (a) The gain $t_i (c_i) - t_i (v) - z sigma_i (v)$ does not go up with $z$, because $sigma_i >= 0$, and Theorem 2 (b)
  applies. (b) The plan keeps its changed features and its bins, so Lemma 1 gives the same robust margin.
]

= The counterfactual of a chosen class <sec-target>

A multiclass classifier with the classes $K$ predicts the class with the highest score. The counterfactual of a chosen
class $tau$ (`_target_counterfactual`) asks for changes after which $tau$ beats every rival $j eq.not tau$. For a
change $(S, w)$, the robust margin of $tau$ against $j$ is
$ R_j (S, w) = b_tau - b_j + sum_(i in.not S) (s_(tau,i)(c_i) - s_(j,i)(c_i))
  + sum_(i in S) (s_(tau,i)(w_i) - s_(j,i)(w_i) - z (sigma_(tau,i)(w_i) + sigma_(j,i)(w_i))). $
The changed features take the score of the new bin, moved by $z$ deviations against $tau$, as `_alternatives` does
with `view.scores - deviation_weight * view.stds`. A change _reaches_ $tau$ when each changed feature ends in an allowed bin or in the
bin of the instance, and $R_j (S, w) > 0$ for every rival. The problem of the code has one group for each feature, the
alternatives $E_i without {c_i}$, one margin for each rival with the worst case $R_j (emptyset, c)$, and the gain of a
bin $v$ for the rival $j$ that is the term of $v$ minus the term of $c_i$.

#lemma("a valid plan reaches the class", [
  The margin of a plan for the rival $j$ is $R_j$ of its change. With no cap and no exclusion, a plan is valid iff its
  change makes every margin of $tau$ positive.
], lean: ("proofs/EBaMlProofs/Recourse/Target.lean", "EBaMlProofs.Recourse.Multiclass.margin_targetProblem", "EBaMlProofs.Recourse.Multiclass.valid_targetProblem_iff", "EBaMlProofs.Recourse.Multiclass.reaches_of_valid"))

#proof[
  The margin of a plan is the worst case plus the gains of its picks. A pick adds the term of its bin and removes the
  term of $c_i$, so the sum is the sum of $R_j$.
]

#theorem("the plans of a chosen class", [
  (a) Every change that reaches $tau$ gives a valid plan with at most as many changes. (b) A valid plan exists iff
  some change reaches $tau$. (c) A valid plan with at most $k$ changes exists iff a change of at most $k$ features
  reaches $tau$. So the smallest plan is the fewest changes that reach $tau$, and with costs, Theorem 1 makes an
  optimum of the integer program a cheapest plan of the chosen class.
], lean: ("proofs/EBaMlProofs/Recourse/Target.lean", "EBaMlProofs.Recourse.Multiclass.plan_of_reaching", "EBaMlProofs.Recourse.Multiclass.exists_plan_iff", "EBaMlProofs.Recourse.Multiclass.smallest_plan_iff"))

#proof[
  *ASSUME:* a change $(S, w)$ that reaches $tau$. *PROVE:* (a) to (c).

  #step(1, "1", [Let the plan pick $w_i$ for each $i in S$ with $w_i eq.not c_i$. It changes at most $|S|$ features.])
  #step(1, "2", [For $i in S$ with $w_i = c_i$, the term of the change is the term of $c_i$ minus
    $z (sigma_(tau,i)(c_i) + sigma_(j,i)(c_i)) >= 0$, so the plan has each margin at least $R_j (S, w) > 0$.])
  #step(1, "3", [(a) holds by $chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$ with Lemma 3, and (b) and (c)
    follow from (a) and Lemma 3.])
]

#theorem("a chosen class contains Set Cover", [
  Let a Set Cover instance have the sets $T_i$ over the elements $K$. Build the multiclass classifier with one feature
  for each set, with the bins `false` (the instance) and `true`, the target class $tau$ and one rival class for each
  element $k$, no deviation, and the margin of $tau$ against $k$ equal to $-1/2$ plus $1$ for each changed feature $i$
  with $k in T_i$. Then, for any positive costs, (a) a plan is valid iff its changed features are a cover, and (b)
  the sets of changes of the valid plans are exactly the covers. So the fewest changes of a chosen class equal the
  size of a smallest cover, and a $rho$-approximate set of changes is a $rho$-approximate cover. (c) The question "does a
  valid plan with at most $K$ changes reach $tau$" is NP-complete for classifiers with rational numbers.
], lean: ("proofs/EBaMlProofs/Recourse/TargetHardness.lean and TargetNP.lean", "EBaMlProofs.Recourse.Multiclass.target_valid_iff_cover", "EBaMlProofs.Recourse.Multiclass.target_changed_eq_cover", "EBaMlProofs.Recourse.Multiclass.target_isOptimum_iff", "EBaMlProofs.Recourse.Multiclass.target_isApprox_iff", "EBaMlProofs.Recourse.Multiclass.target_complete"))

#proof[
  *ASSUME:* the classifier of the statement, and for (c) that Set Cover is NP-hard @karp1972. *PROVE:* (a), (b) and (c).

  #step(1, "1", [Each feature has one alternative, the bin `true`, so a changed feature of a plan takes it
    (`targetBins_cover`).])
  #step(1, "2", [The margin of $tau$ against $k$ is $-1/2 + sum_(i in S) [k in T_i]$ for the changed set $S$
    (`rivalMargin_cover`). It is positive iff some $i in S$ has $k in T_i$, by Theorem 7 of @ebamllocal.])
  #step(1, "3", [(a) holds by $chevron.l 1 chevron.r 2$ and Lemma 3. For (b), the plan that changes exactly the
    features of a cover is valid by (a).])
  #step(1, "4", [The optimum and the approximate sets follow, because the two properties of sets are equal.])
  #step(1, "5", [*Q.E.D.* (c) A certificate says which features change, and a check adds the terms of each margin in polynomial time
    (`target_mem_NP`). A Turing machine writes the classifier of a Set Cover instance in polynomial time
    (`coverToTarget_polyTime`), and by (a) the answers are equal. The local-explanations paper @ebamllocal gives the
    definitions of polynomial time and of NP.])
]

The Lean statement of (c) is about classifiers with two bins for each feature and no deviation. So the counterfactual of a
chosen class is NP-hard for the fewest changes and for the cheapest plan. The result of Karp is the only premise of the theorem. The hardness of approximation that the local-explanations paper carries
from Set Cover to the sufficient reason (its Corollary 4) carries to this problem by Theorem 8 in the same way.

The rule for one margin moves each feature to its best bin (Theorem 4). With several margins, no bin of a feature has
to be the best for every margin. The next example shows that the sum of the gains over the margins does not choose the
right bin, so the problem of the code has every bin as an alternative.

#example("the largest sum needs two changes", [
  Take three classes with the intercepts $0$, $9$ and $1$, no deviation, and two features with the instance in the bin
  $0$ of each. The table lists the scores of the other bins. The scores of the bin $0$ are $0$. The predicted class is
  $1$, and the target is $tau = 0$, so the worst cases are $-9$ and $-1$.
  #align(center, table(
    columns: 7,
    stroke: 0.4pt + luma(160),
    inset: 5pt,
    align: center,
    [*Bin*], [$s_0$], [$s_1$], [$s_2$], [*Gain against $1$*], [*Gain against $2$*], [*Sum*],
    [feature $0$, bin $1$], [$10$], [$0$], [$8$], [$10$], [$2$], [$12$],
    [feature $0$, bin $2$], [$6$], [$0$], [$-1$], [$6$], [$7$], [$13$],
    [feature $1$, bin $1$], [$4$], [$0$], [$4$], [$4$], [$0$], [$4$],
  ))
  Then, for any positive costs, (a) the bin $2$ of the feature $0$ has the larger sum, (b) the plan that moves only
  the feature $0$, to its bin $1$, is valid, and no valid plan has fewer changes, (c) each valid plan that does not
  move the feature $0$ to its bin $1$ changes both features, and (d) such a plan exists with the bin $2$.
], lean: ("proofs/EBaMlProofs/Recourse/TargetExample.lean", "EBaMlProofs.Recourse.Multiclass.largest_sum_example", "EBaMlProofs.Recourse.Multiclass.one_change_example", "EBaMlProofs.Recourse.Multiclass.largest_sum_needs_two", "EBaMlProofs.Recourse.Multiclass.two_changes_example"))

#proof[
  By Lemma 3, a plan is valid iff its two sums of gains are above $9$ and $1$ (`valid_example_iff`). (a) The table has
  the sums. (b) The gains are $10 > 9$ and $2 > 1$. The plan with no change has the margin $-9$, so Lemma 5 gives at
  least one change. (c) The bin $2$ alone gains $6 < 9$ against the class $1$, and the feature $1$ alone gains
  $4 < 9$. (d) Both changes gain $10 > 9$ and $7 > 1$.
]

The test in `test_counterfactuals.py` whose name ends in `largest_sum_needs_two` runs `choose_counterfactuals` on these
numbers with each solver of OR-Tools, and expects the plan of (b).

= The lower bound of the cost <sec-bound>

The code reports `cost_lower_bound` when the search does not prove an optimum (`_cost_lower_bound`). For unit costs,
the number of changes comes from the linear relaxation, whose bound Lemma 17 of @ebamllocal proves in Lean
(`Recourse/Bounds.lean`, `lp_lower_bound`). For other costs, `make_weighted_cover` uses the number $1$.

#lemma("the number of changes times the cheapest cost", [
  Let every valid plan change at least $n$ groups, and let $0 <= w <= w_(i,a)$ for every alternative. Then every valid
  plan costs at least $n w$.
], lean: ("proofs/EBaMlProofs/Recourse/Bounds.lean", "EBaMlProofs.Recourse.Problem.card_mul_le_cost", "EBaMlProofs.Recourse.Problem.cost_lower_bound"))

#proof[
  Each pick of a plan costs at least $w$, so a plan with $m$ picks costs at least $m w >= n w$.
]

#lemma("one change", [
  If some margin has $W_k <= 0$, so that the plan with no change is not valid, every valid plan changes at least one
  group.
], lean: ("proofs/EBaMlProofs/Recourse/Bounds.lean", "EBaMlProofs.Recourse.Problem.one_le_card"))

#proof[
  The plan with no change has the margins $W_k$.
]

= The masks of the diverse plans <sec-masks>

The function `_diverse_plans` of `counterfactuals.py` finds each plan after the earlier ones. Between two plans,
`_exclude` removes from the reachable bins of each feature the bin that the plan moves the feature to. It runs
kernel K12, the Rust function `exclude_bins` of `rust/kernels`, through `ebaml.core.kernels.exclude_bins`. Charon and
a fork of Aeneas translate the Rust code to Lean, as in @ebamllocal.

#definition("the masks after a plan", [
  Let $m_0, dots, m_(n-1)$ be the mask of a feature, with $m_v$ true when the bin $v$ is reachable, and let $U$ be the
  list of the bins that the plan moves the feature to. The mask after the plan is true at $v$ if and only if $m_v$ is
  true and $U$ does not hold $v$.
], lean: ("proofs/kernels/EBaMlKernels/DiversePlans.lean", "EBaMlKernels.DiversePlans.usesBin", "EBaMlKernels.DiversePlans.excludeBins"))

#theorem("the Rust masks", [
  (a) The translation of `exclude_bins` does not fail, and it returns the mask of Definition 1. (b) Let each
  alternative $a$ of the group $i$ have the bin $b_i (a)$, with $b_i$ injective and $b_i (a)$ below the length of the mask of $i$. Let the masks
  of the features be the limits after the plans $p_1, dots, p_k$: the alternative $a$ is excluded if and only if the
  mask of $i$ is false at $b_i (a)$. Then the masks that the code writes for the plan $p$ are the limits after
  $p_1, dots, p_k, p$. A feature that $p$ does not change keeps its mask.
], lean: ("EBaMlProofs/Kernels/DiversePlansLimits.lean", "Kernels.DiversePlans.exclude_bins_spec", "Kernels.DiversePlansLimits.rust_exclude_bins_after"))

#proof[
  #step(1, "1", [The inner loop of the translation sets a flag when an entry of $U$ is $v$, and the outer loop pushes
    one value for each bin. An induction on the number of entries that are left shows that each loop returns the
    value of the Lean kernel. This gives (a). (`uses_bin_loop_spec`, `uses_bin_spec`, `exclude_bins_loop_spec`,
    `exclude_bins_spec`)])
  #step(1, "2", [$U$ holds $b_i (a)$ if and only if $p$ picks $a$ in the group $i$, because $U$ is the bin of the pick
    of $p$, or empty, and $b_i$ is injective. So the mask after the plan is false at $b_i (a)$ if and only if $a$ was
    excluded or $p$ picks it. (`usesBin_iff`, `excludeBins_getElem`, `exclude_bins_limits`, `excludeBins_nil`)])
  #step(1, "3", qed[The limits after $p$ of the limits after $p_1, dots, p_k$ are the limits after $p_1, dots, p_k,
    p$ (`excludeUsed_append`, `rust_exclude_bins_limits`, `rust_exclude_bins_after`)])
]

The first plan reads the reachable masks of the features, which are the limits $L$ of the problem. By induction on
the plans, Theorem 9 makes the masks before each plan the limits of Theorem 3. So Theorem 3 holds for the plans of
the code, under its hypothesis that the solver returns a cheapest plan. The masks are Booleans, so the kernel has no
rounding.

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the mask after a plan], [`excludeBins`], [`exclude_bins` (Rust and Python); `_exclude`],
  [$m$, $U$], [`reachable`, `used`], [`Feature.reachable`, the bins `Change.to_bin` of the feature],
  [$b_i (a)$], [`binOf`], [the bin of an alternative],
  [the limits after the plans], [`Problem.excludeUsed`], [the features `current` of `_diverse_plans`],
))

= The reduction for costs <sec-reduction>

A feature has many bins, and most of them are in no cheapest plan. The function `reduce_weighted` of
`cost_reduction.py` removes such alternatives before the solver starts. Its first rule compares the alternatives of
one group. Its second rule needs one margin, whose index is $k$, and a price $lambda >= 0$ for one unit of it.

#lemma("an alternative that another one beats", [
  Add the margin with the worst case $0$ and the gains $-w_(i,a)$ to the problem, and let the _kept_ alternatives be
  those that the reduction of @ebamllocal keeps in it. Then (a) each alternative with a positive gain has a kept
  alternative in its group that gains no less for every margin and costs no more. (b) With no exclusion, each valid
  plan has a valid plan of kept alternatives that costs no more.
], lean: ("proofs/EBaMlProofs/Recourse/CostReduction.lean", "EBaMlProofs.Recourse.Problem.exists_kept_cost", "EBaMlProofs.Recourse.Problem.exists_kept_cheaper"))

#proof[
  (a) The extra gain is negative, so the same alternatives have a positive gain in both problems. The reduction gives
  a kept alternative with each gain at least as large, and the extra gain says that its cost is not larger. (b)
  Replace each pick by its kept alternative, and remove each pick with no positive gain. No margin goes down, the
  cost does not go up, and no new group changes.
]

#lemma("the bound of a price", [
  Let $m_j <= 0$ for each group $j$, and let $m_j <= w_(j,b) - lambda g_(j,b,k)$ for the pick $b$ of a valid plan $p$ in
  the group $j$. If $p$ picks $a$ in the group $i$, the cost of $p$ is at least
  $ - lambda W_k + sum_j m_j - m_i + w_(i,a) - lambda g_(i,a,k). $
], lean: ("proofs/EBaMlProofs/Recourse/CostReduction.lean", "EBaMlProofs.Recourse.Problem.price_bound"))

#proof[
  The margin of $p$ is positive, so the gains of its picks add up to more than $-W_k$, and the cost of $p$ is at least
  $-lambda W_k$ plus the sum of $w - lambda g$ over its picks. The pick $a$ adds its own term. Each other group $j$
  adds at least $m_j$, because a group with no pick adds $0 >= m_j$.
]

#theorem("the smaller program", [
  Let there be one margin that the rule reads, any cap and no exclusion. Let $m_i$ be the smaller of $0$ and the least
  $w_(i,b) - lambda g_(i,b,k)$ of the kept alternatives, and let $U$ be at least the cost of a valid plan. _Offer_ the
  kept alternatives whose bound of Lemma 7 is at most $U$. If a cheapest plan exists, (a) some cheapest plan picks
  offered alternatives only, and (b) a plan that is cheapest among the plans of offered alternatives is a cheapest
  plan.
], lean: ("proofs/EBaMlProofs/Recourse/CostReduction.lean", "EBaMlProofs.Recourse.Problem.exists_cheapest_offered", "EBaMlProofs.Recourse.Problem.offered_cheapest"))

#proof[
  (a) Lemma 6 (b) turns a cheapest plan into a cheapest plan $q$ of kept alternatives. By Lemma 7, the bound of each
  pick of $q$ is at most the cost of $q$, which is at most $U$. (b) The plan of (a) is a plan of offered alternatives,
  so the plan that is cheapest among them costs no more.
]

The theorem holds for every price, so the search for a good price needs no proof: a bad price removes fewer
alternatives. `_bounds` halves an interval 40 times, and takes $U$ from the plans that it meets. An excluded alternative is not in the problem that the code builds.

With one margin and no cap, `cheapest_of_one_margin` of `margin_knapsack.py` finds the plan with no solver. It goes
through the groups one after another and keeps partial plans, which are the picks from the groups so far. It drops a partial plan in
two cases. In the first case, another partial plan costs no more and gains no less, so each completion of the first is a completion of the second
that costs no more and is as valid. In the second case, the cost of the partial plan plus the bound of Lemma 7 for the groups that are left is
above $U$. That bound holds for every price, so the code takes the largest bound of a grid of prices. If a
group makes more than `_MOST_SETS` partial plans, the search gives up, and the solver gets the program of `reduce_weighted`.
Lean covers the bound of a price for whole plans, but not the search itself. Two tests compare its plans with an
exhaustive search and with the solver (`test_the_search_finds_the_cheapest_set_of_an_enumeration` and
`test_the_search_agrees_with_the_solver_on_large_problems`).

With several margins and at most `_CORE_ROWS` alternatives, the code uses Lemma 6 only. With more alternatives,
`margin_prices` takes a price $lambda_k >= 0$ for each margin. A valid plan makes each margin positive, so it also makes the
sum of the margins times their prices positive, or zero when every price is $0$. If some price is positive, this sum is one margin with the worst case
$sum_k lambda_k W_k$ and the gains $sum_k lambda_k g_(i,a,k)$, so Lemma 7 with the price $1$ gives a bound for each alternative. If every price is
$0$, the bound is a sum of costs. The solver first gets the `_CORE_ROWS` alternatives with the least bounds. The cost of
its plan is $U$. `_cheapest_picks` then offers each alternative whose bound is at most $U$, and Theorem 10 (b) applies. No Lean
proof covers the sum of the margins. With `extra_cost` $e > 0$, the solver returns a plan that costs at most $1 + e$ times
the least cost of its program. Let $U$ be the cost of the first plan. `_cheapest_picks` then offers the alternatives whose bound is
at most $U \/ (1 + e)$. A valid plan that picks another alternative costs more than $U \/ (1 + e)$. So the cheaper one of the two plans
costs at most $1 + e$ times the least cost, and `minimality` is `WITHIN_EXTRA_COST`. Two tests compare the bound and the cost with an exhaustive search
(`test_each_set_costs_at_least_the_bound_of_each_alternative_that_it_picks` and
`test_a_small_first_program_leaves_the_cheapest_set`).

With one margin, `frontier` first sorts each group by the cost, and drops each alternative that a cheaper or equally
cheap one beats. This changes only the time: "beats" is transitive, so an alternative that a dropped one beats is also
beaten by one that stays, and Lemma 6 then applies to the rest. No Lean proof covers the sort. A test compares its result with the kernel.

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the problem with one more margin], [`Problem.withCost`], [`_undominated`],
  [$lambda$, $U$], [`price`, `known`], [`_Bounds.price`, `_Bounds.known_cost`],
  [$w - lambda g$], [`Problem.reducedCost`], [`_Group.reduced_costs`],
  [$m_i$], [`least`], [`least` in `reduce_weighted`],
  [offered], [`Problem.Offered`], [the result of `reduce_weighted`],
  [$lambda_k$, the bound], [`price_bound` with one margin], [`margin_prices`, `MarginPrices.lower_bound` and `MarginPrices.excess`],
))

= Limits <sec-limits>

- *Floating point and tolerances.* The proofs work over the real numbers. The masks of @sec-masks are Booleans. The MIP solver tests each margin against a
  tolerance (`MARGIN_EPSILON`), and its optimum rests on its certificate, which Lean does not check.
- *Ties.* Two plans can have the same cost. With equal costs and no chosen class, the code prefers the largest drops,
  and then lower feature positions. Otherwise `settle_ties` moves a pick to an alternative that costs no more when this
  gives the scores more room for a new fit. The proofs allow any cheapest plan, and they do not model the tie rule. No
  theorem says that a new fit accepts the plan.
- *Rounding in the reduction.* `reduce_weighted` computes the bound of Lemma 7 in floating point. It removes an
  alternative only if the bound is above $U$ by a relative $10^(-7)$. Lean does not check that this is enough. A test
  compares the cost with an exhaustive search on random problems
  (`test_the_reduction_keeps_the_smallest_cost`).
- *The code.* Two tests compare the cost of each plan of the code, the diverse plans included, with an exhaustive
  oracle of this model on small models: `test_each_plan_matches_the_oracle` and
  `test_each_diverse_plan_matches_the_oracle`. They check the link on some inputs, and they are not a proof.
- *Pair terms.* The proofs model a score as a sum of one table for each feature. For a model with pair terms the code
  gives the same limits (immutable features, allowed values, costs, the cap and the diverse plans) to the integer
  programs of the pair-term paper, and the cheapest plan of those programs is outside the theorems of this paper. Lean
  checks only the cell variables of those programs (`EBaMlProofs.PairPrograms`). Three tests compare the cost of the
  plan with an exhaustive oracle of the atoms under each limit:
  `test_the_plan_with_immutable_features_and_weighted_costs_is_the_cheapest_of_the_oracle`,
  `test_the_plan_inside_an_allowed_range_is_the_cheapest_of_the_oracle` and
  `test_a_cap_on_the_changes_leaves_the_cheapest_plan_within_the_cap_of_the_oracle`. They check the link on some inputs, and they are not a proof.
- *Several margins.* The abstract results hold for any number of margins. @sec-application covers one margin, and
  @sec-target covers the margins of a chosen class. Theorem 8 has the result of Karp on Set Cover @karp1972 as a
  named premise. Its statement (c) covers classifiers with rational numbers, two bins for each feature and no deviation.
- *The lower bound.* Lemmas 4 and 5 hold for any number $n$ that every valid plan needs. The number of the code
  comes from the optimum of the linear relaxation that GLOP returns (Lemma 17 of @ebamllocal), so it rests on the
  tolerances of GLOP. The paper proves no bound of a linear relaxation with costs. The code uses the bound
  of @sec-reduction to leave alternatives out, and it does not report that bound.
- *The paper of GAM Coach.* Its appendix A.8 excludes only a whole earlier solution. Its code, which this model
  follows, excludes each pick of an earlier plan, so the plans of this model can differ from those of the appendix.
- *Running time.* The reduction of Theorem 5 has the size of the instance. Lean does not check the running time, and
  the NP-completeness of the knapsack problem is a citation @karp1972.

= Computer check <sec-computer>

The Lean files are `proofs/EBaMlProofs/Recourse/Plans.lean`, `Counterfactual.lean`, `Target.lean`,
`TargetHardness.lean`, `TargetNP.lean`, `TargetExample.lean`, `Bounds.lean`, `Reduction.lean` and `CostReduction.lean`. `Axioms.lean`
prints the axioms of each main theorem. The Lean files of @sec-masks are `proofs/kernels/EBaMlKernels/DiversePlans.lean`,
`proofs/EBaMlProofs/Kernels/DiversePlans.lean`, `DiversePlansLimits.lean` and the translation `Rust.lean`, and
`Kernels/Axioms.lean` prints the axioms of their theorems. The appendix gives the commands and the expected output.

= References <sec-references>

#bibliography("references.yml", title: none, style: "ieee")

= Appendix: how to repeat the check <sec-appendix>

*Versions.*
#table(
  columns: (auto, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Item*], [*Value*],
  [Repository], [`https://github.com/johnny-godoy/EBaMl`],
  [Lean sources checked at commit], [`72b96e8fd2317740af9e99f334e3e4030d6ae40a`],
  [Lean], [`leanprover/lean4:v4.35.0` (commit `eb6cafb7290e`)],
  [Mathlib], [tag `v4.35.0` (commit `56a005855ea17e0b0958f73ec801ae140b0a1679`)],
  [Aeneas], [fork `michaeljancsy/aeneas`, commit `5433b0974205f917f8393ea8c03d9683d9e464e3`, Lean library vendored],
  [Typst], [`0.15.1`],
)

The files in `proofs/EBaMlProofs/Recourse/`, `proofs/lakefile.toml`, `proofs/lean-toolchain` and
`proofs/lake-manifest.json` are the same at the commit above and at the commit of this paper.

*Commands from a clean clone.*

```sh
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
git clone https://github.com/johnny-godoy/EBaMl && cd EBaMl
git checkout 72b96e8fd2317740af9e99f334e3e4030d6ae40a
cd proofs
lake exe cache get
lake build
typst compile --root papers papers/recourse/paper.typ
```

*Expected output of `lake build`.* The build ends with `Build completed successfully` and no line that starts with
`error`. The file `Recourse/Axioms.lean` prints these lines:

```text
info: EBaMlProofs/Recourse/Axioms.lean:18:0: 'EBaMlProofs.Recourse.Problem.ofPlan_feasible_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:19:0: 'EBaMlProofs.Recourse.Problem.objective_ofPlan' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:20:0: 'EBaMlProofs.Recourse.Problem.toPlan_valid' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:21:0: 'EBaMlProofs.Recourse.Problem.objective_toPlan' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:22:0: 'EBaMlProofs.Recourse.Problem.cheapest_of_optimum' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:23:0: 'EBaMlProofs.Recourse.Problem.cost_le_of_valid_imp' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:24:0: 'EBaMlProofs.Recourse.Problem.valid_of_gain_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:25:0: 'EBaMlProofs.Recourse.Problem.valid_of_limits_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:26:0: 'EBaMlProofs.Recourse.Problem.valid_excludeUsed_new' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:27:0: 'EBaMlProofs.Recourse.Problem.cost_mono_excludeUsed' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:28:0: 'EBaMlProofs.Recourse.margin_cfProblem' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:29:0: 'EBaMlProofs.Recourse.valid_cfProblem_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:30:0: 'EBaMlProofs.Recourse.sorting_cheapest' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:31:0: 'EBaMlProofs.Recourse.valid_of_higher_confidence' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:32:0: 'EBaMlProofs.Recourse.valid_embed' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:33:0: 'EBaMlProofs.Recourse.cost_embed' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:34:0: 'EBaMlProofs.Recourse.sorting_not_cheapest' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:35:0: 'EBaMlProofs.Recourse.knapsack_canFlipOn_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:36:0: 'EBaMlProofs.Recourse.Multiclass.margin_targetProblem' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:37:0: 'EBaMlProofs.Recourse.Multiclass.valid_targetProblem_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:38:0: 'EBaMlProofs.Recourse.Multiclass.reaches_of_valid' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:39:0: 'EBaMlProofs.Recourse.Multiclass.plan_of_reaching' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:40:0: 'EBaMlProofs.Recourse.Multiclass.exists_plan_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:41:0: 'EBaMlProofs.Recourse.Multiclass.smallest_plan_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:42:0: 'EBaMlProofs.Recourse.Problem.valid_erase' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:43:0: 'EBaMlProofs.Recourse.Problem.valid_swap' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:44:0: 'EBaMlProofs.Recourse.Problem.exists_kept' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:45:0: 'EBaMlProofs.Recourse.Problem.exists_kept_plan' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:46:0: 'EBaMlProofs.Recourse.Problem.exists_plan_iff_kept' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:47:0: 'EBaMlProofs.Recourse.Problem.smallest_plan_iff_kept' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:48:0: 'EBaMlProofs.Recourse.Problem.lp_lower_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:49:0: 'EBaMlProofs.Recourse.Problem.no_plan_of_relaxation_infeasible' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:50:0: 'EBaMlProofs.Recourse.Problem.card_mul_le_cost' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:51:0: 'EBaMlProofs.Recourse.Problem.cost_lower_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:52:0: 'EBaMlProofs.Recourse.Problem.one_le_card' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:53:0: 'EBaMlProofs.Recourse.Multiclass.target_valid_iff_cover' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:54:0: 'EBaMlProofs.Recourse.Multiclass.target_changed_eq_cover' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:55:0: 'EBaMlProofs.Recourse.Multiclass.target_isOptimum_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:56:0: 'EBaMlProofs.Recourse.Multiclass.target_isApprox_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:57:0: 'EBaMlProofs.Recourse.Problem.exists_kept_cost' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:58:0: 'EBaMlProofs.Recourse.Problem.exists_kept_cheaper' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:59:0: 'EBaMlProofs.Recourse.Problem.price_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:60:0: 'EBaMlProofs.Recourse.Problem.exists_cheapest_offered' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:61:0: 'EBaMlProofs.Recourse.Problem.offered_cheapest' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:62:0: 'EBaMlProofs.Recourse.Multiclass.predicted_example' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:63:0: 'EBaMlProofs.Recourse.Multiclass.gain_exampleProblem' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:64:0: 'EBaMlProofs.Recourse.Multiclass.largest_sum_example' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:65:0: 'EBaMlProofs.Recourse.Multiclass.one_change_example' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:66:0: 'EBaMlProofs.Recourse.Multiclass.largest_sum_needs_two' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:67:0: 'EBaMlProofs.Recourse.Multiclass.two_changes_example' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:68:0: 'EBaMlProofs.Recourse.Multiclass.target_mem_NP' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Recourse/Axioms.lean:69:0: 'EBaMlProofs.Recourse.Multiclass.target_complete' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The file `Kernels/Axioms.lean` prints these lines for Theorem 9:

```text
info: EBaMlProofs/Kernels/Axioms.lean:76:0: 'EBaMlProofs.Kernels.DiversePlans.exclude_bins_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:77:0: 'EBaMlProofs.Kernels.DiversePlansLimits.rust_exclude_bins_limits' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:78:0: 'EBaMlProofs.Kernels.DiversePlansLimits.rust_exclude_bins_after' depends on axioms: [propext, Classical.choice, Quot.sound]
```

*Statements and Lean names.* `P.` stands for `EBaMlProofs.Recourse.Problem.`, `R.` for `EBaMlProofs.Recourse.`, `EDP.`
for `EBaMlKernels.DiversePlans.` in `proofs/kernels/EBaMlKernels/`, `KDP.` for `EBaMlProofs.Kernels.DiversePlans.` and `KDL.` for
`EBaMlProofs.Kernels.DiversePlansLimits.`.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Statement*], [*Lean name*], [*File*],
  [Theorem 1], [`P.ofPlan_feasible_iff`, `P.objective_ofPlan`, `P.toPlan_valid`, `P.objective_toPlan`], [`Plans.lean`],
  [Corollary 1], [`P.cheapest_of_optimum`], [`Plans.lean`],
  [Theorem 2], [`P.cost_le_of_valid_imp`, `P.valid_of_gain_le`, `P.valid_of_limits_le`], [`Plans.lean`],
  [Theorem 3], [`P.valid_excludeUsed_new`, `P.cost_mono_excludeUsed`], [`Plans.lean`],
  [Lemma 1], [`R.margin_cfProblem`, `R.valid_cfProblem_iff`], [`Counterfactual.lean`],
  [Theorem 4], [`R.sorting_cheapest`, `R.cost_unit`], [`Counterfactual.lean`],
  [Lemma 2], [`R.sorting_not_cheapest`], [`Counterfactual.lean`],
  [Theorem 5], [`R.knapsack_canFlipOn_iff`], [`Counterfactual.lean`],
  [Theorem 6], [`R.valid_of_higher_confidence`, `R.valid_embed`, `R.cost_embed`], [`Counterfactual.lean`],
  [Lemma 3], [`R.Multiclass.margin_targetProblem`, `R.Multiclass.valid_targetProblem_iff`,
    `R.Multiclass.reaches_of_valid`], [`Target.lean`],
  [Theorem 7], [`R.Multiclass.plan_of_reaching`, `R.Multiclass.exists_plan_iff`, `R.Multiclass.smallest_plan_iff`],
    [`Target.lean`],
  [Theorem 8 (a), (b)], [`R.Multiclass.target_valid_iff_cover`, `R.Multiclass.target_changed_eq_cover`,
    `R.Multiclass.target_isOptimum_iff`, `R.Multiclass.target_isApprox_iff`], [`TargetHardness.lean`],
  [Theorem 8 (c)], [`R.Multiclass.target_complete`, `R.Multiclass.target_mem_NP`, `R.Multiclass.coverToTarget_polyTime`,
    `R.Multiclass.cover_iff_target`], [`TargetNP.lean`],
  [Example 1], [`R.Multiclass.predicted_example`, `R.Multiclass.gain_exampleProblem`,
    `R.Multiclass.gains_example`, `R.Multiclass.valid_example_iff`, `R.Multiclass.largest_sum_example`,
    `R.Multiclass.one_change_example`, `R.Multiclass.largest_sum_needs_two`,
    `R.Multiclass.two_changes_example`], [`TargetExample.lean`],
  [Lemma 4], [`P.card_mul_le_cost`, `P.cost_lower_bound`], [`Bounds.lean`],
  [Lemma 5], [`P.one_le_card`], [`Bounds.lean`],
  [Definition 1], [`EDP.usesBin`, `EDP.excludeBins`], [`DiversePlans.lean`],
  [Theorem 9 (a)], [`KDP.uses_bin_loop_spec`, `KDP.uses_bin_spec`, `KDP.exclude_bins_loop_spec`,
    `KDP.exclude_bins_spec`], [`Kernels/DiversePlans.lean`],
  [Theorem 9 (b)], [`KDL.usesBin_iff`, `KDL.excludeBins_getElem`, `KDL.excludeBins_nil`, `KDL.exclude_bins_limits`,
    `KDL.excludeUsed_append`, `KDL.rust_exclude_bins_limits`, `KDL.rust_exclude_bins_after`],
    [`Kernels/DiversePlansLimits.lean`],
  [Lemma 6], [`P.exists_kept_cost`, `P.exists_kept_cheaper`], [`CostReduction.lean`],
  [Lemma 7], [`P.price_bound`], [`CostReduction.lean`],
  [Theorem 10], [`P.exists_cheapest_offered`, `P.offered_cheapest`], [`CostReduction.lean`],
)
