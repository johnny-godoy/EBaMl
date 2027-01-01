// Paper: why sorting solves two queries of local EBM explanations exactly.
// Compile from proofs/ with: typst compile --root papers papers/local-explanations/paper.typ

#import "/style.typ": *
#show: paper.with(title: "Optimality of the Greedy Local Explanations of EBaMl")




// ---- Title ----------------------------------------------------------------------------------------------------

#align(center)[
  #text(size: 17pt, weight: "bold")[Optimality of the Greedy Local Explanations of EBaMl]
  #v(0.4em)
  #text(size: 11pt)[A proof checked in Lean 4]
]

#v(1em)

*Summary.* EBaMl explains one prediction of a binary, multiclass or regression Explainable Boosting Machine (EBM) in two exact ways. The
_minimum change required_ is the fewest features to change so that the prediction flips. The _minimum sufficient
reason_ is the fewest features to fix so that no values of the other features can flip the prediction. Both queries
come from Barceló, Monet, Pérez and Subercaseaux @barcelo2020. The code in `src/ebaml/local/` solves both with
one sort. This paper proves that the sort is optimal. A regressor reduces to the binary case by a shift of the intercept, and the answer "inside an interval" has two margins.
The counterfactual of two margins is the smaller of two exact answers. The sufficient reason of two margins is a
covering problem. The code solves it with a MIP solver, a local search or a greedy, and the paper states what a result proves. A multiclass classifier has one margin for each rival
class, so it uses the same results. The sufficient reason of several margins is NP-hard, because it contains Set Cover, and it has the same hardness of
approximation. It stays NP-hard with two margins only, so for three classes, because it contains the partition problem.
The set of the greedy has a logarithmic bound (@sec-bounds). Lean 4 @lean4 checks every statement except the published
results on hardness, which are named premises (@sec-premises), and the certificates of the solvers (@sec-solvers,
@sec-limits). The appendix tells the reader how to repeat the check.

= Claims and scope <sec-claims>

The proof covers a binary EBM, a multiclass EBM and a regressor, all without interaction terms. The score of such a model is a sum of
one term per feature, and this is the only fact that the proof needs.

*Claim 1 (minimum change required).* The function `_counterfactual` returns a set of features whose change flips
the prediction. No set with fewer features has a change that flips the prediction. If the function returns `None`, no
change of any set of features flips the prediction.

*Claim 2 (minimum sufficient reason).* The function `_sufficient_reason`, with the order of `fixing_order`, returns
a set of features that is sufficient. No set with fewer features is sufficient. If the function returns `None`, no set
of features is sufficient, and the set of all features is not sufficient either.

*Claim 3 (regressor).* For a regressor with a threshold $tau$, the margin of the decision is the margin of the binary
model with the intercept $b - tau$. Claims 1 and 2 therefore hold for the decisions "above $tau$" and "at most $tau$"
with no new proof (@sec-regressor, Lemmas 7 and 8). The code does this shift in `compute_local_facts`.

*Claim 4 (inside an interval).* When the predicted value is inside the interval, the decision has two margins. The
fewest features that flip it are the fewest of the two answers for the margins, and `_smallest_counterfactual` returns
this number (Theorem 5).

*Claim 5 (solvers).* For a decision with several margins, the code builds a covering problem, and a `CoveringSolver`
of `covering_solvers.py` solves it: `MipCover`, `LocalSearchCover` or `GreedyCover`. Each set that a solver returns is
sufficient, because the code checks it with the definition of @sec-covering. The status `minimality` says that the set is
the smallest only if the MIP solver reports a proved optimum (`SOLVER_PROOF`), or if the size of the set equals a lower
bound (`AT_LOWER_BOUND`) (Theorem 12, Corollary 6, Lemma 17). A
proved optimum rests on the certificate of the MIP solver, which Lean does not check, and on floating-point tolerances
(@sec-solvers). The removal pass of the greedy returns a set from which no feature can be removed (Theorem 4).

*Claim 6 (multiclass classifier).* For a multiclass classifier, the predicted class $w$ has one margin for each rival
class $j$: the score of $w$ minus the score of $j$, with the deviation $sigma_w + sigma_j$. The fewest features that
change the predicted class are the fewest of the answers for the rivals, and `_smallest_counterfactual` returns this
number (Theorem 6). A set keeps the class iff it is sufficient for the margin of every rival, so Claim 5 holds for the
sufficient reason of a multiclass classifier (Lemma 11). The sum $sigma_w + sigma_j$ is an upper bound of the deviation
of the margin for any correlation between the two scores (Lemma 12).

*Claim 7 (hardness).* The covering problem of several margins contains Set Cover. A set of features is sufficient for
the problem of the reduction iff the matching sets cover every element (Theorem 7). A multiclass classifier with one
rival class for each element has this problem as its sufficient reason (Theorem 8). The decision problem is NP-complete
(Corollary 3), so an algorithm that finds a smallest sufficient set in polynomial time exists only if P = NP. The
reduction keeps the optimum and the approximation ratio (Theorem 9). So the hardness of approximation of Set Cover
@dinur2014 holds for the sufficient reason (Corollary 4). The claim covers the gain table of the sufficient reason.
The recourse paper @ebamlrecourse states the same facts for the counterfactual of a chosen class. The question stays NP-complete for each
fixed number of margins from two up, so also for a classifier with three classes (Theorem 33, Corollary 11). Lean proves
these statements for polynomial time on a Turing machine, and it trusts only the published results of @sec-premises.

*Claim 8 (allowed bins).* When the caller limits the bins that a feature may move to, and makes some features
immutable, Claims 1, 4 and 6 hold for the changes that keep to these limits. The answer never changes an immutable
feature, and fewer allowed bins never make a flip easier (@sec-allowed, Theorems 10 and 11, Lemmas 18 and 19). The
code builds $A$ from `LocalOptions.recourse` in `RecourseOptions.restrict`, and computes the case $A = P$ when the
options set no limit.

*Claim 9 (the size of the greedy set).* For the sufficient reason, `GreedyCover` returns at most
$1 + g ln(m (1 + epsilon) \/ epsilon)$ features over the real numbers, for each set of $g$ features whose $m$ margins reach the
tolerance $epsilon$ of the code (Theorem 34). On the problems of the reduction from Set Cover, the ratio to the smallest
size is $1 + ln m$.

The proof does not cover the other parts of the code. @sec-limits lists them. The counterfactual and the sufficient
reason move different scores by $z$ deviations. @sec-limits states the uncertainty model of each claim.

= Model <sec-model>

This section fixes the model and the glossary. The model follows the code line by line. The glossary gives one
term to each concept, and the text uses this term everywhere.

*Glossary.*
#table(
  columns: (auto, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Term*], [*Meaning*],
  [feature], [An element $i$ of the finite set $I$. The set $I$ has $n$ elements.],
  [bin], [A value class of a feature. Feature $i$ has the set of bins $B_i$. A categorical value is one bin.],
  [score], [The mean score $s_i (v)$ of bin $v$ of feature $i$. It is a real number.],
  [deviation], [The standard deviation $sigma_i (v) >= 0$ of the score of bin $v$.],
  [plausible bin], [A bin with enough training support. The set $P_i subset.eq B_i$ holds them.],
  [instance], [The input to explain. It has bin $c_i in P_i$ for each feature $i$.],
  [margin], [The distance of the prediction from the decision boundary, seen from the predicted class.],
  [change], [A set $S$ of features and a plausible bin $w_i$ for each feature in $S$.],
  [flip], [A change _flips_ the prediction when its robust margin is below zero.],
  [fixed], [A feature is _fixed_ when its bin is known to be $c_i$.],
  [sufficient], [A set $F$ of fixed features is _sufficient_ when its worst-case margin is above zero.],
  [drop, gain], [The numbers $d_i$ and $h_i$ of @sec-model. The code sorts them.],
  [threshold], [The score $tau$ at which a margin changes sign. It is $0$ for a classifier.],
  [decision], [The claim that the explanations keep. A decision holds while every one of its margins is positive.],
)

The code reads a model with one term per feature, and it rejects interaction terms (`read_features`). The model is
therefore the data below. A bin set $B_i$ may be any set. Only $P_i$ must be finite, and it is, because the
code stores one flag per bin.

#notation("data", [
  The finite set $I$ of features. For each feature $i$: the set $B_i$, the score $s_i : B_i -> RR$, the deviation
  $sigma_i : B_i -> RR$ with $sigma_i >= 0$, the finite set $P_i subset.eq B_i$ of plausible bins, and the bin
  $c_i in P_i$ of the instance. The intercept $b in RR$. The number $z >= 0$ of deviations. The code takes $z$ from
  `confidence_level` in $[0, 1)$ with the inverse normal distribution, so $z >= 0$.
])

The code marks $c_i$ as plausible for each feature (in `read_features`). Therefore $P_i$ is not empty, and a minimum
over $P_i$ exists.

#notation("sign and margin", [
  The logit is $L = b + sum_(i in I) s_i (c_i)$. The sign is $epsilon = 1$ if $L > 0$, and $epsilon = -1$ otherwise.
  The signed score is $t_i (v) = epsilon dot s_i (v)$. The margin is
  $ M = epsilon b + sum_(i in I) t_i (c_i) = epsilon L. $
])

The sign is $-1$ for $L = 0$. This is the same as in the code (`sign = 1 if logit > 0 else -1`).

#notation("pessimistic and guaranteed score", [
  For $v in P_i$ let $p_i (v) = t_i (v) + z sigma_i (v)$ and $g_i (v) = t_i (v) - z sigma_i (v)$.
  The score $p_i (v)$ is the highest signed score of bin $v$ within $z$ deviations. It is the hardest case for a
  flip. The score $g_i (v)$ is the lowest signed score within $z$ deviations. It is the hardest case for the
  prediction to stay.
])

The code gives the value $+infinity$ to each bin outside $P_i$ (in `robust_scores`). A minimum over all bins is then
a minimum over $P_i$. The paper restricts the minimum to $P_i$, and so it needs no extended reals.

#notation("change and robust margin", [
  A _change_ is a set $S subset.eq I$ and a bin $w_i in P_i$ for each $i in S$. Its robust margin is
  $ R(S, w) = epsilon b + sum_(i in.not S) t_i (c_i) + sum_(i in S) p_i (w_i). $
  The change _flips_ the prediction iff $R(S, w) < 0$.
])

A feature outside $S$ keeps its score without deviation. The code does this (in `_counterfactual`), and the module
docstring says so. @sec-limits compares this uncertainty model with the model of the sufficient reason.

#notation("drop", [
  $d_i = t_i (c_i) - min_(v in P_i) p_i (v)$. Let $beta_i in P_i$ be a bin where $p_i$ reaches this minimum.
])

#notation("worst-case margin and gain", [
  For a set $F subset.eq I$ of fixed features,
  $ W(F) = epsilon b + sum_(i in F) g_i (c_i) + sum_(i in.not F) min_(v in P_i) g_i (v). $
  The set $F$ is _sufficient_ iff $W(F) > 0$. The gain of feature $i$ is
  $h_i = g_i (c_i) - min_(v in P_i) g_i (v)$. Then $h_i >= 0$, because $c_i in P_i$.
])

#notation("greedy rule", [
  Let $e : {0, dots, n - 1} -> I$ be a bijection such that the values $d_(e(0)), dots, d_(e(n-1))$ do not increase
  (for the gains, the values $h_(e(j))$). Ties may have any order. Let $Pi_k$ be the sum of the first $k$ values.
  The code returns the first $k$ with $Pi_k > M$ for the drops (the search starts at $k = 1$), and the first $k$
  with $W(emptyset) + Pi_k > 0$ for the gains (the search starts at $k = 0$). If no $k <= n$ has this property,
  the code returns `None`.
])

*Correspondence of symbols to the code.* The code is in `src/ebaml/local/facts.py`, `fact_features.py`,
`counterfactuals.py`, `sufficient_reasons.py` and `completions.py`. The table names the function
that computes each symbol.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$z$], [`statistics.NormalDist().inv_cdf((1 + confidence_level) / 2)`], [`compute_local_facts`],
  [$b$], [`intercept = float(np.ravel(ebm.intercept_)[0])`], [`compute_local_facts`],
  [$L$], [`logit = intercept + sum(f.current ...)`], [`compute_local_facts`],
  [$epsilon$], [`sign = 1 if logit > 0 else -1`], [`compute_local_facts`],
  [$t_i (v)$], [`scores = sign * feature.scores`], [`robust_scores`],
  [$P_i$, $c_i in P_i$], [`_plausible_bins`, then `plausible[bin_index] = True`], [`_plausible_bins, read_features`],
  [$p_i$, $g_i$], [`scores + stds` and `scores - stds`, with `np.inf` outside $P_i$], [`robust_scores`],
  [$M$], [`margin = sign * intercept + sum(sign * f.current ...)`], [`_counterfactual`],
  [$min p_i$, $beta_i$], [`best = int(np.argmin(pessimistic))`], [`_counterfactual`],
  [$d_i$], [`sign * feature.current - float(pessimistic[best])`], [`_counterfactual`],
  [order $e$ for $d$], [`sorted(drops, ..., reverse=True)`], [`_counterfactual`],
  [first $k$ with $Pi_k > M$], [`np.flatnonzero(margin - np.cumsum(...) < 0)`, `flips[0] + 1`], [`_counterfactual`],
  [$h_i$], [`guaranteed[feature.bin_index] - guaranteed.min()`], [`fixing_order`],
  [order $e$ for $h$], [`sorted(gains, ..., reverse=True)`], [`fixing_order`],
  [$W(emptyset)$], [`worst = sign * intercept + sum(... .min() ...)`], [`_sufficient_reason`],
  [$W(emptyset) + Pi_k$], [`margins = worst + np.concatenate(([0.0], np.cumsum(...)))`], [`_sufficient_reason`],
  [first $k$ with $W(emptyset) + Pi_k > 0$], [`np.flatnonzero(margins > 0)`, `enough[0]`], [`_sufficient_reason`],
)

The Lean file `proofs/EBaMlProofs/LocalExplanations/Model.lean` states these notations as the structure `EBaMlProofs.LocalExplanations.Model` and the
definitions `logit`, `eps`, `t`, `margin`, `p`, `g`, `pmin`, `drop`, `gain`, `beta`, `robustMargin`, `Admissible`,
`CanFlip`, `worst` and `Sufficient`.

= The abstract result <sec-abstract>

This section knows nothing about EBMs. Let $I$ be a finite set with $n$ elements, and let $d : I -> RR$.
For a finite set $S$, write $d(S) = sum_(i in S) d(i)$.

#definition("top set", [
  A set $T subset.eq I$ is a _top set_ of $d$ iff $d(j) <= d(i)$ for each $i in T$ and each $j in.not T$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Greedy.lean", "EBaMlProofs.LocalExplanations.Greedy.IsTopSet"))

#lemma("top-set bound", [
  If $T$ is a top set of $d$ and $|S| = |T|$, then $d(S) <= d(T)$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Greedy.lean", "EBaMlProofs.LocalExplanations.Greedy.topSet_sum_le"))

#v(0.3em)
*Warning.* The condition $|S| = |T|$ is necessary. Take $d = (5, -1)$, $T = I$ and $S = {1}$. Then $T$ is a top
set, but $d(S) = 5 > 4 = d(T)$.
#v(0.5em)

#proof[
  *ASSUME:* $T$ is a top set of $d$, and $|S| = |T|$. *PROVE:* $d(S) <= d(T)$.

  #step(1, "1", [$d(S) - d(T) = d(S without T) - d(T without S)$, because both sets contain the part $S inter T$.])
  #step(1, "2", [$|S without T| = |T without S|$, because $|S| = |T|$ and both differences remove $|S inter T|$.])
  #step(1, "3", [*Case* $S without T = emptyset$.])
  #step(2, "1", [$T without S = emptyset$ by $chevron.l 1 chevron.r 2$.])
  #step(2, "2", [*Q.E.D.* Both differences are empty sums, so $d(S) - d(T) = 0$ by $chevron.l 1 chevron.r 1$.])
  #step(1, "4", [*Case* $S without T eq.not emptyset$. Choose $i_0 in S without T$ with $d(i_0)$ largest in
    $S without T$.])
  #step(2, "1", [$d(i) <= d(i_0)$ for each $i in S without T$, by the choice of $i_0$.])
  #step(2, "2", [$d(i_0) <= d(j)$ for each $j in T without S$, because $j in T$, $i_0 in.not T$, and
    Definition 1.])
  #step(2, "3", [$d(S without T) <= |S without T| dot d(i_0) = |T without S| dot d(i_0) <= d(T without S)$,
    by $chevron.l 2 chevron.r 1$, $chevron.l 1 chevron.r 2$ and $chevron.l 2 chevron.r 2$.])
  #step(2, "4", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ and $chevron.l 2 chevron.r 3$.])
  #step(1, "5", [*Q.E.D.* by $chevron.l 1 chevron.r 3$ and $chevron.l 1 chevron.r 4$.])
]

The proof compares each value of $S without T$ with one common bound $d(i_0)$. This replaces the pairing of the
two sets by a bijection. It needs no choice of a bijection and gives the same bound.

#lemma("prefixes are top sets", [
  Let $e : {0, dots, n - 1} -> I$ be a bijection such that $d compose e$ does not increase. Let
  $T_k = e({0, dots, k - 1})$ and $Pi_k = sum_(j < k) d(e(j))$. For $k <= n$, the set $T_k$ is a top set of $d$,
  $|T_k| = k$, and $d(T_k) = Pi_k$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Greedy.lean", "EBaMlProofs.LocalExplanations.Greedy.isTopSet_prefixSet", "EBaMlProofs.LocalExplanations.Greedy.card_prefixSet", "EBaMlProofs.LocalExplanations.Greedy.sum_prefixSet"))

#proof[
  *ASSUME:* $e$ is a bijection, $d compose e$ does not increase, and $k <= n$. *PROVE:* the three claims.

  #step(1, "1", [$|T_k| = k$, because $e$ is injective.])
  #step(1, "2", [$d(T_k) = Pi_k$, because $e$ maps the positions $0, dots, k - 1$ one-to-one onto $T_k$.])
  #step(1, "3", [$T_k$ is a top set.])
  #step(2, "1", [*Let* $i in T_k$ and $j in.not T_k$. *Let* $a = e^(-1)(i)$ and $b = e^(-1)(j)$.])
  #step(2, "2", [$a < k <= b$, by the definition of $T_k$.])
  #step(2, "3", [$d(j) = d(e(b)) <= d(e(a)) = d(i)$, because $d compose e$ does not increase and $a < b$.])
  #step(2, "4", [*Q.E.D.* by $chevron.l 2 chevron.r 3$.])
  #step(1, "4", [*Q.E.D.* by $chevron.l 1 chevron.r 1$, $chevron.l 1 chevron.r 2$ and $chevron.l 1 chevron.r 3$.])
]

#theorem("greedy threshold", [
  Let $tau in RR$, and let $e$ be as in Lemma 2. *Assume* $k <= n$, $Pi_k > tau$, and $Pi_j <= tau$ for each
  $j < k$. Then (a) $d(T_k) > tau$, and (b) each set $S$ with $d(S) > tau$ has $|S| >= k$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Greedy.lean", "EBaMlProofs.LocalExplanations.Greedy.threshold_minimal"))

#proof[
  *ASSUME:* $k <= n$, $Pi_k > tau$, and $Pi_j <= tau$ for each $j < k$. *PROVE:* (a) and (b).

  #step(1, "1", [(a) holds, because $d(T_k) = Pi_k > tau$ by Lemma 2.])
  #step(1, "2", [(b) holds. *Assume* $|S| < k$. *Prove* $d(S) <= tau$.])
  #step(2, "1", [$|S| <= n$, so $T_(|S|)$ exists, and $|T_(|S|)| = |S|$ by Lemma 2.])
  #step(2, "2", [$d(S) <= d(T_(|S|)) = Pi_(|S|)$ by Lemma 1, Lemma 2 and $chevron.l 2 chevron.r 1$.])
  #step(2, "3", [$Pi_(|S|) <= tau$ by the assumption, because $|S| < k$.])
  #step(2, "4", [*Q.E.D.* by $chevron.l 2 chevron.r 2$ and $chevron.l 2 chevron.r 3$.])
  #step(1, "3", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$.])
]

#corollary("no answer", [
  If $Pi_k <= tau$ for each $k <= n$, then $d(S) <= tau$ for each set $S$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Greedy.lean", "EBaMlProofs.LocalExplanations.Greedy.no_answer"))

#proof[
  Let $S$ be a set. Then $|S| <= n$, and $d(S) <= d(T_(|S|)) = Pi_(|S|) <= tau$ by Lemma 1, Lemma 2 and the
  assumption.
]

#corollary("chosen values are positive", [
  Under the assumptions of Theorem 1, $d(e(j)) > 0$ for each $j < k$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Greedy.lean", "EBaMlProofs.LocalExplanations.Greedy.pos_of_threshold"))

#proof[
  *ASSUME:* the assumptions of Theorem 1, and $j < k$ (so $k >= 1$). *PROVE:* $d(e(j)) > 0$.

  #step(1, "1", [$d(e(k - 1)) = Pi_k - Pi_(k-1) > 0$, because $Pi_(k-1) <= tau < Pi_k$.])
  #step(1, "2", [$d(e(j)) >= d(e(k - 1))$, because $j <= k - 1$ and $d compose e$ does not increase.])
  #step(1, "3", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$.])
]

= Application to EBMs <sec-application>

This section applies Theorem 1 to the model of @sec-model. The sum of all scores is additive over the features,
and this is the reason why the abstract result applies.

#lemma("the margin is not negative", [
  $M >= 0$. Therefore no change with $S = emptyset$ flips the prediction.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.margin_nonneg"))

#proof[
  *ASSUME:* the model of @sec-model. *PROVE:* $M >= 0$.

  #step(1, "1", [*Case* $L > 0$. Then $epsilon = 1$ and $M = L > 0$.])
  #step(1, "2", [*Case* $L <= 0$. Then $epsilon = -1$ and $M = -L >= 0$.])
  #step(1, "3", [*Q.E.D.* by the two cases, which cover all values of $L$.])
  The change $(emptyset, w)$ has $R(emptyset, w) = M >= 0$. The code searches from $k = 1$, so it loses nothing.
]

#lemma("best change of a set", [
  For each change $(S, w)$: $R(S, w) = M - sum_(i in S) (t_i (c_i) - p_i (w_i)) >= M - d(S)$, with equality when
  $w = beta$. Therefore a set $S$ has a change that flips the prediction iff $d(S) > M$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.robustMargin_eq", "EBaMlProofs.LocalExplanations.Model.robustMargin_ge", "EBaMlProofs.LocalExplanations.Model.robustMargin_beta", "EBaMlProofs.LocalExplanations.Model.canFlip_iff"))

#proof[
  *ASSUME:* a change $(S, w)$. *PROVE:* the equation, the bound, the equality and the equivalence.

  #step(1, "1", [The equation holds. The sum in $R(S, w)$ differs from the sum in $M$ only in the terms with
    $i in S$. There $p_i (w_i)$ replaces $t_i (c_i)$.])
  #step(1, "2", [The bound holds. For $i in S$ the bin $w_i$ is in $P_i$, so $p_i (w_i) >= min_(v in P_i) p_i (v)$.
    Hence $t_i (c_i) - p_i (w_i) <= d_i$. Sum over $S$ and use $chevron.l 1 chevron.r 1$.])
  #step(1, "3", [The equality holds for $w = beta$, because $p_i (beta_i) = min_(v in P_i) p_i (v)$, so each term
    equals $d_i$.])
  #step(1, "4", [*Case* a change $(S, w)$ flips the prediction. Then $0 > R(S, w) >= M - d(S)$ by
    $chevron.l 1 chevron.r 2$, so $d(S) > M$.])
  #step(1, "5", [*Case* $d(S) > M$. Then $R(S, beta) = M - d(S) < 0$ by $chevron.l 1 chevron.r 3$, and $beta$ is a
    change because $beta_i in P_i$.])
  #step(1, "6", [*Q.E.D.* by $chevron.l 1 chevron.r 4$ and $chevron.l 1 chevron.r 5$.])
]

#lemma("fixing adds the gain", [
  $W(F) = W(emptyset) + sum_(i in F) h_i$. Therefore $F$ is sufficient iff $sum_(i in F) h_i > -W(emptyset)$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.worst_eq", "EBaMlProofs.LocalExplanations.Model.sufficient_iff"))

#proof[
  *ASSUME:* a set $F$. *PROVE:* the equation and the equivalence.

  #step(1, "1", [For each feature $i$ the term of $W(F)$ is $min_(v in P_i) g_i (v)$ if $i in.not F$, and
    $g_i (c_i) = min_(v in P_i) g_i (v) + h_i$ if $i in F$.])
  #step(1, "2", [The equation holds. Sum $chevron.l 1 chevron.r 1$ over all features. The sum of the minima is the
    part of $W(emptyset)$ without $epsilon b$, and the extra terms are $sum_(i in F) h_i$.])
  #step(1, "3", [*Q.E.D.* The equivalence follows from the equation and the definition $W(F) > 0$.])
]

#theorem("minimum change", [
  Let $e$ sort the drops $d_i$ in descending order, and let $k$ be the first position with $Pi_k > M$ (so $k <= n$,
  $Pi_k > M$, and $Pi_j <= M$ for $1 <= j < k$). Then
  (a) the change of the first $k$ features to the bins $beta_i$ flips the prediction,
  (b) no change of fewer than $k$ features flips the prediction,
  (c) each of these $k$ features moves to a bin $beta_i eq.not c_i$, and
  (d) if $Pi_k <= M$ for each $k <= n$, no change of any set of features flips the prediction.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.min_change (a, b)", "EBaMlProofs.LocalExplanations.Model.chosen_bin_differs (c)", "EBaMlProofs.LocalExplanations.Model.min_change_none (d)"))

#proof[
  *ASSUME:* the model, an ordering $e$ of the drops, and the conditions of the statement. *PROVE:* (a)–(d).

  #step(1, "1", [$Pi_0 = 0 <= M$ by Lemma 3, so $Pi_j <= M$ for each $j < k$ including $j = 0$.])
  #step(1, "2", [Theorem 1 with $d$ the drops and $tau = M$ applies, by $chevron.l 1 chevron.r 1$.])
  #step(1, "3", [(a) holds. Theorem 1(a) gives $d(T_k) > M$, and Lemma 4 gives $R(T_k, beta) = M - d(T_k) < 0$.])
  #step(1, "4", [(b) holds. A change of a set $S$ that flips the prediction gives $d(S) > M$ by Lemma 4.
    Theorem 1(b) gives $|S| >= k$.])
  #step(1, "5", [(c) holds. Let $j < k$ and $i = e(j)$.])
  #step(2, "1", [$d_i > 0$ by Corollary 2.])
  #step(2, "2", [*Assume* $beta_i = c_i$. Then $min_(v in P_i) p_i (v) = p_i (c_i) = t_i (c_i) + z sigma_i (c_i)
    >= t_i (c_i)$, because $z >= 0$ and $sigma_i >= 0$. Hence $d_i <= 0$. This contradicts
    $chevron.l 2 chevron.r 1$.])
  #step(2, "3", [*Q.E.D.* by $chevron.l 2 chevron.r 2$.])
  #step(1, "6", [(d) holds. By Corollary 1, $d(S) <= M$ for each set $S$. Lemma 4 then shows that no change of
    $S$ flips the prediction.])
  #step(1, "7", [*Q.E.D.* by $chevron.l 1 chevron.r 3$ to $chevron.l 1 chevron.r 6$.])
]

#theorem("minimum sufficient reason", [
  Let $e$ sort the gains $h_i$ in descending order, and let $k$ be the first position, counted from $0$, with
  $W(emptyset) + Pi_k > 0$. Then
  (a) the first $k$ features are sufficient,
  (b) no set of fewer than $k$ features is sufficient, and
  (c) if $W(emptyset) + Pi_k <= 0$ for each $k <= n$, no set of features is sufficient. This includes the set of all
  features.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.min_sufficient_reason (a, b)", "EBaMlProofs.LocalExplanations.Model.min_sufficient_reason_none (c)"))

#proof[
  *ASSUME:* the model, an ordering $e$ of the gains, and the conditions of the statement. *PROVE:* (a)–(c).

  #step(1, "1", [Theorem 1 with $d$ the gains and $tau = -W(emptyset)$ applies. The condition
    $W(emptyset) + Pi_k > 0$ means $Pi_k > tau$, and $W(emptyset) + Pi_j <= 0$ for $j < k$ means $Pi_j <= tau$.
    For $k = 0$ the second condition is empty.])
  #step(1, "2", [(a) holds. Theorem 1(a) gives $h(T_k) > -W(emptyset)$, so $T_k$ is sufficient by Lemma 5.])
  #step(1, "3", [(b) holds. A sufficient set $F$ has $h(F) > -W(emptyset)$ by Lemma 5, so $|F| >= k$ by
    Theorem 1(b).])
  #step(1, "4", [(c) holds. By Corollary 1, $h(F) <= -W(emptyset)$ for each set $F$, so no set is sufficient by
    Lemma 5.])
  #step(1, "5", [*Q.E.D.* by $chevron.l 1 chevron.r 2$ to $chevron.l 1 chevron.r 4$.])
]

The code returns the first $k$ in each case, and `None` in the case of Theorem 2(d) and Theorem 3(c). Claims 1 and 2 of
@sec-claims follow from Theorems 2 and 3, provided that the code computes the quantities of @sec-model. The
table in @sec-model shows where.

= Decisions with several margins <sec-covering>

A decision such as "inside an interval" holds while two margins are positive at the same time. This section knows
nothing about EBMs. A _problem_ has a finite set $I$ of features, a finite index set $K$ of margins, a number
$W_k$ for each margin (the worst case when no feature is fixed), and a gain $h_(k,i) >= 0$ for each margin $k$ and
feature $i$. A set $F subset.eq I$ is _sufficient_ iff $W_k + sum_(i in F) h_(k,i) > 0$ for each $k in K$. With one
margin this is the definition of @sec-model.

#lemma("monotone", [
  If $F subset.eq G$ and $F$ is sufficient, then $G$ is sufficient.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Covering.lean", "EBaMlProofs.LocalExplanations.Covering.Problem.sufficient_mono"))

#proof[
  Let $k in K$. The gains are not negative, so $sum_(i in F) h_(k,i) <= sum_(i in G) h_(k,i)$. Hence
  $W_k + sum_(i in G) h_(k,i) >= W_k + sum_(i in F) h_(k,i) > 0$.
]

The greedy (`greedy_cover` in `covering_greedy.py`) has two passes. The first pass adds the feature with the largest gain of coverage
(@sec-solvers) until the set is sufficient. The second pass, _prune_, visits the added features from the last to the first.
It removes a feature when the set stays sufficient without it. The proof allows any order in both passes. Let
$"prune"(l, C)$ be the result for a list $l$ of features and a set $C$ at the start of the second pass.

#theorem("the removal pass", [
  Let $C$ be sufficient, and let $l$ hold every feature of $C$. Then $"prune"(l, C)$ is a sufficient subset of $C$,
  and no feature can be removed from it: for each $f in "prune"(l, C)$, the set $"prune"(l, C) without {f}$ is not
  sufficient.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Covering.lean", "EBaMlProofs.LocalExplanations.Covering.Problem.prune_minimal", "EBaMlProofs.LocalExplanations.Covering.Problem.prune_invariant"))

#proof[
  *ASSUME:* a sufficient set $C$, and a list $l$ that holds every feature of $C$. *PROVE:* the three claims.
  *Invariant* for a list $l$ and a set $C$: $C$ is sufficient, and each $f in C$ is in $l$ or is needed (that is,
  $C without {f}$ is not sufficient). We show by induction on $l$ that the invariant gives the three claims.

  #step(1, "1", [*Case* $l$ is empty. Then $"prune"(l, C) = C$, and each $f in C$ is needed, because it is not in
    $l$.])
  #step(1, "2", [*Case* $l = f_0 :: l'$. Let $C'$ be $C without {f_0}$ if this set is sufficient, and $C$ otherwise.
    The pass continues with $C'$ and $l'$.])
  #step(2, "1", [$C'$ is sufficient, and $C' subset.eq C$, by the choice of $C'$.])
  #step(2, "2", [Each $f in C'$ is in $l'$ or is needed in $C'$.])
  #step(3, "1", [*Case* $f$ is in $l'$. Done.])
  #step(3, "2", [*Case* $f = f_0$. Then $f_0 in C'$, so the first choice was not taken, $C' = C$, and
    $C without {f_0}$ is not sufficient. Hence $f_0$ is needed in $C'$.])
  #step(3, "3", [*Case* $f$ is needed in $C$. Then $C' without {f} subset.eq C without {f}$. If $C' without {f}$ were
    sufficient, then $C without {f}$ would be sufficient by Lemma 6. So $f$ is needed in $C'$.])
  #step(3, "4", [*Q.E.D.* The three cases cover each $f in C'$, because $f in C$ and the invariant holds for $C$.])
  #step(2, "3", [The invariant holds for $C'$ and $l'$ by $chevron.l 2 chevron.r 1$ and $chevron.l 2 chevron.r 2$.
    The induction hypothesis gives the three claims for the result, and the result is a subset of $C' subset.eq C$.])
  #step(1, "3", [*Q.E.D.* The assumption of the theorem is the invariant for $C$, because each $f in C$ is in $l$.])
]

Each solver of the code checks the empty set first. When the empty set is not sufficient, the lower bound of the
solver is at least $1$: the code takes `max(1, ...)` of the LP value in `_lower_bound`, and it uses $1$ when the solver
has no backend for the LP. So a result with one feature reaches the bound, and its status
`minimality` is `AT_LOWER_BOUND`. Corollary 6 proves this case. For a larger result, the status rests on the solver or on
the bound of Lemma 17. An example shows that the two passes of the greedy alone do not give a smallest set. Take three margins with
$W = (-3/2, -5/2, -7/2)$ and four features with the gains $h_1 = (2, 2, 0)$, $h_2 = (2, 0, 2)$, $h_3 = (1, 2, 3)$
and $h_4 = (0, 3, 3)$. The first pass adds the features $3, 1, 2$, and the set is sufficient. No feature can be
removed, but $\{2, 4\}$ is also sufficient and has fewer features. The test problem `GREEDY_IS_NOT_OPTIMAL` is this
example.

= Regressors and the answer inside an interval <sec-regressor>

A regressor predicts the value $L = b + sum_i s_i (c_i)$. A decision is a claim about $L$. The code gives it as a
list of _margins_ (`Margin` in `decisions.py`). Each margin has a sign $sigma in {1, -1}$ and a threshold $tau$, and its
value is $sigma (L - tau)$. A binary classifier is the case with one margin and $tau = 0$.
The code (`Threshold.side` and `Interval.side`) chooses the margins as follows.

#table(
  columns: (auto, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Claim that holds*], [*Margins $(sigma, tau)$*],
  [above $t$], [$(1, t)$],
  [at most $t$], [$(-1, t)$],
  [above $l$ and at most $u$ (inside)], [$(1, l)$ and $(-1, u)$],
)

The next lemmas apply to the margin with the data $(sigma, tau)$ when $sigma$ is the sign that the claim has. Let
$m_tau$ be the model of @sec-model with the intercept $b - tau$ and the same scores, deviations, plausible bins and
instance bins. The code does this shift: it passes `intercept - margin.threshold` to the algorithms (`Bound` in
`compute_local_facts`).

#lemma("the shift", [
  (a) The logit of $m_tau$ is $L - tau$. (b) The sign of $m_tau$ is $1$ if $tau < L$, and $-1$ otherwise. (c) The
  margin of $m_tau$ is $epsilon (L - tau)$ with this sign. So a prediction above $tau$ has the margin $L - tau$ of the
  claim "above $tau$", and any other prediction has the margin $tau - L$ of the claim "at most $tau$".
], lean: ("proofs/EBaMlProofs/LocalExplanations/Regressor.lean", "EBaMlProofs.LocalExplanations.Model.shift_logit", "EBaMlProofs.LocalExplanations.Model.shift_eps", "EBaMlProofs.LocalExplanations.Model.shift_margin_eq"))

#proof[
  (a) $(b - tau) + sum_i s_i (c_i) = L - tau$. (b) The sign is $1$ iff the logit $L - tau$ is above $0$, which holds
  iff $tau < L$. (c) The margin is the sign times the logit (Notation of @sec-model), and the logit is $L - tau$.
]

The shifted model $m_tau$ is a model of @sec-model. Theorems 2 and 3 therefore hold for it, and they are the
statements about the regressor decision "above $tau$" or "at most $tau$" (Claim 3). The function
`_counterfactual` and the function `_sufficient_reason` run on $m_tau$.

#lemma("a flip crosses the threshold", [
  Let $z = 0$, and let $x$ be the predicted value after a change $(S, w)$. The robust margin $R(S, w)$ of $m_tau$ is
  negative iff $x < tau$ when $tau < L$, and iff $x > tau$ when $L <= tau$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Regressor.lean", "EBaMlProofs.LocalExplanations.Model.shift_robustMargin_neg_iff"))

#proof[
  With $z = 0$ the pessimistic score is the signed score, so $R(S, w) = epsilon (x - tau)$ for the sign $epsilon$ of
  $m_tau$. For $epsilon = 1$ this is negative iff $x < tau$. For $epsilon = -1$ it is negative iff $x > tau$.
]

A change that the code finds therefore moves the value to the other side of $tau$. The converse fails only at the
point $x = tau$ for a prediction above $tau$. @sec-limits discusses this tie.

When the predicted value is inside the interval $(l, u]$, the two shifted models have the signs $1$ and $-1$.
A change flips the decision "inside" iff it makes one of the two robust margins negative.

#theorem("inside an interval", [
  Let $l < L <= u$. Let $k_1$ and $k_2$ be the positions of Theorem 2 for the models $m_l$ and $m_u$. Then
  (a) the signs of $m_l$ and $m_u$ are $1$ and $-1$,
  (b) a set $S$ flips the decision iff it flips the margin of $m_l$ or the margin of $m_u$,
  (c) the smallest set that flips the decision has $min(k_1, k_2)$ features, and
  (d) if neither model has a position, no set flips the decision.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Regressor.lean", "EBaMlProofs.LocalExplanations.Model.inside_eps (a)", "EBaMlProofs.LocalExplanations.Model.canFlipInside_iff (b)", "EBaMlProofs.LocalExplanations.Model.min_change_inside (c)", "EBaMlProofs.LocalExplanations.Model.min_change_inside_none (d)"))

#proof[
  *ASSUME:* $l < L <= u$ and the positions $k_1$ and $k_2$ of Theorem 2. *PROVE:* (a)–(d).

  #step(1, "1", [(a) holds by Lemma 7(b), because $l < L$ and $not (u < L)$.])
  #step(1, "2", [(b) holds. A change $(S, w)$ flips the decision iff $R_l (S, w) < 0$ or $R_u (S, w) < 0$. The
    plausible bins and the set $S$ are the same for both models. So the change flips one margin iff $S$ can flip
    that margin.])
  #step(1, "3", [(c) holds.])
  #step(2, "1", [The first $min(k_1, k_2)$ features of the model with the smaller position, moved to the bins
    $beta$, flip the decision, by Theorem 2(a) and $chevron.l 1 chevron.r 2$.])
  #step(2, "2", [A set $S$ that flips the decision has $|S| >= k_1$ or $|S| >= k_2$ by Theorem 2(b) and
    $chevron.l 1 chevron.r 2$. So $|S| >= min(k_1, k_2)$.])
  #step(2, "3", [*Q.E.D.* by $chevron.l 2 chevron.r 1$ and $chevron.l 2 chevron.r 2$.])
  #step(1, "4", [(d) holds by Theorem 2(d) for each model and $chevron.l 1 chevron.r 2$.])
  #step(1, "5", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 4$.])
]

The code takes the first of the two answers when both have the same size (`min` in `_smallest_counterfactual`). The
size is the same, and the named features may differ.

The sufficient reason of a decision with the margins $m_k$ is a covering problem.

#lemma("several margins", [
  Let $m_k$ be the shifted models of the margins of a decision. A set $F$ is sufficient for the problem with
  $W_k = W_k (emptyset)$ and the gains $h_(k,i)$ of $m_k$ iff $F$ is sufficient for each model $m_k$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Regressor.lean", "EBaMlProofs.LocalExplanations.problemOfModels_sufficient"))

#proof[
  By Lemma 5, $F$ is sufficient for $m_k$ iff $W_k (emptyset) + sum_(i in F) h_(k,i) > 0$. This is the condition of
  the problem for the margin $k$. The gains of a model are not negative, so the data form a problem.
]

Lemma 9 puts the sufficient reason of "inside" under Lemma 6, Theorems 4 and 12 and Corollary 6. The function
`gain_table` computes the numbers $W_k$ and $h_(k,i)$, and `_several_margins_reason` gives them to the solver of
`LocalOptions.search` as a problem with one alternative for each feature.

*Correspondence of symbols to the code* for this section.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$(sigma, tau)$], [`Margin(sign, threshold, opposite)`], [`Threshold.side`, `Interval.side`],
  [intercept $b - tau$], [`Bound(intercept - margin.threshold, margin.sign)`], [`compute_local_facts`],
  [the answer for a margin], [`_change_search(view, margin.offset(intercepts), margin.sign, deviation_weight)`], [`_smallest_counterfactual`],
  [$min(k_1, k_2)$], [`kernels.smallest_margin(answers)` (kernel K5, @sec-margin-choice)], [`_smallest_counterfactual`],
  [$W_k (emptyset)$], [`bound.sign * bound.intercept + sum(scores.min() ...)`], [`gain_table`],
  [$h_(k,i)$], [`scores[f.bin_index] - scores.min()`], [`gain_table`],
  [first pass of `Greedy`], [`_next_pick` until `problem.sufficient(picked)`], [`greedy_cover`],
  [$"prune"$], [`for pick in reversed(list(picked))`], [`greedy_cover`],
  [$F$ is sufficient], [`all(margin > 0 for margin in self.margins(choices))`], [`CoveringProblem.sufficient`],
  [the bound $1$ of Corollary 6], [`max(1, math.ceil(...))`, or `1` with no backend], [`_lower_bound`, `_open`],
  [the status `minimality`], [`len(ordered) <= lower_bound`, then `proved`], [`make_cover`],
)


= Multiclass classifiers <sec-multiclass>

A multiclass EBM has one score $s_(k,i) (v)$ for each class $k$, each feature $i$ and each bin $v$, and one intercept
$b_k$ for each class. The score of the class $k$ at the instance is $S_k = b_k + sum_i s_(k,i) (c_i)$. The predicted
class $w$ has the highest score. `MulticlassLocal.frame` gives it one margin for each rival $j != w$: the sign is $1$,
the threshold is $0$, and `Margin.columns` names the pair $(w, j)$. The code reads the scores, the intercepts and the
deviations of the pair in `Feature.against`, `Margin.offset` and `Margin.value`.

Let $m_j$ be the model of @sec-model with the intercept $b_w - b_j$, the scores $s_(w,i) - s_(j,i)$, the deviations
$sigma_(w,i) + sigma_(j,i)$, and the same plausible bins and instance bins. The deviation of a difference of two scores
has no covariance term, because an EBM stores no covariance between the scores of two classes.

#lemma("the winner", [
  (a) The logit of $m_j$ is $S_w - S_j$. (b) Every logit of $m_j$ with $j != w$ is positive iff $S_j < S_w$ for every
  rival. (c) When the logit of $m_j$ is positive, the sign of $m_j$ is $1$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Multiclass.lean", "EBaMlProofs.LocalExplanations.Multiclass.logit_marginModel (a)", "EBaMlProofs.LocalExplanations.Multiclass.winner_iff (b)", "EBaMlProofs.LocalExplanations.Multiclass.marginModel_eps (c)"))

#proof[
  (a) $(b_w - b_j) + sum_i (s_(w,i) (c_i) - s_(j,i) (c_i)) = S_w - S_j$. (b) follows from (a). (c) The sign is $1$
  iff the logit is above $0$.
]

Lemma 10 shows that the models $m_j$ are the margins of the code, and it holds only when the predicted class wins
every pair strictly. @sec-limits discusses the tie.

#theorem("the class changes", [
  Let $S_w > S_j$ for every rival $j$. Let a set $S$ _change the class_ if some admissible change of $S$ makes the
  robust margin of some $m_j$ negative. Then (a) $S$ changes the class iff it can flip the margin of $m_j$ for some
  rival $j$. Let the rival $j_0$ have the position $k$ of Theorem 2, and let every other rival either have no set that
  flips its margin, or need at least $k$ features. Then (b) the set of the first $k$ features of $j_0$, moved to the
  bins $beta$, changes the class, and no set of fewer than $k$ features changes it. (c) If no set can flip the margin
  of any rival, no set changes the class.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Multiclass.lean", "EBaMlProofs.LocalExplanations.Multiclass.canFlipClass_iff (a)", "EBaMlProofs.LocalExplanations.Multiclass.min_change_class (b)", "EBaMlProofs.LocalExplanations.Multiclass.min_change_class_none (c)"))

#proof[
  *ASSUME:* $S_w > S_j$ for every rival, and the positions of Theorem 2.
  *PROVE:* (a)–(c).

  #step(1, "1", [(a) holds. A change $(S, v)$ changes the class iff $R_j (S, v) < 0$ for some rival $j$. The plausible
    bins and the set $S$ are the same for every rival, so the change flips the margin of $m_j$ iff $S$ can flip it.])
  #step(1, "2", [(b) holds.])
  #step(2, "1", [The first $k$ features of $j_0$, moved to the bins $beta$, flip the margin of $m_(j_0)$ by Theorem 2(a).
    So they change the class by $chevron.l 1 chevron.r 1$.])
  #step(2, "2", [A set $S$ that changes the class can flip the margin of some rival $j$ by $chevron.l 1 chevron.r 1$.
    By the assumption on the rivals, either this is impossible, or $|S| >= k$.])
  #step(2, "3", [*Q.E.D.* by $chevron.l 2 chevron.r 1$ and $chevron.l 2 chevron.r 2$.])
  #step(1, "3", [(c) holds by $chevron.l 1 chevron.r 1$.])
  #step(1, "4", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$.])
]

Each rival has its own position $k_j$ from Theorem 2, or no position. The rival with the smallest position is $j_0$, and
the other rivals have a larger position or none, so the assumption of Theorem 6 holds. The code takes the first rival
when two rivals have the same position (`min` in `_smallest_counterfactual`). The size is the same, and the named
features may differ.

The sufficient reason of the predicted class has one condition for each rival, so it is a covering problem.

#lemma("several rivals", [
  A set $F$ is sufficient for the covering problem of the rivals iff $F$ is sufficient for each model $m_j$ with
  $j != w$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Multiclass.lean", "EBaMlProofs.LocalExplanations.Multiclass.sufficient_class_iff"))

#proof[
  This is Lemma 9 for the family of the models $m_j$, indexed by the rivals.
]

Lemma 11 puts the sufficient reason of a multiclass classifier under Lemma 6, Theorems 4 and 12 and Corollary 6, as
Lemma 9 does for the answer "inside". The function `gain_table` computes the numbers, and the search of
`LocalOptions.search` solves the problem. The status `minimality` has the same meaning as in Claim 5.

#lemma("the deviation of a margin", [
  Let $sigma_x, sigma_y >= 0$ be the deviations of two scores, and let $rho in [-1, 1]$ be their correlation. The
  variance of their difference, $sigma_x^2 + sigma_y^2 - 2 rho sigma_x sigma_y$, is at most $(sigma_x + sigma_y)^2$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Multiclass.lean", "EBaMlProofs.LocalExplanations.sd_sum_bound"))

#proof[
  The difference of the two sides is $2 (1 + rho) sigma_x sigma_y >= 0$.
]

Lemma 12 shows that the sum $sigma_w + sigma_j$ is at least the deviation of the margin for every correlation. The model
of @sec-model takes the deviation of each margin as given, so the proof covers the code with this sum.

*Correspondence of symbols to the code* for this section.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$w$], [`int(np.argmax(scores))`], [`MulticlassLocal.frame`],
  [margin of $m_j$], [`Margin(1, 0.0, self.classes[rival], (winner, rival))`], [`MulticlassLocal.frame`],
  [$b_w - b_j$], [`intercepts[winner] - intercepts[rival]`], [`Margin.offset`],
  [$s_(w,i) - s_(j,i)$], [`scores[:, winner] - scores[:, rival]`], [`Feature.scores`],
  [$sigma_(w,i) + sigma_(j,i)$], [`stds[:, winner] + stds[:, rival]`], [`Feature.stds`],
  [the answer for a rival], [`_change_search(view, margin.offset(intercepts), margin.sign, deviation_weight)`], [`_smallest_counterfactual`],
  [the rival with the smallest position], [`kernels.smallest_margin(answers)` (kernel K5, @sec-margin-choice)], [`_smallest_counterfactual`],
  [$W_j (emptyset)$, $h_(j,i)$], [`robust_scores(f.against(bound.columns), ...)`], [`gain_table`],
)

= The sufficient reason of several margins is NP-hard <sec-hardness>

@sec-covering shows that sorting does not solve the covering problem. This section shows that no fast exact algorithm
exists unless P = NP, which is why the code uses a MIP solver with a time limit. The covering problem contains Set
Cover, so each exact algorithm for it is also an exact algorithm for Set Cover.

An instance of _Set Cover_ has a finite set $U$ of elements, a finite family of sets $S_i subset.eq U$ with an index
$i in I$, and a number $K$. The question is whether some $F subset.eq I$ with $|F| <= K$ has $union.big_(i in F) S_i = U$.
Such an $F$ is a _cover_. Karp @karp1972 proves that this question is NP-complete.

The reduction makes one margin for each element and one feature for each set. For each $k in U$ and $i in I$, let
$W_k = -1/2$, and let $h_(k,i) = 1$ if $k in S_i$ and $h_(k,i) = 0$ otherwise. The gains are not negative, so the
numbers form a problem in the sense of @sec-covering. The table has $|U| |I|$ entries, so the reduction needs a time
that is linear in the size of the instance.

#lemma("counting the gains", [
  Let $k in U$ and $F subset.eq I$. Then $sum_(i in F) h_(k,i) > 1/2$ iff some $i in F$ has $k in S_i$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Hardness.lean", "EBaMlProofs.LocalExplanations.Hardness.SetCover.half_lt_sum_iff"))

#proof[
  The sum is the number of sets in $F$ that hold $k$. This number is an integer, so it is greater than $1/2$ iff it is
  at least $1$, that is, iff some set in $F$ holds $k$.
]

#theorem("the reduction", [
  A set $F subset.eq I$ is sufficient for the problem of the reduction iff $F$ is a cover. Hence a cover of at most $K$
  sets exists iff a sufficient set of at most $K$ features exists.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Hardness.lean", "EBaMlProofs.LocalExplanations.Hardness.SetCover.sufficient_iff_cover", "EBaMlProofs.LocalExplanations.Hardness.SetCover.min_size_iff"))

#proof[
  *ASSUME:* an instance of Set Cover and a set $F$. *PROVE:* $F$ is sufficient iff $F$ is a cover.
  #step(1, "1", [$F$ is sufficient iff $-1/2 + sum_(i in F) h_(k,i) > 0$ for each $k in U$. This is the definition
    of @sec-covering with $W_k = -1/2$.])
  #step(1, "2", [For each $k in U$, $-1/2 + sum_(i in F) h_(k,i) > 0$ iff $sum_(i in F) h_(k,i) > 1/2$.])
  #step(1, "3", [For each $k in U$, this holds iff some $i in F$ has $k in S_i$, by Lemma 13.])
  #step(1, "4", [*Q.E.D.* The three steps say that $F$ is sufficient iff each element lies in a set of $F$. The second
    statement of the theorem follows, because the same $F$ serves both questions and $|F|$ is the same.])
]

The second statement of Theorem 7 is the claim of a reduction. It maps a question about covers to a question about sufficient
sets, and the answers are equal.

#corollary("NP-completeness", [
  The question "does a sufficient set of at most $K$ features exist" for a problem with rational numbers is
  NP-complete. The same holds for the sufficient reason of a multiclass classifier with rational numbers.
], lean: ("proofs/EBaMlProofs/LocalExplanations/HardnessNP.lean", "EBaMlProofs.LocalExplanations.Hardness.covering_complete", "EBaMlProofs.LocalExplanations.Hardness.classifier_complete"))

#proof[
  *ASSUME:* Set Cover is NP-hard @karp1972. *PROVE:* both questions are NP-complete.
  #step(1, "1", [The question is in NP. A certificate has one symbol for each feature, which says whether the feature is in
    $F$. The check counts the features of $F$ and adds the gains of $F$ for each margin. It uses fractions with binary
    numbers, and its time is polynomial in the length of the instance (`covering_mem_NP`, `classifier_mem_NP`).])
  #step(1, "2", [The table of the reduction has one entry for each pair of an element and a set, so a machine writes it in
    polynomial time (`coverToCovering_polyTime`). By Theorem 7, the answers are equal. So the question for a covering
    problem is NP-hard.])
  #step(1, "3", [The classifier of Lemma 28 has one score for each entry of the table, and a machine writes it in polynomial
    time (`coveringToClassifier_polyTime`). So the question for a classifier is NP-hard.])
  #step(1, "4", [*Q.E.D.* @sec-premises gives the meaning of polynomial time and of NP.])
]

Theorem 7 is about an abstract table of gains. The next two statements show that a multiclass classifier of the model
of @sec-model produces this table. The first one is about a binary model with two bins for each feature.

#lemma("a model of the shape of the reduction", [
  Let $m$ be a binary model with $z = 0$, with the intercept $b$, and with two bins for each feature, both
  plausible. Let the instance have the bin that scores $a_i >= 0$, and let the other bin score $0$. If
  $b + sum_i a_i > 0$, then $F$ is sufficient iff $b + sum_(i in F) a_i > 0$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Hardness.lean", "EBaMlProofs.LocalExplanations.Hardness.sufficient_of_shape"))

#proof[
  *ASSUME:* the model of the lemma. *PROVE:* $F$ is sufficient iff $b + sum_(i in F) a_i > 0$.
  #step(1, "1", [The logit is $b + sum_i a_i > 0$, so $epsilon = 1$.])
  #step(1, "2", [Because $z = 0$ and $epsilon = 1$, the guaranteed score $g_i(v)$ is the score $s_i(v)$.])
  #step(1, "3", [For each feature $i$, $min_(v in P_i) g_i(v) = min(a_i, 0) = 0$, because $a_i >= 0$.])
  #step(1, "4", [Hence $W(emptyset) = epsilon b + sum_i 0 = b$, and $h_i = g_i(c_i) - 0 = a_i$.])
  #step(1, "5", [*Q.E.D.* Lemma 5 gives that $F$ is sufficient iff $b + sum_(i in F) a_i > 0$.])
]

#theorem("a multiclass classifier with the problem of the reduction", [
  Let each element of $U$ lie in some set $S_i$. Let $M(I)$ be the multiclass classifier with the predicted class $w$ and
  one rival class $j_k$ for each element $k in U$. Let it have $z = 0$, the intercepts $b_w = 0$ and $b_(j_k) = 1/2$, two
  plausible bins for each feature with the instance in the bin "yes", $s_(w,i) = 0$, $s_(j_k,i)("yes") = -h_(k,i)$ and
  $s_(j_k,i)("no") = 0$. Then a set $F$ is sufficient for the predicted class iff $F$ is a cover.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Hardness.lean", "EBaMlProofs.LocalExplanations.Hardness.sufficient_reason_iff_cover", "EBaMlProofs.LocalExplanations.Hardness.multiclass"))

#proof[
  *ASSUME:* an instance in which each element lies in a set, and a set $F$. *PROVE:* $F$ is sufficient iff $F$ is a
  cover.
  #step(1, "1", [$F$ is sufficient iff $F$ is sufficient for the margin model $m_(j_k)$ of each rival, by Lemma 11.])
  #step(1, "2", [The model $m_(j_k)$ has $z = 0$, the intercept $b_w - b_(j_k) = -1/2$ and the scores
    $s_(w,i) - s_(j_k,i)$. These scores are $h_(k,i)$ in the bin "yes" and $0$ in the bin "no".])
  #step(1, "3", [The sum $sum_i h_(k,i)$ counts the sets that hold $k$. It is at least $1$, because $k$ lies in a set.
    So the condition of Lemma 14 holds for $b = -1/2$ and $a_i = h_(k,i)$.])
  #step(1, "4", [By Lemma 14, $F$ is sufficient for $m_(j_k)$ iff $sum_(i in F) h_(k,i) > 1/2$. By Lemma 13, this holds iff
    some $i in F$ has $k in S_i$.])
  #step(1, "5", [*Q.E.D.* By $chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 4$, $F$ is sufficient iff each element lies in
    a set of $F$.])
]

If an element lies in no set, no cover exists, and a check in linear time finds this case. So the restriction of
Theorem 8 does not change the hardness.

The question for a classifier asks for more than a sufficient set: the class $w$ must also be the predicted class. Then
no restriction is necessary. If a covering problem has a sufficient set, the set of all features is sufficient by
Lemma 6, and $w$ wins. So a set is a sufficient reason of the classifier iff it is sufficient for the covering problem
(`classifier_reason_iff`).

The reduction also keeps the quality of an answer. For a property $P$ of sets of features, the _optimum_ is the smallest
size of a set with $P$. A set $F$ is a _$rho$-approximate_ set if $F$ has $P$ and $|F| <= rho$ times the optimum. The
properties "sufficient" and "cover" are the two cases of this section.

#theorem("the approximation ratio", [
  Let each element of $U$ lie in some set $S_i$. Then the following hold, both for the problem of the reduction and for
  the multiclass classifier $M(I)$ of Theorem 8.
  + A number $o$ is the smallest size of a sufficient set iff $o$ is the smallest size of a cover.
  + For each $rho$, a set $F$ is a $rho$-approximate sufficient set iff $F$ is a $rho$-approximate cover.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Hardness.lean", "EBaMlProofs.LocalExplanations.Hardness.SetCover.isOptimum_iff", "EBaMlProofs.LocalExplanations.Hardness.SetCover.isApprox_iff", "EBaMlProofs.LocalExplanations.Hardness.multiclass_isOptimum_iff", "EBaMlProofs.LocalExplanations.Hardness.multiclass_isApprox_iff"))

#proof[
  By Theorems 7 and 8, the sufficient sets are exactly the covers. The optimum and the $rho$-approximate sets depend
  only on which sets have the property, so they are the same for both properties.
]

Theorem 9 says that the reduction is _strict_: it maps each solution to itself, and it keeps both the optimum and the
ratio. So each guarantee of an approximation algorithm for one problem is the same guarantee for the other. The next
statement uses this fact for the lower bound.

#corollary("the same hardness of approximation as Set Cover", [
  Let $rho$ be a function of the number $m$ of margins. Suppose that a polynomial-time algorithm gets a covering problem
  with $m$ margins that has a sufficient set, and returns a sufficient set with at most $rho(m)$ times the smallest
  number of features. Then a polynomial-time algorithm gets a Set Cover instance with $m$ elements and returns a cover
  with at most $rho(m)$ times the smallest size. Hence, for each $alpha > 0$, it is NP-hard to find a sufficient set with
  at most $max(1, (1 - alpha) ln m)$ times the smallest number of features. This holds for a covering problem with
  rational numbers, and for a multiclass classifier with one rival class for each element.
], lean: ("proofs/EBaMlProofs/LocalExplanations/HardnessPremises.lean and HardnessNP.lean", "EBaMlProofs.LocalExplanations.Hardness.covering_approximation", "EBaMlProofs.LocalExplanations.Hardness.classifier_approximation", "EBaMlProofs.LocalExplanations.Hardness.covering_ratio", "EBaMlProofs.LocalExplanations.Hardness.classifier_ratio"))

#proof[
  *ASSUME:* an algorithm $A$ as in the statement. *PROVE:* an algorithm for Set Cover with the same ratio.
  #step(1, "1", [Given a Set Cover instance with a cover, build the problem of the reduction in linear time. The
    algorithm promises nothing for an instance without a cover.])
  #step(1, "2", [The problem has $m$ margins, and a sufficient set exists by Theorem 7.])
  #step(1, "3", [Run $A$ and return its set. By Theorem 9, this set is a cover with at most $rho(m)$ times the smallest
    size of a cover.])
  #step(1, "4", [*Q.E.D.* For the second sentence, take $rho(m) = max(1, (1 - alpha) ln m)$. By Corollary 1.5 of Dinur and
    Steurer @dinur2014, for each $alpha > 0$ it is NP-hard to approximate Set Cover within $(1 - alpha) ln n$ for an
    instance of size $n$. The maximum changes this ratio only for small $n$, which does not change the hardness. We read $n$ as the number of
    elements, as the proof of that corollary does. So an algorithm $A$ with this ratio would give a polynomial-time
    algorithm for an NP-hard problem. The last sentence follows from the classifier of Lemma 28 in the same way.])
]

*The size $n$.* The corollary does not depend on this reading. Let another reading give an instance the size $n'$, and let
$n'$ be at least the number $m$ of elements. An example is the length of the word of the instance, which has at least one
symbol for each element (`elements_le_length`). The ratio $max(1, (1 - alpha) ln n)$ does not fall when $n$ grows. So a
cover within the ratio for $m$ is also within the ratio for $n'$, and hardness for $n'$ gives hardness for $m$
(`hard_to_approximate_of_le`). The Lean statements of Corollary 4 take the result of Dinur and Steurer for any such size.

The maximum in the ratio is necessary. A set with fewer elements than the optimum does not exist, so no algorithm meets
a ratio below $1$ when the optimum is positive (`not_isApprox_of_ratio_lt_one`). For small $m$, the number
$(1 - alpha) ln m$ is below $1$. Without the maximum, no algorithm at all would have the ratio, and the hardness would
hold for a trivial reason.

*The upper bound.* Set Cover has a polynomial-time algorithm with the ratio $1 + ln m$ @chvatal1979. For the covering
problem with rational numbers and one fixed bin for each feature, the problem is a covering integer program with the
bounds $x_i <= 1$, after one change: for rational numbers with the common denominator $q$, the condition
$W_k + sum_(i in F) h_(k,i) > 0$ is the same as $W_k + sum_(i in F) h_(k,i) >= 1/q$. Kolliopoulos and Young
@kolliopoulos2005 give a polynomial-time algorithm with the ratio $O(log m)$ for such programs. So, with the bins fixed,
the covering problem and Set Cover have the same approximability up to a constant factor. This paper does not prove the
guarantee of Kolliopoulos and Young, and the code does not implement it. The solver `GreedyCover` follows the greedy of
Chvátal with the coverage of Wolsey @wolsey1982 for real gains, and Theorem 34 gives its bound. The
counterfactual of a chosen class picks at most one bin for each feature. This constraint is not a covering constraint,
and the paper states nothing about its approximability.

*Meaning for the code.* `MipCover` runs a MIP solver with a time limit, the set of `GreedyCover` has only a logarithmic
bound (Theorem 34), and the status `minimality` needs a proof of the MIP solver or the lower bound of Lemma 17. These facts match the
hardness. The test `test_the_mip_solves_set_cover_through_the_reduction_of_the_proof` runs the reduction on small
instances, and compares the size of `MipCover`, with each of the three solvers of OR-Tools, with the size of a
smallest cover.

*Correspondence of symbols to the code* for this section.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$W_k$], [`[-0.5] * ELEMENT_COUNT`], [`set_cover_problem` of the tests],
  [$h_(k,i)$], [`1.0 if element in members else 0.0`], [`set_cover_problem` of the tests],
  [the smallest sufficient set], [`solver.solve(set_cover_problem(sets), seed=0)`], [`MipCover.solve`],
  [a cover of the smallest size], [`min(size for size ... if set().union(*chosen) >= set(elements))`], [the test of the reduction],
)

== What the hardness trusts <sec-premises>

Lean proves Corollaries 3, 4 and 11 from hypotheses that name each fact that the paper does not prove. These facts are
published results.

#block(breakable: false, table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Premise in Lean*], [*Meaning*], [*Source*],
  [`karp_set_cover`], [Set Cover is NP-hard.], [@karp1972],
  [`karp_partition`], [The partition problem is NP-hard.], [@karp1972],
  [`dinur_steurer`], [For each $alpha > 0$, Set Cover with an instance of size $n$ is NP-hard to approximate within
    $max(1, (1 - alpha) ln n)$.], [@dinur2014, Corollary 1.5],
))

The file `EfficientFunctions.lean` defines an abstract class of _efficient_ functions between encoded types. The class holds
the identity and is closed under composition. A question is _hard_ if each question of a class $cal(N)$ reduces to it by
an efficient function. A problem is _hard to approximate_ within a ratio if an efficient algorithm with the ratio gives
an efficient algorithm for each question of $cal(N)$. The files of `EBaMlProofs/PolynomialTime/` give these words their
usual meaning:

- _Polynomial time._ An efficient function is one that a Turing machine with several stacks computes in polynomial time
  (`polynomialTime`). The machine is `TM2ComputableInPolyTime` of Mathlib. Mathlib proves only that the identity is such a
  function. The file `Composition.lean` proves that the composition of two such functions is one.
- _NP._ A question is in NP if a check in polynomial time accepts some certificate of polynomial length exactly when the
  answer is yes (`NP`). The certificate is a word of bits.
- _The word of an instance._ Each instance is a binary tree, and its word is the preorder of the tree (`treeCode`). A
  table is a list with one row for each margin, and a row is a list with one entry for each feature. Each rational
  number has its sign, its numerator and its denominator in lowest terms, both in binary notation. So the word is at most
  a constant factor longer than the usual notation.
- _The running times._ A small language of programs on trees computes the reductions and the checks. A theorem for each
  construction of the language bounds the time by a polynomial in the length of the word, and a machine runs each program
  (`PolyTime.efficient`). The file `HardnessCodes.lean` bounds the time of each reduction, and `HardnessNP.lean` proves
  that each question is in NP.

= Solvers, the greedy and the lower bound <sec-solvers>

This section states what the solvers of `covering_solvers.py` prove. Lean checks Lemmas 15 to 17 and Corollary 5 in
`proofs/EBaMlProofs/Recourse/Reduction.lean` and `Bounds.lean`, on the groups of alternatives of the recourse paper
(`Recourse.Problem`), which allow gains of any sign and positive costs. The covering problem of this section is the
case with no cap and no exclusion. Lean does not check what a MIP or LP solver returns (@sec-limits).

*The problem of the code.* `CoveringProblem` extends the problem of @sec-covering. The features are _groups_, and each
group has a finite list of _alternatives_ $a$ with a gain $h_(k,a)$ for each margin $k$. A gain can be negative. A
_set of picks_ takes at most one alternative from each group, and its size is the number of picks. It is sufficient iff
$W_k + sum_(a "picked") h_(k,a) > 0$ for each $k$. The sufficient reason has one alternative for each group, with the
gains of `gain_table`, which are not negative. This is the problem of @sec-covering. The counterfactual of a chosen
class $j$ has one alternative for each plausible bin $v$ other than the bin of the instance, with the gain
$s_(j,i)(v) - z sigma_(j,i)(v) - s_(j,i)(c_i)$ for each margin of $j$, as `_alternatives` computes it.

#lemma("an alternative with no positive gain", [
  Let the alternative $a$ have $h_(k,a) <= 0$ for each margin $k$. If a sufficient set of picks contains $a$, then the
  set without $a$ is sufficient and has one pick fewer.
], lean: ("proofs/EBaMlProofs/Recourse/Reduction.lean", "EBaMlProofs.Recourse.Problem.valid_erase"))

#proof[
  Each margin of the set without $a$ is the margin of the set plus $-h_(k,a) >= 0$, so it stays positive.
]

#lemma("a dominated alternative", [
  Let $a$ and $b$ be two alternatives of one group with $h_(k,a) <= h_(k,b)$ for each margin $k$. If a sufficient set of
  picks contains $a$, then the set with $b$ in place of $a$ is sufficient and has the same size.
], lean: ("proofs/EBaMlProofs/Recourse/Reduction.lean", "EBaMlProofs.Recourse.Problem.valid_swap"))

#proof[
  The set picks at most one alternative of the group, so it does not contain $b$, and the swap keeps one pick in the
  group. Each margin changes by $h_(k,b) - h_(k,a) >= 0$, so it stays positive.
]

#corollary("the reduction of the code", [
  Let `reduce_problem` remove each alternative with no positive gain, and each alternative $a$ that another alternative
  $b$ of its group dominates, where $b$ has a larger gain for some margin or $b$ comes first. Then the smallest size of a
  sufficient set is the same before and after the removal, and a sufficient set exists before iff one exists after.
], lean: ("proofs/EBaMlProofs/Recourse/Reduction.lean", "EBaMlProofs.Recourse.Problem.exists_kept", "EBaMlProofs.Recourse.Problem.exists_kept_plan", "EBaMlProofs.Recourse.Problem.exists_plan_iff_kept", "EBaMlProofs.Recourse.Problem.smallest_plan_iff_kept"))

#proof[
  *ASSUME:* a sufficient set $F$ of the problem. *PROVE:* a sufficient set of the reduced problem with at most $|F|$
  picks. The reduced problem has fewer alternatives, so its sets are sets of the problem, and the other direction is
  clear.
  #step(1, "1", [Remove from $F$ each alternative with no positive gain. The set stays sufficient, and it does not grow,
    by Lemma 15.])
  #step(1, "2", [The relation "$b$ dominates $a$" of the statement is a strict order on the useful alternatives of a
    group (`dominates_irrefl`, `dominates_trans`), so each removed alternative $a$ has a dominating alternative that
    is not removed: a maximal one above $a$. Lean finds it by induction on the number of useful alternatives that
    dominate $a$, which falls at each step (`exists_kept`). Swap each such $a$ for it. The set stays sufficient, and
    its size stays, by Lemma 16.])
  #step(1, "3", [*Q.E.D.* The result uses only the alternatives that stay.])
]

The reduction does not compare alternatives of different groups. Two groups may be needed together: with one margin,
$W = -3/2$ and two groups with the gain $1$ each, both groups are needed, and the removal of one of them leaves no
sufficient set. So the rule "remove a feature that another feature dominates" of set cover does not hold for this
problem. The test `test_the_reduction_keeps_two_groups_with_equal_gains` is this example.

#lemma("the lower bound of the LP", [
  Let $L$ be the optimum of the linear program that minimizes $sum_a x_a$ over $0 <= x_a <= 1$, with
  $sum_(a in g) x_a <= 1$ for each group $g$ and $sum_a h_(k,a) x_a >= -W_k$ for each margin $k$. Then each
  sufficient set of picks has at least $ceil(L)$ picks. If the linear program has no feasible point, no set is
  sufficient.
], lean: ("proofs/EBaMlProofs/Recourse/Bounds.lean", "EBaMlProofs.Recourse.Problem.lp_lower_bound", "EBaMlProofs.Recourse.Problem.no_plan_of_relaxation_infeasible"))

#proof[
  Let $F$ be a sufficient set of picks, and let $x_a = 1$ for $a in F$ and $x_a = 0$ otherwise. Then $x$ meets each
  constraint, because $F$ takes at most one alternative of each group and $W_k + sum_(a in F) h_(k,a) > 0 >= 0$. Hence
  $|F| = sum_a x_a >= L$, and $|F| >= ceil(L)$ because $|F|$ is an integer.
]

The code writes the LP of Lemma 17 as a `CoveringModel` (`build_model`), after a division of each margin by the largest
absolute value of its numbers, which does not change the set of solutions, and a `MipBackend` solves it. The backend
of OR-Tools uses GLOP. GLOP returns $L$ up to its tolerances, so the code subtracts $10^(-6)$ before the rounding up
(`_lower_bound`). The bound therefore holds up to the tolerances of the LP solver. If the backend proves the LP
infeasible, Lemma 17 shows that no sufficient set exists, and the solver returns `None`.

*What `MipCover` proves.* The MIP of the code asks each margin to be at least $epsilon$ times the size of its numbers, in
place of positive, because a solver works with tolerances. The first $epsilon$ is $10^(-6)$. The code checks each set
of the solver in Python with the definition above. If the check fails, it solves again with an $epsilon$ that is 100
times larger, and it tries three values. When the greedy found a set of size $g$, the MIP also asks for at most $g - 1$
picks. A solver that ends with the status `OPTIMAL` then proves its set smallest among the sets whose margins reach
$epsilon$, and a solver that proves this MIP infeasible proves the set of the greedy smallest in the same sense
(Theorem 12). A set whose smallest margin is positive but below $epsilon$ times the size of its numbers can be missed. In
that case the status `minimality` can say that a set is the smallest when it is not. Lean does not check the certificate of a
solver, and no solver on PyPI gives an exact answer in rational numbers.

*The time limit.* If the time limit ends before the MIP solver proves the optimum, `MipCover` returns the set that the
solver found, which is smaller than the greedy set, or else the greedy set, and `minimality` is `AT_LOWER_BOUND` only if its
size equals the bound of Lemma 17. If no set is known, the problem of the sufficient reason returns all its features, which Lemma 6
shows to be sufficient when any set is, and the counterfactual of a chosen class raises `SearchLimitError`, because
`None` would claim that no set exists. `GreedyCover` and `LocalSearchCover` raise it too when the greedy finds no set
of a problem with negative gains.

*The greedy.* Let $d_k = epsilon l_k - W_k$ be the deficit of the margin $k$, where $l_k$ is the largest size of its numbers, and $c_k (F)$ the sum of the positive parts of
the gains of $F$ for $k$. The coverage of $F$ is $sum_(k : d_k > 0) min(1, c_k (F) \/ d_k)$. Each step adds the
alternative of an unused group with the largest gain of coverage, and the lowest position on a tie. The search keeps
the last gain of each alternative in a heap and computes a gain again only at the top, as Minoux does @minoux1978. The
gain of an alternative never grows when the set grows, because each term $min(h^+, max(d_k - c_k, 0)) \/ d_k$ falls
when $c_k$ grows. So the lazy search picks what the plain search picks, and the test
`test_the_lazy_greedy_picks_what_the_plain_greedy_picks` compares them. Lean proves this fact (`rise_antitone`). Wolsey
@wolsey1982 proves a ratio for the greedy of a submodular cover function. Theorem 34 proves the bound for the search of the code,
with its $epsilon$ and its removal pass, for one alternative in each group and gains that are not negative. The counterfactual of a
chosen class has several alternatives in a group and negative gains, so the theorem says nothing about it. There, the
guarantee of `GreedyCover` is the bound of Lemma 17.

*The local search.* `LocalSearchCover` starts from the greedy set. Each step removes a random share of the current
picks, at least one, and runs the greedy from the picks that stay, without the removed ones. It keeps the new set if it
is not larger, and it remembers the smallest set. The removal pass of the greedy runs in each step, so Theorem 4 holds
for each set of the search. The search is not global and proves nothing about the size, except through Corollary 6 and
Lemma 17. It stops early when a set reaches the bound. A fixed seed gives the same set.

*Correspondence of symbols to the code* for this section.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$h_(k,a)$ of a chosen class], [`view.scores[bin_index] - deviation_weight * view.stds[bin_index] - view.current`], [`_alternatives`],
  [Lemmas 15 and 16], [`reduce_cover` (kernel K9, @sec-cover-reduce)], [`reduce_problem`],
  [$L$], [`result.objective` of the LP], [`_lower_bound`],
  [$ceil(L)$], [`math.ceil(result.objective - _ROUNDING_TOLERANCE)`], [`_lower_bound`],
  [$epsilon$], [`MARGIN_EPSILON`, times `_EPSILON_STEP`], [`MipCover.solve`],
  [at most $g - 1$ picks], [`max_picks=len(opening.greedy) - 1`], [`MipCover.solve`, `build_model`],
  [$d_k$], [`MARGIN_EPSILON * scale - worst`], [`_deficits`],
  [the coverage gain], [`min(max(gain, 0.0), max(deficit - margin_covered, 0.0)) / deficit`], [`_coverage_gain`],
  [a step of the local search], [`greedy_cover(problem, stay, excluded=...)`], [`LocalSearchCover.solve`],
)

= Allowed bins of a recourse plan <sec-allowed>

A recourse plan is a counterfactual that a person can carry out. The person may be unable to change some features,
and may reach only some bins of the others. This section restates the counterfactual for such limits and proves
Lemma 4 and Theorem 2 again in the general model. It then shows that the model of @sec-model is the case in which
every plausible bin is allowed, so that Lemma 4 and Theorem 2 are corollaries. Lean checks this reduction, and the
paper does not assume that the old proofs carry over.

#definition("allowed bins", [
  For each feature $i$, the _allowed bins_ are a finite set $A_i subset.eq B_i$. An _immutable_ feature has
  $A_i = emptyset$. The _end bins_ of feature $i$ are $E_i = A_i union {c_i}$, because to keep the bin of the instance
  is no change. A change $(S, w)$ is _admissible over $A$_ when $w_i in E_i$ for each $i in S$. The _drop over $A$_ is
  $d_i (A) = t_i (c_i) - min_(v in E_i) p_i (v)$, and the bins $w$ are _lowest over $A$_ when
  $w_i in E_i$ and $p_i (w_i) = min_(v in E_i) p_i (v)$ for each feature $i$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.bins", "EBaMlProofs.LocalExplanations.Model.dropOn", "EBaMlProofs.LocalExplanations.Model.IsLowest", "EBaMlProofs.LocalExplanations.Model.AdmissibleOn", "EBaMlProofs.LocalExplanations.Model.CanFlipOn"))

The set $E_i$ holds $c_i$, so it is not empty, and the minimum exists. The recourse options of the code give
$A_i subset.eq P_i$: an allowed bin must be plausible. The theorems below do not need this fact. Lemma 19 uses it to
link a flip over $A$ to a flip of @sec-model. Lowest bins exist, because each $E_i$ is finite and not empty
(`Model.exists_isLowest`). The sufficient reason does not read $A$: $W(F)$ and the gains $h_i$ use $P_i$ only. So the
allowed bins never change a sufficient reason.

#lemma("best change over allowed bins", [
  For each change $(S, w)$ that is admissible over $A$: $R(S, w) >= M - d(S; A)$, where
  $d(S; A) = sum_(i in S) d_i (A)$. Equality holds when $w$ is lowest over $A$. Therefore a set $S$ has an admissible
  change over $A$ that flips the prediction iff $d(S; A) > M$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.robustMargin_geOn", "EBaMlProofs.LocalExplanations.Model.robustMargin_lowest", "EBaMlProofs.LocalExplanations.Model.canFlipOn_iff"))

#proof[
  *ASSUME:* allowed bins $A$ and a change $(S, w)$. *PROVE:* the bound, the equality and the equivalence.

  #step(1, "1", [The bound holds. The equation of Lemma 4 does not use $P_i$. For $i in S$ the bin $w_i$ is in $E_i$,
    so $p_i (w_i) >= min_(v in E_i) p_i (v)$, and $t_i (c_i) - p_i (w_i) <= d_i (A)$. Sum over $S$.])
  #step(1, "2", [The equality holds when $w$ is lowest over $A$, because then each term equals $d_i (A)$.])
  #step(1, "3", [*Case* an admissible change flips the prediction. Then $0 > R(S, w) >= M - d(S; A)$ by
    $chevron.l 1 chevron.r 1$.])
  #step(1, "4", [*Case* $d(S; A) > M$. Take lowest bins $w$. They are admissible over $A$, and
    $R(S, w) = M - d(S; A) < 0$ by $chevron.l 1 chevron.r 2$.])
  #step(1, "5", [*Q.E.D.* by $chevron.l 1 chevron.r 3$ and $chevron.l 1 chevron.r 4$.])
]

#theorem("minimum change over allowed bins", [
  Let $e$ sort the drops $d_i (A)$ in descending order, and let $k$ be the first position at which the sum $Pi_k$ of
  the first $k$ drops is above $M$. Let $w$ be lowest over $A$. Then
  (a) the change of the first $k$ features to the bins $w_i$ is admissible over $A$ and flips the prediction,
  (b) no admissible change over $A$ of fewer than $k$ features flips the prediction,
  (c) each of these $k$ features moves to a bin $w_i in A_i$ with $w_i eq.not c_i$, so no immutable feature is among
  them, and
  (d) if $Pi_k <= M$ for each $k <= n$, no admissible change over $A$ of any set flips the prediction.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.min_changeOn (a, b)", "EBaMlProofs.LocalExplanations.Model.chosen_bin_differsOn (c)", "EBaMlProofs.LocalExplanations.Model.min_changeOn_none (d)"))

#proof[
  *ASSUME:* allowed bins $A$, an ordering $e$ of the drops over $A$, lowest bins $w$, and the conditions of the
  statement. *PROVE:* (a)–(d).

  #step(1, "1", [(a), (b) and (d) hold. Repeat the proof of Theorem 2 with $d_i (A)$ for $d_i$, $w$ for $beta$, and
    Lemma 18 for Lemma 4. That proof uses only Theorem 1, Corollary 1, Lemma 3 and Lemma 4.])
  #step(1, "2", [(c) holds. Let $j < k$ and $i = e(j)$.])
  #step(2, "1", [$d_i (A) > 0$ by Corollary 2.])
  #step(2, "2", [*Assume* $w_i = c_i$. Then $min_(v in E_i) p_i (v) = p_i (c_i) >= t_i (c_i)$, because $z >= 0$ and
    $sigma_i >= 0$. Hence $d_i (A) <= 0$, which contradicts $chevron.l 2 chevron.r 1$.])
  #step(2, "3", [$w_i in E_i = A_i union {c_i}$ and $w_i eq.not c_i$ by $chevron.l 2 chevron.r 2$, so $w_i in A_i$.
    An immutable feature has $A_i = emptyset$, so it is not among the first $k$.])
  #step(1, "3", [*Q.E.D.* by $chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$.])
]

The code picks the lowest bin with `np.argmin`. The theorem holds for each lowest bin, so a tie in `np.argmin` does
not change (a) to (d).

#theorem([the model of @sec-model is the case $A = P$], [
  Let $A_i = P_i$ for each feature. Then $E_i = P_i$, $d_i (A) = d_i$, the bins $beta$ are lowest over $A$, and a change
  is admissible over $A$ iff it is a change of @sec-model. Therefore Lemma 4 and Theorem 2 are Lemma 18 and Theorem 10
  with $A = P$. The same holds for Theorem 5 and Theorem 6, which Lean restates for allowed bins.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.bins_P", "EBaMlProofs.LocalExplanations.Model.dropOn_P", "EBaMlProofs.LocalExplanations.Model.isLowest_beta", "EBaMlProofs.LocalExplanations.Model.canFlipOn_P"))

#proof[
  *ASSUME:* $A = P$. *PROVE:* the four equalities and the corollaries.

  #step(1, "1", [$E_i = P_i union {c_i} = P_i$, because $c_i in P_i$.])
  #step(1, "2", [$d_i (A) = d_i$ and the bins $beta$ are lowest, because the minimum over $E_i$ is the minimum over
    $P_i$ by $chevron.l 1 chevron.r 1$, and $p_i (beta_i)$ is that minimum.])
  #step(1, "3", [The admissible changes are the changes of @sec-model by $chevron.l 1 chevron.r 1$.])
  #step(1, "4", [*Q.E.D.* Lean derives Lemma 4 and Theorem 2 from Lemma 18 and Theorem 10 with
    $chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$. It derives Theorems 5 and 6 from their statements over
    $A$ in the same way. The appendix names each Lean theorem.])
]

#lemma("fewer allowed bins never make a flip easier", [
  If $A_i subset.eq A'_i$ for each feature, then $d_i (A) <= d_i (A')$ for each feature, and each set that has an
  admissible change over $A$ that flips the prediction has one over $A'$. In particular, a new immutable feature or a
  smaller interval of allowed values never makes a plan possible. If $A_i subset.eq P_i$ for each feature, a flip
  over $A$ is a flip of @sec-model.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Model.lean", "EBaMlProofs.LocalExplanations.Model.dropOn_mono", "EBaMlProofs.LocalExplanations.Model.canFlipOn_mono", "EBaMlProofs.LocalExplanations.Model.canFlip_of_canFlipOn"))

#proof[
  *ASSUME:* $A_i subset.eq A'_i$ for each feature. *PROVE:* the inequality and the two implications.

  #step(1, "1", [$E_i subset.eq E'_i$, so the minimum of $p_i$ over $E'_i$ is at most the minimum over $E_i$, and
    $d_i (A) <= d_i (A')$.])
  #step(1, "2", [An admissible change over $A$ is admissible over $A'$ by $chevron.l 1 chevron.r 1$. Its robust
    margin does not depend on $A$.])
  #step(1, "3", [*Q.E.D.* The last claim is $chevron.l 1 chevron.r 2$ with $A' = P$ and Theorem 11.])
]

= Results with no code <sec-no-code>

The results of this section describe no function of the code. They state two facts about the covering problem of
@sec-covering that the statuses of `minimality` rest on: a solver that proves that no smaller set is sufficient, and a
set of one feature when the empty set is not sufficient.

A MIP solver that ends with the status `OPTIMAL` claims two facts: its set $F$ is sufficient, and no set with fewer
features is sufficient. The next theorem states what these two facts give. A search by size, as the
brute-force oracle of the tests does, visits at most $2^n$ sets. The code does not search by size.

#theorem("the exact search", [
  Let $F$ be sufficient, and let no set with fewer than $|F|$ features be sufficient. Then each sufficient set has
  at least $|F|$ features. A search by size visits at most $2^n$ sets for $n$ features.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Covering.lean", "EBaMlProofs.LocalExplanations.Covering.Problem.exact_minimum", "EBaMlProofs.LocalExplanations.Covering.Problem.card_search_space"))

#proof[
  A sufficient set $G$ with $|G| < |F|$ would contradict the assumption. The sets that a search by size visits are
  subsets of $I$, and there are $2^n$ of them.
]

#corollary("a set of at most one feature", [
  Let $R$ be sufficient with $|R| <= 1$. If $R$ is empty, or the empty set is not sufficient, then each sufficient
  set has at least $|R|$ features.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Covering.lean", "EBaMlProofs.LocalExplanations.Covering.Problem.minimum_of_card_le_one"))

#proof[
  If $R$ is empty, the claim is $0 <= |G|$. Otherwise the empty set is not sufficient, so each sufficient set $G$ is
  not empty, and $|G| >= 1 >= |R|$.
]

= Floating-point refinement <sec-float>

The results of the other sections work over the real numbers. This section covers three steps of the code in
floating point. The first is the robust scores of `robust_scores` in `fact_features.py`, which move the score of each
bin by $z$ standard deviations. The code that runs is kernel K2, the Rust function `robust_scores` of `rust/kernels`.
The second is the stable sort of @sec-sort, and the third is the threshold search of @sec-threshold. Charon and
a fork of Aeneas @aeneas translate it to Lean. The proof links three levels: the Rust code, a Lean kernel at `Float`, and the
same Lean kernel at $RR$, which is the model of @sec-model.

#definition("the robust score", [
  For numbers $epsilon$, $z$, $s$, $d$ of one type and a flag $T$, the robust score is $epsilon s - z d$ if $T$ holds and
  $epsilon s + z d$ otherwise. The two products come first, then the difference or the sum. The robust scores of two
  lists are the robust scores of their pairs, in order.
], lean: ("proofs/kernels/EBaMlKernels/RobustScores.lean", "EBaMlKernels.RobustScores.robustScore", "EBaMlKernels.RobustScores.robustScores"))

#lemma("the scores at R", [
  At $RR$, with the sign $epsilon$ of the logit, $s = s_i (v)$ and $d = sigma_i (v)$, the robust score with $T$ is the guaranteed
  score $g_i (v)$, and without $T$ it is the pessimistic score $p_i (v)$. The sign $epsilon$ is $1$ or $-1$.
], lean: ("EBaMlProofs/LocalExplanations/RobustScores.lean", "RobustScores.robustScore_real_g", "RobustScores.robustScore_real_p", "RobustScores.eps_cases"))

#proof[
  #qed[the definitions of $t_i$, $p_i$ and $g_i$ in @sec-model, and the definition of $epsilon$]
]

In the rest of this section, $v(a) = x$ says that the `Float` value $a$ is finite with the real value $x$, $"rd"$ is
the rounding to the nearest binary64 number with ties to even, and $q(x)$ is the unit in the last place of binary64 at
$x$. The library lean-ieee754 @leanieee754 proves that the sum, the difference and the product of two finite `Float`
values round the exact result with $"rd"$ when it is below the overflow threshold of binary64
(`FP.Native.float_add_equiv`, `float_sub_equiv`, `float_mul_equiv`).

#lemma("finite values", [
  If $v(a) = x$, then $|x|$ is below the overflow threshold, and $"rd"(x) = x$.
], lean: ("EBaMlProofs/GraphSimplification/FloatOrder.lean", "FloatOrder.abs_lt_overflow_of_representable", "FloatOrder.representable_of_floatValue"))

#proof[
  #step(1, "1", [$x = m 2^e$ with $|m| < 2^53$ and $e <= 1023 - 52$, so $|x| <= (2^53 - 1) 2^(971)$, which is below
    $(2^53 - 1/2) 2^(971)$.])
  #step(1, "2", qed[$chevron.l 1 chevron.r 1$, and the exactness of $"rd"$ on binary64 numbers])
]

#theorem("the value at Float", [
  Let $v(epsilon') = epsilon in {1, -1}$, $v(z') = z$, $v(s') = s$ and $v(d') = d$. Let $|z d|$ and
  $|epsilon s plus.minus "rd"(z d)|$ be below the overflow threshold, with $-$ if $T$ holds and $+$ otherwise. Then
  the robust score of $epsilon'$, $z'$, $s'$, $d'$ at `Float` has the value $"rd"(epsilon s plus.minus "rd"(z d))$.
], lean: ("EBaMlProofs/LocalExplanations/RobustScores.lean", "RobustScores.sign_mul_value", "RobustScores.robustScore_float_value"))

#proof[
  #step(1, "1", [$epsilon s$ is $s$ or $-s$, which is a binary64 number, so $v(epsilon' s') = epsilon s$ by Lemma 21.])
  #step(1, "2", [$v(z' d') = "rd"(z d)$ by the product theorem of lean-ieee754.])
  #step(1, "3", qed[$chevron.l 1 chevron.r 1$, $chevron.l 1 chevron.r 2$ and the sum or difference theorem of lean-ieee754])
]

#theorem("the error bound", [
  Under the hypotheses of Theorem 13, let $r$ be the value of the robust score at `Float`, let $R$ be the robust score
  of $epsilon$, $z$, $s$, $d$ at $RR$, and let $c = epsilon s plus.minus "rd"(z d)$. Then
  (a) $|r - R| <= q(z d) \/ 2 + q(c) \/ 2$, and
  (b) $|r - R| <= u (|z d| + |c|) + eta$, with $u = 2^(-53)$ and the smallest subnormal $eta = 2^(-1074)$.
], lean: ("EBaMlProofs/LocalExplanations/RobustScores.lean", "RobustScores.robustScore_float_error", "RobustScores.robustScore_float_mixed_error"))

#proof[
  #step(1, "1", [$r - R = ("rd"(c) - c) plus.minus ("rd"(z d) - z d)$ by Theorem 13.])
  #step(1, "2", [(a) holds: each rounding error is at most half a unit in the last place
    (lean-ieee754, `roundFinite_abs_error`).])
  #step(1, "3", [(b) holds: each rounding error is at most $u |x| + eta \/ 2$ (lean-ieee754,
    `roundFinite_mixed_error`).])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$])
]

The Rust function `robust_scores` reads two slices of `f64` and returns a `Vec<f64>`. Aeneas translates it to a Lean
function in the monad `Result`, in which each overflow of a `usize`, each index out of bounds and each failed
`Vec.push` is a failure, and it maps `f64` to `Float`. A triple $f space {x => P(x)}$ says that $f$ does not fail and
that its value $x$ satisfies $P$.

#theorem("the Rust code", [
  Let the slices $S$ and $D$ hold at least $n$ values. Then the translation of `robust_scores` $(S, D, n, epsilon', z',
  T)$ does not fail, and its value is the list of the robust scores of $S_k$ and $D_k$ at `Float`, for $k = 0, ...,
  n - 1$. If $S$ and $D$ hold exactly $n$ values, the value is the list of the robust scores of $S$ and $D$.
], lean: ("EBaMlProofs/Kernels/RobustScores.lean", "Kernels.RobustScores.robust_scores_spec", "Kernels.RobustScores.robust_scores_eq"))

#proof[
  #step(1, "1", [`robust_score` returns the robust score of Definition 3: the translation computes the same `Float`
    products, then the same difference or sum. (`robust_score_spec`)])
  #step(1, "2", [The loop, from bin $b$ on, appends the robust scores of the bins $b$ to $n - 1$ to the vector, and it
    does not fail. The proof is by induction on $n - b$. Each index is below $n$, and the invariant "the vector has $b$
    values" keeps each `Vec.push` below the largest `usize`. (`robust_scores_loop_spec`)])
  #step(1, "3", qed[$chevron.l 1 chevron.r 2$ with $b = 0$ and an empty vector, and the definition of the robust
    scores of two lists])
]

#corollary("the error bound of the Rust code", [
  Under the hypotheses of Theorems 13 and 15 for each bin, the value of the translation of `robust_scores` has $n$
  values, and each satisfies the bound (a) of Theorem 14.
], lean: ("EBaMlProofs/Kernels/RobustScores.lean", "Kernels.RobustScores.rust_robust_scores_error"))

#proof[
  #qed[Theorem 15, which makes each value the robust score at `Float`, and Theorem 14]
]

The table links each symbol of this section to the code.

#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [$epsilon'$, $epsilon$], [`sign`, `signValue`], [`sign` of `robust_scores` (Rust and Python)],
  [$z'$, $z$], [`deviationWeight`, `deviationWeightValue`], [`deviation_weight`],
  [$s'$, $d'$], [`score`, `deviation`], [`Feature.scores`, `Feature.stds` of one bin],
  [$T$], [`towardsOutcome`], [`towards_outcome`],
  [$n$], [`bin_count`], [the length of the arrays (`rust/binding`)],
  [robust scores], [`robustScores`], [`ebaml_kernels::robust_scores`, `ebaml.core.kernels.robust_scores`],
)

The kernel does not read the masks of the bins, which stay Booleans in Python. After the kernel returns, the Python
function puts $infinity$ at each bin outside its mask (`Feature.plausible` or `Feature.reachable`), so the masks take no
part in the arithmetic. The function `read_features` rejects a graph with a value that is not finite, so the
hypotheses $v(s') = s$ and $v(d') = d$ hold for every call. The overflow hypotheses hold when $|s|$ and $|z d|$ are
below $8 dot 10^(307)$.

== The stable sort <sec-sort>

Theorems 2 and 3 sort the features by their drops $d_i$ or by their gains, from the largest to the smallest. The
code sorts with `sorted(..., reverse=True)`, which keeps the order of equal values. The Rust kernels of the next steps
use the Rust function `sort_descending` of `rust/kernels`, because Aeneas does not translate the sort methods of the
standard library of Rust. This part proves that `sort_descending` is the stable merge sort of the Lean core library.

#definition("the sort", [
  For a key $kappa : NN -> alpha$ with values in an ordered type and a number $n$, the sort of $n$ indices is the merge
  sort `List.mergeSort` of the list $0, ..., n - 1$, in which $i$ may come before $j$ if $kappa(j) <= kappa(i)$. The
  merge sort is stable: two indices of equal keys keep their order. The order of insertion $<=_kappa$ is this relation
  on indices.
], lean: ("proofs/kernels/EBaMlKernels/StableSort.lean", "EBaMlKernels.StableSort.sortDescending"))

Mathlib proves that a merge sort and an insertion sort by a total and transitive relation give the same list, but only
for an antisymmetric relation (`List.mergeSort_eq_insertionSort`). Equal keys make $<=_kappa$ not antisymmetric. The
next lemma breaks the ties by the index, as `List.zipIdxLE` of the Lean core library does.

#lemma("the tie break", [
  Let $v : NN -> RR$, and let $i lt.tri.eq_v j$ hold if $v(j) <= v(i)$, and $i <= j$ in the case $v(i) <= v(j)$ too.
  Then
  (a) $lt.tri.eq_v$ is total, transitive and antisymmetric,
  (b) the insertion sort by $<=_v$ of a strictly increasing list is its insertion sort by $lt.tri.eq_v$, and
  (c) the merge sort by $<=_v$ of $0, ..., n - 1$ is its merge sort by $lt.tri.eq_v$.
], lean: ("EBaMlProofs/Kernels/StableSort.lean", "Kernels.StableSort.insertionSort_valueLE_eq", "Kernels.StableSort.mergeSort_valueLE_eq"))

#proof[
  #step(1, "1", [Two indices of equal values compare by the index, and two indices of different values compare by the
    value. Each property follows by cases.])
  #step(1, "2", [The insertion sort inserts each index into the sort of the indices after it, which are larger. For a
    larger index $j$, $i lt.tri.eq_v j$ holds exactly if $v(j) <= v(i)$. The two insertions agree, and the claim follows
    by induction on the list.])
  #step(1, "3", qed[`List.mergeSort_zipIdx` of the Lean core library: the merge sort of a list is the merge sort of the
    pairs (item, index) by `List.zipIdxLE`, without the indices. For the list $0, ..., n - 1$ each pair is $(i, i)$,
    and `List.zipIdxLE` of $(i, i)$ and $(j, j)$ is $i lt.tri.eq_v j$])
]

#theorem("the Rust sort", [
  Let the slice $K$ hold at least $n$ keys. Then
  (a) the translation of `sort_descending` $(K, n)$ does not fail, and its value is the insertion sort
  `List.insertionSort` of Mathlib of $0, ..., n - 1$ by $<=_kappa$, with $kappa(i) = K_i$ at `Float`, and
  (b) if each of the first $n$ keys is finite, with $v(K_i) = w_i$, the value is the sort of Definition 4 at $RR$ with
  the key $w$.
], lean: ("EBaMlProofs/Kernels/StableSort.lean", "Kernels.StableSort.sort_descending_spec", "Kernels.StableSort.sort_descending_eq"))

#proof[
  #step(1, "1", [`ordered_insert` inserts an index before the first index of the list whose key is at most its key, or
    at the end. The loop holds the indices read so far, with the new index if it is placed, and the flag "placed". The
    invariant is that the vector is the insertion into the indices read so far if one of them takes the new index
    before it, and those indices otherwise. (`ordered_insert_loop_spec`, `ordered_insert_spec`)])
  #step(1, "2", [The outer loop inserts the indices from $n - 1$ to $0$, so after it reaches the index $b$ the vector is
    the insertion sort of $b, ..., n - 1$, which is how `List.insertionSort` folds from the right. Each index and each
    index in the vector is below $n$, and the vector has at most $n - 1$ entries before each insertion, so no index is
    out of bounds and no `Vec.push` fails. (`sort_descending_loop_spec`)])
  #step(1, "3", [$chevron.l 1 chevron.r 2$ with $b = 0$ gives (a).])
  #step(1, "4", [For finite keys, $K_j <= K_i$ at `Float` exactly if $w_j <= w_i$ (`FO.float_le_iff`),
    so the insertion sorts by the two relations agree on $0, ..., n - 1$.])
  #step(1, "5", qed[$chevron.l 1 chevron.r 4$, Lemma 22 (b) and (c), and `List.mergeSort_eq_insertionSort` for the
    antisymmetric relation $lt.tri.eq_w$ give (b)])
]

The table links each symbol of this part to the code.

#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [$kappa$, $K$], [`key`, `keys`], [`keys` of `sort_descending`],
  [$n$], [`count`], [`count`],
  [$<=_kappa$], [`keyLE`, `valueLE`], [`keys[other] <= key` in `ordered_insert`],
  [$lt.tri.eq_v$], [`indexedLE`], [none: a tool of the proof],
  [the sort], [`sortDescending`], [`ebaml_kernels::sort_descending`; `sorted(..., reverse=True)` in Python],
)

Theorem 16 is the sort step of kernels K3 and K4, the Rust function `threshold_search` of the next part.

== The threshold search <sec-threshold>

Theorems 2 and 3 find the minimum change and the minimum sufficient reason of one margin with the greedy threshold
rule of Theorem 1. The code that runs is the Rust function `threshold_search` of `rust/kernels` (kernels K3 and K4).
`_counterfactual` in `counterfactuals.py` and `_sufficient_reason` in `sufficient_reasons.py` call it through
`ebaml.core.kernels.threshold_search`. The kernel computes in binary64, so its values are not the exact values $d_i$
and gains of Theorems 2 and 3. This part proves that a certified answer of the kernel is the exact answer of the model.

#definition("the threshold search", [
  For a number type with a zero, the threshold search reads the scores, the deviations and the allowed bins of
  $n$ features as flat lists, the start of each feature, the bin of the instance in each feature, a sign $epsilon$, a
  number $z$, an offset $o$, a flag $T$, a first length $f$, a slack $lambda$ and a floor $phi$. It runs five steps.
  (1) For each feature, it finds the first allowed bin $beta_i$ of lowest robust score $ell_i$ (Definition 3 with
  $T$).
  (2) It computes the value $a_i = c_i - ell_i$ of each feature. The anchor $c_i$ is the robust score of the bin of
  the instance if $T$ holds, and $epsilon s$ of that bin otherwise.
  (3) It sorts the features by value with the insertion sort of Theorem 16.
  (4) It adds the values in that order. The partial sum $A_k$ holds the first $k$ values. The threshold $t$ is
  $epsilon o + sum_i c_i$ without $T$ and $0 - (epsilon o + sum_i ell_i)$ with $T$. The answer is the first $k >= f$
  with $A_k > t$, or no answer.
  (5) The flag "certified" holds if each $A_j$ with $j$ below the answer, or each $A_j$ if there is no answer, is below
  $t - (lambda L + phi)$, and $A_k$ is above $t + (lambda L + phi)$ for the answer $k$. Here $L$ is the largest size of
  a number of the run.
  Each sum adds its terms from the first to the last, as the code does.
], lean: ("proofs/kernels/EBaMlKernels/ThresholdSearch.lean", "EBaMlKernels.ThresholdSearch.thresholdSearch", "EBaMlKernels.ThresholdSearch.clearOfThreshold"))

At $RR$, without $T$, the values are the drops $d_i$ of Theorem 2 and the threshold is the margin $M$. With $T$, the
values are the gains of Theorem 3 and the threshold is $-W(emptyset)$. K3 starts at $f = 1$ and K4 at $f = 0$.

#theorem("the Rust search", [
  Let the starts of the features be in order, let each feature end inside the three lists, and let the bin of the
  instance be a bin of its feature (`Bounds`). Then the translation of `threshold_search` does not fail, and it
  returns the order, the bins $beta_i$, the answer, the flag and the total of Definition 5 at `Float`.
], lean: ("EBaMlProofs/Kernels/ThresholdSearch.lean", "Kernels.ThresholdSearch.threshold_search_spec", "Kernels.FeatureValues.feature_values_spec"))

#proof[
  #step(1, "1", [`lowest_bin` and `feature_values` follow steps 1 and 2. Each loop keeps an invariant that names the
    state of the Lean fold after the bins or the features read so far. (`lowest_bin_loop_spec`,
    `feature_values_loop_spec`)])
  #step(1, "2", [The sort is `sort_descending` of Theorem 16 (a), which is the insertion of step 3.
    (`insertionSort_eq_sortByValue`)])
  #step(1, "3", [The loops of the partial sums, of the first passing length and of the tolerance test follow steps 4 and
    5 in the same way. `Bounds` keeps each index in its list. (`prefix_sums_loop_spec`, `first_passing_loop_spec`,
    `clear_of_threshold_loop_spec`)])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$])
]

The run at `Float` is hard to compare with the exact run, because a `Float` value can be infinite. The proof puts a
third run between them.

#definition("the rounded numbers", [
  A rounded number is a real number. The sum, the difference and the product of two rounded numbers are $"rd"(x + y)$,
  $"rd"(x - y)$ and $"rd"(x y)$, and $x <= y$ is the order of $RR$. The rounded run is Definition 5 on rounded numbers.
  A `Float` value $a$ agrees with a rounded number $x$ if $v(a) = x$. The error unit at a size $L$ is $u_L = 2 u L +
  eta$, with $u = 2^(-53)$ and $eta = 2^(-1074)$.
], lean: ("EBaMlProofs/LocalExplanations/RoundedRun.lean", "RoundedRun.Rounded", "RoundedRun.Agrees", "RoundedRun.errorUnit"))

#lemma("one step", [
  Let $a$ agree with $x$ and $b$ agree with $y$. (a) If $|"rd"(x + y)|$ is below the overflow threshold, $a + b$
  agrees with $x + y$ in the rounded numbers. The same holds for the difference and the product. (b) $a <= b$ at
  `Float` exactly if $x <= y$. (c) If $|"rd"(w)| <= L$, then $|"rd"(w) - w| <= u_L$.
], lean: ("EBaMlProofs/LocalExplanations/RoundedRun.lean", "RoundedRun.agrees_add", "RoundedRun.agrees_mul", "RoundedRun.agrees_le", "RoundedRun.round_error_of_le"))

#proof[
  #step(1, "1", [(a) is the sum, difference and product theorem of lean-ieee754.])
  #step(1, "2", [(b) is `FO.float_le_iff`.])
  #step(1, "3", qed[(c) follows from the mixed error bound of lean-ieee754, $|"rd"(w) - w| <= u |w| + eta \/ 2$, and
    $|w| <= 2 L$ for $L$ above the smallest normal size])
]

The next lemma is abstract. It is the greedy rule of Theorem 1 with values that are known only up to an error
$delta$.

#lemma("the greedy rule with approximate values", [
  Let $e$ order the $n$ elements so that the approximate values $tilde(a)_(e(1)), ..., tilde(a)_(e(n))$ decrease. Let
  $|tilde(a)_i - a_i| <= delta$ for each element, and let $tilde(A)_k$ be the sum of the first $k$ approximate values.
  (a) If $tilde(A)_k > tau + k delta$ and $tilde(A)_j + j delta <= tau$ for each $j < k$, the first $k$ elements have
  an exact sum above $tau$, and each set with an exact sum above $tau$ has at least $k$ elements.
  (b) If $tilde(A)_j + j delta <= tau$ for each $j <= n$, no set has an exact sum above $tau$.
], lean: ("EBaMlProofs/LocalExplanations/ThresholdGap.lean", "ThresholdGap.gap_threshold_minimal", "ThresholdGap.gap_no_answer"))

#proof[
  #step(1, "1", [The exact sum of a set $S$ is within $|S| delta$ of its approximate sum.])
  #step(1, "2", [The approximate sum of a set $S$ is at most $tilde(A)_(|S|)$ by Lemma 1 for the approximate values.])
  #step(1, "3", qed[$chevron.l 1 chevron.r 1$ gives the first claim of (a). $chevron.l 1 chevron.r 1$ and $chevron.l 1
    chevron.r 2$ give $sum_(i in S) a_i <= tilde(A)_(|S|) + |S| delta <= tau$ for each set with fewer than $k$ elements,
    and for each set in (b)])
]

The rounded run needs proper inputs: the sign is $1$ or $-1$, the scores and the offset are binary64 numbers, and the
bin of the instance is a bin of its feature (`Inputs.Proper`). A bound $L$ _covers_ the run if the values of the
features, $|epsilon o|$ and the size of the base $b$ are at most $L$, and $L <= 2^(1000)$ (`Inputs.Covers`). The base
is $epsilon o + sum_i ell_i$ with $T$ and $epsilon o + sum_i c_i$ without $T$, so the threshold of Definition 5 is
$-b$ with $T$ and $b$ without $T$. The inputs are valid if they are proper and the largest size of the run covers it
(`Inputs.Valid`, `covers_largest`).

#theorem("the errors of the rounded run", [
  Let the inputs be proper, let $L$ cover the run, and let $u_L$ be the error unit at $L$. Then
  (a) each value of the run is within $5 u_L$ of the exact value $c_i - ell_i$, with the exact anchor and the exact
  lowest robust score, and within $5 u_L$ of the exact value with the robust score of the bin $beta_i$ of the run, and
  (b) if the offset $o$ of the inputs is within $u_L$ of a real number $o^*$, the base of the run is within
  $(3 n + 2) u_L$ of the exact base with the offset $o^*$, and the threshold of the run is within $(3 n + 2)
  u_L$ of the exact threshold with the offset $o^*$. If $o = "rd"(o^*)$, then $o$ is within $u_L$ of $o^*$.
], lean: ("EBaMlProofs/LocalExplanations/RoundedSearch.lean", "RoundedSearch.Inputs.value_error", "RoundedSearch.Inputs.base_error", "RoundedSearch.Inputs.threshold_error", "RoundedSearch.Inputs.offset_close_of_round"))

#proof[
  #step(1, "1", [Each robust score has two roundings, so it is within $2 u_L$ of its exact value. The lowest score of
    the run is within $2 u_L$ of the exact lowest score, because both minima are taken over the same allowed bins.
    (`robust_error`, `lowest_error`)])
  #step(1, "2", [The anchor has at most two roundings, and the value has one more rounding. This gives (a). (`value_error`)])
  #step(1, "3", [A sum of $m$ terms that rounds after each term adds at most $m u_L$ to the errors of its terms. The
    base adds $n$ terms of at most two units each, and $epsilon o$ last. The offset adds one unit more. The threshold
    is the base or its negation, with no rounding. This gives (b). For $o = "rd"(o^*)$, Lemma 23 (c) applies, because
    $|o| <= L$. (`sum_error`, `base_error`, `threshold_error`, `offset_close_of_round`)])
  #step(1, "4", qed[$chevron.l 1 chevron.r 2$ and $chevron.l 1 chevron.r 3$])
]

#lemma("the tolerance", [
  Let $N >= 2$, $L >= 0$, $4 N u <= lambda$ and $2 N eta <= phi$. Then $N u_L <= "rd"("rd"(lambda L) + phi)$, the
  tolerance of the rounded run.
], lean: ("EBaMlProofs/LocalExplanations/RoundedOrder.lean", "RoundedOrder.tolerance_ge"))

#proof[
  #qed[Lemma 23 (c) for the two roundings, and $u <= 1 \/ 4$]
]

The code passes $lambda = (9 n + 3) 2^(-51)$ and $phi = (9 n + 3) 2^(-1073)$, so Lemma 25 holds with $N = 9 n + 3$.
Both numbers are exact in binary64.

#theorem("a certified rounded answer is exact", [
  Let the inputs be valid, let each exact value $a_i$ be within $5 u_L$ of the value of the rounded run, let $tau$ be
  within $(3 n + 2) u_L$ of the threshold of the run, and let $4 (9 n + 3) u <= lambda$ and $2 (9 n + 3) eta <= phi$.
  If the rounded run is certified, then
  (a) if its answer is $k$, the first $k$ features of its order have an exact sum above $tau$, and each set with an
  exact sum above $tau$ has at least $k$ features, and
  (b) if it has no answer, no set of features has an exact sum above $tau$.
], lean: ("EBaMlProofs/LocalExplanations/RoundedCertified.lean", "RoundedCertified.certified_some", "RoundedCertified.certified_none"))

#proof[
  #step(1, "1", [The order of the rounded run decreases in its values, and it holds each feature once.
    (`sortByValue_perm`, `sortByValue_pairwise`)])
  #step(1, "2", [Each partial sum $A_k$ of the run is within $k u_L$ of the sum of its values, so within $6 k u_L$
    of the exact sum. (`sum_close`)])
  #step(1, "3", [$6 k + 3 n + 2 <= 9 n + 3$, so the certificate and Lemma 25 give $A_k$ with the margins of
    Lemma 24 for $delta = 5 u_L$, after the error $k u_L$ of each partial sum and the error of the threshold.
    (`below_of_clear`, `above_of_clear`)])
  #step(1, "4", qed[Lemma 24 (a) for the answer $k$ and Lemma 24 (b) for no answer])
]

#theorem("Float follows the rounded run", [
  Let the inputs at `Float` agree with valid inputs of the rounded run: the sign, $z$, the offset, $lambda$, $phi$ and
  each score and deviation agree, $0 <= lambda, phi <= 1$, and each feature ends inside the lists (`Matches`). Then the
  search at `Float` returns the order, the bins, the answer and the flag of the rounded run, and its total agrees with
  the total of the rounded run.
], lean: ("EBaMlProofs/LocalExplanations/FloatSearch.lean", "FloatSearch.agrees_thresholdSearch"))

#proof[
  #step(1, "1", [Every number of the rounded run is at most $L <= 2^(1000)$ in size, so each operation is below the
    overflow threshold, and Lemma 23 (a) applies at each step.])
  #step(1, "2", [Each comparison has the same result at `Float` and in the rounded run by Lemma 23 (b), so each `if`
    takes the same branch. The search of the lowest bin, the values, the sort, the sums, the first passing length and
    the tolerance test follow. (`agrees_lowestBin`, `agrees_values_fold`, `sortByValue_agree`, `agrees_sums`,
    `agrees_passing`, `agrees_certified`)])
  #step(1, "3", qed[$chevron.l 1 chevron.r 2$])
]

An EBM of @sec-model is described by the inputs if the bins of the feature $i$ are its bins in the lists, the
plausible bins $P_i$ are the allowed bins, $z >= 0$, each deviation is at least $0$, the bin of the instance is
allowed, and the offset $o$ of the inputs is within $u_L$ of the intercept $o^*$ of the model (`Describes`). The code
passes $o = "rd"(b - t)$ for a threshold $t$ of a regressor and $o = "rd"(b_w - b_j)$ for a rival $j$, so Theorem 18 (b)
gives the last condition for the exact intercept $b - t$ or $b_w - b_j$. The model then has the drops and the gains of Theorems 2 and 3, and Theorem 18 bounds the
errors of the run against them.

#theorem("the answer of the model", [
  Let the inputs be valid and describe a model whose sign is the sign of the inputs, and let $4 (9 n + 3) u <=
  lambda$ and $2 (9 n + 3) eta <= phi$. Let the rounded run be certified.
  (a) Without $T$, if the answer is $k$, the first $k$ features of the order, moved to the bins $beta_i$ of the run,
  flip the prediction, and each change that flips it moves at least $k$ features. If there is no answer, no change
  flips the prediction.
  (b) With $T$, if the answer is $k$, the first $k$ features of the order are a sufficient reason, and each sufficient
  reason has at least $k$ features. If there is no answer, no set is a sufficient reason.
], lean: ("EBaMlProofs/LocalExplanations/ThresholdModel.lean", "ThresholdModel.certified_change", "ThresholdModel.certified_no_change", "ThresholdModel.certified_sufficient", "ThresholdModel.certified_no_sufficient"))

#proof[
  #step(1, "1", [The exact values with the exact lowest scores are the drops $d_i$ or the gains, and the exact
    threshold is $M$ or $-W(emptyset)$. (`exact_value_eq`, `exact_threshold_eq`)])
  #step(1, "2", [Theorem 19 with these exact values gives the answer of the greedy rule at $RR$.])
  #step(1, "3", [For (a), the robust margin of the change to the bins $beta_i$ is $M$ minus the exact values with the
    robust scores of $beta_i$. Theorem 18 (a) bounds them too, so Theorem 19 applies to them, and the change flips
    the prediction. (`values_close`, `chosenBin_mem`)])
  #step(1, "4", qed[$chevron.l 1 chevron.r 2$, $chevron.l 1 chevron.r 3$, Lemma 4 and Lemma 5])
]

#corollary("a certified answer of the Rust code", [
  Under the hypotheses of Theorems 17, 20 and 21, if the translation of `threshold_search` returns the flag
  "certified", its answer is the answer of Theorem 21 (a) without $T$ and of Theorem 21 (b) with $T$.
], lean: ("EBaMlProofs/Kernels/ThresholdCertified.lean", "Kernels.ThresholdCertified.rust_change", "Kernels.ThresholdCertified.rust_no_change", "Kernels.ThresholdCertified.rust_sufficient", "Kernels.ThresholdCertified.rust_no_sufficient"))

#proof[
  #qed[Theorem 17 gives the run at `Float`, Theorem 20 gives the rounded run, and Theorem 21 gives the model]
]

The table links each symbol of this part to the code.

#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [$beta_i$, $ell_i$], [`lowestBin`, `Lowest.bin`, `Lowest.score`], [`lowest_bin` (Rust); `ThresholdAnswer.bins`],
  [$c_i$], [`anchorOf`], [the anchor in `feature_values`],
  [$a_i$], [`featureValues`, `Values.values`], [`feature_values` (Rust)],
  [$A_k$], [`prefixSums`], [`prefix_sums` (Rust)],
  [$t$], [`Inputs.threshold`], [`threshold` of `threshold_search` (Rust)],
  [$f$], [`first`], [`ThresholdProblem.first`],
  [$T$], [`towardsOutcome`], [`ThresholdProblem.towards_outcome`],
  [$o$, $o^*$], [`offset`, `exactOffset`], [`margin.offset(intercepts)`, which rounds $b - t$ or $b_w - b_j$ to $o$],
  [$lambda$, $phi$], [`slack`, `floor`], [`math.ldexp(9 n + 3, -51)` and `math.ldexp(9 n + 3, -1073)` in `kernels.py`],
  [the answer $k$], [`firstPassing`], [`ThresholdAnswer.count`],
  [certified], [`clearOfThreshold`], [`ThresholdAnswer.certified`],
  [$u_L$], [`errorUnit`], [none: a tool of the proof],
)

The Python functions read the answer as follows. A certified answer has the status `SORTING_PROOF`, as Corollary 8
proves. An answer that is not certified has the status `FLOAT_NEAR_TIE`: it is the answer of the code, but no proof
shows that it is the smallest, and its lower bound is $0$. The wrapper `ebaml.core.kernels.threshold_search` rejects
inputs that are not finite or larger than $2^(900)$ in size, a negative $z$ or deviation, and a bin of the instance
that is not allowed, so the hypotheses of Theorem 17 and of `Describes` hold for every call. The setting
`EBAML_UNPROVEN_INPUTS=warn` turns the rejection of a finite input larger than $2^(900)$ into a warning. The answer then
has the status `INPUT_OUTSIDE_PROVED_RANGE` and the lower bound $0$, whether or not it is certified, because the
tolerance of the certificate assumes the bound.

== The choice of the margin <sec-margin-choice>

Theorems 5 and 6 show that a decision with several margins fails when one margin fails. For each margin, the
function `_smallest_counterfactual` runs kernel K3. Then the Rust function `smallest_margin` of `rust/kernels`
(kernel K5) chooses the margin, through `ebaml.core.kernels.smallest_margin`. This part proves that a certified choice is the minimum change of the
decision.

#definition("the choice of the margin", [
  Let $r$ margins each have a flag $"found"_j$ and a count $k_j$. The choice runs over the margins from $r - 1$ down
  to $0$. The margin $j$ replaces the choice if $"found"_j$ holds and the choice is empty or has a count of at least
  $k_j$. So the choice is the first margin of the smallest count among the margins with an answer, or empty if no
  margin has one. The flag of the choice holds if the answer of every margin is certified.
], lean: ("proofs/kernels/EBaMlKernels/SmallestMargin.lean", "EBaMlKernels.SmallestMargin.smallestMargin", "EBaMlKernels.SmallestMargin.allCertified"))

#lemma("the choice", [
  (a) If the choice is the margin $m$, then $m < r$, $"found"_m$ holds, and $k_m <= k_j$ for each margin $j$ with
  $"found"_j$. (b) If the choice is empty, no margin has $"found"_j$.
], lean: ("EBaMlProofs/LocalExplanations/SeveralMargins.lean", "LE.SeveralMargins.foldl_chooseStep", "LE.SeveralMargins.smallestMargin_some", "LE.SeveralMargins.smallestMargin_none"))

#proof[
  #qed[induction on the list of margins, with the facts of the choice so far as the hypothesis]
]

Let each margin $j$ have a property $Q_j$ of a set of features. The answer of the margin $j$ is _the minimum of_
$Q_j$ if, with $"found"_j$, some set of at most $k_j$ features has $Q_j$ and each set with $Q_j$ has at least $k_j$
features, and, without $"found"_j$, no set has $Q_j$ (`MinimumOf`).

#theorem("the minimum over the margins", [
  Let the answer of each margin $j < r$ be the minimum of $Q_j$. (a) If the choice is $m$, some set of at most $k_m$
  features has $Q_m$, and each set with $Q_j$ for some $j < r$ has at least $k_m$ features. (b) If the choice is
  empty, no set has $Q_j$ for any $j < r$.
], lean: ("EBaMlProofs/LocalExplanations/SeveralMargins.lean", "LE.SeveralMargins.smallest_minimum"))

#proof[
  #qed[Lemma 26, and the minimum of each margin]
]

#corollary("inside an interval and the class", [
  (a) Let the margin $0$ have $Q_0 = $ "flips the margin of the low end" and the margin $1$ have $Q_1 = $ "flips the
  margin of the high end". If both answers are minima and the choice is $m$, each set that flips "inside" has at least
  $k_m$ features. If the choice is empty, no set flips "inside". (b) Let the margins be the rivals $j != w$ of a
  multiclass classifier, each rival once, with $Q_j = $ "flips $m_j$". If each answer is a minimum and the choice is
  $m$, each set that changes the class has at least $k_m$ features. If the choice is empty, no set changes it.
], lean: ("EBaMlProofs/LocalExplanations/SeveralMargins.lean", "LE.SeveralMargins.smallest_inside", "LE.SeveralMargins.smallest_class"))

#proof[
  #qed[Theorem 22 with Theorem 5 (b) for (a), and with Theorem 6 (a) for (b)]
]

#theorem("the Rust choice", [
  If each of the three lists of the call holds an entry for each margin, the translation of `smallest_margin` does
  not fail, and it returns the choice and the flag of Definition 7.
], lean: ("EBaMlProofs/Kernels/SmallestMargin.lean", "Kernels.SmallestMargin.smallest_margin_loop_spec", "Kernels.SmallestMargin.smallest_margin_spec"))

#proof[
  #qed[induction on the loop, which reads the margins from the last to the first, as Definition 7 does]
]

#corollary("a certified choice of the Rust code", [
  Under the hypotheses of Corollary 8 for each margin, let the translation of `threshold_search` return a certified
  answer for each margin, and let `smallest_margin` read their flags and counts. Then each answer is the minimum of
  "flips the model of the margin", and the choice of `smallest_margin` has the minimum of Theorem 22 and of
  Corollary 9.
], lean: ("EBaMlProofs/Kernels/ThresholdCertified.lean", "Kernels.ThresholdCertified.rust_minimum"))

#proof[
  #qed[Theorem 21 (a) gives the minimum of each margin (`rust_minimum`), Theorem 23 gives the choice, and Theorem 22
    and Corollary 9 give the minimum of the decision]
]

The Python function reads the choice as follows. If the flag holds, the counterfactual has the status `SORTING_PROOF`,
as Corollary 10 proves. Else at least one margin has an answer that is not certified, and a change of fewer features
can exist for that margin, so the counterfactual has the status `FLOAT_NEAR_TIE` and the lower bound $0$.

#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [$"found"_j$, $k_j$], [`found`, `counts`], [`ThresholdAnswer.count` of each margin],
  [the choice $m$], [`smallestMargin`], [`smallest_margin` (Rust); `MarginChoice.margin`],
  [the flag], [`allCertified`], [`MarginChoice.certified`],
  [$Q_j$], [`(model ...).CanFlip`], [the model of the view of the margin `j`],
)

== The gain table <sec-gain-table>

A decision with several margins has a sufficient reason that is a covering problem (@sec-covering). For each margin,
the function `gain_table` of `sufficient_reasons.py` reads the worst case $W(emptyset)$ and the gain of each feature
of Theorem 3. The code that computes them is kernel K6, the Rust function `gain_table` of `rust/kernels`, through
`ebaml.core.kernels.gain_table`. This part bounds the error of each number.

#definition("the gain table", [
  The gain table reads the inputs of the threshold search with $T$, except $f$, $lambda$ and $phi$. It runs the steps
  (1) and (2) of Definition 5, and returns three numbers: the worst case $epsilon o + sum_i ell_i$, the list of the
  values $a_i = c_i - ell_i$, and the largest size $L = max(L_F, |epsilon o|, |epsilon o + sum_i ell_i|)$, where $L_F$
  is the largest size of the steps (1) and (2). The sum adds its terms from the first to the last.
], lean: ("proofs/kernels/EBaMlKernels/GainTable.lean", "EBaMlKernels.GainTable.gainTable"))

At $RR$, with $T$, the values are the gains of Theorem 3 and the worst case is $W(emptyset)$.

#lemma("the table and the run", [
  In the rounded numbers, with $T$, the worst case of the gain table is the base $b$ of the threshold search, its values
  are the values of the search, and its largest size $L$ covers the run if $L <= 2^(1000)$.
], lean: ("EBaMlProofs/Kernels/GainTable.lean", "Kernels.GainTable.AtRounded.rounded_table", "Kernels.GainTable.AtRounded.covers_table"))

#proof[
  #qed[the definitions: the gain table runs the same steps as the search, and $L$ is at least each size of
    `Inputs.Covers`]
]

#theorem("the Rust gain table", [
  (a) If the bins of the features are in bounds, the translation of `gain_table` does not fail, and it returns the
  gain table at `Float`. (b) Let the inputs at `Float` agree with proper inputs of the rounded run with $T$, let the
  largest size $L$ of the rounded gain table be at most $2^(1000)$, let $o = "rd"(o^*)$, and let $ell_i^*$ be the
  exact lowest robust score of each feature. Then the translation returns the size $L$, each gain is within $5 u_L$
  of $c_i^* - ell_i^*$, with the exact anchor $c_i^*$, and the worst case is within $(3 n + 2) u_L$ of
  $epsilon o^* + sum_i ell_i^*$.
], lean: ("EBaMlProofs/Kernels/GainTable.lean", "Kernels.GainTable.gain_table_spec", "Kernels.GainTable.rust_gain_table_error"))

#proof[
  #step(1, "1", [The translation calls the steps (1) and (2) of K4, which do not fail for bins in bounds and return
    the values of the Lean kernel (`feature_values_spec`). The rest is one product, two sums and two maxima of sizes.
    This gives (a). (`gain_table_spec`)])
  #step(1, "2", [The values, the base and $L$ at `Float` agree with those of the rounded run by Theorem 20, because
    $L$ covers the run by Lemma 27. (`agrees_features_of`, `agrees_base_of`)])
  #step(1, "3", qed[$chevron.l 1 chevron.r 1$, $chevron.l 1 chevron.r 2$, Lemma 27 and Theorem 18 with the bound $L$])
]

The kernel returns $L$, so the caller can compute the bound $u_L$ of each number. The covering solvers of
@sec-covering read the gains and the worst cases as binary64 numbers, and the proof does not cover their arithmetic.

#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the gain table], [`gainTable`], [`gain_table` (Rust); `ebaml.core.kernels.gain_table`],
  [$epsilon o + sum_i ell_i$], [`Table.worst`], [`MarginGains.worst`, `GainTable.worst`],
  [$a_i$], [`Table.gains`], [`MarginGains.gains`, `GainTable.gains`],
  [$L$], [`Table.largest`, `tableLargest`], [`MarginGains.largest`],
  [$o$], [`offset`], [`Bound.intercept` of the margin],
)

== The alternatives of a counterfactual <sec-alternatives>

The counterfactual of a target class, and the cheapest flip of @sec-covering, are covering problems whose alternatives
are bins. For each margin, the function `_margin_alternatives` of `counterfactuals.py` reads the worst case and the
gain of each reachable bin other than the bin of the instance. The code that computes them is kernel K6, the Rust
function `alternative_gains` of `rust/kernels`, through `ebaml.core.kernels.alternative_gains`. This part proves that
the Rust code computes the Lean kernel, and it bounds the error of each number.

#definition("the alternatives", [
  The alternatives read the inputs of the threshold search, except $f$, $lambda$ and $phi$, and a flag $T$ (a target
  class). Let $c_i = epsilon s_i (b_i)$ be the anchor of feature $i$ and $b = epsilon o + sum_i c_i$, with the sum from
  the first term to the last. The worst case is $b$ with $T$ and $0 - b$ without it. For each feature in order, and
  each allowed bin $j != b_i$ in order, the gain is $r_i (j) - c_i$ with $T$ and $c_i - r_i (j)$ without it, where
  $r_i (j)$ is the robust score of Definition 3 in the direction of $T$. The alternatives also return the largest size
  of the run.
], lean: ("proofs/kernels/EBaMlKernels/Alternatives.lean", "EBaMlKernels.Alternatives.alternativeGains"))

#theorem("the Rust alternatives", [
  (a) If the bins of the features are in bounds, the translation of `alternative_gains` does not fail, and it returns
  the alternatives at `Float`. (b) Let the inputs at `Float` agree with proper inputs of the rounded run without $T$
  (the anchors $c_i$), let the largest size $L$ of the rounded alternatives be at most $2^(1000)$, and let
  $o = "rd"(o^*)$. Then the translation returns the size $L$, its gains come in the order of the gains of Definition 9
  at $RR$ on the same inputs, each gain is within $3 u_L$ of its exact gain, and the worst case is within
  $(3 n + 2) u_L$ of $plus.minus (epsilon o^* + sum_i c_i)$, with $+$ for $T$.
], lean: ("EBaMlProofs/Kernels/AlternativesError.lean", "Kernels.Alternatives.alternative_gains_spec", "Kernels.AlternativesError.rust_alternatives_error"))

#proof[
  #step(1, "1", [The translation calls the steps (1) and (2) of Definition 5 without $T$, which do not fail for bins
    in bounds and return the values of the Lean kernel (`feature_values_spec`). Their total is $sum_i c_i$.])
  #step(1, "2", [The loop over the bins of one feature appends one gain for each allowed bin other than $b_i$, and the
    loop over the features calls it once for each feature. An induction on the loops shows that each loop returns the
    fold of the Lean kernel. This gives (a). (`bin_gains_loop_spec`, `alternative_gains_loop_spec`,
    `alternative_gains_spec`)])
  #step(1, "3", [One step of the loop over the bins keeps three runs matched: the run at `Float`, the rounded run and
    the run at $RR$. The gain at `Float` agrees with the rounded gain, which is within $3 u_L$ of the gain at $RR$:
    $2 u_L$ for the robust score (Theorem 18) and $u_L$ for the subtraction. The anchor $epsilon s_i (b_i)$ is exact,
    because $epsilon = plus.minus 1$ and $s_i (b_i)$ is a binary64 number. Each size of the step is at most $L$,
    because the largest size grows along the run. (`match_step`)])
  #step(1, "4", [An induction on the bins and on the features extends $chevron.l 1 chevron.r 3$ to the whole run.
    (`match_bins`, `match_feature`, `match_features`)])
  #step(1, "5", [The base $epsilon o + sum_i c_i$ is within $(3 n + 2) u_L$ of $epsilon o^* + sum_i c_i$ by the bound of
    Theorem 18 on the base, because each term $c_i$ is within $2 u_L$ of itself for any lowest score. The worst case of
    a flip is $0 - b$, which rounds to $-b$ exactly. (`base_error_of_summands`, `summand_error_of_anchor`,
    `table_match`)])
  #step(1, "6", qed[$chevron.l 1 chevron.r 2$, $chevron.l 1 chevron.r 4$ and $chevron.l 1 chevron.r 5$
    (`rust_alternatives_error`)])
]

#table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the alternatives], [`alternativeGains`], [`alternative_gains` (Rust); `ebaml.core.kernels.alternative_gains`],
  [$T$], [`towardsOutcome`], [`AlternativeProblem.towards_outcome`],
  [the worst case], [`Table.worst`], [`MarginAlternatives.worst`],
  [the gains], [`Table.gains`, `binGains`], [`MarginAlternatives.gains`, `_Alternatives.gains`],
  [$c_i$], [the anchor of `featureGains`], [`view.current` times the sign],
)

== The view of a margin <sec-margin-view>

A multiclass classifier decides by the margins of @sec-multiclass. The searches read one margin of the predicted class
$w$ against a rival $j$ as a model with one output, whose score is $s_w - s_j$ and whose deviation is
$sigma_w + sigma_j$ (Lemma 12). The properties `Feature.scores` and `Feature.stds` of `fact_features.py` compute this
view with kernel K6 of a margin, the Rust function `margin_view` of `rust/kernels`, through
`ebaml.core.kernels.margin_view`. This part proves that the Rust code computes the Lean kernel, and it bounds the error
of each value.

#definition("the view of a margin", [
  The view reads four lists of one length: the scores $s_w$ and $s_j$ and the deviations $sigma_w$ and $sigma_j$ of
  the bins of a feature. For each bin $v$, the view has the score $s_w (v) - s_j (v)$ and the deviation
  $sigma_w (v) + sigma_j (v)$.
], lean: ("proofs/kernels/EBaMlKernels/MarginView.lean", "EBaMlKernels.MarginView.marginView"))

#theorem("the Rust view of a margin", [
  (a) If the four slices hold at least $m$ values, the translation of `margin_view` with the count $m$ does not fail,
  and it returns the difference and the sum of each of the first $m$ bins. If each slice holds $m$ values, it returns
  the view of Definition 10 at `Float`. (b) Let the four slices hold $m$ finite values, let the deviations be at least
  $0$, and let no exact difference or sum reach the overflow threshold. Then each difference is within
  $u abs(s_w (v) - s_j (v)) + eta / 2$ of the exact difference. Each sum $r$ is within
  $e = u (sigma_w (v) + sigma_j (v)) + eta / 2$ of the exact sum, and
  $sigma_w (v)^2 + sigma_j (v)^2 - 2 rho sigma_w (v) sigma_j (v) <= (r + e)^2$ for every $rho >= -1$.
], lean: ("EBaMlProofs/Kernels/MarginView.lean", "Kernels.MarginView.margin_view_eq", "Kernels.MarginView.rust_margin_view_error"))

#proof[
  #step(1, "1", [The loop of the translation pushes one difference and one sum for each bin. An induction on the loop
    shows that it returns the differences and the sums of the bins from the current bin to $m - 1$. With four lists of
    $m$ values, these are the pairwise lists of Definition 10. This gives (a). (`margin_view_loop_spec`,
    `margin_view_spec`, `margin_view_eq`)])
  #step(1, "2", [A difference or a sum at `Float` of two finite values is the rounding of the exact value, if the
    exact value is below the overflow threshold. The error of one rounding is at most $u$ times the size of the exact
    value plus $eta / 2$. (`difference_error`, `sum_error`)])
  #step(1, "3", [The exact sum $sigma_w (v) + sigma_j (v)$ is at most $r + e$ by $chevron.l 1 chevron.r 2$, and it is
    at least $0$. So its square is at most $(r + e)^2$, and Lemma 12 bounds the variance by its square.
    (`sd_sum_bound_of_le`)])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$ (`rust_margin_view_error`)])
]

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the view], [`marginView`], [`margin_view` (Rust); `ebaml.core.kernels.margin_view`],
  [$s_w - s_j$], [`View.scores`], [`MarginView.scores`, `Feature.scores`],
  [$sigma_w + sigma_j$], [`View.deviations`], [`MarginView.deviations`, `Feature.stds`],
  [$w$, $j$], [the first and the second list], [`Feature.columns`],
))

== The check of a cover <sec-cover-check>

The solvers of @sec-solvers test a set of picks of a covering problem many times, and the set that they return gives
its smallest margin and its status. The method `CoveringProblem.check` of `covering_problem.py` computes the margins
with kernel K7, the Rust function `cover_check` of `rust/kernels`, through `ebaml.core.cover_kernels.cover_check`.
`CoveringProblem.margins` and `CoveringProblem.sufficient` read its answer. This part proves that the Rust code
computes the Lean kernel, and that a certified check gives the sign of the exact sum of each margin.

#definition("the check of a cover", [
  The check reads the worst case $w_m$ of each margin $m < M$, the gains $g_(a, m)$ of each alternative $a$, a list
  of picks $a_1, dots, a_k$, a slack $lambda$ and a floor $phi$. The total of margin $m$ is
  $t_m = (dots((w_m + g_(a_1, m)) + g_(a_2, m)) dots) + g_(a_k, m)$, with each addition in the order of the picks.
  The largest size $L$ is the largest absolute value of a partial sum of a margin, over the margins in order. The
  check is *sufficient* if no $t_m$ is at most $0$, and *certified* if no $abs(t_m)$ is at most
  $lambda L + phi$.
], lean: ("proofs/kernels/EBaMlKernels/CoverCheck.lean", "EBaMlKernels.CoverCheck.coverCheck"))

#theorem("the Rust check of a cover", [
  (a) If each pick names a row of the gains and the worst cases hold $M$ values, the translation of `cover_check`
  does not fail, and it returns the check of Definition 11 at `Float`. (b) Let the inputs at `Float` agree with inputs
  of the rounded run, let $4 (k + 2) u <= lambda <= 1$ and $2 (k + 2) eta <= phi <= 1$, and let the largest size $L$
  of the rounded run be at most $2^(1000)$. If the translation returns a certified check, then it returns a
  sufficient check exactly when $w_m + sum_(i = 1)^k g_(a_i, m) > 0$ at $RR$ for each margin $m$.
], lean: ("EBaMlProofs/Kernels/CoverCheckError.lean", "Kernels.CoverCheck.cover_check_spec", "Kernels.CoverCheckError.rust_cover_check_certified"))

#proof[
  #step(1, "1", [The loop over the picks adds one gain and widens the size, and the loop over the margins appends one
    total. The loop of the tests ands the two tests of each total. An induction on each loop shows that it returns the
    fold of the Lean kernel. This gives (a). (`margin_total_loop_spec`, `cover_check_loop0_spec`,
    `cover_check_loop1_spec`, `cover_check_spec`)])
  #step(1, "2", [Each partial sum of the rounded run is the rounding of the partial sum before it plus a gain. Its
    size is at most $L$, so the rounding adds at most $u_L$ of error. An induction on the picks shows that $t_m$ is a
    binary64 number within $k u_L$ of its exact sum. (`fold_error`, `totals_close`)])
  #step(1, "3", [The run at `Float` agrees with the rounded run: each sum is below the overflow threshold, because
    its rounding is at most $2^(1000)$ in size. The tolerance $lambda L + phi$ agrees too, because $lambda, phi <= 1$.
    So the two tests have the same answers at `Float` and in the rounded run. (`agrees_fold`, `agrees_totals`,
    `agrees_cover_tolerance`, `agrees_check`)])
  #step(1, "4", [The rounded tolerance is at least $(k + 2) u_L$ by the bound of the tolerance of
    @sec-threshold. A certified total has $abs(t_m) > (k + 2) u_L >= k u_L$, which is at least the distance from
    $t_m$ to its exact sum by $chevron.l 1 chevron.r 2$. So $t_m$ and its exact sum have one sign, and neither is $0$.
    (`sign_of_clear`, `rounded_certified`)])
  #step(1, "5", qed[$chevron.l 1 chevron.r 1$, $chevron.l 1 chevron.r 3$ and $chevron.l 1 chevron.r 4$
    (`rust_cover_check_certified`)])
]

When the check of the returned set is not certified, the functions `make_cover` and `make_weighted_cover` report the
status `FLOAT_NEAR_TIE`: the set is the answer of the code, but no proof shows that it is sufficient at $RR$. The
binding computes $lambda = 4 (k + 2) u$ and $phi = 2 (k + 2) eta$. It rejects a worst case or a gain that is not
finite or is larger than $2^(900)$, so that $L$ stays below $2^(1000)$ for fewer than $2^(90)$ picks. With
`EBAML_UNPROVEN_INPUTS=warn`, the binding and the removal pass accept a finite number larger than $2^(900)$ with a
warning, and the set has the status `INPUT_OUTSIDE_PROVED_RANGE`.

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the check], [`coverCheck`], [`cover_check` (Rust); `ebaml.core.cover_kernels.cover_check`],
  [$w_m$], [`worst`], [`CoveringProblem.worst`],
  [$g_(a, m)$], [`gains[a * M + m]`], [`CoveringProblem.groups`, `_rows_of_gains`],
  [$a_1, dots, a_k$], [`choices`], [the rows of `CoveringProblem.check`],
  [$t_m$], [`Check.margins`], [`CoverCheck.margins`, `CoveringProblem.margins`],
  [sufficient, certified], [`Check.sufficient`, `Check.certified`], [`CoverCheck.sufficient`, `CoverCheck.certified`],
))

== The removal pass <sec-cover-prune>

When the greedy of @sec-solvers has a sufficient set, it removes each pick that the set does not need, from the last
pick to the first. Theorem 4 says that the result is minimal when the test of a set is monotone. The method
`CoveringProblem.prune` of `covering_problem.py` runs this pass with kernel K8, the Rust function `prune_cover` of
`rust/kernels`, through `ebaml.core.cover_kernels.prune_cover`, and `greedy_cover` calls it. This part proves that the Rust
code computes the Lean kernel, and that its result is minimal for the test of kernel K7.

#definition("the removal pass", [
  The test $T(S)$ of a list of picks $S$ is the test *sufficient* of Definition 11: no total $t_m$ of $S$ is at most
  $0$. The removal pass starts from the picks $a_1, dots, a_k$, and for $i = k, k - 1, dots, 1$ it removes $a_i$ from
  the kept picks when the kept picks without $a_i$ pass $T$. The kept picks stay in the order of the picks.
], lean: ("proofs/kernels/EBaMlKernels/CoverPrune.lean", "EBaMlKernels.CoverPrune.pruneCover"))

#theorem("the Rust removal pass", [
  (a) If each pick names a row of the gains and the worst cases hold $M$ values, the translation of `prune_cover`
  does not fail, and it returns the removal pass of Definition 12 at `Float`. Its test is the test *sufficient* of
  kernel K7. (b) The result $R$ is a sublist of the picks, and if the picks pass $T$, then $R$ passes $T$. (c) Let the
  inputs at `Float` agree with inputs of the rounded run, let each gain $g_(a_i, m)$ be at least $0$, and let the
  largest size of the rounded run of each sublist of the picks be at most $2^(1000)$. If the picks pass $T$, then $R$
  without any one of its picks fails $T$.
], lean: ("EBaMlProofs/Kernels/CoverPruneMinimal.lean", "Kernels.CoverPrune.prune_cover_spec", "Kernels.CoverPruneMinimal.rust_prune_cover_minimal"))

#proof[
  #step(1, "1", [The loops of the translation copy the picks, remove one pick from a list, and test a list. An
    induction on each loop shows that it returns the fold of the Lean kernel. The test of a list computes the totals
    of `margin_total`, as kernel K7 does, and its value does not depend on the largest size. This gives (a).
    (`cover_sufficient_spec`, `copy_picks_spec`, `without_pick_spec`, `prune_cover_loop_spec`, `prune_cover_spec`,
    `coverCheck_sufficient`)])
  #step(1, "2", [For any test, each step keeps a sublist that passes the test. If the test is monotone on the
    sublists of the picks, each kept pick that the pass already tried stays needed, because the kept list only
    shrinks. This gives (b), and (c) for a monotone test. (`pruneWith_sublist`, `pruneWith_passes`,
    `invariant_fold`, `pruneWith_minimal`)])
  #step(1, "3", [Rounding to binary64 is monotone below the overflow threshold: if $x <= y$ and
    $"rd"(x) > "rd"(y)$, the two nearest-value conditions of $x$ and $y$ give $y <= x$. (`round_mono`)])
  #step(1, "4", [Let $S$ be a sublist of $S'$, and let each gain be at least $0$. An induction on the sublist shows
    that each rounded total of $S$ is at most the rounded total of $S'$: a pick of $S'$ alone adds a gain at least
    $0$, and a common pick adds one gain to both, so $chevron.l 1 chevron.r 3$ applies at each step. So the rounded
    test is monotone. (`fold_total_mono`, `rounded_sufficient_mono`)])
  #step(1, "5", [The test at `Float` agrees with the rounded test on each sublist, as in Theorem 27.
    (`agrees_sufficient`)])
  #step(1, "6", qed[$chevron.l 1 chevron.r 1$, $chevron.l 1 chevron.r 2$, $chevron.l 1 chevron.r 4$ and
    $chevron.l 1 chevron.r 5$ (`rust_prune_cover_minimal`)])
]

The hypothesis on the gains holds for the sufficient reason of several margins, whose gains are at least zero
(`CoveringProblem.monotone`). The counterfactual of a target class can have negative gains. Then (a) and (b) still
hold, but Lean does not show (c).

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the removal pass], [`pruneCover`, `pruneWith`], [`prune_cover` (Rust); `CoveringProblem.prune`],
  [$T$], [`coverSufficient`], [`cover_sufficient` (Rust); `CoveringProblem.sufficient`],
  [$R$], [the result of `pruneCover`], [the result of `greedy_cover`],
))

== The reduction <sec-cover-reduce>

The function `reduce_problem` of `covering_problem.py` removes the alternatives that Corollary 5 lets it remove. It
runs kernel K9, the Rust function `reduce_cover` of `rust/kernels`, through `ebaml.core.cover_kernels.reduce_cover`. The
kernel reads the gains of the alternatives as one slice, one row for each alternative, and the bounds of the groups.
This part proves that the Rust code computes the Lean kernel, and that the kernel keeps exactly the alternatives of
Corollary 5 for the real values of the gains.

#definition("the reduction", [
  Let $b_0 <= b_1 <= dots <= b_G$ be the bounds of the groups: the group $i$ holds the rows $b_i, dots, b_(i+1) - 1$,
  and the gain of the row $r$ for the margin $k$ is $g_(r, k)$. A row $r$ is _useful_ when $g_(r, k)$ is not at most
  $0$ for some $k$. A row $s$ _dominates_ a row $r$ when $g_(r, k) <= g_(s, k)$ for every $k$, and $g_(s, k) <= g_(r, k)$
  fails for some $k$ or $s < r$. The reduction returns, group after group and in order, each useful row of the group
  that no useful row of its group dominates.
], lean: ("proofs/kernels/EBaMlKernels/CoverReduce.lean", "EBaMlKernels.CoverReduce.reduceCover"))

#theorem("the Rust reduction", [
  (a) If the bounds do not decrease and $b_i M$ is at most the length of the slice of the gains for each bound $b_i$,
  the translation of `reduce_cover` does not fail, and it returns the reduction of Definition 13 at `Float`. (b) Let
  each gain be finite with the real value $v_(r, k)$, and let $P$ be the problem of @sec-solvers with the group $i$,
  the alternatives $0, dots, b_(i+1) - b_i - 1$ of the group, the gain $v_(b_i + a, k)$ of the alternative $a$, and
  the position $a$. Then the result lists, group after group and in order, the rows $b_i + a$ of the alternatives $a$
  that Corollary 5 keeps in $P$.
], lean: ("EBaMlProofs/Kernels/CoverReduceKept.lean", "Kernels.CoverReduce.reduce_cover_spec", "Kernels.CoverReduceKept.rust_reduce_cover_kept"))

#proof[
  #step(1, "1", [The loops of the translation test one row for a gain above zero, compare two rows margin by margin,
    look for a useful row that dominates a row, keep the rows of one group, and run over the groups. An induction on
    each loop shows that it returns the fold of the Lean kernel. The bounds do not decrease, so the number of kept
    rows stays below the current row, and no push of the vector overflows. This gives (a).
    (`row_useful_spec`, `row_dominates_spec`, `row_kept_spec`, `kept_rows_spec`, `reduce_cover_loop_spec`,
    `reduce_cover_spec`)])
  #step(1, "2", [On finite values, the test $x <= y$ of `Float` decides the order of the real values, and the value of
    the zero of `Float` is $0$. So the kernel decides "useful" and "dominates" of Corollary 5 exactly.
    (`float_le_iff`, `rowUseful_iff`, `rowDominates_iff`)])
  #step(1, "3", [A row $b_i + o$ of the group is a useful row that dominates the row $b_i + a$ iff the alternative $o$
    is useful and dominates $a$ in $P$, because $b_i + o < b_i + a$ iff $o < a$. So the kernel keeps the row of $a$
    iff Corollary 5 keeps $a$. (`rowKept_iff`, `keptRows_eq_kept`)])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 3$, with the fold of the groups written as
    a concatenation (`reduceCover_eq_kept`, `rust_reduce_cover_kept`)])
]

The comparisons are exact, so the reduction needs no gap condition: it is exact for the values of the gains that
the solvers read. A gain of the code is a rounded number, and the theorems of @sec-gain-table and @sec-alternatives
bound its distance to the exact gain of the model. Theorem 29 is a statement about the rounded gains, as Theorem 27 is.

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the reduction], [`reduceCover`], [`reduce_cover` (Rust); `reduce_problem`],
  [$b_i$], [`bounds`], [`bounds` of `reduce_problem`],
  [$g_(r, k)$], [`gainAt gains marginCount r k`], [`gains[r * margin_count + k]` (Rust); `_rows_of_gains`],
  [$P$], [`reductionProblem`], [the problem `CoveringProblem`],
))

== The status of a cover and the bound of the cost <sec-cover-bounds>

The functions `make_cover` and `make_weighted_cover` of `covering_problem.py` pick the status of the set that a solver
returns, and `_cost_lower_bound` of `counterfactuals.py` reports a cost that no plan beats. Kernel K10 does both: the
Rust function `cover_status` picks the status from the size, the lower bound, the proof of the solver and the
certificate of kernel K7, and the Rust function `cost_bound` multiplies a number of changes by the cheapest cost of a
change. The code also scales the bound by the cost of one change with `cost_bound`.

#definition("the status and the bound", [
  The status of a set of $s$ picks with the lower bound $b$ is $3$ if kernel K7 does not certify its check, else $0$ if
  the search is by size and $s <= b$, else $1$ if the solver proved the set, else $2$. The codes $0, 1, 2, 3$ are
  `AT_LOWER_BOUND`, `SOLVER_PROOF`, `UNPROVED` and `FLOAT_NEAR_TIE`. The bound of the cost is $n c$ for a number of
  changes $n$ and a cheapest cost $c$.
], lean: ("proofs/kernels/EBaMlKernels/CoverBounds.lean", "EBaMlKernels.CoverBounds.coverStatus", "EBaMlKernels.CoverBounds.costBound"))

#theorem("the Rust status and bound", [
  (a) The translation of `cover_status` returns the status of Definition 14, and the translation of `cost_bound`
  returns the product at `Float`. (b) If every valid plan changes at least $b$ groups, a valid plan with the status $0$
  changes the fewest groups. The status $0$ or $1$ needs a certified check. (c) Let $n$ and $c$ be finite, with
  $|n c| <= 2^(1000)$. The bound of the code is $"rd"(n c)$, within $u |n c| + eta / 2$ of $n c$. (d) If every valid
  plan changes at least $n$ groups, $0 <= c$, $c$ is at most every cost, and $n c$ is a binary64 number, the bound of
  the code is at most the cost of every valid plan. With $c = 1$, the case of unit costs, $n c$ is the number $n$, a
  binary64 number.
], lean: ("EBaMlProofs/Kernels/CoverBounds.lean", "Kernels.CoverBounds.cover_status_spec", "Kernels.CoverBounds.smallest_of_status", "Kernels.CoverBounds.rust_cost_bound_exact"))

#proof[
  #step(1, "1", [The translations have no loop. A case split on the three flags gives the status, and the product
    is one `Float` multiplication. This gives (a). (`cover_status_spec`, `cost_bound_spec`)])
  #step(1, "2", [The status $0$ needs $s <= b$ and a certified check, so $s <= b <=$ the number of changes of every
    valid plan. This gives (b). (`at_lower_bound_of_status`, `certified_of_status`, `smallest_of_status`)])
  #step(1, "3", [The product of two finite `Float` values below the overflow threshold is the rounded real product,
    and one rounding has the error of (c). (`agrees_mul`, `round_error`, `rust_cost_bound_error`)])
  #step(1, "4", qed[If $n c$ is a binary64 number, rounding does not change it, and `cost_lower_bound` of Lemma 17
    bounds $n c$ by the cost of every valid plan. A count is a `Float` value, so $n dot 1$ is a binary64 number.
    (`rust_cost_bound_exact`, `rust_cost_bound_one`)])
]

When $n c$ is not a binary64 number, the bound of the code can be larger than $n c$ by at most $u |n c| + eta / 2$,
so a plan whose exact cost is $n c$ can cost slightly less than the bound. Theorem 30 (c) bounds this error, and the
limits name it.

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the status], [`coverStatus`], [`cover_status` (Rust); `_cover` of `covering_problem.py`],
  [$s$, $b$], [`size`, `lowerBound`], [`len(ordered)`, `lower_bound`],
  [the bound of the cost], [`costBound`], [`cost_bound` (Rust); `_cost_lower_bound`, `_counterfactual`],
  [$n$, $c$], [`count`, `cheapest`], [`cover.lower_bound`, the cheapest cost; or the bound, `limits.unit`],
))

== The linear model <sec-mip-encoding>

The function `build_model` of `covering_backend.py` writes the problem of @sec-solvers as a linear model for the
solvers. It divides each margin $k$ by a positive scale $s_k$, the size of the numbers of the margin, so that the
number $epsilon$ is relative. Kernel K11 computes the numbers of the model: the Rust function `scaled_rows` writes the
coefficients, `scaled_needs` writes the right sides, and `picked` reads the set from the values that a solver returns.
The code calls them through `ebaml.core.model_kernels`.

#definition("the linear model", [
  Let $g_(c, k)$ be the gain of the choice $c$ for the margin $k$, $w_k$ the worst case of the margin, $s_k$ its scale,
  $nu$ a noise level and $epsilon$ a number. The coefficient of $c$ for $k$ is $g_(c, k) \/ s_k$ if $nu <=
  |g_(c, k) \/ s_k|$, and $0$ otherwise. The need of the margin $k$ is $epsilon - w_k \/ s_k$. The picks of the values
  $x_0, dots, x_(n-1)$ with the threshold $t$ are, in order, the positions $i$ for which $x_i <= t$ fails.
], lean: ("proofs/kernels/EBaMlKernels/MipEncoding.lean", "EBaMlKernels.MipEncoding.scaledCoefficient", "EBaMlKernels.MipEncoding.scaledRows", "EBaMlKernels.MipEncoding.scaledNeeds", "EBaMlKernels.MipEncoding.picked"))

#theorem("the Rust linear model", [
  (a) Let the slice of the gains hold one row of $M$ gains for each choice. If the slice is empty or $M > 0$, the
  translation of `scaled_rows` does not fail, and it returns the coefficients of Definition 15 at `Float`, with the
  scale $s_(i mod M)$ for the entry $i$. If the slice of the scales is at least as long as the slice of the worst
  cases, the translation of `scaled_needs` returns the needs at `Float`. The translation of `picked` returns the picks
  at `Float`. (b) If $s_k > 0$, then $epsilon - w_k \/ s_k <= sum_c g_(c, k) \/ s_k dot x_c$ if and only if
  $epsilon s_k <= w_k + sum_c g_(c, k) x_c$. (c) Let the gains, the worst cases, the scales, $nu$ and $epsilon$ be
  finite, with $s_k != 0$, and let each quotient $g \/ s$ be at most $2^(1000)$ in size. Then each coefficient of the code is $"rd"(g \/ s)$, or $0$ when $|"rd"(g \/ s)| < nu$, and it is within
  $nu + u |g \/ s| + eta \/ 2$ of $g \/ s$ if $nu >= 0$. Each need is $"rd"(epsilon - "rd"(w_k \/ s_k))$ when this
  difference is below the overflow threshold. (d) If each coefficient of a row is within $beta$ of its exact value and
  $0 <= x_c <= 1$ for each of the $n$ choices, the left side of the row moves by at most $n beta$. (e) On finite values,
  the picks of the code are the positions whose real value is above the real threshold.
], lean: ("EBaMlProofs/Kernels/MipEncodingError.lean", "Kernels.MipEncoding.scaled_rows_spec", "Kernels.MipEncodingError.coefficient_error", "Kernels.MipEncodingError.rust_picked_eq"))

#proof[
  #step(1, "1", [Each loop of the translation pushes one value for each entry. An induction on the number of entries
    that are left shows that it returns the map of the Lean kernel over the positions. Each index is below the length
    of its slice, because $i mod M < M$ and the slice of the scales is long enough. This gives (a).
    (`scaled_coefficient_spec`, `scaled_rows_loop_spec`, `scaled_rows_spec`, `scaled_needs_loop_spec`,
    `scaled_needs_spec`, `picked_loop_spec`, `picked_spec`)])
  #step(1, "2", [The sum of the quotients is the quotient of the sum, and a division by $s_k > 0$ keeps the order.
    This gives (b). (`scaled_margin_iff`)])
  #step(1, "3", [The division of two finite `Float` values is the rounded real quotient under the hypotheses of (c)
    (`div_value`, from `FP.Native.float_div_equiv`). The size of the quotient and the comparison with $nu$ agree with
    the real values (`agrees_magnitude`, `le_iff_of_agrees`). One rounding moves the quotient by at most $u |g \/ s| +
    eta \/ 2$, and a coefficient set to $0$ moves it by less than $nu$ plus that rounding. The need is one more
    rounding of a difference. This gives (c). (`agrees_quotient`, `coefficient_value`, `coefficient_error`,
    `rust_scaled_rows_value`, `rust_scaled_needs_value`)])
  #step(1, "4", [The change of the left side is a sum of $n$ terms, each the error of one coefficient times $x_c$, so each
    is at most $beta$ in size, because $0 <= x_c <= 1$. This gives (d). (`row_close`)])
  #step(1, "5", qed[On finite values, the test $x <= t$ of `Float` decides the order of the real values
    (`float_le_iff`, `rust_picked_eq`)])
]

The functions `scaled_rows` and `scaled_needs` of `ebaml.core.model_kernels` check the hypotheses of (c) and nothing
more. They reject a number, a scale, $nu$ or $epsilon$ that is not finite, a scale that is not positive, a quotient
$g \/ s$ larger than $2^(1000)$ in size and an $epsilon$ larger than $2^(1000)$ in size. The test $|g| <= 2^(1000) s$
is exact at `Float`, because the product by a power of two is exact or overflows to infinity. The difference of a need
is then at most $2^(1001)$ in size, below the overflow threshold. Lean does not check this step, and a property test
compares the check with an exact rational oracle. A quotient below $eta$ in size is in the scope of (c): it rounds to $0$ up
to $eta \/ 2$, ties to even included, and to $plus.minus eta$ above it (`FP.Native.float_div_tiny`). The code takes
$nu = 10^(-12)$, and each coefficient is at most about $1$ in size, because the scale is the size of the numbers of the
margin. So by (c) and (d), each row of the model differs from the scaled margin of @sec-solvers by at most about
$n (10^(-12) + 2^(-53))$. For fewer than about $10^6$ choices, this is below `MARGIN_EPSILON` $= 10^(-6)$. The model is
only the question to the solver: the code checks the set that the solver returns with kernel K7 on the gains of the
code (Theorem 27), so an error of the model can lose a set but cannot make a wrong set certified.

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the coefficients], [`scaledRows`], [`scaled_rows` (Rust); `CoveringModel.margin_rows`],
  [the needs], [`scaledNeeds`], [`scaled_needs` (Rust); `CoveringModel.margin_needs`],
  [the picks], [`picked`], [`picked` (Rust); `solve` of `ortools_backend.py`],
  [$s_k$, $w_k$], [`scales`, `worst`], [`CoveringProblem.scales`, `CoveringProblem.worst`],
  [$nu$, $t$], [`noise`, `threshold`], [`_NOISE`, `_PICKED`],
))

= A fixed number of margins <sec-fixed-margins>

The reduction of @sec-hardness needs one margin for each element, so it says nothing about a classifier with few
classes. This section shows that two margins are enough. The sufficient reason is NP-hard for each fixed number $m >= 2$
of margins, so also for a classifier with three classes. One margin is the case that sorting solves (Theorem 3).

*What is known.* The covering problem with two margins is a knapsack question in another form. A set $F$ with at most
$K$ features is sufficient iff the features outside $F$, at least $|I| - K$ of them, keep the sum of their gains below
$W_k + sum_i h_(k,i)$ for each margin $k$. The question whether at least $K'$ objects fit into two knapsacks is known to
be NP-complete: Bampis, Escoffier and Teiller state it as Theorem 2 of @bampis2022, and they credit the book of
Kellerer, Pferschy and Pisinger @kellerer2004. The hardness of the covering problem is therefore not a new fact about
knapsacks. This section gives a short reduction that Lean checks, and it shows that the sufficient reason of a
classifier has this problem in it.

*The source.* An instance of the _partition problem_ has natural numbers $x_1, ..., x_n$. The question is whether some
$G subset.eq {1, ..., n}$ has $2 sum_(i in G) x_i = sum_i x_i$. Such a $G$ is a _half_. Karp @karp1972 proves that this
question is NP-complete. If the sum of all numbers is odd, no half exists, so let the sum be $2 T$.

*The reduction.* Let $C >= 1$ be a number with $x_i <= C$ for each $i$. The problem has $2 n$ features. The feature
$i <= n$ has the number $y_i = x_i$, and the feature $n + i$ has the number $y_(n + i) = 0$. The zeros fill a set up to the
size $n$. Each margin has a sign $e_k in {1, -1}$, and both signs occur. Let
$ W_k = 1/2 - (n C + e_k T), quad h_(k,i) = C + e_k y_i. $
The gains are not negative, because $y_i <= C$. A margin with $e_k = 1$ asks for a large sum of the numbers, and a margin
with $e_k = -1$ asks for a small one. The term $C$ counts the features.

#theorem("the sufficient sets of the reduction", [
  Let the sum of the numbers be $2 T$, and let both signs occur. A set $F$ with at most $n$ features is sufficient iff
  $|F| = n$ and $sum_(i in F) y_i = T$.
], lean: ("proofs/EBaMlProofs/LocalExplanations/FixedMargins.lean", "EBaMlProofs.LocalExplanations.Hardness.Partition.sum_gain", "EBaMlProofs.LocalExplanations.Hardness.Partition.sufficient_iff_half"))

#proof[
  *ASSUME:* a set $F$ with $|F| <= n$. Let $Y = sum_(i in F) y_i$. *PROVE:* $F$ is sufficient iff $|F| = n$ and $Y = T$.
  #step(1, "1", [The gains of $F$ for the margin $k$ have the sum $|F| C + e_k Y$. So the worst case of the margin $k$ with
    $F$ fixed is $1/2 + (|F| - n) C + e_k (Y - T)$.])
  #step(1, "2", [If $|F| = n$ and $Y = T$, this number is $1/2$ for each $k$, so $F$ is sufficient.])
  #step(1, "3", [Let $F$ be sufficient. The numbers are integers, so $(|F| - n) C + e_k (Y - T) >= 0$ for each $k$. The sum of
    the two inequalities for $e_k = 1$ and $e_k = -1$ is $2 (|F| - n) C >= 0$. Because $C >= 1$, $|F| >= n$, so $|F| = n$.])
  #step(1, "4", [*Q.E.D.* With $|F| = n$, the two inequalities of $chevron.l 1 chevron.r 3$ are $Y - T >= 0$ and
    $T - Y >= 0$, so $Y = T$.])
]

#lemma("a covering problem as a classifier", [
  Take a covering problem for which the set of all features is sufficient. Let $M$ be the multiclass classifier with the
  predicted class $w$ and one rival class $j_k$ for each margin $k$. Let it have $z = 0$, the intercepts $b_w = 0$ and
  $b_(j_k) = -W_k$, two plausible bins for each feature with the instance in the bin "yes", $s_(w,i) = 0$,
  $s_(j_k,i)("yes") = -h_(k,i)$ and $s_(j_k,i)("no") = 0$. Then $w$ wins, and a set is sufficient for $w$ iff it is
  sufficient for the covering problem.
], lean: ("proofs/EBaMlProofs/LocalExplanations/Hardness.lean", "EBaMlProofs.LocalExplanations.Hardness.classifier", "EBaMlProofs.LocalExplanations.Hardness.classifier_sufficient_iff"))

#proof[
  The margin model of the rival $j_k$ has the intercept $W_k$ and the scores $h_(k,i)$ in the bin "yes" and $0$ in the bin
  "no". Its logit is $W_k + sum_i h_(k,i)$, which is positive because the set of all features is sufficient. So $w$ wins. By
  Lemma 14, a set $F$ is sufficient for this model iff $W_k + sum_(i in F) h_(k,i) > 0$. Lemma 11 gives the statement for
  all rivals.
]

#theorem("the partition problem in the sufficient reason", [
  Let the sum of the numbers be even, and let both signs occur. A sufficient set of at most $n$ features exists iff the
  numbers have a half. The same holds for the multiclass classifier of Lemma 28 for the problem of the reduction. With
  one margin of each sign, this classifier has three classes.
], lean: ("proofs/EBaMlProofs/LocalExplanations/FixedMargins.lean", "EBaMlProofs.LocalExplanations.Hardness.Partition.small_sufficient_iff", "EBaMlProofs.LocalExplanations.Hardness.Partition.all_sufficient", "EBaMlProofs.LocalExplanations.Hardness.Partition.classifier_small_sufficient_iff"))

#proof[
  *ASSUME:* numbers with the sum $2 T$. *PROVE:* a sufficient set of at most $n$ features exists iff a half exists.
  #step(1, "1", [Let $F$ be sufficient with $|F| <= n$. By Theorem 32, its numbers have the sum $T$. The features above $n$
    add zero, so the features of $F$ up to $n$ are a half.])
  #step(1, "2", [Let $G$ be a half. Add $n - |G|$ features above $n$ to $G$. The result has $n$ features, and its numbers have
    the sum $T$. By Theorem 32, it is sufficient.])
  #step(1, "3", [The set of all features has the worst case $1/2 + n C + e_k T$ for the margin $k$. This is positive,
    because $2 T = sum_i x_i <= n C$. So Lemma 28 applies.])
  #step(1, "4", [*Q.E.D.* The first statement is $chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$. The second one
    follows by $chevron.l 1 chevron.r 3$.])
]

#corollary("NP-completeness for a fixed number of margins", [
  Let $m >= 2$ be fixed. The question "does a sufficient set of at most $K$ features exist" is NP-complete for a covering
  problem with $m$ margins and rational numbers in binary notation. It is also NP-complete for a multiclass classifier
  with $m + 1$ classes.
], lean: ("proofs/EBaMlProofs/LocalExplanations/HardnessNP.lean", "EBaMlProofs.LocalExplanations.Hardness.fixed_covering_complete", "EBaMlProofs.LocalExplanations.Hardness.fixed_classifier_complete"))

#proof[
  The question is in NP, as in Corollary 3. Take one margin with the sign $1$ and $m - 1$ margins with the sign $-1$, and
  let $T$ be half of the sum of the numbers, also if the sum is odd. If the sum is odd, no half exists. The table also has
  no sufficient set of at most $n$ features. As in the proof of Theorem 32, such a set would have $n$ features and
  $|Y - T| < 1/2$, but $|Y - T| >= 1/2$ for an integer $Y$ (`Partition.small_sufficient_iff_hasHalf`). The table has $2 n m$ entries, and each entry has a number of
  digits that is linear in the size of the instance. So the reduction needs polynomial time
  (`partitionToCovering_polyTime`). By Theorem 33, it maps the partition problem @karp1972 to the question with $K = n$. The
  classifier follows as in Corollary 3.
]

*Why a fixed number of margins is easier than many.* The hardness of Corollary 11 comes from large numbers, and the
hardness of Corollary 3 does not. Theorem 35 (@sec-bounds) marks the difference with two algorithms for a fixed number of margins.

*Meaning for the code.* The code uses the same solvers for each number of margins above one. Corollary 11 says that no
sorting rule replaces them for three classes, unless P = NP. The test
`test_the_mip_decides_the_partition_problem_through_two_margins` runs the reduction on small instances, and compares
the answer of `MipCover` with a search for a half.

*Correspondence of symbols to the code* for this section.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$x_i$, $y_i$], [`numbers`, `[*numbers, *[0] * count]`], [`partition_problem` of the tests],
  [$W_k$], [`0.5 - (count * bound + sign * half)`], [`partition_problem` of the tests],
  [$h_(k,i)$], [`bound + sign * number`], [`partition_problem` of the tests],
  [a half], [`any(2 * sum(chosen) == sum(numbers) ...)`], [`has_half` of the tests],
)

= Algorithms with a bound <sec-bounds>

@sec-hardness excludes a fast algorithm with a ratio below $(1 - alpha) ln m$, unless P = NP. This section states what three
algorithms reach. The first one is the greedy of the code. The other two solve a problem with a fixed number of
margins, and the code does not use them.

*The setting.* Take a problem in the sense of @sec-covering with $m$ margins. Each feature has one alternative, and the
gains are not negative. Each margin $k$ has a _need_ $t_k > 0$. A set $G$ _meets the needs_ iff
$W_k + sum_(i in G) h_(k,i) >= t_k$ for each $k$. Such a set is sufficient. Let $d_k = t_k - W_k$ and
$c_k (F) = sum_(i in F) h_(k,i)$. What a set $F$ _lacks_ is
$ L(F) = sum_(k : d_k > 0) max(0, 1 - c_k (F) \/ d_k). $
The gain of coverage of a feature $i in.not F$ is $L(F) - L(F union {i})$. The search of the code starts with the empty
set. While the set is not sufficient, it adds a feature with the largest gain of coverage, and this gain is positive.

#theorem("the size of the greedy set", [
  #set enum(numbering: "(a)")
  Let the empty set not be sufficient. Let $G$ be a set of $g$ features that meets the needs. Then the search ends with a
  sufficient set, and the following hold.
  + Let $lambda > 0$ be such that each set that is not sufficient lacks at least $lambda$. Then each set $F$ that the search
    reaches has $|F| <= 1 + g ln(m \/ lambda)$.
  + The number $lambda$ of (a) can be the smallest $t_k \/ d_k$ over the margins with $W_k <= 0$. The result of the
    removal pass is a sufficient subset of $F$, so it has the same bound.
  + Let $t_k = epsilon l_k$ with $epsilon > 0$, $l_k > 0$ and $-W_k <= l_k$, as in the code. Then the result has at most
    $1 + g ln(m (1 + epsilon) \/ epsilon)$ features.
  + For the problem of the reduction from Set Cover with $m >= 1$ elements, let $t_k <= 1/2$ for each $k$. Then the result
    is a cover with at most $1 + ln m$ times the smallest number of sets.
], lean: ("proofs/EBaMlProofs/LocalExplanations/GreedyRatio.lean", "EBaMlProofs.LocalExplanations.Covering.Problem.reached_card_le", "EBaMlProofs.LocalExplanations.Covering.Problem.exists_reached_sufficient", "EBaMlProofs.LocalExplanations.Covering.Problem.greedy_ratio", "EBaMlProofs.LocalExplanations.Covering.Problem.greedy_ratio_scale", "EBaMlProofs.LocalExplanations.Hardness.SetCover.greedy_ratio_cover"))

#proof[
  *ASSUME:* the empty set is not sufficient, and $G$ meets the needs with $|G| = g$. *PROVE:* the end of the search and (a) to (d).
  #step(1, "1", [For each $F$, the gains of coverage of the features in $G without F$ have a sum of at least $L(F)$. For a
    margin $k$ that is not full, $sum_(i in G) h_(k,i) >= d_k$, so the features of $G without F$ add at least
    $d_k - c_k (F)$ to it. A cut of each gain at $d_k - c_k (F)$ keeps the sum at least this large.])
  #step(1, "2", [If $F$ is not sufficient, then $L(F) > 0$, because a set with $L(F) = 0$ meets the needs. So some feature
    of $G without F$ has a positive gain, and the search does not stop at $F$. The features are finite, so the search ends
    with a sufficient set.])
  #step(1, "3", [A pick $i$ has the largest gain, which is at least $L(F) \/ g$ by $chevron.l 1 chevron.r 1$. So
    $L(F union {i}) <= (1 - 1 \/ g) L(F)$.])
  #step(1, "4", [$L(emptyset) <= m$, so $L(F) <= m (1 - 1 \/ g)^(|F|) <= m e^(-|F| \/ g)$ for each set $F$ that the search
    reaches.])
  #step(1, "5", [(a) Let $F$ have a last pick, and let $F'$ be the set before it. $F'$ is not sufficient, so
    $lambda <= L(F') <= m e^(-(|F| - 1) \/ g)$. The logarithm gives the bound.])
  #step(1, "6", [(b) A set $F$ that is not sufficient has a margin with $W_k + c_k (F) <= 0$. Then $W_k <= 0$, and
    $L(F) >= 1 - c_k (F) \/ d_k >= (d_k + W_k) \/ d_k = t_k \/ d_k$. Theorem 4 gives the claim on the removal pass.])
  #step(1, "7", [(c) $t_k \/ d_k = epsilon l_k \/ (epsilon l_k - W_k) >= epsilon \/ (1 + epsilon)$, because $-W_k <= l_k$.])
  #step(1, "8", [*Q.E.D.* (d) Here $d_k = t_k + 1/2 <= 1$, so one set that holds the element $k$ fills the margin $k$. So $L(F)$ is
    the number of elements that $F$ does not cover, and $lambda = 1$. A smallest cover meets the needs, and it has $g >= 1$
    sets, so $1 + g ln m <= (1 + ln m) g$.])
]

*What the bound says about the code.* The gain of coverage is the one of `_coverage_gain`. The sizes $l_k$ are
`CoveringProblem.scales`, and $epsilon$ is `MARGIN_EPSILON` $= 10^(-6)$. The code breaks a tie by the lowest position, and
the theorem allows any rule. Three limits remain. The bound (c) is weak: for three margins it is about $1 + 15 g$. The bound
(a) depends on the problem and is often much smaller. The set $G$ must meet the needs, so the theorem does not compare the result
with a set whose smallest margin is positive but below $epsilon l_k$. And the theorem works over the real numbers, while the code
adds floating-point numbers. The lower bound of Lemma 17 says more about one result, because it comes from the problem itself. The
test `test_the_greedy_meets_the_proved_bound_of_its_size` compares the search of the code with (a) on small problems, and it
finds $g$ and $lambda$ by a search over every set.

*The linear program.* The _relaxation_ of a problem with needs is the set of the vectors $x$ with $0 <= x_i <= 1$ for each feature
and $W_k + sum_i h_(k,i) x_i >= t_k$ for each margin. A _vertex_ is an extreme point of this set. A problem with rational
numbers that have the common denominator $q$ takes $t_k = 1 \/ q$, and then each sufficient set meets the needs
(`meets_of_integers`).

#theorem("a fixed number of margins", [
  #set enum(numbering: "(a)")
  + Let some set meet the needs. Then a vertex $x$ with the smallest $sum_i x_i$ of the relaxation exists. At most $m$ of its
    values are not integers. For each such vertex, the features with $x_i > 0$ form a sufficient set, and it has at most
    $m - 1$ features more than each set that meets the needs.
  + Let the worst cases and the gains be integers, and let $n$ be the number of features. A dynamic program gives the size of a smallest
    sufficient set. Its table has one row for each number of features from $0$ to $n$, and a row has at most $(N + 1)^m$ entries,
    where $N$ is the largest $max(0, 1 - W_k)$. Each entry reads two entries of the row before.
], lean: ("proofs/EBaMlProofs/LocalExplanations/VertexRounding.lean and SmallNumbers.lean", "EBaMlProofs.LocalExplanations.Covering.Problem.card_fractional_le", "EBaMlProofs.LocalExplanations.Covering.Problem.support_card_le", "EBaMlProofs.LocalExplanations.Covering.Problem.exists_optimal_vertex", "EBaMlProofs.LocalExplanations.Covering.fewest_le_iff_sufficient", "EBaMlProofs.LocalExplanations.Covering.card_remaining", "EBaMlProofs.LocalExplanations.Covering.sub_mem_remaining"))

#proof[
  (a) The relaxation is compact and convex. So the linear function $sum_i x_i$ has its smallest value on it, and it takes this value
  at an extreme point.
  #step(1, "1", [Let more than $m$ values of a vertex $x$ be strictly between $0$ and $1$. Then a vector $y != 0$ on these
    features has $sum_i h_(k,i) y_i = 0$ for each of the $m$ margins. For a small $s > 0$, both $x + s y$ and $x - s y$ are in the
    relaxation, so $x$ is not an extreme point. This is a contradiction.])
  #step(1, "2", [Let $S$ be the set of the features with $x_i > 0$. The gains are not negative, so
    $W_k + sum_(i in S) h_(k,i) >= W_k + sum_i h_(k,i) x_i >= t_k > 0$, and $S$ is sufficient.])
  #step(1, "3", [Let $G$ meet the needs. The vector with the value $1$ on $G$ and $0$ elsewhere is in the relaxation, so
    $sum_i x_i <= |G|$. If each $x_i$ is an integer, then $|S| = sum_i x_i <= |G|$. If not, the values that are not integers have a
    positive sum, and at most $m$ features have them. So $|S| < sum_i x_i + m <= |G| + m$, and $|S| <= |G| + m - 1$.])
  (b) For integers, $F$ is sufficient iff $sum_(i in F) h_(k,i) >= 1 - W_k$ for each $k$. The entry of a list of features and a
  vector of needs is the fewest features of the list that meet the needs. It is $0$ if each need is $0$. If not, a smallest set skips the
  first feature, or it uses it and the needs fall by the gains of this feature, with a cut at $0$. So the entry is the smaller of two entries of the rest of
  the list. Each need stays between $0$ and $N$, which bounds the number of entries.
]

For a fixed number $m$, the table of (b) has a size that is polynomial in $n$ and $N$. This is the known algorithm for a knapsack with a fixed
number of dimensions @gurski2019. It needs exponential time in the number of digits of $N$, as Corollary 11 demands unless P = NP. By
(a), a classifier with three classes has a sufficient set with at most one feature more than a smallest one at a
vertex of a linear program. Corollary 4 excludes such a bound for a number of margins that grows, unless P = NP. Lean checks the
statements of the theorem. It does not check the running time of a solver for linear programs or of the dynamic program.

*Meaning for the code.* The code implements neither the dynamic program nor the rounding of the vertex, and it claims no bound
from Theorem 35.

= Limits <sec-limits>

The proof does not cover the following points.

- *Floating point.* The proof works over the real numbers, except the robust scores of @sec-float, the sort of
  @sec-sort, the threshold search of @sec-threshold, the gain table of @sec-gain-table, the alternatives of
  @sec-alternatives, the view of a margin of @sec-margin-view, the check of a cover of @sec-cover-check, the removal
  pass of @sec-cover-prune, the reduction of @sec-cover-reduce, the status and the bound of @sec-cover-bounds and the
  linear model of @sec-mip-encoding. Theorem 16 (b) needs finite keys. For a key that is infinite or a NaN, the proof states only (a). The other searches of the code
  use 64-bit floating point with no proof. A rounding error can change the order of two nearly equal values. The check
  of the set that a solver returns is certified, or the set has the status `FLOAT_NEAR_TIE`.
- *The bound of the cost.* Theorem 30 (d) needs an exact product $n c$. With costs that are not $1$, the bound of
  the code is the product rounded once, and it can be larger than the exact bound by one rounding. The cost of the
  plan itself is a sum in Python with no proof.
- *The hypotheses of the linear model.* Theorem 31 (c) assumes that each quotient is at most $2^(1000)$ in size. The
  range check of `ebaml.core.model_kernels` makes this hold, but Lean does not check
  the step. The bound of a row, $n (nu + u + eta \/ 2)$, is below `MARGIN_EPSILON` only for fewer than about $10^6$
  choices. Lean does not prove that a solver finds a set when one exists in the rounded model.
- *The removal pass with negative gains.* Theorem 28 (c) needs gains at least zero. For the counterfactual of a target
  class, a pick of the result of the greedy can be one that the set does not need.
- *The hypotheses of the check of a cover.* Theorem 27 (b) and Theorem 28 (c) assume that the largest size $L$ of the
  rounded run is at most $2^(1000)$. The wrapper rejects a worst case or a gain larger than $2^(900)$ in size, which keeps $L$ below
  $2^(1000)$ for fewer than $2^(90)$ picks, but Lean does not check this step.
- *The hypotheses of the threshold search.* Corollary 8 assumes that the largest size $L$ of the rounded run is at most
  $2^(1000)$. Lean does not derive it from the inputs. The wrapper rejects a score, a product $z d$ and an offset
  larger than $2^(900)$ in size. Each number of the run is then at most about $(4 n + 4) 2^(900)$ in size, so $L <=
  2^(1000)$ holds for fewer than about $2^(97)$ features. The values of $lambda$ and $phi$ that `kernels.py` computes satisfy the hypotheses of
  Lemma 25 and $lambda, phi <= 1$ by arithmetic on exact binary64 numbers, which Lean does not check either.
- *The rounded inputs of a margin.* The Python code rounds the offset of a margin to $o = "rd"(b - t)$ or $o =
  "rd"(b_w - b_j)$. Corollary 8 holds for the exact offset, because Theorem 18 (b) covers this rounding, but Lean
  does not check that the Python subtraction rounds to the nearest binary64 number. A multiclass classifier also
  passes the scores of a view as $"rd"(s_w - s_j)$ and the deviations as $"rd"(sigma_w + sigma_j)$. Theorem 26 bounds
  each of these roundings by one unit, but Corollaries 8 and 10 are about the model with the rounded scores and
  deviations. So a rounding error of the scores can move a margin that is nearly zero, and the rounded deviation can
  be smaller than the bound of Lemma 12 by the error $e$ of Theorem 26. For a classifier with one output and for a regressor, the scores are the scores of the
  graphs.
- *An input outside the proved range.* With `EBAML_UNPROVEN_INPUTS=warn`, the code runs the threshold search, the
  check of a cover and the removal pass on a finite number larger than $2^(900)$. No theorem covers such a run. The
  code reports its result with the status `INPUT_OUTSIDE_PROVED_RANGE`.
- *An answer that is not certified.* Corollary 8 says nothing about such an answer. The code reports it with the status
  `FLOAT_NEAR_TIE`. When the rounded run finds no answer and is not certified, the code reports no answer, although an
  exact answer can exist.
- *The translation of the Rust code.* @sec-float trusts Charon and the fork `michaeljancsy/aeneas` of Aeneas to
  translate the Rust code faithfully, rustc to compile it without a fused multiply-add or a change of the order of the
  operations, and PyO3 to pass the arrays. The Lean library of the fork is vendored in `proofs/vendor/aeneas`, and CI
  checks that its files are those of the fork at the commit in the appendix. The vendored parts of lean-ieee754 and
  of the fork are not reviewed by their authors as a release.
- *Ties of the lowest bin.* When two allowed bins reach the lowest robust score, the kernel returns the first
  (Definition 5). Theorems 2 and 3 allow any bin $beta_i$ at the minimum, and the value $d_i$ does not depend on the
  choice. Theorem 21 (a) proves that the bins of the kernel flip the prediction.
- *Completions.* `sample_completions` samples the unknown features from the training weights. The result is an estimate,
  so there is nothing exact to prove.
- *`new_output`.* The counterfactual reports the probability of the new class from the mean scores, with no
  deviation. It is a report and not an optimality claim.
- *The uncertainty model of each claim.* The two claims move different scores by $z$ deviations, and the module
  docstring names both models. For the sufficient reason, each score moves against the decision: the fixed and the
  unknown features both use $g$. For the counterfactual, only the changed features use $p$. The unchanged features keep
  their mean scores in $M$ (in `_counterfactual`). The proof covers these two models. A counterfactual that also moves
  the unchanged features needs a different definition of $M$, and a new proof of Theorem 2.
- *The tie at the threshold.* A change of a prediction above $tau$ that lands exactly on $tau$ gives the robust margin
  $0$, so the code does not count it as a flip, although the value is then "at most $tau$". This is the same
  convention as the logit $0$ of a classifier. Every change that the code finds does flip the decision (Lemma 8), and
  "fewest" counts the changes that cross $tau$ strictly. A point mass at $tau$ has no meaning in floating point.
- *The order of the greedy.* The proof allows any order in both passes of the greedy. It proves a set from which no feature
  can be removed (Theorem 4). About the size, it proves Corollary 6, the bound of Lemma 17, and Theorem 34 over the real numbers
  for one alternative in each group and gains that are not negative. The theorem compares the result only with sets that meet the
  needs of the code.
- *The published results.* The hardness of Corollaries 3, 4 and 11 trusts the results of Karp @karp1972 and Corollary 1.5 of
  @dinur2014. They are named premises of the Lean theorems (@sec-premises), and the paper proves none of them.
- *The upper bound.* The ratio $O(log m)$ of Kolliopoulos and Young @kolliopoulos2005 is a citation, and the code does not
  implement their algorithm. The code implements a greedy of the kind of Chvátal @chvatal1979, and Theorem 34 is its bound.
- *A fixed number of margins.* The hardness of approximation of Corollary 4 needs a number of margins that grows. Lean
  checks the statements of Theorem 35, and not the running times of the two algorithms.
- *The solvers.* A proved optimum rests on the certificate of HiGHS, SCIP or CP-SAT, which Lean does not check, and on
  their floating-point tolerances. A set whose smallest margin is positive but below $epsilon$ times the size of its
  numbers can be missed, so the status `minimality` can be wrong in that case (@sec-solvers). The lower bound depends on the
  tolerances of GLOP. Lean checks Lemmas 15 to 17 and Corollary 5 over the real numbers, for any number $L$ that
  bounds the linear program from below, but not that the number of GLOP is such a bound.
- *The statement `card_search_space`.* Theorem 12 keeps the bound $2^n$ of a search by size. No function of the code
  searches by size, so this part describes the oracle of the tests only.
- *The confidence of a decision with several margins.* Each margin moves by $z$ deviations against its own claim, as in
  @sec-model. The proof covers this definition, which is the code. EBMs store no covariance between the scores of two
  margins, and the proof does not need one.
- *Ties between classes.* Lemma 10 needs $S_w > S_j$ for every rival. When two classes have the same top score, the code
  takes the first class, and its margin against the other is $0$. The proof does not cover this case, and
  `points_towards` reads the direction of a contribution wrongly there. A tie of two floating-point scores has no
  meaning.
- *The class $j$ as target.* The Lean model of this paper covers the counterfactual "the predicted class is no longer
  $w$". The recourse paper models the counterfactual of a chosen class $j$ in Lean (`Recourse/Target.lean`): its valid
  plans are exactly the changes that make every margin of $j$ positive. Its problem is a `Recourse.Problem`, so the
  Lean statements of Lemmas 15 to 17 and Corollary 5 apply to it, and Theorem 8 of the recourse paper checks the
  reduction from Set Cover to it (`Recourse/TargetHardness.lean`). The code solves
  it as a problem of @sec-solvers with one alternative for each plausible bin (`_target_counterfactual`), so the search
  runs over every choice of bins. Lemmas 15 to 17 apply to it. Theorems 4 and 12 model one alternative for each feature
  with gains that are not negative, so they do not apply. Theorem 34 does not apply for the same reason. Lean
  proves that the question for a chosen class is NP-complete (`Recourse/TargetNP.lean`).
- *The probability of the new class.* `Counterfactual.new_output` of a multiclass classifier is the softmax probability
  from the mean scores after the change. It is a report and not an optimality claim, as for a binary classifier.
- *The correlation between classes.* Lemma 12 shows an upper bound for the deviation of a margin. The code uses the
  bound, so the claims are conservative, and the proof does not state how much.
- *Interaction terms.* With interaction terms the score is not a sum of one term per feature, and the greedy rule
  is not minimal. Take three features $a$, $b$ and $c$ with bins in ${0, 1}$, and the instance $(0, 0, 0)$. Let the
  score be $f = 1 - 0.6 a - 0.6 b + u(b, c)$, where $u(b, c) = -2$ for $(b, c) = (0, 1)$ and $u(b, c) = 0$
  otherwise. The main effects give the drops $0.6$, $0.6$ and $0$ for $a$, $b$ and $c$, and the margin is $1$. The
  greedy rule needs $0.6 + 0.6 > 1$, so it returns two features. The change of $c$ alone to $1$ gives
  $f = -1 < 0$ and flips the prediction. The code rejects such models (`read_features`).
- *The empirical link to the code.* The test `test_the_facts_match_the_oracle_of_the_paper` in
  `tests/unit/ebaml/local/test_facts.py` compares the code with an oracle on random small models of each kind. The
  oracle enumerates the changes and the completions by the definitions of @sec-model, with $z > 0$ and with bins
  outside $P_i$. The test checks the link between the code and this model on some inputs. It is not a proof.

= Computer check <sec-computer>

The Lean 4 library in `proofs/` states each lemma, theorem and corollary of @sec-abstract, @sec-application,
@sec-covering, @sec-regressor, @sec-multiclass and @sec-hardness and proves it with the Mathlib library @mathlib2020. The file
`EBaMlProofs/LocalExplanations/Greedy.lean` holds the abstract part, the file `EBaMlProofs/LocalExplanations/Model.lean`
holds the model and the two theorems, the file `EBaMlProofs/LocalExplanations/Covering.lean` holds the problem of several
margins, the file `EBaMlProofs/LocalExplanations/Regressor.lean` holds the shift and the answer "inside", and the file
`EBaMlProofs/LocalExplanations/Multiclass.lean` holds the models of the rivals, and the file
`EBaMlProofs/LocalExplanations/Hardness.lean` holds the reduction from Set Cover. The file
`EBaMlProofs/LocalExplanations/FixedMargins.lean` holds the reduction of @sec-fixed-margins. The files
`EfficientFunctions.lean` and `HardnessPremises.lean` in `EBaMlProofs/LocalExplanations/` hold Corollaries 3, 4 and 11
from premises for any class of efficient functions. The files `HardnessCodes.lean` and `HardnessNP.lean` in the same directory hold the
running times, the memberships in NP and the results with the published premises only, and the files of
`EBaMlProofs/PolynomialTime/` hold the machines of @sec-premises. The files `GreedyRatio.lean`, `VertexRounding.lean` and
`SmallNumbers.lean` hold the statements of @sec-bounds. The file
`EBaMlProofs/LocalExplanations/RobustScores.lean` holds the robust scores at $RR$ and at `Float`, and the file
`EBaMlProofs/Kernels/RobustScores.lean` holds the refinement of the Rust code of @sec-float, and the file
`EBaMlProofs/Kernels/StableSort.lean` holds the stable sort of @sec-sort. The files `ThresholdGap.lean`, `RoundedRun.lean`
to `RoundedCertified.lean`, `FloatLowest.lean`, `FloatValues.lean`, `FloatSearch.lean` and `ThresholdModel.lean` in
`EBaMlProofs/LocalExplanations/`, and `FeatureValues.lean`, `ThresholdSearch.lean` and `ThresholdCertified.lean` in
`EBaMlProofs/Kernels/`, hold the threshold search of @sec-threshold. The files
`EBaMlProofs/LocalExplanations/SeveralMargins.lean` and `EBaMlProofs/Kernels/SmallestMargin.lean` hold the choice of the
margin of @sec-margin-choice. The files `EBaMlKernels/GainTable.lean`, in `proofs/kernels/`, and
`EBaMlProofs/Kernels/GainTable.lean` hold the gain table of @sec-gain-table. The files `EBaMlKernels/Alternatives.lean`
and `EBaMlProofs/Kernels/Alternatives.lean` and `AlternativesError.lean` hold the alternatives of @sec-alternatives. The
files `EBaMlKernels/MarginView.lean` and `EBaMlProofs/Kernels/MarginView.lean` hold the view of a margin of
@sec-margin-view. The files `EBaMlKernels/CoverCheck.lean` and `EBaMlProofs/Kernels/CoverCheck.lean` and
`CoverCheckError.lean` hold the check of a cover of @sec-cover-check. The files `EBaMlKernels/CoverPrune.lean` and
`EBaMlProofs/Kernels/CoverPrune.lean` and `CoverPruneMinimal.lean` hold the removal pass of @sec-cover-prune. The files
`EBaMlKernels/CoverReduce.lean` and `EBaMlProofs/Kernels/CoverReduce.lean` and `CoverReduceKept.lean` hold the reduction
of @sec-cover-reduce. The files `EBaMlKernels/CoverBounds.lean` and `EBaMlProofs/Kernels/CoverBounds.lean` hold the
status and the bound of @sec-cover-bounds. The file
`EBaMlProofs/LocalExplanations/Axioms.lean` prints the
axioms of the main theorems. The proof has no `sorry`, no `admit` and no new `axiom`. The files
`EBaMlProofs/Recourse/Reduction.lean` and `EBaMlProofs/Recourse/Bounds.lean` hold the statements of @sec-solvers,
and `EBaMlProofs/Recourse/Axioms.lean` prints their axioms.

A continuous integration job runs `lake build` when the Lean files or the pins change. A reader can also run the check
by hand. @sec-appendix gives the exact commands,
the versions, the expected output and a table from each statement to its Lean name.

= References <sec-references>

#bibliography("references.yml", title: none, style: "ieee")

#pagebreak()

#set heading(numbering: "A.1")
#counter(heading).update(0)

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

The files in `proofs/EBaMlProofs/LocalExplanations/` and `proofs/EBaMlProofs/PolynomialTime/`, `proofs/lakefile.toml`, `proofs/lean-toolchain` and `proofs/lake-manifest.json`
are the same at the commit above and at the commit of this paper. The Lean files of Lemmas 15 to 17 and Corollary 5,
`proofs/EBaMlProofs/Recourse/Reduction.lean` and `Bounds.lean`, were checked at the same commit, and the recourse paper
prints their axioms. The Lean files of @sec-float are `proofs/kernels/EBaMlKernels/RobustScores.lean`,
`proofs/kernels/EBaMlKernels/StableSort.lean`, `proofs/EBaMlProofs/LocalExplanations/RobustScores.lean`,
`proofs/kernels/EBaMlKernels/ThresholdSearch.lean`, `proofs/kernels/EBaMlKernels/SmallestMargin.lean`,
`proofs/kernels/EBaMlKernels/GainTable.lean`, `proofs/EBaMlProofs/Kernels/GainTable.lean`,
`proofs/EBaMlProofs/Kernels/RobustScores.lean`,
`proofs/EBaMlProofs/Kernels/StableSort.lean`, the files of the threshold search and of the choice of the margin that @sec-computer names, and the
translation `proofs/EBaMlProofs/Kernels/Rust.lean`, and `proofs/EBaMlProofs/Kernels/Axioms.lean` prints the axioms of
the Rust statements. The Rust kernels are in `rust/kernels/src/lib.rs`. The functions of @sec-model are in
`src/ebaml/local/facts.py`, `fact_features.py`, `counterfactuals.py`, `sufficient_reasons.py`,
`completions.py` and `recourse.py`. Read the paper together with the version of those files at the commit of this paper.

*Commands from a clean clone.*

```sh
# install elan, then restart the shell
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
git clone https://github.com/johnny-godoy/EBaMl && cd EBaMl
git checkout 72b96e8fd2317740af9e99f334e3e4030d6ae40a
cd proofs
lake exe cache get        # download the compiled Mathlib
lake build                # check every proof
typst compile --root papers papers/local-explanations/paper.typ
```

If `lake exe cache get` cannot reach its server, `lake build` compiles the imported part of Mathlib from source.
This takes tens of minutes, and the result is the same.

*Expected output of `lake build`.* The build ends with `Build completed successfully` and no line that starts
with `error`. The file `Axioms.lean` prints these lines, in this order:

```text
info: EBaMlProofs/LocalExplanations/Axioms.lean:19:0: 'EBaMlProofs.LocalExplanations.Greedy.threshold_minimal' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:20:0: 'EBaMlProofs.LocalExplanations.Model.min_change' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:21:0: 'EBaMlProofs.LocalExplanations.Model.min_change_none' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:22:0: 'EBaMlProofs.LocalExplanations.Model.chosen_bin_differs' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:23:0: 'EBaMlProofs.LocalExplanations.Model.min_sufficient_reason' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:24:0: 'EBaMlProofs.LocalExplanations.Model.min_sufficient_reason_none' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:25:0: 'EBaMlProofs.LocalExplanations.Model.shift_eps' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:26:0: 'EBaMlProofs.LocalExplanations.Model.shift_margin_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:27:0: 'EBaMlProofs.LocalExplanations.Model.shift_robustMargin_neg_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:28:0: 'EBaMlProofs.LocalExplanations.Model.canFlipInside_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:29:0: 'EBaMlProofs.LocalExplanations.Model.min_change_inside' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:30:0: 'EBaMlProofs.LocalExplanations.Model.min_change_inside_none' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:31:0: 'EBaMlProofs.LocalExplanations.problemOfModels_sufficient' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:32:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.sufficient_mono' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:33:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.prune_minimal' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:34:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.exact_minimum' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:35:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.card_search_space' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:36:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.minimum_of_card_le_one' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:37:0: 'EBaMlProofs.LocalExplanations.Multiclass.logit_marginModel' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:38:0: 'EBaMlProofs.LocalExplanations.Multiclass.winner_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:39:0: 'EBaMlProofs.LocalExplanations.Multiclass.marginModel_eps' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:40:0: 'EBaMlProofs.LocalExplanations.Multiclass.canFlipClass_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:41:0: 'EBaMlProofs.LocalExplanations.Multiclass.min_change_class' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:42:0: 'EBaMlProofs.LocalExplanations.Multiclass.min_change_class_none' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:43:0: 'EBaMlProofs.LocalExplanations.Multiclass.sufficient_class_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:44:0: 'EBaMlProofs.LocalExplanations.sd_sum_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:45:0: 'EBaMlProofs.LocalExplanations.Hardness.SetCover.half_lt_sum_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:46:0: 'EBaMlProofs.LocalExplanations.Hardness.SetCover.sufficient_iff_cover' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:47:0: 'EBaMlProofs.LocalExplanations.Hardness.SetCover.min_size_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:48:0: 'EBaMlProofs.LocalExplanations.Hardness.sufficient_of_shape' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:49:0: 'EBaMlProofs.LocalExplanations.Hardness.sufficient_reason_iff_cover' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:50:0: 'EBaMlProofs.LocalExplanations.Hardness.SetCover.isOptimum_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:51:0: 'EBaMlProofs.LocalExplanations.Hardness.SetCover.isApprox_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:52:0: 'EBaMlProofs.LocalExplanations.Hardness.multiclass_isOptimum_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:53:0: 'EBaMlProofs.LocalExplanations.Hardness.multiclass_isApprox_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:54:0: 'EBaMlProofs.LocalExplanations.Model.canFlipOn_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:55:0: 'EBaMlProofs.LocalExplanations.Model.min_changeOn' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:56:0: 'EBaMlProofs.LocalExplanations.Model.min_changeOn_none' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:57:0: 'EBaMlProofs.LocalExplanations.Model.chosen_bin_differsOn' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:58:0: 'EBaMlProofs.LocalExplanations.Model.dropOn_mono' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:59:0: 'EBaMlProofs.LocalExplanations.Model.canFlipOn_mono' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:60:0: 'EBaMlProofs.LocalExplanations.Model.dropOn_P' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:61:0: 'EBaMlProofs.LocalExplanations.Model.canFlipOn_P' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:62:0: 'EBaMlProofs.LocalExplanations.Model.isLowest_beta' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:63:0: 'EBaMlProofs.LocalExplanations.Model.canFlip_of_canFlipOn' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:64:0: 'EBaMlProofs.LocalExplanations.Model.canFlipInsideOn_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:65:0: 'EBaMlProofs.LocalExplanations.Model.min_change_insideOn' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:66:0: 'EBaMlProofs.LocalExplanations.Model.min_change_insideOn_none' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:67:0: 'EBaMlProofs.LocalExplanations.Model.canFlipInsideOn_P' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:68:0: 'EBaMlProofs.LocalExplanations.Multiclass.canFlipClassOn_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:69:0: 'EBaMlProofs.LocalExplanations.Multiclass.min_change_classOn' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:70:0: 'EBaMlProofs.LocalExplanations.Multiclass.min_change_classOn_none' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:71:0: 'EBaMlProofs.LocalExplanations.Multiclass.canFlipClassOn_P' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:72:0: 'FP.Native.float_add_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:73:0: 'FP.Native.float_mul_equiv' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:74:0: 'EBaMlProofs.GraphSimplification.FloatOrder.abs_lt_overflow_of_representable' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:75:0: 'EBaMlProofs.LocalExplanations.RobustScores.robustScore_real_g' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:76:0: 'EBaMlProofs.LocalExplanations.RobustScores.robustScore_real_p' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:77:0: 'EBaMlProofs.LocalExplanations.RobustScores.robustScore_float_value' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:78:0: 'EBaMlProofs.LocalExplanations.RobustScores.robustScore_float_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:79:0: 'EBaMlProofs.LocalExplanations.RobustScores.robustScore_float_mixed_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:80:0: 'EBaMlProofs.LocalExplanations.Hardness.classifier_sufficient_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:81:0: 'EBaMlProofs.LocalExplanations.Hardness.Partition.sufficient_iff_half' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:82:0: 'EBaMlProofs.LocalExplanations.Hardness.Partition.small_sufficient_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:83:0: 'EBaMlProofs.LocalExplanations.Hardness.Partition.all_sufficient' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:84:0: 'EBaMlProofs.LocalExplanations.Hardness.Partition.classifier_small_sufficient_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:85:0: 'EBaMlProofs.LocalExplanations.Hardness.exists_isOptimum' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:86:0: 'EBaMlProofs.LocalExplanations.Hardness.not_isApprox_of_ratio_lt_one' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:87:0: 'EBaMlProofs.LocalExplanations.Hardness.EfficientFunctions.Hard.of_reduces' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:88:0: 'EBaMlProofs.LocalExplanations.Hardness.EfficientFunctions.Hard.decides' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:89:0: 'EBaMlProofs.LocalExplanations.Hardness.EfficientFunctions.approximable_of_map' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:90:0: 'EBaMlProofs.LocalExplanations.Hardness.coverTable_problem' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:91:0: 'EBaMlProofs.LocalExplanations.Hardness.classifier_reason_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:92:0: 'EBaMlProofs.LocalExplanations.Hardness.Partition.small_sufficient_iff_hasHalf' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:93:0: 'EBaMlProofs.LocalExplanations.Hardness.partitionTable_small_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:94:0: 'EBaMlProofs.LocalExplanations.Hardness.covering_hard' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:95:0: 'EBaMlProofs.LocalExplanations.Hardness.classifier_hard' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:96:0: 'EBaMlProofs.LocalExplanations.Hardness.fixed_covering_hard' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:97:0: 'EBaMlProofs.LocalExplanations.Hardness.fixed_classifier_hard' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:98:0: 'EBaMlProofs.LocalExplanations.Hardness.covering_approximation' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:99:0: 'EBaMlProofs.LocalExplanations.Hardness.classifier_approximation' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:100:0: 'EBaMlProofs.LocalExplanations.Hardness.covering_hard_to_approximate' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:101:0: 'EBaMlProofs.LocalExplanations.Hardness.classifier_hard_to_approximate' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:102:0: 'EBaMlProofs.LocalExplanations.Hardness.covering_complete' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:103:0: 'EBaMlProofs.LocalExplanations.Hardness.classifier_complete' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:104:0: 'EBaMlProofs.LocalExplanations.Hardness.fixed_covering_complete' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:105:0: 'EBaMlProofs.LocalExplanations.Hardness.fixed_classifier_complete' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:106:0: 'EBaMlProofs.LocalExplanations.Hardness.covering_ratio' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:107:0: 'EBaMlProofs.LocalExplanations.Hardness.classifier_ratio' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:108:0: 'EBaMlProofs.LocalExplanations.Hardness.elements_le_length' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:109:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.card_fractional_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:110:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.support_card_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:111:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.exists_optimal_vertex' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:112:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.meets_of_integers' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:113:0: 'EBaMlProofs.LocalExplanations.Covering.fewest_le_iff_sufficient' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:114:0: 'EBaMlProofs.LocalExplanations.Covering.sub_mem_remaining' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:115:0: 'EBaMlProofs.LocalExplanations.Covering.card_remaining' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:116:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.rise_antitone' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:117:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.exists_reached_sufficient' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:118:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.reached_card_le' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:119:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.greedy_ratio' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:120:0: 'EBaMlProofs.LocalExplanations.Covering.Problem.greedy_ratio_scale' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/LocalExplanations/Axioms.lean:121:0: 'EBaMlProofs.LocalExplanations.Hardness.SetCover.greedy_ratio_cover' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The file `Kernels/Axioms.lean` prints these lines for the Rust statements of @sec-float to @sec-mip-encoding, after
two lines for the graph simplification paper:

```text
info: EBaMlProofs/Kernels/Axioms.lean:29:0: 'EBaMlProofs.Kernels.RobustScores.robust_scores_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:30:0: 'EBaMlProofs.Kernels.RobustScores.rust_robust_scores_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:31:0: 'EBaMlProofs.Kernels.StableSort.sort_descending_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:32:0: 'EBaMlProofs.Kernels.StableSort.sort_descending_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:33:0: 'EBaMlProofs.Kernels.FeatureValues.feature_values_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:34:0: 'EBaMlProofs.Kernels.ThresholdSearch.threshold_search_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:35:0: 'EBaMlProofs.Kernels.ThresholdCertified.rust_change' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:36:0: 'EBaMlProofs.Kernels.ThresholdCertified.rust_no_change' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:37:0: 'EBaMlProofs.Kernels.ThresholdCertified.rust_sufficient' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:38:0: 'EBaMlProofs.Kernels.ThresholdCertified.rust_no_sufficient' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:39:0: 'EBaMlProofs.Kernels.ThresholdCertified.rust_minimum' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:40:0: 'EBaMlProofs.LocalExplanations.SeveralMargins.smallest_inside' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:41:0: 'EBaMlProofs.LocalExplanations.SeveralMargins.smallest_class' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:42:0: 'EBaMlProofs.Kernels.SmallestMargin.smallest_margin_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:43:0: 'EBaMlProofs.Kernels.GainTable.gain_table_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:44:0: 'EBaMlProofs.Kernels.GainTable.rust_gain_table_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:45:0: 'EBaMlProofs.Kernels.Alternatives.alternative_gains_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:46:0: 'EBaMlProofs.Kernels.AlternativesError.table_match' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:47:0: 'EBaMlProofs.Kernels.AlternativesError.rust_alternatives_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:48:0: 'EBaMlProofs.Kernels.MarginView.margin_view_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:49:0: 'EBaMlProofs.Kernels.MarginView.margin_view_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:50:0: 'EBaMlProofs.Kernels.MarginView.rust_margin_view_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:51:0: 'EBaMlProofs.Kernels.CoverCheck.cover_check_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:52:0: 'EBaMlProofs.Kernels.CoverCheckError.rounded_certified' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:53:0: 'EBaMlProofs.Kernels.CoverCheckError.rust_cover_check_certified' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:54:0: 'EBaMlProofs.Kernels.CoverPrune.prune_cover_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:55:0: 'EBaMlProofs.Kernels.CoverPruneMinimal.rounded_sufficient_mono' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:56:0: 'EBaMlProofs.Kernels.CoverPruneMinimal.round_mono' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:57:0: 'EBaMlProofs.Kernels.CoverPruneMinimal.rust_prune_cover_minimal' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:58:0: 'EBaMlProofs.Kernels.CoverReduce.reduce_cover_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:59:0: 'EBaMlProofs.Kernels.CoverReduceKept.reduceCover_eq_kept' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:60:0: 'EBaMlProofs.Kernels.CoverReduceKept.rust_reduce_cover_kept' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:61:0: 'EBaMlProofs.Kernels.CoverBounds.cover_status_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:62:0: 'EBaMlProofs.Kernels.CoverBounds.smallest_of_status' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:63:0: 'EBaMlProofs.Kernels.CoverBounds.cost_bound_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:64:0: 'EBaMlProofs.Kernels.CoverBounds.rust_cost_bound_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:65:0: 'EBaMlProofs.Kernels.CoverBounds.rust_cost_bound_exact' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:66:0: 'EBaMlProofs.Kernels.CoverBounds.rust_cost_bound_one' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:67:0: 'EBaMlProofs.Kernels.MipEncoding.scaled_rows_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:68:0: 'EBaMlProofs.Kernels.MipEncoding.scaled_needs_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:69:0: 'EBaMlProofs.Kernels.MipEncoding.picked_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:70:0: 'EBaMlProofs.Kernels.MipEncodingError.scaled_margin_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:71:0: 'EBaMlProofs.Kernels.MipEncodingError.row_close' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:72:0: 'EBaMlProofs.Kernels.MipEncodingError.coefficient_error' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:73:0: 'EBaMlProofs.Kernels.MipEncodingError.rust_scaled_rows_value' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:74:0: 'EBaMlProofs.Kernels.MipEncodingError.rust_scaled_needs_value' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:75:0: 'EBaMlProofs.Kernels.MipEncodingError.rust_picked_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The build may print warnings that Mathlib modules are "designed for use with the module system". These warnings
are expected, and they do not affect the result. The output of each `#print axioms` shows only `propext`, `Classical.choice` and `Quot.sound`. The line breaks of long lines may differ. The word `sorryAx`
must not appear. To search for it, run `lake build 2>&1 | grep -c sorry`. The expected result is `0`.

The last command writes `papers/local-explanations/paper.pdf` and prints nothing.

*Statements and Lean names.* The directory is `proofs/EBaMlProofs/LocalExplanations/`. In the table, each prefix
stands for a Lean namespace:

- `Greedy.` stands for `EBaMlProofs.LocalExplanations.Greedy.`
- `Model.` stands for `EBaMlProofs.LocalExplanations.Model.`
- `Covering.` stands for `EBaMlProofs.LocalExplanations.Covering.Problem.`
- `MC.` stands for `EBaMlProofs.LocalExplanations.Multiclass.`
- `LE.` stands for `EBaMlProofs.LocalExplanations.`
- `HD.` stands for `EBaMlProofs.LocalExplanations.Hardness.`
- `PT.` stands for `EBaMlProofs.PolynomialTime.`, in `proofs/EBaMlProofs/PolynomialTime/`
- `RP.` stands for `EBaMlProofs.Recourse.Problem.`, in `proofs/EBaMlProofs/Recourse/`
- `RS.` stands for `EBaMlProofs.LocalExplanations.RobustScores.`
- `KRS.` stands for `EBaMlProofs.Kernels.RobustScores.`, in `proofs/EBaMlProofs/Kernels/`
- `EK.` stands for `EBaMlKernels.RobustScores.`, in `proofs/kernels/EBaMlKernels/`
- `ESS.` stands for `EBaMlKernels.StableSort.`, in `proofs/kernels/EBaMlKernels/`
- `KSS.` stands for `EBaMlProofs.Kernels.StableSort.`, in `proofs/EBaMlProofs/Kernels/`
- `FO.` stands for `EBaMlProofs.GraphSimplification.FloatOrder.`
- `ETS.` stands for `EBaMlKernels.ThresholdSearch.`, in `proofs/kernels/EBaMlKernels/`
- `KFV.` stands for `EBaMlProofs.Kernels.FeatureValues.`, in `proofs/EBaMlProofs/Kernels/`
- `KTS.` stands for `EBaMlProofs.Kernels.ThresholdSearch.`, in `proofs/EBaMlProofs/Kernels/`
- `KTC.` stands for `EBaMlProofs.Kernels.ThresholdCertified.`, in `proofs/EBaMlProofs/Kernels/`
- `KSM.` stands for `EBaMlProofs.Kernels.SmallestMargin.`, in `proofs/EBaMlProofs/Kernels/`
- `ESM.` stands for `EBaMlKernels.SmallestMargin.`, in `proofs/kernels/EBaMlKernels/`
- `KGT.` stands for `EBaMlProofs.Kernels.GainTable.`, in `proofs/EBaMlProofs/Kernels/`
- `EGT.` stands for `EBaMlKernels.GainTable.`, in `proofs/kernels/EBaMlKernels/`
- `KAL.` stands for `EBaMlProofs.Kernels.Alternatives.`, in `proofs/EBaMlProofs/Kernels/`
- `EAL.` stands for `EBaMlKernels.Alternatives.`, in `proofs/kernels/EBaMlKernels/`
- `KAE.` stands for `EBaMlProofs.Kernels.AlternativesError.`, in `proofs/EBaMlProofs/Kernels/`
- `EMV.` stands for `EBaMlKernels.MarginView.`, in `proofs/kernels/EBaMlKernels/`
- `KMV.` stands for `EBaMlProofs.Kernels.MarginView.`, in `proofs/EBaMlProofs/Kernels/`
- `ECC.` stands for `EBaMlKernels.CoverCheck.`, in `proofs/kernels/EBaMlKernels/`
- `KCC.` stands for `EBaMlProofs.Kernels.CoverCheck.`, in `proofs/EBaMlProofs/Kernels/`
- `KCE.` stands for `EBaMlProofs.Kernels.CoverCheckError.`, in `proofs/EBaMlProofs/Kernels/`
- `ECP.` stands for `EBaMlKernels.CoverPrune.`, in `proofs/kernels/EBaMlKernels/`
- `KCP.` stands for `EBaMlProofs.Kernels.CoverPrune.`, in `proofs/EBaMlProofs/Kernels/`
- `KCM.` stands for `EBaMlProofs.Kernels.CoverPruneMinimal.`, in `proofs/EBaMlProofs/Kernels/`
- `ECR.` stands for `EBaMlKernels.CoverReduce.`, in `proofs/kernels/EBaMlKernels/`
- `KCR.` stands for `EBaMlProofs.Kernels.CoverReduce.`, in `proofs/EBaMlProofs/Kernels/`
- `KCK.` stands for `EBaMlProofs.Kernels.CoverReduceKept.`, in `proofs/EBaMlProofs/Kernels/`
- `ECB.` stands for `EBaMlKernels.CoverBounds.`, in `proofs/kernels/EBaMlKernels/`
- `KCB.` stands for `EBaMlProofs.Kernels.CoverBounds.`, in `proofs/EBaMlProofs/Kernels/`
- `EME.` stands for `EBaMlKernels.MipEncoding.`, in `proofs/kernels/EBaMlKernels/`
- `KME.` stands for `EBaMlProofs.Kernels.MipEncoding.`, in `proofs/EBaMlProofs/Kernels/`
- `KMX.` stands for `EBaMlProofs.Kernels.MipEncodingError.`, in `proofs/EBaMlProofs/Kernels/`

#table(
  columns: (8em, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  table.header([*Statement*], [*Lean name*], [*File*]),
  [Definition 1 (top set)], [`Greedy.IsTopSet`], [`Greedy.lean`],
  [Lemma 1 (top-set bound)], [`Greedy.topSet_sum_le`], [`Greedy.lean`],
  [Lemma 2 (prefixes)], [`Greedy.isTopSet_prefixSet`, `Greedy.card_prefixSet`, `Greedy.sum_prefixSet`], [`Greedy.lean`],
  [Theorem 1 (greedy threshold)], [`Greedy.threshold_minimal`], [`Greedy.lean`],
  [Corollary 1 (no answer)], [`Greedy.no_answer`], [`Greedy.lean`],
  [Corollary 2 (positive values)], [`Greedy.pos_of_threshold`], [`Greedy.lean`],
  [Lemma 3 (margin)], [`Model.margin_nonneg`], [`Model.lean`],
  [Lemma 4 (best change)], [`Model.robustMargin_eq`, `Model.robustMargin_ge`, `Model.robustMargin_beta`,
    `Model.canFlip_iff`], [`Model.lean`],
  [Lemma 5 (gain)], [`Model.worst_eq`, `Model.sufficient_iff`], [`Model.lean`],
  [Theorem 2 (a, b)], [`Model.min_change`], [`Model.lean`],
  [Theorem 2 (c)], [`Model.chosen_bin_differs`], [`Model.lean`],
  [Theorem 2 (d)], [`Model.min_change_none`], [`Model.lean`],
  [Theorem 3 (a, b)], [`Model.min_sufficient_reason`], [`Model.lean`],
  [Theorem 3 (c)], [`Model.min_sufficient_reason_none`], [`Model.lean`],
  [Lemma 6 (monotone)], [`Covering.sufficient_mono`], [`Covering.lean`],
  [Theorem 4 (removal pass)], [`Covering.prune_minimal`, `Covering.prune_invariant`], [`Covering.lean`],
  [Lemma 7 (shift)], [`Model.shift_logit`, `Model.shift_eps`, `Model.shift_margin_eq`], [`Regressor.lean`],
  [Lemma 8 (crossing)], [`Model.shift_robustMargin_neg_iff`], [`Regressor.lean`],
  [Theorem 5 (a)], [`Model.inside_eps`], [`Regressor.lean`],
  [Theorem 5 (b)], [`Model.canFlipInside_iff`], [`Regressor.lean`],
  [Theorem 5 (c)], [`Model.min_change_inside`], [`Regressor.lean`],
  [Theorem 5 (d)], [`Model.min_change_inside_none`], [`Regressor.lean`],
  [Lemma 9 (several margins)], [`LE.problemOfModels_sufficient`], [`Regressor.lean`],
  [Lemma 10 (the winner)], [`MC.logit_marginModel`, `MC.winner_iff`, `MC.marginModel_eps`], [`Multiclass.lean`],
  [Theorem 6 (a)], [`MC.canFlipClass_iff`], [`Multiclass.lean`],
  [Theorem 6 (b)], [`MC.min_change_class`], [`Multiclass.lean`],
  [Theorem 6 (c)], [`MC.min_change_class_none`], [`Multiclass.lean`],
  [Lemma 11 (several rivals)], [`MC.sufficient_class_iff`], [`Multiclass.lean`],
  [Lemma 12 (deviation)], [`LE.sd_sum_bound`], [`Multiclass.lean`],
  [Lemma 13 (counting the gains)], [`HD.SetCover.half_lt_sum_iff`], [`Hardness.lean`],
  [Theorem 7 (the reduction)], [`HD.SetCover.sufficient_iff_cover`, `HD.SetCover.min_size_iff`], [`Hardness.lean`],
  [Corollary 3 (NP-hardness from premises)], [`HD.covering_hard`, `HD.classifier_hard`, `HD.coverTable_problem`,
    `HD.classifier_reason_iff`, `HD.EfficientFunctions.Hard.of_reduces`, `HD.EfficientFunctions.Hard.decides`],
    [`HardnessPremises.lean` \ `EfficientFunctions.lean`],
  [Corollary 3], [`HD.covering_complete`, `HD.classifier_complete`, `HD.covering_mem_NP`, `HD.classifier_mem_NP`],
    [`HardnessNP.lean`],
  [Corollary 3 (running times)], [`HD.coverToCovering_polyTime`, `HD.coveringToClassifier_polyTime`], [`HardnessCodes.lean`],
  [Lemma 14 (the shape)], [`HD.sufficient_of_shape`], [`Hardness.lean`],
  [Theorem 8 (multiclass)], [`HD.multiclass`, `HD.sufficient_reason_iff_cover`], [`Hardness.lean`],
  [Theorem 9 (approximation ratio)], [`HD.SetCover.isOptimum_iff`, `HD.SetCover.isApprox_iff`, `HD.multiclass_isOptimum_iff`, `HD.multiclass_isApprox_iff`], [`Hardness.lean`],
  [Corollary 4 (same hardness, from premises)], [`HD.covering_approximation`, `HD.classifier_approximation`,
    `HD.covering_hard_to_approximate`, `HD.classifier_hard_to_approximate`, `HD.exists_isOptimum`,
    `HD.EfficientFunctions.approximable_of_map`, `HD.not_isApprox_of_ratio_lt_one`],
    [`HardnessPremises.lean` \ `EfficientFunctions.lean`],
  [Corollary 4], [`HD.covering_ratio`, `HD.classifier_ratio`, `HD.hard_to_approximate_of_le`, `HD.logRatio_mono`,
    `HD.elements_le_length`], [`HardnessNP.lean`],
  [Lemma 15 (no positive gain)], [`RP.valid_erase`], [`Recourse/Reduction.lean`],
  [Lemma 16 (a dominated alternative)], [`RP.valid_swap`], [`Recourse/Reduction.lean`],
  [Corollary 5 (the reduction of the code)], [`RP.exists_kept`, `RP.exists_kept_plan`, `RP.exists_plan_iff_kept`, `RP.smallest_plan_iff_kept`], [`Recourse/Reduction.lean`],
  [Lemma 17 (the lower bound of the LP)], [`RP.lp_lower_bound`, `RP.no_plan_of_relaxation_infeasible`], [`Recourse/Bounds.lean`],
  [Definition 2 (allowed bins)], [`Model.bins`, `Model.dropOn`, `Model.IsLowest`, `Model.AdmissibleOn`,
    `Model.CanFlipOn`, `Model.exists_isLowest`], [`Model.lean`],
  [Lemma 18 (best change over allowed bins)], [`Model.robustMargin_geOn`, `Model.robustMargin_lowest`,
    `Model.canFlipOn_iff`], [`Model.lean`],
  [Theorem 10 (a, b)], [`Model.min_changeOn`], [`Model.lean`],
  [Theorem 10 (c)], [`Model.chosen_bin_differsOn`], [`Model.lean`],
  [Theorem 10 (d)], [`Model.min_changeOn_none`], [`Model.lean`],
  [Theorem 11 (the case $A = P$)], [`Model.bins_P`, `Model.amin_P`, `Model.dropOn_P`, `Model.isLowest_beta`,
    `Model.admissibleOn_P`, `Model.canFlipOn_P`], [`Model.lean`],
  [Theorem 11 for Theorem 5], [`Model.canFlipInsideOn_iff`, `Model.min_change_insideOn`,
    `Model.min_change_insideOn_none`, `Model.canFlipInsideOn_P`], [`Regressor.lean`],
  [Theorem 11 for Theorem 6], [`MC.canFlipClassOn_iff`, `MC.min_change_classOn`, `MC.min_change_classOn_none`,
    `MC.canFlipClassOn_P`], [`Multiclass.lean`],
  [Lemma 19 (fewer allowed bins)], [`Model.dropOn_mono`, `Model.canFlipOn_mono`, `Model.canFlip_of_canFlipOn`],
    [`Model.lean`],
  [Theorem 12 (exact search)], [`Covering.exact_minimum`, `Covering.card_search_space`], [`Covering.lean`],
  [Corollary 6 (at most one feature)], [`Covering.minimum_of_card_le_one`], [`Covering.lean`],
  [Definition 3 (the robust score)], [`EK.robustScore`, `EK.robustScores`], [`RobustScores.lean`],
  [Lemma 20 (the scores at R)], [`RS.robustScore_real_g`, `RS.robustScore_real_p`, `RS.eps_cases`],
    [`RobustScores.lean`],
  [Lemma 21 (finite values)], [`FO.abs_lt_overflow_of_representable`, `FO.representable_of_floatValue`],
    [`FloatOrder.lean`],
  [Theorem 13 (the value at Float)], [`RS.sign_mul_value`, `RS.robustScore_float_value`], [`RobustScores.lean`],
  [Theorem 14 (the error bound)], [`RS.robustScore_float_error`, `RS.robustScore_float_mixed_error`],
    [`RobustScores.lean`],
  [Theorem 15 (the Rust code)], [`KRS.robust_score_spec`, `KRS.robust_scores_loop_spec`, `KRS.robust_scores_spec`,
    `KRS.robust_scores_eq`], [`Kernels/RobustScores.lean`],
  [Corollary 7 (the error bound of the Rust code)], [`KRS.rust_robust_scores_error`], [`Kernels/RobustScores.lean`],
  [Definition 4 (the sort)], [`ESS.sortDescending`], [`StableSort.lean`],
  [Lemma 22 (the tie break)], [`KSS.indexedLE` and its instances, `KSS.insertionSort_valueLE_eq`,
    `KSS.mergeSort_valueLE_eq`], [`Kernels/StableSort.lean`],
  [Theorem 16 (a)], [`KSS.ordered_insert_loop_spec`, `KSS.ordered_insert_spec`, `KSS.sort_descending_loop_spec`,
    `KSS.sort_descending_spec`], [`Kernels/StableSort.lean`],
  [Theorem 16 (b)], [`KSS.insertionSort_congr`, `KSS.insertionSort_keyLE_eq`, `KSS.sort_descending_eq`],
    [`Kernels/StableSort.lean`],
  [Definition 5 (the threshold search)], [`ETS.lowestBin`, `ETS.featureValues`, `ETS.sortByValue`, `ETS.prefixSums`,
    `ETS.firstPassing`, `ETS.clearOfThreshold`, `ETS.thresholdSearch`], [`ThresholdSearch.lean`],
  [Theorem 17 (the Rust search)], [`KFV.lowest_bin_loop_spec`, `KFV.feature_values_loop_spec`,
    `KFV.feature_values_spec`, `KTS.prefix_sums_loop_spec`, `KTS.first_passing_loop_spec`,
    `KTS.clear_of_threshold_loop_spec`, `KTS.insertionSort_eq_sortByValue`, `KTS.threshold_search_spec`],
    [`Kernels/FeatureValues.lean` \ `Kernels/ThresholdSearch.lean`],
  [Definition 6 (the rounded numbers)], [`LE.RoundedRun.Rounded`, `LE.RoundedRun.Agrees`, `LE.RoundedRun.errorUnit`],
    [`RoundedRun.lean`],
  [Lemma 23 (one step)], [`LE.RoundedRun.agrees_add`, `LE.RoundedRun.agrees_sub`, `LE.RoundedRun.agrees_mul`,
    `LE.RoundedRun.agrees_le`, `LE.RoundedRun.round_error_of_le`], [`RoundedRun.lean`],
  [Lemma 24 (approximate values)], [`LE.ThresholdGap.gap_threshold_minimal`, `LE.ThresholdGap.gap_no_answer`],
    [`ThresholdGap.lean`],
  [Theorem 18 (a)], [`LE.RoundedSearch.Inputs.Covers`, `LE.RoundedSearch.Inputs.covers_largest`,
    `LE.RoundedErrors.robust_error`, `LE.RoundedErrors.lowest_error`,
    `LE.RoundedSearch.Inputs.value_error`], [`RoundedErrors.lean` \ `RoundedSearch.lean`],
  [Theorem 18 (b)], [`LE.RoundedValues.sum_error`, `LE.RoundedSearch.Inputs.base_error`,
    `LE.RoundedSearch.Inputs.threshold_error`,
    `LE.RoundedSearch.Inputs.offset_close_of_round`],
    [`RoundedValues.lean` \ `RoundedSearch.lean`],
  [Lemma 25 (the tolerance)], [`LE.RoundedOrder.tolerance_ge`, `LE.RoundedCertified.tolerance_ge`],
    [`RoundedOrder.lean` \ `RoundedCertified.lean`],
  [Theorem 19 (a)], [`LE.RoundedOrder.sortByValue_perm`, `LE.RoundedOrder.sortByValue_pairwise`,
    `LE.RoundedCertified.certified_some`], [`RoundedOrder.lean` \ `RoundedCertified.lean`],
  [Theorem 19 (b)], [`LE.RoundedCertified.certified_none`], [`RoundedCertified.lean`],
  [Theorem 20 (Float follows)], [`LE.FloatLowest.agrees_lowestBin`, `LE.FloatValues.agrees_values_fold`,
    `LE.FloatSearch.agrees_thresholdSearch`], [`FloatLowest.lean` \ `FloatValues.lean` \ `FloatSearch.lean`],
  [Theorem 21 (a)], [`LE.ThresholdModel.certified_change`, `LE.ThresholdModel.certified_no_change`],
    [`ThresholdModel.lean`],
  [Theorem 21 (b)], [`LE.ThresholdModel.certified_sufficient`, `LE.ThresholdModel.certified_no_sufficient`],
    [`ThresholdModel.lean`],
  [Corollary 8 (the Rust code)], [`KTC.rust_follows_rounded`, `KTC.rust_change`, `KTC.rust_no_change`,
    `KTC.rust_sufficient`, `KTC.rust_no_sufficient`], [`Kernels/ThresholdCertified.lean`],
  [Definition 7 (the choice of the margin)], [`ESM.improves`, `ESM.chooseStep`, `ESM.smallestMargin`,
    `ESM.allCertified`], [`SmallestMargin.lean`],
  [Lemma 26 (the choice)], [`LE.SeveralMargins.foldl_chooseStep`, `LE.SeveralMargins.smallestMargin_some`,
    `LE.SeveralMargins.smallestMargin_none`], [`SeveralMargins.lean`],
  [Theorem 22 (the minimum over the margins)], [`LE.SeveralMargins.MinimumOf`, `LE.SeveralMargins.smallest_minimum`],
    [`SeveralMargins.lean`],
  [Corollary 9 (inside and the class)], [`LE.SeveralMargins.smallest_inside`, `LE.SeveralMargins.smallest_class`],
    [`SeveralMargins.lean`],
  [Theorem 23 (the Rust choice)], [`KSM.smallest_margin_loop_spec`, `KSM.smallest_margin_spec`],
    [`Kernels/SmallestMargin.lean`],
  [Corollary 10 (the certified choice)], [`KTC.rust_minimum`], [`Kernels/ThresholdCertified.lean`],
  [Definition 8 (the gain table)], [`EGT.Table`, `EGT.gainTable`], [`GainTable.lean`],
  [Lemma 27 (the table and the run)], [`KGT.AtRounded.rounded_table`, `KGT.AtRounded.covers_table`],
    [`Kernels/GainTable.lean`],
  [Theorem 24 (a)], [`KGT.gain_table_spec`], [`Kernels/GainTable.lean`],
  [Theorem 24 (b)], [`LE.FloatSearch.agrees_features_of`, `LE.FloatSearch.agrees_base_of`,
    `KGT.rust_gain_table_error`], [`FloatSearch.lean` \ `Kernels/GainTable.lean`],
  [Definition 9 (the alternatives)], [`EAL.Table`, `EAL.binGains`, `EAL.alternativeGains`], [`Alternatives.lean`],
  [Theorem 25 (a)], [`KAL.bin_gains_loop_spec`, `KAL.alternative_gains_loop_spec`,
    `KAL.alternative_gains_spec`], [`Kernels/Alternatives.lean`],
  [Theorem 25 (b)], [`LE.RoundedSearch.Inputs.base_error_of_summands`,
    `LE.RoundedSearch.Inputs.summand_error_of_anchor`, `KAE.match_step`, `KAE.match_bins`, `KAE.match_feature`,
    `KAE.match_features`, `KAE.table_match`, `KAE.rust_alternatives_error`],
    [`RoundedSearch.lean` \ `Kernels/AlternativesError.lean`],
  [Definition 10 (the view of a margin)], [`EMV.View`, `EMV.marginView`], [`MarginView.lean`],
  [Theorem 26 (a)], [`KMV.margin_view_loop_spec`, `KMV.margin_view_spec`, `KMV.margin_view_eq`],
    [`Kernels/MarginView.lean`],
  [Theorem 26 (b)], [`KMV.difference_error`, `KMV.sum_error`, `KMV.sd_sum_bound_of_le`,
    `KMV.rust_margin_view_error`], [`Kernels/MarginView.lean`],
  [Definition 11 (the check of a cover)], [`ECC.Total`, `ECC.marginTotal`, `ECC.totals`, `ECC.coverCheck`],
    [`CoverCheck.lean`],
  [Theorem 27 (a)], [`KCC.margin_total_loop_spec`, `KCC.cover_check_loop0_spec`, `KCC.cover_check_loop1_spec`,
    `KCC.cover_check_spec`], [`Kernels/CoverCheck.lean`],
  [Theorem 27 (b)], [`KCE.fold_error`, `KCE.totals_close`, `KCE.agrees_fold`, `KCE.agrees_totals`,
    `KCE.agrees_cover_tolerance`, `KCE.agrees_check`, `KCE.sign_of_clear`, `KCE.rounded_certified`,
    `KCE.rust_cover_check_certified`], [`Kernels/CoverCheckError.lean`],
  [Definition 12 (the removal pass)], [`ECP.coverSufficient`, `ECP.pruneStep`, `ECP.pruneCover`],
    [`CoverPrune.lean`],
  [Theorem 28 (a)], [`KCP.cover_sufficient_spec`, `KCP.copy_picks_spec`, `KCP.without_pick_spec`,
    `KCP.prune_cover_loop_spec`, `KCP.prune_cover_spec`, `KCM.coverCheck_sufficient`], [`Kernels/CoverPrune.lean` \
    `Kernels/CoverPruneMinimal.lean`],
  [Theorem 28 (b), (c)], [`KCM.pruneWith_sublist`, `KCM.pruneWith_passes`, `KCM.invariant_fold`,
    `KCM.pruneWith_minimal`, `KCM.round_mono`, `KCM.fold_total_mono`, `KCM.rounded_sufficient_mono`,
    `KCM.agrees_sufficient`, `KCM.rust_prune_cover_minimal`], [`Kernels/CoverPruneMinimal.lean`],
  [Definition 13 (the reduction)], [`ECR.rowUseful`, `ECR.rowDominates`, `ECR.rowKept`, `ECR.keptRows`,
    `ECR.reduceCover`], [`CoverReduce.lean`],
  [Theorem 29 (a)], [`KCR.row_useful_spec`, `KCR.row_dominates_spec`, `KCR.row_kept_spec`, `KCR.kept_rows_spec`,
    `KCR.reduce_cover_loop_spec`, `KCR.reduce_cover_spec`], [`Kernels/CoverReduce.lean`],
  [Theorem 29 (b)], [`KCK.reductionProblem`, `KCK.rowUseful_iff`, `KCK.rowDominates_iff`, `KCK.rowKept_iff`,
    `KCK.keptRows_eq_kept`, `KCK.reduceCover_eq_kept`, `KCK.rust_reduce_cover_kept`], [`Kernels/CoverReduceKept.lean`],
  [Definition 14 (the status and the bound)], [`ECB.coverStatus`, `ECB.costBound`], [`CoverBounds.lean`],
  [Theorem 30], [`KCB.cover_status_spec`, `KCB.cost_bound_spec`, `KCB.certified_of_status`,
    `KCB.at_lower_bound_of_status`, `KCB.smallest_of_status`, `KCB.rust_cost_bound_error`, `KCB.rust_cost_bound_exact`,
    `KCB.rust_cost_bound_one`], [`Kernels/CoverBounds.lean`],
  [Definition 15 (the linear model)], [`EME.scaledCoefficient`, `EME.scaledRows`, `EME.scaledNeeds`, `EME.picked`],
    [`MipEncoding.lean`],
  [Theorem 31 (a)], [`KME.scaled_coefficient_spec`, `KME.scaled_rows_loop_spec`, `KME.scaled_rows_spec`,
    `KME.scaled_needs_loop_spec`, `KME.scaled_needs_spec`, `KME.picked_loop_spec`, `KME.picked_spec`],
    [`Kernels/MipEncoding.lean`],
  [Theorem 31 (b), (d)], [`KMX.scaled_margin_iff`, `KMX.row_close`], [`Kernels/MipEncodingError.lean`],
  [Theorem 31 (c), (e)], [`KMX.agrees_quotient`, `KMX.coefficient_value`, `KMX.coefficient_error`,
    `KMX.rust_scaled_rows_value`, `KMX.rust_scaled_needs_value`, `KMX.rust_picked_eq`], [`Kernels/MipEncodingError.lean`],
  [Theorem 32 (the sufficient sets)], [`HD.Partition`, `HD.Partition.problem`, `HD.Partition.sum_gain`,
    `HD.Partition.sufficient_iff_half`], [`FixedMargins.lean`],
  [Lemma 28 (a classifier)], [`HD.classifier`, `HD.classifier_sufficient_iff`], [`Hardness.lean`],
  [Theorem 33 (the partition problem)], [`HD.Partition.HasHalf`, `HD.Partition.exists_padded`,
    `HD.Partition.small_sufficient_iff`, `HD.Partition.all_sufficient`,
    `HD.Partition.classifier_small_sufficient_iff`], [`FixedMargins.lean`],
  [Corollary 11 (NP-hardness from premises)], [`HD.fixed_covering_hard`, `HD.fixed_classifier_hard`,
    `HD.partitionTable_small_iff`, `HD.Partition.small_sufficient_iff_hasHalf`], [`HardnessPremises.lean`],
  [Corollary 11], [`HD.fixed_covering_complete`, `HD.fixed_classifier_complete`, `HD.fixed_covering_mem_NP`,
    `HD.fixed_classifier_mem_NP`], [`HardnessNP.lean`],
  [Corollary 11 (running times)], [`HD.partitionToCovering_polyTime`, `HD.fixedToClassifier_polyTime`], [`HardnessCodes.lean`],
  [Theorem 34 (the end of the search)], [`Covering.exists_reached_sufficient`, `Covering.exists_pick`, `Covering.rise_antitone`],
    [`GreedyRatio.lean`],
  [Theorem 34 (a)], [`Covering.reached_card_le`, `Covering.missing_pick`, `Covering.missing_le`], [`GreedyRatio.lean`],
  [Theorem 34 (b), (c)], [`Covering.greedy_ratio`, `Covering.greedy_ratio_scale`, `Covering.least_le_missing`],
    [`GreedyRatio.lean`],
  [Theorem 34 (d)], [`HD.SetCover.greedy_ratio_cover`], [`GreedyRatio.lean`],
  [Theorem 35 (a)], [`Covering.exists_optimal_vertex`, `Covering.card_fractional_le`, `Covering.support_sufficient`,
    `Covering.support_card_le`, `Covering.meets_of_integers`], [`VertexRounding.lean`],
  [Theorem 35 (b)], [`LE.Covering.fewest_le_iff`, `LE.Covering.fewest_le_iff_sufficient`, `LE.Covering.sufficient_iff_needs`,
    `LE.Covering.sub_mem_remaining`, `LE.Covering.card_remaining`], [`SmallNumbers.lean`],
  [Polynomial time and NP (@sec-premises)], [`PT.polynomialTime`, `PT.Composition.comp_nonempty`, `PT.treeCode`,
    `PT.PolyTime.efficient`, `PT.NP`, `PT.mem_NP`, `PT.mem_NP_of_choice`], [`PolynomialTime/`],
)
