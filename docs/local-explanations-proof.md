---
title: Proof of the local explanations
description: What the Lean proof shows about the counterfactual and the sufficient reason of a local explanation.
---

# Proof of the local explanations

The counterfactual and the sufficient reason of [local explanations](local-explanations.md) are exact. This page
states what a proof shows, and where to read it.

<p><a href="proofs/local-explanations.pdf">Read the paper (PDF)</a></p>

## What is proved

The proof covers a binary EBM, a multiclass EBM and a regressor without interaction terms. The score of such a model is a sum of one
term per feature.

- **Minimum change required.** `_counterfactual` returns a set of features whose change flips the prediction. No set
  with fewer features has a change that flips it. If the function returns `None`, no change flips the prediction.
- **Minimum sufficient reason.** `_sufficient_reason` returns a set of features that is sufficient. No set with fewer
  features is sufficient. If the function returns `None`, no set of features is sufficient.

- **Regressors.** The decision of a regressor ("above `t`" or "at most `t`") has the margin of the binary model with the
  intercept moved by `t`. The code does this shift, so the two claims above hold for it. A change that the code finds
  moves the predicted value across `t`.
- **Inside an interval.** When the predicted value is inside `Interval(low, high)`, the decision has two margins. The
  counterfactual has as many features as the smaller of the two answers for the margins.
- **Several margins.** The solver of `LocalOptions.search` returns a set that the code checks with the definition of a
  sufficient set. The removal pass of `GreedyCover` and `LocalSearchCover` leaves no feature that the set does not need. A result with one feature
  is a smallest set when the empty set is not sufficient. If a solver proves its set optimal, each sufficient set has at
  least as many features: Lean checks this form of the claim, and the certificate of the solver gives its premise.

- **Multiclass classifiers.** The predicted class `c` has one margin for each rival class `j`: the score of `c` minus the
  score of `j`. Each margin is the binary model with the intercept `b_c - b_j`, the scores `s_c - s_j` and the
  deviations `σ_c + σ_j`. The counterfactual "the predicted class is no longer `c`" has as many features as the
  smallest of the answers for the rivals, and `_smallest_counterfactual` returns this number. A set keeps the class
  iff it is sufficient for every margin, so the claims about the solvers above hold for the sufficient reason. The sum of the two deviations is an upper bound of the deviation of the margin for any correlation.

- **Hardness.** The sufficient reason of several margins contains Set Cover. A set of features is sufficient for the
  reduction iff the matching sets cover every element, and a multiclass classifier with one rival class for each
  element has this problem as its sufficient reason. The decision problem is NP-complete, so a polynomial algorithm for
  the smallest sufficient set exists only if P = NP. This is why `MipCover` has a
  time limit.
- **The same approximability as Set Cover.** The sufficient sets of the reduction are exactly the covers. So the two
  problems have the same smallest size and the same approximate solutions for every ratio. Lean checks this. The
  hardness result of Dinur and Steurer for Set Cover then holds for the sufficient reason: for every `α > 0`, it is
  NP-hard to find a sufficient set that is at most `max(1, (1 - α) ln m)` times the smallest, with `m` margins.
- **What the hardness trusts.** Lean proves the three hardness results from published results only: the two results of
  Karp, and the result of Dinur and Steurer. The signature of each Lean theorem shows them as named premises. Lean proves
  the rest for Turing machines: each reduction runs in polynomial time, and each decision problem is in NP.
- **The size of the greedy set.** For the sufficient reason, `GreedyCover` returns at most `1 + g ln(m (1 + ε) / ε)`
  features. Here `m` is the number of margins, `ε` is the tolerance `1e-6` of the code, and `g` is the size of any set whose
  margins reach the tolerance. The bound is weak for small problems, so the lower bound of a result says more. On the
  problems of the reduction from Set Cover, the set is at most `1 + ln m` times the smallest one.

- **Three classes are enough.** The hardness needs no large number of classes. With two margins, the sufficient reason
  contains the partition problem: do some of the given numbers add up to half of their sum? So the decision problem is
  NP-complete for each fixed number of margins from two up, and a classifier with three classes has two margins. Lean
  checks the reduction. The general fact about two knapsacks is known, and the paper cites it.

- **The easier cases of a fixed number of margins.** With `m` margins, an optimal vertex of a linear program gives a
  sufficient set with at most `m - 1` features too many. That is one feature for three classes. For integer scores, a
  dynamic program with a table of polynomial size gives the smallest set. Lean checks both. The code uses neither.

- **Allowed bins.** The model of the counterfactual also accepts limits on the bins that each feature may move to.
  An immutable feature may move to no bin. The minimum change, the answer "inside" and the change of the class keep
  their guarantees under such limits, and the counterfactual never changes an immutable feature. Fewer allowed bins
  never make a flip possible. The model without limits is the case in which every plausible bin is allowed, and Lean
  derives the claims above from the claims with limits. The sufficient reason does not read the limits. The limits are
  `LocalOptions.recourse` (see [Recourse limits](local-explanations.md#recourse-limits)).

- **The robust scores in floating point.** The score of each bin moved by `deviation_weight` standard deviations runs as
  compiled Rust code (kernel K2). A Lean proof shows that the Rust code computes the robust score of the Lean model, and
  that each score is within two roundings of the exact value: half a unit in the last place of the product
  `deviation_weight * σ`, plus half a unit in the last place of the result. The proof needs finite inputs, and the
  explanation rejects a model with a NaN or an infinite score.

- **The stable sort of the kernels.** The Rust kernels sort features from the largest key to the smallest with the
  Rust function `sort_descending`, because Aeneas does not translate the sorts of the standard library. A Lean proof
  shows that it never fails and that, for finite keys, it gives the stable merge sort of Lean: the order of
  `sorted(..., reverse=True)`, with equal keys in their order.
- **The threshold search in floating point.** `_counterfactual` and `_sufficient_reason` run as compiled Rust code
  (kernels K3 and K4). The kernel checks that each sum that it tests is clear of the threshold by a tolerance that
  covers the rounding errors of the run. A Lean proof shows that a certified answer is the exact minimum change or the
  exact minimum sufficient reason of the model. Such an answer has the status `SORTING_PROOF`. An answer that is not
  certified has the status `FLOAT_NEAR_TIE`, and no proof covers it.
- **The choice of the margin.** A decision with several margins, such as "inside an interval" or the class of a
  multiclass classifier, fails when one margin fails. The Rust function `smallest_margin` (kernel K5) takes the answer
  of kernel K3 for each margin and chooses the margin with the fewest changes, the first one on a tie. A Lean proof
  shows that the choice is the minimum change of the decision when the answer of every margin is certified. The
  counterfactual then has the status `SORTING_PROOF`. If one answer is not certified, it has the status
  `FLOAT_NEAR_TIE`.
- **The gain table in floating point.** A sufficient reason of a decision with several margins is a covering problem.
  The Rust function `gain_table` (kernel K6) computes the worst case and the gain of each feature for each margin. A
  Lean proof shows that each gain is within five units of the exact gain, and that the worst case is within `3 n + 2`
  units of the exact worst case. A unit is `2 u L + η`, where `L` is the largest size of a number of the run, which
  the kernel returns.
- **The alternatives of a counterfactual.** A counterfactual of a target class, or a cheapest flip, is a covering
  problem whose alternatives are bins. The Rust function `alternative_gains` (kernel K6) computes the worst case of
  each margin and the gain of each reachable bin. A Lean proof shows that each gain is within three units of the
  exact gain, and that the worst case is within `3 n + 2` units of the exact worst case.
- **The view of a margin.** A multiclass classifier reads each margin as a model with one output. The Rust function
  `margin_view` (kernel K6) computes the score of the winner minus the score of the rival, and the sum of their
  deviations, for each bin. A Lean proof shows that each value is within one rounding of the exact value. The rounded
  sum plus that rounding still bounds the deviation of the difference, for every correlation between the two classes.
- **The check of a cover.** The solvers of a covering problem check each set of picks with the Rust function
  `cover_check` (kernel K7). It adds the gains of the picks to the worst case of each margin, in the order of the
  picks. A Lean proof shows that a certified check gives the sign of the exact sum of each margin. If the check of
  the returned set is not certified, the set has the status `FLOAT_NEAR_TIE`.
- **The removal pass.** `GreedyCover` removes each pick that its set does not need with the Rust function
  `prune_cover` (kernel K8), from the last pick to the first. A Lean proof shows that the result is a sublist of the
  picks that passes the check of kernel K7. If each gain is at least zero, no pick of the result can be removed.
- **The reduction.** `reduce_problem` removes the alternatives that no smallest set needs with the Rust function
  `reduce_cover` (kernel K9). A Lean proof shows that it keeps exactly the alternatives that the rules of Corollary 5
  keep, for the values of the gains. The comparisons of finite numbers are exact, so this claim needs no tolerance.
- **The status and the bound of the cost.** The Rust function `cover_status` (kernel K10) gives the status of a cover.
  A Lean proof shows that a set has the status of a smallest set only if its check is certified, and either the solver
  proved the optimum or the size equals the lower bound. The Rust function `cost_bound` multiplies the number of
  changes by the cheapest cost. A Lean proof shows that the result is within one rounding of the exact product, and
  that it is exact when every change costs 1.
- **The linear model of the solvers.** `build_model` divides each margin by the size of its numbers. The Rust
  functions `scaled_rows` and `scaled_needs` (kernel K11) compute the coefficients and the right sides, and `picked`
  reads the set from the values of the solver. A Lean proof shows that the division keeps the set of solutions, that
  each coefficient is within the noise level plus one rounding of the exact quotient, and that the picks are the
  values above the threshold.

Both claims of the first two items come from one abstract result. Sort numbers from the largest to the smallest, and add them until the sum
passes a threshold. The number of terms that this takes is the smallest number of terms of any set that passes the
threshold. For the counterfactual, the numbers are the *drops* of the features. For the sufficient reason, they are
the *gains*.

## What is not proved

- Floating point, except the robust scores, the sort, the threshold search, the gain table, the alternatives, the
  view of a margin, the check of a cover, the removal pass, the reduction, the status and the bound of the cost, and
  the linear model of the solvers. The other claims work over the real numbers. The covering solvers themselves have
  no proof: the code checks the set that they return with kernel K7. A rounding error can change the order of two nearly equal values.
- The minimality of the removal pass when a gain is negative, as in the counterfactual of a target class. The result
  is a sufficient sublist of the picks, but no proof shows that it is minimal.
- A check of a cover that is not certified (`FLOAT_NEAR_TIE`). The set is the answer of the code, but no proof shows
  that every margin of the set is above zero.
- An answer of the threshold search that is not certified (`FLOAT_NEAR_TIE`). If the search finds no answer and does
  not certify it, the code reports no answer, although an exact answer can exist.
- The rounded scores of a multiclass classifier. The code rounds the differences of the scores of two classes and the
  sums of their deviations before the threshold search. The proof bounds each rounding, but the claims of the search
  are about the model with these rounded numbers. The rounded deviation can be smaller than the exact sum by one
  rounding.
  The proof covers the rounding of the offset `b - t` of a margin, but it assumes that the Python subtraction rounds
  to the nearest number.
- The size of the numbers of the threshold search. The proof assumes that no number of the run is larger than
  `2^1000`. The code rejects inputs larger than `2^900`, unless `EBAML_UNPROVEN_INPUTS=warn` turns the rejection into a warning. The result then has the status `INPUT_OUTSIDE_PROVED_RANGE`. The bound keeps the run below `2^1000` for any realistic number
  of features, but Lean does not check this step.
- The translation of the Rust code. Charon and a fork of Aeneas translate it to Lean, and the proof trusts them,
  rustc and the binding of PyO3.
- Ties between bins. The proof allows any bin at the minimum, and the code takes the first.
- The completions. They are sampled, so there is nothing exact to prove.
- A change that lands exactly on the threshold. The robust margin is then zero, and the code does not count it as a
  flip. A classifier has the same convention at the log-odds zero.
- The size of the greedy set in floating point, or compared with a set whose smallest margin is positive but below the
  tolerance of the code. The counterfactual of a target class is also outside the bound, because its features have
  several bins and its gains can be negative.
- The certificates of the solvers. An optimal result of HiGHS, SCIP or CP-SAT rests on the solver and on its
  floating-point tolerances. A set whose smallest margin is positive but tiny can be missed, so `minimality` can be wrong
  in that case.
- The number that the LP solver returns. Lean checks the reduction of the problem and
  the lower bound of the LP for any number that bounds the LP from below. It does not check that the optimum of GLOP
  is such a number, because that depends on the tolerances of the solver. The
  guarantee that `GreedyCover` and `LocalSearchCover` report is this lower bound.
- A tie between the two highest classes of a multiclass classifier. The code takes the first class, and the margin is
  then zero. The proof needs a strict winner.
- The published results behind the hardness. The paper cites Karp, Dinur and Steurer, and Kolliopoulos and Young as
  stated, and it proves none of them.
- The running time of the two algorithms for a fixed number of margins. Lean checks their results and the size of the
  table.
- The confidence level of the counterfactual. Only the features that the counterfactual changes move by
  `deviation_weight` standard deviations. The other features keep their mean scores, and the proof covers this behavior.

## Definitions for every model kind

`explain_instance` accepts binary classifiers, multiclass classifiers and regressors. The definitions below set what the
explanations of each kind mean. The result types of `ebaml.local` hold all of them, and each kind has a proof. A
regressor uses the same sorting algorithms on a shifted intercept for each margin, and the answer "inside" uses the
covering solvers below. A multiclass classifier uses them on the margin of each rival class. The counterfactual with a chosen
target class `j` uses the covering solvers below.

### Notation

The score of an EBM without interactions is `s(x) = b + Σ f_i(x_i)`. The intercept is `b`, and `f_i` is the graph of
feature `i`. A multiclass classifier has one score `s_k(x)` for each class `k`. A *decision* is what the explanation
keeps or changes. A *margin* is a number that is positive when the decision holds. Each decision below has one margin or
more, and each margin is a sum of one term for each feature.

| Kind | Decision | Margins | Output |
| --- | --- | --- | --- |
| Binary classifier | The predicted class. | `±s(x)`, with the sign of the predicted class. | The probability of the predicted class. |
| Regressor, threshold `t` | The prediction is above `t`, or not above `t`. | `±(s(x) - t)`. | The predicted value. |
| Regressor, interval `(lo, hi]` | The prediction is at most `lo`, inside the interval, or above `hi`. | At most `lo`: `lo - s(x)`. Inside: `s(x) - lo` and `hi - s(x)`. Above: `s(x) - hi`. | The predicted value. |
| Multiclass classifier | The predicted class `c`. | `s_c(x) - s_j(x)` for each other class `j`. | The probability of `c`. |

### Counterfactual

The counterfactual is the smallest set of changes after which the decision does not hold.

- **One margin.** This is the binary problem on that margin, so sorting solves it exactly. A regressor with a
  threshold is the binary problem with the intercept `b - t`, and so is an interval decision of "below" or "above".
- **Several margins, the decision "inside" or "class `c`".** The decision fails when one margin becomes negative.
  The answer is the smallest of the answers of the binary problems on each margin, so sorting solves it exactly. This
  is the default counterfactual of a multiclass classifier: "the predicted class is no longer `c`".
- **A chosen target class `j`.** An option of the multiclass counterfactual asks for the smallest set of changes after
  which the predicted class is `j`. All the margins of `j` must become positive together, so sorting does not solve it.
  Each plausible bin of a feature is an alternative, and the solver of the sufficient reason below finds the smallest
  set over every choice of bins, with the same claims.

### Sufficient reason

The sufficient reason is a set of features. When these features keep their values, the decision holds for every value
of the other features.

- **One margin.** This is the binary problem, so sorting finds the smallest set exactly.
- **Several margins.** The decision holds for every completion when the worst case of each margin is positive. Each
  margin gives one linear condition, so the smallest set that meets all of them is a covering problem. Sorting does
  not solve it in general, and the problem is NP-hard. `LocalOptions.search` selects the algorithm:

  | Solver | Algorithm | Claim |
  | --- | --- | --- |
  | `MipCover` (default) | Branch and bound in a MIP solver (HiGHS, SCIP or CP-SAT) with a time limit. `Stop.OPTIMAL` sets the gap tolerances to zero, and `Stop.FIRST` ends at the first set. | *Minimum* when the solver proves the optimum, or when the size equals the lower bound. |
  | `LocalSearchCover` | Remove a random part of the greedy set and build it again, with a seed. | *Minimal*: no feature of the set can be removed. *Minimum* when the size equals the lower bound. |
  | `GreedyCover` | Add the feature with the largest gain of coverage, then remove each feature that is not necessary. | *Minimal*: no feature of the set can be removed. *Minimum* when the size equals the lower bound. |

  `SufficientReason.minimality` tells which claim the result has, and `SufficientReason.lower_bound` gives the bound of
  the LP relaxation.

### Count completions

The share of completions that keep the decision, estimated by sampling. This works for every kind, because it needs
only a test of the decision. It is an estimate, so it makes no exact claim.

### Confidence

Each margin moves by `deviation_weight` standard deviations against the claim, as for the binary case. EBMs store no
covariance between the scores of two classes. The standard deviation of a margin `s_c - s_j` therefore uses the sum of
the two standard deviations. For any correlation, the sum is an upper bound of the true value. The proofs of 1.2.0 must
check this bound.

### Result types

| Field | Binary classifier | Regressor | Multiclass classifier |
| --- | --- | --- | --- |
| `Prediction.decision` | The predicted class. | The decision, for example "above `t`". | The predicted class. |
| `Prediction.output`, `lower`, `upper` | The probability of the class, and its interval. | The predicted value, and its interval. | The probability of the class, and its interval. |
| `Prediction.score`, `score_std` | The log-odds of the second class. | The predicted value. | The score of the predicted class. |
| `Prediction.threshold` | `0`, the log-odds zero. | The threshold of the binding margin. | The highest score of the other classes. |
| `Prediction.margin` | The log-odds of the predicted class. | The margin of the decision. | The smallest margin. |
| `Counterfactual.new_decision` | The other class. | The other decision. | The new predicted class. |
| `Counterfactual.new_output` | The probability of the new class. | The new predicted value. | The probability of the new class. |
| `SufficientReason.guaranteed_margin` | The worst case of the margin. | The worst case of the margin. | The smallest worst case over the margins. |
| `SufficientReason.minimality` | `SORTING_PROOF`, or `FLOAT_NEAR_TIE` at a near tie. | `SORTING_PROOF` or `FLOAT_NEAR_TIE` for one margin. | See the solver. |
| `SufficientReason.lower_bound`, `Counterfactual.cost_lower_bound` (with equal costs of 1) | The size of the set. | The size of the set for one margin, else the bound of the LP. | The bound of the LP for a covering problem. |

## How the proof is checked

A Lean 4 library checks each statement with the Mathlib library. The paper names the Lean theorem of each statement.
Its appendix gives the commands to repeat the check. A CI job repeats it when the Lean files change.

- [Lean files](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/EBaMlProofs)
- [Lean code of the kernels](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/kernels)
- [Rust code of the kernels](https://github.com/johnny-godoy/EBaMl/tree/main/rust/kernels)
- [Proofs that the Rust code refines the Lean kernels](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/EBaMlProofs/Kernels)
- [Typst source of the paper](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/papers/local-explanations)

<p><a href="proofs/local-explanations.pdf">Open the paper (PDF) in its own page</a></p>

<iframe
  src="proofs/local-explanations.pdf"
  title="The proof of the local explanations, as a PDF"
  loading="lazy"
  style="width: 100%; height: 80vh; border: 1px solid var(--md-default-fg-color--lightest, #ccc);"
></iframe>
