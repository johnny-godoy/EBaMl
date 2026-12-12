// Paper: why the graphs of a multiclass EBM keep its predictions.
// Compile from proofs/ with: typst compile --root papers papers/multiclass-scores/paper.typ

#import "/style.typ": *
#show: paper.with(title: "The Graphs of a Multiclass EBM Keep Its Predictions")

// ---- Title ----------------------------------------------------------------------------------------------------

#align(center)[
  #text(size: 17pt, weight: "bold")[The Graphs of a Multiclass EBM Keep Its Predictions]
  #v(0.4em)
  #text(size: 11pt)[A proof checked in Lean 4]
]

#v(1em)

*Summary.* A multiclass Explainable Boosting Machine (EBM) @nori2019 gives one score per class to each bin of each
term, and softmax turns the sum of the scores into probabilities. EBaMl shows these scores to an LLM as graphs. The
code in `src/ebaml/graphs/ebm_graph.py` centres the scores of each bin over all the classes, and then it can lower all
the scores by one constant. The text of the graph and the prompt tell the LLM that only the differences between the
classes of a bin change the predicted probabilities. This paper proves that statement, and it proves that the graphs
keep the predictions of the EBM. A Lean 4 file @lean4 checks every statement, and the appendix tells the reader how to
repeat the check.

= Claims and scope <sec-claims>

The proof covers a multiclass EBM: a model whose score for each class is an intercept plus one term score for each
term, and whose probabilities are the softmax of these scores.

*Claim 1 (only the differences count).* Two score vectors give the same probabilities if and only if they differ by
one constant for all the classes. Thus the probabilities depend only on the differences between the scores of the
classes.

*Claim 2 (same mean).* In every bin of every graph that `EBMGraph.from_ebm` reads from a multiclass EBM, the scores
have the same mean over all the classes of the model. The mean is zero when the normalization is `NONE`.

*Claim 3 (same differences).* In every bin, the graph keeps the difference between the scores of two classes.

*Claim 4 (same predictions).* The model with the scores of the graphs predicts the same probabilities as the EBM, for
every instance.

The claims are about the mean scores of the graphs. @sec-limits lists what the proof does not cover.

= Model <sec-model>

This section fixes the model and the glossary. The glossary gives one term to each concept, and the text uses this
term everywhere.

*Glossary.*
#table(
  columns: (auto, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Term*], [*Meaning*],
  [class], [An element $k$ of the finite, non-empty set $K$ of the classes of the model.],
  [term], [An element $t$ of the finite set $T$. A term is a feature or an interaction.],
  [bin], [A value class of a term. Term $t$ has the set of bins $B_t$.],
  [score], [The number $s_t (v, k)$ that bin $v$ of term $t$ adds to class $k$.],
  [instance], [The input to explain. It falls in the bin $c_t in B_t$ of each term $t$.],
  [shift], [A function $d$ that gives one number $d_t (v)$ to each bin. It lowers the scores of all the classes of the bin by that number.],
  [graph], [The scores that `EBMGraph.from_ebm` shows for a bin.],
)

#notation("data", [
  The finite, non-empty set $K$ of classes and the finite set $T$ of terms. For each term $t$: the set $B_t$, the
  score $s_t : B_t times K -> RR$ and the bin $c_t in B_t$ of the instance. The intercept $b : K -> RR$.
])

#definition("softmax", [
  For a score vector $x : K -> RR$, the softmax is $sigma(x)_k = e^(x_k) \/ sum_(j in K) e^(x_j)$.
], lean: ("EBaMlProofs/MulticlassScores/Softmax.lean", "Softmax.softmax"))

#definition("prediction", [
  The score of class $k$ is $L_k = b_k + sum_(t in T) s_t (c_t, k)$. The prediction is $sigma(L)$.
], lean: ("EBaMlProofs/MulticlassScores/Model.lean", "Model.score", "Model.predict"))

#definition("shift and graph", [
  For a shift $d$, the shifted model has the scores $s_t (v, k) - d_t (v)$, the same intercept and the same instance.
  The mean of bin $v$ of term $t$ is $mu_t (v) = 1/(|K|) sum_(j in K) s_t (v, j)$. For a number $a$, the graph is
  the shifted model with $d_t (v) = mu_t (v) + a$.
], lean: ("EBaMlProofs/MulticlassScores/Model.lean", "Model.shift", "Model.mean", "Model.graph"))

*Correspondence of symbols to the code.* The table names the function that computes each symbol.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$K$], [`model_kind(ebm).outputs`], [`EBMGraph.from_ebm`],
  [$s_t (v, k)$], [`np.array(ebm.term_scores_[feature_index][1:-1], dtype=float)`], [`EBMGraph.from_ebm`],
  [$mu_t (v)$], [`row_means` of kernel K13 (@sec-float)], [`kernels.centre_rows`],
  [$s_t (v, k) - mu_t (v)$], [`centred = kernels.centre_rows(scores)`], [`_select_outputs`],
  [$a$], [`normalization_constant`], [`EBMGraph.from_ebm`],
  [graph], [`scores -= normalization_constant`], [`EBMGraph.from_ebm`],
  [$sigma$], [`scipy.special.softmax(..., axis=-1)`], [`MulticlassClassifier.predict`],
)

The code computes the mean over all the outputs of the model, and only then selects the columns of `classes`. The
symbol $mu_t (v)$ is therefore the mean over all of $K$. The normalization constant $a$ is the mean or the minimum of
the selected scores, or zero. The proof allows any number $a$, so it covers all three options.

= The abstract result <sec-abstract>

This section knows nothing about EBMs.

#lemma("positive denominator", [
  If $K$ is not empty, then $sum_(j in K) e^(x_j) > 0$ for every $x : K -> RR$.
], lean: ("EBaMlProofs/MulticlassScores/Softmax.lean", "Softmax.sum_exp_pos"))

#proof[
  #qed[$e^y > 0$ for every real $y$, and a sum of positive numbers over a non-empty set is positive]
]

#theorem("shift", [
  For every $x : K -> RR$ and every $c in RR$, $sigma(x + c) = sigma(x)$, where $(x + c)_k = x_k + c$.
], lean: ("EBaMlProofs/MulticlassScores/Softmax.lean", "Softmax.softmax_add_const"))

#proof[
  #step(1, "1", [$e^(x_k + c) = e^(x_k) e^c$ for each $k$, so $sum_j e^(x_j + c) = e^c sum_j e^(x_j)$.])
  #step(1, "2", [$e^c != 0$, so the factor $e^c$ of the numerator and the denominator cancels.])
  #step(1, "3", qed[$chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$])
]

#theorem("only the differences count", [
  Let $K$ be non-empty, and let $x, y : K -> RR$. Then $sigma(y) = sigma(x)$ if and only if there is a $c in RR$ with
  $y_k = x_k + c$ for every $k$.
], lean: ("EBaMlProofs/MulticlassScores/Softmax.lean", "Softmax.softmax_eq_iff"))

#proof[
  #step(1, "1", [Assume $sigma(y) = sigma(x)$. Let $Z_x = sum_j e^(x_j)$ and $Z_y = sum_j e^(y_j)$, and let
    $c = log Z_y - log Z_x$.])
  #step(2, "1", [$Z_x > 0$ and $Z_y > 0$ by Lemma 1.])
  #step(2, "2", [The logarithm of $e^(y_k) \/ Z_y = e^(x_k) \/ Z_x$ is $y_k - log Z_y = x_k - log Z_x$, by
    $chevron.l 2 chevron.r 1$.])
  #step(2, "3", qed[$chevron.l 2 chevron.r 2$, which gives $y_k = x_k + c$])
  #step(1, "2", [Assume $y_k = x_k + c$ for every $k$. Then $sigma(y) = sigma(x)$ by Theorem 1.])
  #step(1, "3", qed[$chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$])
]

= The application <sec-application>

#lemma("score of a shift", [
  For every shift $d$ and every class $k$, the score of class $k$ in the shifted model is
  $L_k - sum_(t in T) d_t (c_t)$.
], lean: ("EBaMlProofs/MulticlassScores/Model.lean", "Model.score_shift"))

#proof[
  #qed[$sum_t (s_t (c_t, k) - d_t (c_t)) = sum_t s_t (c_t, k) - sum_t d_t (c_t)$, and the last sum does not depend on
    $k$]
]

#theorem("shift of a model", [
  For every shift $d$, the shifted model predicts the same probabilities as the model.
], lean: ("EBaMlProofs/MulticlassScores/Model.lean", "Model.predict_shift"))

#proof[
  #qed[Lemma 2 and Theorem 1, with $c = -sum_t d_t (c_t)$]
]

#theorem("graph", [
  Let $a in RR$. For every term $t$, every bin $v$ and all classes $k$ and $j$:
  (a) the mean of the graph scores of bin $v$ over all of $K$ is $-a$;
  (b) the difference of the graph scores of $k$ and $j$ in bin $v$ is $s_t (v, k) - s_t (v, j)$;
  (c) the graph predicts the same probabilities as the model.
], lean: ("EBaMlProofs/MulticlassScores/Model.lean", "Model.graph_mean", "Model.graph_sub", "Model.predict_graph"))

#proof[
  #step(1, "1", [(a) holds. The sum of the graph scores is $sum_k s_t (v, k) - |K| (mu_t (v) + a) = -|K| a$, by the
    definition of $mu_t (v)$ and $|K| != 0$.])
  #step(1, "2", [(b) holds, because the number $mu_t (v) + a$ is the same for $k$ and $j$, and cancels.])
  #step(1, "3", [(c) holds by Theorem 3, because the graph is a shifted model.])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$])
]

Claim 1 of @sec-claims is Theorem 2. Claims 2, 3 and 4 are Theorem 4 (a), (b) and (c), provided that the code computes
the quantities of @sec-model. The table in @sec-model shows where.

= The centring in floating point <sec-float>

The function `_select_outputs` of `ebm_graph.py` centres the scores of each bin. It runs kernel K13, the Rust
functions `row_means` and `centre_rows` of `rust/kernels`, which the function `centre_scores` composes, through
`ebaml.core.kernels.centre_rows`. Charon and a fork of Aeneas translate the Rust code to Lean. The proof links the Rust
code to a Lean kernel at `Float`, and it bounds the distance of the Lean kernel to Theorem 4 (b).

In this section, $v(a) = x$ says that the `Float` value $a$ is finite with the real value $x$, $"rd"$ is the rounding to
the nearest binary64 number with ties to even, $u = 2^(-53)$ is the unit roundoff and $eta = 2^(-1074)$ is the smallest
subnormal number.

#definition("the centred scores", [
  Let a bin hold the scores $x_1, dots, x_w$ of $w$ classes, in the order of the classes. The _sum_ of the bin adds the
  scores from $x_1$ to $x_w$, starting at $0$, and the _mean_ $m$ of the bin is the sum divided by $w$. The centred
  score of the class $k$ is $x_k - m$. Each operation is one `Float` operation.
], lean: ("proofs/kernels/EBaMlKernels/MulticlassCentring.lean", "EBaMlKernels.MulticlassCentring.sumScores", "EBaMlKernels.MulticlassCentring.rowMeans", "EBaMlKernels.MulticlassCentring.centreRows"))

#theorem("the Rust centring", [
  (a) If $w > 0$ and the scores are $w$ values for each bin, the translation of `centre_scores` does not fail, and it
  returns the centred scores of Definition 4 at `Float`. (b) Let each score be finite with the real value $x_k$, let the
  mean $m$ of the bin that the kernel writes be finite, and let $|x_k - m|$ be below the overflow threshold. Then
  the centred score of the class $k$ is $"rd"(x_k - m)$. (c) For two classes $k$ and $j$ of one bin, the difference of
  their centred scores is within $u (|x_k - m| + |x_j - m|) + eta$ of $x_k - x_j$, whatever the value of $m$.
], lean: ("EBaMlProofs/Kernels/MulticlassCentringError.lean", "Kernels.MulticlassCentring.centre_scores_spec", "Kernels.MulticlassCentringError.rust_centre_scores_difference"))

#proof[
  #step(1, "1", [The loops of the translation add one score at a time, push one mean for each bin, and push one
    centred score for each score, with the mean at the position $i \/ w$ of the score at the position $i$. An
    induction on each loop shows that it returns the map of the Lean kernel. The vectors stay shorter than the
    scores, so no push overflows. This gives (a). (`sum_scores_loop_spec`, `row_means_spec`, `centre_rows_spec`,
    `centre_scores_spec`)])
  #step(1, "2", [The difference of two finite `Float` values is the rounded real difference when it is below the
    overflow threshold, so the centred score is $"rd"(x_k - m)$. This gives (b). (`float_sub_equiv` of
    lean-ieee754, `rust_centre_rows_value`)])
  #step(1, "3", [$("rd"(x_k - m) - "rd"(x_j - m)) - (x_k - x_j)$ is $("rd"(x_k - m) - (x_k - m)) - ("rd"(x_j - m) -
    (x_j - m))$, because $m$ cancels. Each rounding error is at most $u |x - m| + eta / 2$ (lean-ieee754,
    `roundFinite_mixed_error`). This gives (c). (`centred_difference_error`, `centreRows_difference`,
    `rust_centre_scores_difference`)])
]

So the graphs keep the difference between the scores of two classes up to two roundings of a subtraction. This is Claim
3 in floating point, and Theorem 4 (b) is the case of no rounding. The proof needs no bound of the sum, because the
mean cancels in the difference. A bound of the mean itself needs the error of the sum and the division, and it is
not proved. The code does not claim that the mean of a centred bin is zero.

#block(breakable: false, table(
  columns: (auto, 1fr, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Lean*], [*Code*],
  [the sum of a bin], [`sumScores`], [`sum_scores` (Rust)],
  [$m$], [`rowMeans`], [`row_means` (Rust)],
  [the centred scores], [`centreRows`], [`centre_rows`, `centre_scores` (Rust); `kernels.centre_rows`],
  [$w$], [`width`], [the number of outputs, `scores.shape[1]`],
))

= Limits <sec-limits>

The proof does not cover the following points.

- *Floating point.* Theorems 1 to 4 work over the real numbers. @sec-float proves the difference of two centred scores
  in floating point. The mean of a centred bin is zero only up to a rounding error, and the paper proves no bound
  of that error. The softmax of `MulticlassClassifier.predict` uses `exp`, which IEEE 754 does not require to be
  correctly rounded, so Theorems 1 to 3 and Theorem 4 (c) stay at the real numbers.
- *The hypotheses of the Rust centring.* Theorem 5 (b) and (c) assume that the mean of each bin is finite and that no
  difference of a score and a mean overflows. The wrapper rejects a score that is not finite or is larger than $2^(500)$
  in size, which keeps both below the overflow threshold for fewer than $2^(500)$ classes, but Lean does not check this
  step. The kernel adds the scores from the first class to the last. NumPy adds in the same order for fewer than 8
  classes, so the result is then the same as that of `scores - scores.mean(axis=1, keepdims=True)`. For 8 classes or
  more, the last digit of a centred score can differ.
- *The standard deviations.* The graph keeps the standard deviations of the EBM, and the claims say nothing about
  them. A shift by one number does not change a standard deviation, but the confidence bounds of the graph text are
  not part of the model.
- *The prediction of interpret.* The proof assumes that the EBM predicts the softmax of the intercept plus the term
  scores. This is the model of `interpret` @nori2019, and `MulticlassClassifier.predict` computes the same softmax.
  The proof does not check the code of `interpret`.
- *The missing and unknown bins.* `EBMGraph.from_ebm` drops the first and the last bin of `term_scores_`. The graph
  shows no score for them. Theorem 3 holds for every shift, so the claims hold whether these bins are shifted or not.
- *The text.* The LLM reads the scores as rounded decimal text. The proof is about the numbers before the rounding.

= Computer check <sec-computer>

The Lean 4 library in `proofs/` states each definition, lemma and theorem of @sec-model, @sec-abstract and
@sec-application, and proves it with the Mathlib library @mathlib2020. The file
`EBaMlProofs/MulticlassScores/Softmax.lean` holds the abstract part, and the file
`EBaMlProofs/MulticlassScores/Model.lean` holds the model and the two theorems about it. The file
`EBaMlProofs/MulticlassScores/Axioms.lean` prints the axioms of the main theorems. The proof has no `sorry`, no
`admit` and no new `axiom`. The Lean files of @sec-float are `proofs/kernels/EBaMlKernels/MulticlassCentring.lean`,
`proofs/EBaMlProofs/Kernels/MulticlassCentring.lean`, `MulticlassCentringError.lean` and the translation `Rust.lean`,
and `Kernels/Axioms.lean` prints the axioms of their theorems.

A continuous integration job runs `lake build` when the Lean files or the pins change. A reader can also run the check
by hand. @sec-appendix gives the exact commands, the versions, the expected output and a table from each statement to
its Lean name.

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
  [Lean sources checked at commit], [`18b76179841db28e0f37db1543fc3fdaeb6a44a8`],
  [Lean], [`leanprover/lean4:v4.35.0` (commit `eb6cafb7290e`)],
  [Mathlib], [tag `v4.35.0` (commit `56a005855ea17e0b0958f73ec801ae140b0a1679`)],
  [Aeneas], [fork `michaeljancsy/aeneas`, commit `5433b0974205f917f8393ea8c03d9683d9e464e3`, Lean library vendored],
  [Typst], [`0.15.0`],
)

The files in `proofs/EBaMlProofs/MulticlassScores/`, `proofs/lakefile.toml`, `proofs/lean-toolchain` and `proofs/lake-manifest.json`
are the same at the commit above and at the commit of this paper. The functions of @sec-model are in
`src/ebaml/graphs/ebm_graph.py` and `src/ebaml/graphs/model_kinds.py`. Read the paper together with the version of
these files at the commit of this paper.

*Commands from a clean clone.*

```sh
# install elan, then restart the shell
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
git clone https://github.com/johnny-godoy/EBaMl && cd EBaMl
git checkout 18b76179841db28e0f37db1543fc3fdaeb6a44a8
cd proofs
lake exe cache get        # download the compiled Mathlib
lake build                # check every proof
typst compile --root papers papers/multiclass-scores/paper.typ
```

The last command needs the commit of this paper, because the commit above has no paper. If `lake exe cache get`
cannot reach its server, `lake build` compiles the imported part of Mathlib from source. This takes tens of minutes,
and the result is the same.

*Expected output of `lake build`.* The build ends with `Build completed successfully` and no line that starts
with `error`. The file `EBaMlProofs/MulticlassScores/Axioms.lean` prints these lines, in this order:

```text
info: EBaMlProofs/MulticlassScores/Axioms.lean:10:0: 'EBaMlProofs.MulticlassScores.Softmax.softmax_add_const' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/MulticlassScores/Axioms.lean:11:0: 'EBaMlProofs.MulticlassScores.Softmax.softmax_eq_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/MulticlassScores/Axioms.lean:12:0: 'EBaMlProofs.MulticlassScores.Model.predict_shift' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/MulticlassScores/Axioms.lean:13:0: 'EBaMlProofs.MulticlassScores.Model.graph_mean' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/MulticlassScores/Axioms.lean:14:0: 'EBaMlProofs.MulticlassScores.Model.graph_sub' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/MulticlassScores/Axioms.lean:15:0: 'EBaMlProofs.MulticlassScores.Model.predict_graph' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The file `Kernels/Axioms.lean` prints these lines for Theorem 5:

```text
info: EBaMlProofs/Kernels/Axioms.lean:82:0: 'EBaMlProofs.Kernels.MulticlassCentring.centre_scores_spec' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:84:0: 'EBaMlProofs.Kernels.MulticlassCentringError.rust_centre_rows_value' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/Kernels/Axioms.lean:85:0: 'EBaMlProofs.Kernels.MulticlassCentringError.rust_centre_scores_difference' depends on axioms: [propext, Classical.choice, Quot.sound]
```

The build may print warnings that Mathlib modules are "designed for use with the module system". These warnings
are expected, and they do not affect the result. The line breaks of long lines may differ. The word `sorryAx` must not
appear. To search for it, run `lake build 2>&1 | grep -c sorry`. The expected result is `0`.

The last command writes `papers/multiclass-scores/paper.pdf` and prints nothing.

*Statements and Lean names.* The directory is `proofs/EBaMlProofs/MulticlassScores/`. In the table, `Softmax.` stands
for `EBaMlProofs.MulticlassScores.Softmax.` and `Model.` stands for `EBaMlProofs.MulticlassScores.Model.`. `EMC.` stands for `EBaMlKernels.MulticlassCentring.`, in
`proofs/kernels/EBaMlKernels/`. `KMC.` stands for `EBaMlProofs.Kernels.MulticlassCentring.` and `KME.` for
`EBaMlProofs.Kernels.MulticlassCentringError.`, in `proofs/EBaMlProofs/Kernels/`.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Statement*], [*Lean name*], [*File*],
  [Definition 1 (softmax)], [`Softmax.softmax`], [`Softmax.lean`],
  [Definition 2 (prediction)], [`Model.score`, `Model.predict`], [`Model.lean`],
  [Definition 3 (shift and graph)], [`Model.shift`, `Model.mean`, `Model.graph`], [`Model.lean`],
  [Lemma 1 (positive denominator)], [`Softmax.sum_exp_pos`], [`Softmax.lean`],
  [Theorem 1 (shift)], [`Softmax.softmax_add_const`], [`Softmax.lean`],
  [Theorem 2 (only the differences count)], [`Softmax.softmax_eq_iff`], [`Softmax.lean`],
  [Lemma 2 (score of a shift)], [`Model.score_shift`], [`Model.lean`],
  [Theorem 3 (shift of a model)], [`Model.predict_shift`], [`Model.lean`],
  [Theorem 4 (a)], [`Model.graph_mean`], [`Model.lean`],
  [Theorem 4 (b)], [`Model.graph_sub`], [`Model.lean`],
  [Theorem 4 (c)], [`Model.predict_graph`], [`Model.lean`],
  [Definition 4 (the centred scores)], [`EMC.sumScores`, `EMC.rowMeans`, `EMC.centreRows`], [`MulticlassCentring.lean`],
  [Theorem 5 (a)], [`KMC.sum_scores_loop_spec`, `KMC.row_means_loop_spec`, `KMC.row_means_spec`,
    `KMC.centre_rows_loop_spec`, `KMC.centre_rows_spec`, `KMC.centre_scores_spec`], [`MulticlassCentring.lean`],
  [Theorem 5 (b), (c)], [`KME.centreRows_value`, `KME.rust_centre_rows_value`, `KME.centred_difference_error`,
    `KME.centreRows_difference`, `KME.rust_centre_scores_difference`], [`MulticlassCentringError.lean`],
)
