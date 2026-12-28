// Literature review: a draft for the authors. The documentation site does not publish it.
// Compile from the root of the repository: typst compile --root . docs/papers/verified-explainer.typ

#import "/proofs/papers/style.typ": paper

#let review-table = (stroke: 0.4pt + luma(160), inset: 5pt, align: left)
#show table: it => block(breakable: false, it)
#show: paper.with(title: "A verified explainer, from theorem to running code")

#align(center)[
  #text(size: 17pt, weight: "bold")[A verified explainer, from theorem to running code]
  #v(0.4em)
  #text(size: 11pt)[Related work and open points]
]

#v(1em)

This review covers the paper on the proofs and the Rust kernels of EBaMl. `README.md` says how much of each source we
read.

= Explanations with a guarantee

A sufficient reason is a set of features whose values fix the prediction, whatever the values of the other features
are. The literature also calls it an abductive explanation or a prime implicant explanation. Ignatiev et al. compute
such explanations with a reasoning engine @ignatiev2019abduction. Anchors gives a similar rule, but it estimates the
precision from samples and gives no guarantee @ribeiro2018anchors.

Barceló et al. compare classes of models by the complexity of explaining them @barcelo2020model. For a multilayer
perceptron, the minimum sufficient reason is $Sigma_2^p$-complete. For a perceptron, it takes polynomial time
(Proposition 6), and so does the smallest change that flips the decision (Proposition 5).

= Sorting is a known algorithm

For one margin, a greedy choice in the order of the contributions gives a smallest sufficient reason. The literature
has this result for four classes of models:

#table(
  columns: (1fr, 1.1fr, 1.3fr),
  ..review-table,
  table.header([*Model*], [*Result*], [*Source*]),
  [Perceptrons],
  [Polynomial time for both the smallest reason and the smallest change],
  [@barcelo2020model, Propositions 5 and 6],
  [Naive Bayes and linear classifiers], [A smallest reason in log-linear time], [@marquessilva2020naive],
  [Additive models over enumerable inputs],
  [Polynomial time for both, with Algorithms 1 and 2],
  [@bassan2025additive, Proposition 1, Lemmas 3 and 5],
  [Neural additive models],
  [A smallest reason with a logarithmic number of verifier queries, after a sort],
  [@bassan2026nam],
)

An EBM without pair terms has a finite number of bins, so it is an additive model over an enumerable input. The third
row therefore covers both algorithms of EBaMl for one margin: the sufficient reason and the counterfactual with the
fewest changes. _The paper cannot claim either algorithm as new._ It can claim the machine-checked proof and its link to
the code that runs.

= Several margins

A multiclass classifier has one margin for each rival class. A set is sufficient if it keeps every margin positive.

_A set that is only irreducible stays easy._ Cooper and Marques-Silva define classifiers that combine several
thresholds with "and" @cooper2021tractability. Their Proposition 4 gives a greedy that finds an irreducible reason in
polynomial time when each threshold function is easy to minimize. The margins of a multiclass additive model have this
form.

_A smallest set is a different problem._ The sources disagree about it, or state it with no proof:

- FAME writes the problem as a knapsack with one constraint for each rival class. It says that the problem "is NP-hard"
  for more than two classes (Section 4.3), with no reduction and no citation @boumazouza2026fame.
- OPTIMUS-Prime says that "no single static ordering is available" for several classes. It gives an integer program and
  greedy rules, and no hardness result @hoarau2026optimus.
- Bassan et al. (neural additive models) replace the rivals by their maximum, $f_t - max_(j != t) f_j$, and apply the
  sorting algorithm (Appendix E.1). They give no proof for this case @bassan2026nam.
- Bassan et al. (additive models) say that membership results, polynomial time included, "apply similarly in both
  single- and multi-output configurations" (Appendix D) @bassan2025additive.
- Refaeli et al. replace the margin by one constraint for each rival (Appendix D.1), and state no complexity for this
  case. Their hardness result is about interactions of features @refaeli2026interactions.

Our reading of these sources is as follows. The maximum of the rivals is not a sum over the features, so the exchange
argument of the sorting proof does not apply to it. Theorem 8 of `proofs/papers/local-explanations/paper.typ` maps each
instance of Set Cover to a multiclass additive classifier with two bins for each feature. If the number of classes is
part of the input, the smallest sufficient reason is therefore NP-hard. The statement of Appendix D then cannot hold for
this query as a transfer of polynomial time, unless P = NP. The paper must say this with care, because the authors may
have a fixed number of classes in mind.

Theorem 9 of the same paper also keeps the approximation ratio. With the result of Dinur and Steurer, no
polynomial-time algorithm has the ratio $(1 - alpha) ln m$ for $m$ rival classes, unless P = NP. We found no such
bound for sufficient reasons in the sources.

== Two margins

A fixed number of margins that is larger than one is an open point of `docs/plans/hardness-proof-completion.md`. The
closest source is the work on linear models with a reject option @fernandes2026reject. A rejected instance must stay
between two thresholds, which gives two constraints. The authors solve an integer program, call the formulation
"NP-hard in theory", and give no reduction.

_The following argument is ours. Lean does not check it, and no reviewer has read it._ It suggests that two margins are
already NP-hard when the scores are written in binary:

+ Take $2k$ natural numbers $x_i$ with the sum $2T$. The question whether $k$ of them have the sum $T$ is the partition
   problem with equal sizes, which is NP-complete.
+ Let $M$ be the largest $x_i$. Give feature $i$ the gains $M + x_i$ and $M - x_i$ for the two margins. Both are at
   least zero.
+ Let the two margins need gains of more than $k M + T - 1\/2$ and $k M - T - 1\/2$.
+ A sufficient set with $f$ features has gains that add up to $2 f M$ over the two margins. The gains are integers, so
   they must be at least $k M + T$ and $k M - T$, and $f >= k$ follows.
+ If $f = k$, the first margin gives a sum of at least $T$, and the second one gives a sum of at most $T$. So a
   sufficient set of at most $k$ features exists exactly when the partition exists.

A classifier with three classes and two bins for each feature has these gains, by the construction of Theorem 8. We
compared the claim with a full enumeration on 400 random classifiers with up to eight features, and the two agreed on
each one. This is a test and not a proof. A dynamic program over the integer gains solves the problem in
pseudo-polynomial time for a fixed number of margins, so the hardness here is weak.

= Explainers with a machine-checked proof

The closest work is by Hurault and Marques-Silva. They prove algorithms that explain monotonic classifiers in Coq, and
they extract code from the proofs @hurault2023certified. Contet et al. extend the approach to the enumeration of
explanations, with extracted OCaml code @contet2025enumeration. We could not open either full text. Before the paper
states a difference, read how each one treats numbers and rounding.

Two other results limit what the paper can call a first:

- Certigrad proves a machine learning system in Lean over the real numbers. It then runs a floating-point version, and
  says that this step "technically invalidates the specification" @selsam2017certigrad.
- Murray certifies the robustness of neural networks for their floating-point execution, with a theory in Rocq
  @murray2026rounding. This work covers rounding with a proof assistant. It certifies robustness and does not
  compute explanations.

EBaMl uses another route: Charon and Aeneas translate the Rust code that runs into Lean @ho2022aeneas, and a theorem
says that the translation computes the kernel of the proof. An experience report uses the same tools for cryptographic
code and names the limits of the translation @klaus2026rustlean.

= Rounding breaks guarantees

The need for a proof about binary64 numbers is not theoretical. Jia and Rinard find inputs that refute the claims of a
complete verifier, because the verifier ignores rounding @jia2021exploiting. Zombori et al. build networks for which a
complete verifier reports a wrong robustness @zombori2021fooling. Jin et al. attack certified radii in the same way,
for linear classifiers too @jin2024around.

The solvers have the same weakness. Eifler and Gleixner write that rounding errors in a mixed-integer solver can give
"incorrect claims of optimality" @eifler2021exact. SCIP 10 has an exact mode for rational data, and it can write a
certificate @hojny2025scip. EBaMl trusts the certificate of its solver, so this mode is a way to check its results.

= The size of an explanation

Bounia and Koriche write that abductive explanations "are often too large to be interpretable" @bounia2023approx.
They reduce the size and accept a probability in place of a guarantee. The results of EBaMl show the same problem: the
mean size is 8.8 of 20 features on German Credit and 13.9 of 22 on HELOC
(`benchmark/comparison/results/reasons.json`). The paper should report the sizes and not hide them.

= What the paper can claim

#table(
  columns: (1fr, 1.1fr, 1.3fr),
  ..review-table,
  table.header([*Claim*], [*State of the literature*], [*Wording that the evidence supports*]),
  [Sorting gives a smallest reason and a smallest change for one margin],
  [Published],
  ["We mechanize a known algorithm in Lean 4 for binned additive models."],
  [The multiclass case is NP-hard],
  [Stated with no proof @boumazouza2026fame],
  ["We prove the hardness that earlier work states or leaves open, and a bound on the approximation."],
  [The proof covers the code that runs, with rounding],
  [Not found for an explainer],
  [
    "To our knowledge, this is the first explainer whose deployed kernels have a machine-checked proof that includes
    binary64 rounding."
  ],
)

The third row needs a check of the two Coq papers first. State the trusted base next to it: Charon, the fork of
Aeneas, the Rust compiler, PyO3 and the Lean model of binary64.

= Work before a submission

- Read the full texts of @hurault2023certified and @contet2025enumeration.
- Prove the reduction for two margins in Lean, or leave it out.
- Compare the kernels with an evaluator in exact rational arithmetic, and count the wrong and the uncertified answers.
- Build EBMs with near ties on purpose, as Zombori et al. do for networks.
- Compare the solver with the adaptive greedy rules of OPTIMUS-Prime and the greedy of FAME for several classes.

#bibliography("references.bib", title: "References", style: "ieee")
