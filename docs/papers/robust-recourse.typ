// Literature review: a draft for the authors. The documentation site does not publish it.
// Compile from the root of the repository: typst compile --root . docs/papers/robust-recourse.typ

#import "/proofs/papers/style.typ": paper

#let review-table = (stroke: 0.4pt + luma(160), inset: 5pt, align: left)
#show table: it => block(breakable: false, it)
#show: paper.with(title: "Exact and robust recourse for EBMs")

#align(center)[
  #text(size: 17pt, weight: "bold")[Exact and robust recourse for EBMs]
  #v(0.4em)
  #text(size: 11pt)[Related work and open points]
]

#v(1em)

This review covers the paper on the recourse plans of EBaMl. `README.md` says how much of each source we read.

= Recourse and its assumptions

A recourse plan is a set of feature changes that flips the decision of a model. DiCE made sets of diverse
counterfactuals common @mothilal2020dice. Barocas et al. name what such a plan assumes: a change of a feature maps to
an action, the features have comparable scales, and the model is stable over time @barocas2020hidden.

Two later results question the format itself. Kothari et al. show that some people have no recourse at all, and they
give a method that verifies this from the set of points that a person can reach @kothari2024reachable. Upadhyay et al.
compare counterfactuals with reason codes in experiments with people. Both give comparable success at the second
application, and reason codes give better outcomes when unknown circumstances have a high impact
@upadhyay2025counterfactual.

= Exact recourse

GAM Coach is the closest work @wang2023gamcoach. Its integer program for EBMs already has these parts:

#table(
  columns: (1fr, 1.3fr),
  ..review-table,
  table.header([*Part*], [*Place in the paper of GAM Coach*]),
  [A cheapest plan for a binary EBM, with pair terms], [Section 4.2, Appendix A.4],
  [Regression], [Appendix A.6],
  [Several classes], [Appendix A.7],
  [Difficulty, ranges, a cap on the changes], [Section 4.3],
  [Diverse plans, by a constraint that blocks each earlier plan], [Appendix A.8],
)

_The paper on EBaMl cannot claim this formulation as new._ The package of GAM Coach has no multiclass extension, and
`benchmark/comparison/reports/recourse.typ` finds cases where the package misses the shortest plan. These are
differences between implementations. They support a claim about correct results, not a claim about a new model.

For tree ensembles, OCEAN gives a mixed-integer program @parmentier2021ocean. Khouna et al. compare constraint
programming, MaxSAT and mixed-integer programming for the same task @khouna2026cpcf. An EBM is a sum of small tables
and an easier case, so these methods are context and not direct rivals.

= Complexity

With equal costs, the smallest change of an additive model over enumerable inputs takes polynomial time
@bassan2025additive. The same holds for perceptrons @barcelo2020model. With other costs, one margin already gives a
knapsack problem. The authors of GAM Coach call their problem "a variation of Knapsack Problems" (Appendix A.4), and
they give no hardness theorem @wang2023gamcoach.

Pawelczyk et al. also use a reduction from the knapsack problem, but for another question: which training points to
delete so that recourse becomes invalid @pawelczyk2023forgotten. It is not a result about the cost of a plan. Present
Theorem 5 of `proofs/papers/recourse/paper.typ` as a short proposition with a machine-checked reduction, and not as a
main result.

= Robustness to a change of the model

A plan is of no use if the lender fits the model again and rejects it. The methods differ in the set of models that must
accept the plan:

#table(
  columns: (1fr, 1.1fr, 1.3fr),
  ..review-table,
  table.header([*Method*], [*Set of models*], [*Guarantee*]),
  [Forel et al. @forel2022noise],
  [New fits of a random ensemble on the same data],
  [Statistical, through a higher threshold on the score],
  [RobX @dutta2022robx], [Models near the first one, through a measure of stability], [A test on the measure],
  [BetaRCE @stepka2025betarce], [Any change of the model that can be sampled], [A probability that the user sets],
  [ElliCE @turbal2025ellice], [An ellipsoid that approximates the Rashomon set], [Provable over the ellipsoid],
  [Consensus flow @kostrzewa2026consensus], [40 bootstrap models], [A share of the models that must agree],
)

_The idea that an ensemble must agree on a plan is published._ The method of Forel et al. is the closest one. They show
that a plan just past the threshold of a bagged ensemble has a validity near 50 % after a new fit. Their robust
threshold raises the validity for a small increase of the distance.

The consensus method is close too, because a user sets the share of bootstrap models that must agree. It trains a
generative model for this. We found no work that uses the outer bags that an EBM already holds. This use has two
advantages that the paper can test: it needs no more fits, and the constraint stays inside an exact integer program.

= How the literature measures robustness

Kostrzewa and Zięba test six robust methods and two baselines against eight kinds of model change
@kostrzewa2026which. Three of their points apply here:

+ The kinds of change differ in size. Bootstrap refits change 4.9 % of the test predictions, and bounded changes of the
   parameters change 0.95 %. Report this share for each kind of change.
+ Report robustness with the share of people who get a plan and with the distance, because a farther plan is often a
   safer one.
+ Plot the robustness against the distance. The authors do so for each dataset, so a reviewer can expect the same
   figure.

Their study has neural networks only, so its numbers do not transfer to EBMs. ElliCE also discusses the price of
robustness as a longer distance @turbal2025ellice.

= What the results of EBaMl show so far

These numbers come from `benchmark/comparison/results/recourse.json`, for one plan for each person. _Accepted_ is the
mean share of ten bootstrap refits that accept the plan.

#table(
  columns: (auto, 1fr, 1fr, 1fr, 1fr),
  ..review-table,
  table.header(
    [*Dataset*],
    [*GAM Coach, accepted*],
    [*EBaMl robust, accepted*],
    [*GAM Coach, distance*],
    [*EBaMl robust, distance*],
  ),
  [Adult], [72 %], [97 %], [1.72], [2.71],
  [LendingClub], [82 %], [97 %], [1.02], [1.80],
  [COMPAS], [69 %], [98 %], [1.04], [4.05],
  [German Credit], [57 %], [88 %], [0.78], [1.54],
  [Taiwan], [62 %], [71 %], [1.81], [3.31],
  [HELOC], [74 %], [76 %], [1.87], [3.35],
)

The robust plans are longer on each dataset. On HELOC the distance grows by 79 % and the acceptance by two points only.
The table does not show whether the bags help, because a longer plan toward a higher score can have the same effect. A
comparison at equal distance must answer this question before the paper makes a claim.

= What the paper can claim

#table(
  columns: (1fr, 1.1fr, 1.3fr),
  ..review-table,
  table.header([*Claim*], [*State of the literature*], [*Wording that the evidence supports*]),
  [An integer program for plans with limits, pair terms and classes],
  [Published @wang2023gamcoach],
  ["We build on the integer program of GAM Coach."],
  [Other costs make one margin NP-hard],
  [A known link to the knapsack, with no theorem found],
  ["We give a short machine-checked reduction."],
  [The outer bags make plans robust],
  [The idea is published @forel2022noise, the use of the bags of an EBM was not found],
  ["We use the bags of a fitted EBM as the robustness set, with no more fits."],
)

The third claim is the center of the paper. It stands or falls with the experiment at equal distance.

= Work before a submission

- Add a baseline that asks for a higher score on the model as it is. It is the threshold of Forel et al. in its simplest
  form, and it tests whether the bags add anything.
- Add RobX and BetaRCE, which do not need the gradient of a model. The theory of ElliCE is for linear models and for the
  last layer of a network, so check first whether it can apply to an EBM.
- Trace the acceptance against the distance for each method, and compare the methods at equal distance.
- Refit with new seeds, with bootstrap samples and with data of a later period. Report the share of changed predictions.
- Check a sample of the plans with the exact mode of SCIP @hojny2025scip.
- Decide whether the paper claims a benefit for people. GAM Coach has a study with 41 people @wang2023gamcoach.

#bibliography("references.bib", title: "References", style: "ieee")
