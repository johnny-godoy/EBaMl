#import "report.typ": *

#let rows = results("recourse")
#let datasets = (
  ("german", "German Credit"), ("adult", "Adult"), ("lending-club", "LendingClub"), ("taiwan", "Taiwan default"),
  ("heloc", "HELOC"), ("compas", "COMPAS"),
)
#let methods = (
  ("ebaml", "EBaMl"), ("gam-coach", "GAM Coach"), ("dice-genetic", "DiCE genetic"), ("dice-kdtree", "DiCE KD-tree"),
)
#let variants = (("ebaml-fewest", "EBaMl, fewest changes"), ("ebaml-robust", "EBaMl, robust"))
#let is-ours(key) = key.starts-with("ebaml")

#show: report.with(
  title: "Recourse: EBaMl, GAM Coach and DiCE",
  question: [A model rejects a person. Which tool finds a valid change of the person that is close, small and reliable?],
)

= Summary

FINDINGS

= The original method

GAM Coach @gamcoach finds recourse for a generalized additive model with an integer program. Its authors compare it with
the genetic and the KD-tree method of DiCE @dice. They fit one EBM on each of three datasets, take the test rows that
the model rejects, and ask each method for one plan. They report the distance, the number of changed features and the
failures. @paper gives their numbers.

#figure(
  caption: [The published results of GAM Coach (its Table S1): distance / changed features / failures. The paper uses its own models and splits, so compare the order of the methods, not the numbers.],
  table(
    columns: 4, align: (left, center, center, center),
    table.hline(), table.header([Method], [LendingClub (378 people)], [German (239)], [Adult (400)]), table.hline(),
    [GAM Coach], [0.18 / 2.22 / 0], [1.14 / 2.10 / 0], [1.69 / 2.41 / 0],
    [DiCE genetic], [3.20 / 10.25 / 1], [6.86 / 9.33 / 0], [4.92 / 4.65 / 0],
    [DiCE KD-tree], [3.74 / 10.84 / 6], [7.36 / 9.94 / 0], [5.11 / 4.95 / 0],
    table.hline(),
  ),
) <paper>

= The protocol of this report

*Data.* The three datasets of the paper, and three more: Taiwan credit default, HELOC and COMPAS. Each split is random,
with 20 % of the rows for the test and at most 8000 training rows. Each dataset gives at most 100 rejected test rows.
Class 1 is the good outcome.

*Models.* One EBM without pair terms for each dataset, with the default settings of `interpret` @interpretml. Every
method explains the same model.

*Methods.* GAM Coach 0.1.4, and DiCE with its genetic and its KD-tree method. EBaMl runs in three settings:

- _EBaMl_ minimizes the distance of GAM Coach on the model as it is. This is the like-for-like comparison.
- _EBaMl, fewest changes_ minimizes the number of changed features.
- _EBaMl, robust_ minimizes the distance, but the plan must hold for the 95 % confidence bands of the graphs, and it
  uses only bins with at least 1 % of the training rows.

*Distance.* The distance of the paper for this comparison: the change of a continuous feature divided by its median
absolute deviation, and 1 for each changed category.

*Scores.* No score rests on what a method says about its own plan. Each plan is a whole row, and the script asks the
model for the class of that row. The report adds three measures to the paper:

- _Valid_: the share of people who get a plan that the model accepts.
- _Shortest_: the share of people for whom no other method found a valid plan that is more than 1 % shorter. The packages take slightly
  different values inside the same bin, so an exact comparison would count noise.
- _Refit_: the share of 10 models, each fitted on a bootstrap sample of the training rows, that accept the plan too.
  A plan that only one model accepts is fragile, because a lender fits its model again.

Each interval is a 95 % bootstrap interval over the people.

= One plan for each person

#let charts = datasets.map(((key, name)) => panel(
  name,
  methods.map(((method, label)) => (label, only(rows, dataset: key, scenario: "one-plan", method: method).distance, is-ours(method))),
  low: 0.01, high: 30, ticks: (0.01, 0.1, 1, 10), scale: "log", show-value: value => if value < 0.1 { fixed(value, 3) } else if value < 1 { fixed(value, 2) } else { fixed(value, 1) }, label-width: 2.1cm,
))
#figure(
  caption: [The mean distance of a plan, on a logarithmic scale. A shorter distance is better. EBaMl is in blue.],
  grid(columns: (1fr, 1fr), column-gutter: 14pt, row-gutter: 12pt, ..charts),
) <distance>

#figure(
  caption: [One plan for each person. _Changed_ is the mean number of changed features. _Time_ is the median for one person.],
  table(
    columns: 8, align: (left, left, right, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Valid], [Distance], [Changed], [Shortest], [Refit], [Time]), table.hline(),
    ..datasets.map(((key, name)) => (
      ..(..methods, ..variants).enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, scenario: "one-plan", method: method)
        (
          if position == 0 [#name (#row.people)] else [], label, percent(row.solved / row.people), mean(row.distance), mean(row.changed, digits: 1),
          percent(row.shortest / row.people), share(row.refit_share), duration(row.median_seconds),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <one-plan>

DISCUSSION1

= Features that a person cannot change

GAM Coach lets a person lock a feature. In this scenario every method must leave the immutable features alone, such as
the age. A plan that changes one counts as invalid.

#figure(
  caption: [One plan, with the immutable features locked. _Errors_ counts the people for whom the method raised an exception.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Valid], [Distance], [Shortest], [Refit], [Errors]), table.hline(),
    ..datasets.map(((key, name)) => (
      ..methods.enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, scenario: "limits", method: method)
        (
          if position == 0 { name } else [], label, percent(row.solved / row.people), mean(row.distance),
          percent(row.shortest / row.people), share(row.refit_share), str(row.errors.values().sum(default: 0)),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <limits>

DISCUSSION2

= Five plans for each person

The interface of GAM Coach shows five plans, so that a person can choose. The measure of choice is the diversity of
DiCE: the mean distance between two plans of one person. A larger diversity is not better by itself, because two far
plans can both be out of reach.

#figure(
  caption: [Five plans for each person. _Plans_ is the mean number of valid plans. _Distance_ is that of the shortest one.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Plans], [Invalid], [Distance], [Diversity], [Time]), table.hline(),
    ..datasets.map(((key, name)) => (
      ..methods.enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, scenario: "five-plans", method: method)
        (
          if position == 0 { name } else [], label, fixed(row.plans, 1), str(row.invalid), mean(row.distance),
          mean(row.diversity), duration(row.median_seconds),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <five-plans>

DISCUSSION3

= Models with pair terms

A pair term scores two features together, so a change of one feature moves both. This scenario repeats the one-plan
scenario on models with five pair terms, with #only(rows, dataset: "german", scenario: "pair-terms", method: "ebaml").people people for each dataset.

#figure(
  caption: [One plan for a model with five pair terms.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Valid], [Distance], [Changed], [Shortest], [Time]), table.hline(),
    ..(("german", "German Credit"), ("diabetes", "Diabetes"), ("compas", "COMPAS")).map(((key, name)) => (
      ..methods.enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, scenario: "pair-terms", method: method)
        (
          if position == 0 [#name (#row.people)] else [], label, percent(row.solved / row.people), mean(row.distance),
          mean(row.changed, digits: 1), percent(row.shortest / row.people), duration(row.median_seconds),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <pair-terms>

DISCUSSION4

= Regressors and multiclass classifiers

Three regressors ask for a prediction in the top quarter of the training targets. A multiclass classifier of wines, with
the classes bad, medium and good, asks for the class good. The tasks come from the benchmark of Grinsztajn et al. @grinsztajn. The
paper of GAM Coach describes an extension to multiclass models, but its package has none.

#let kinds = results("model_kinds")
#figure(
  caption: [One plan for each row, for other kinds of model.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Task], [Method], [Valid], [Distance], [Changed], [Shortest], [Time]), table.hline(),
    ..kinds.map(row => row.dataset).dedup().map(key => (
      ..where(kinds, dataset: key).enumerate().map(((position, row)) => (
        if position == 0 [#("reg_num/abalone": "Abalone", "reg_num/Bike_Sharing_Demand": "Bike sharing", "reg_num/house_sales": "House sales", "reg_num/wine_quality": "Wine, 3 classes").at(key) (#row.people)] else [],
        methods.to-dict().at(row.method), percent(row.solved / row.people), mean(row.distance), mean(row.changed, digits: 1),
        percent(row.shortest / row.people), duration(row.median_seconds),
      )).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <kinds>

DISCUSSION5

= Limits

- The rows of LendingClub are a balanced sample of a public copy of the data. A model of the unbalanced rows rejects
  almost nobody: 8 of 5455 test rows.
- The time of EBaMl covers every local fact, with the sufficient reason. The time of the other tools covers the plan only.
- The robust setting optimizes for the confidence bands, and the refits measure something close to it. The other methods
  do not aim at this score.
- DiCE is model-agnostic. It works for any classifier, and an additive model gives EBaMl and GAM Coach an advantage that
  DiCE cannot use. Its genetic method draws at random, and each person gets one run.
- EBaMl proves that a plan is the cheapest only in some cases, and its result says so (`minimality`). This report
  compares the plans that the tools return, not the proofs.
- COMPAS and HELOC are here for their data. A change of a person's record is not advice that a person can follow.
- No person judged a plan. GAM Coach has a study with 41 people, and a paper on recourse needs one too.

= How to run it again

```bash
uv sync --group comparison
uv run --group comparison python benchmark/run.py comparison recourse model_kinds
```
