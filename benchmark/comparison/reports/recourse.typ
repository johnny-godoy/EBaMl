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

#let row-of(dataset, method, scenario: "one-plan") = only(rows, dataset: dataset, scenario: scenario, method: method)
#let total(method, field, scenario: "one-plan") = where(rows, method: method, scenario: scenario).map(row => row.at(field)).sum()
#let ratios(method) = datasets.map(((key, _)) => row-of(key, method).distance.mean / row-of(key, "ebaml").distance.mean)
#let late(row) = row.errors.at("TimeLimitError", default: 0)
// the time of EBaMl for five plans as a multiple of that of GAM Coach, in this run and in an earlier run on slightly different models
#let earlier-rows = results("earlier/recourse")
#let five-plans-time(rows, dataset) = {
  let seconds(method) = only(rows, dataset: dataset, scenario: "five-plans", method: method).median_seconds
  seconds("ebaml") / seconds("gam-coach")
}
#let other-times = (rows, earlier-rows).map(run => datasets.filter(((key, _)) => key != "german").map(((key, _)) => five-plans-time(run, key))).flatten()
#let german-times = (earlier-rows, rows).map(run => fixed(five-plans-time(run, "german"), 1))
// the share of the median time of one robust plan that the shortcut saves
#let saved-by-shortcut(dataset) = percent(1 - row-of(dataset, "ebaml-robust-shortcut").median_seconds / row-of(dataset, "ebaml-robust").median_seconds)
// the most seconds that the shortcut saves for one robust plan outside Taiwan
#let most-saved-elsewhere = calc.max(..datasets.filter(((key, _)) => key != "taiwan").map(((key, _)) => row-of(key, "ebaml-robust").median_seconds - row-of(key, "ebaml-robust-shortcut").median_seconds))
// how much longer the mean plan of the shortcut is than that of the exact robust setting, as a share
#let extra-of-shortcut(scenario) = calc.max(..datasets.map(((key, _)) => row-of(key, "ebaml-robust-shortcut", scenario: scenario).distance.mean / row-of(key, "ebaml-robust", scenario: scenario).distance.mean - 1))
#let refit(dataset, method, scenario: "one-plan") = percent(row-of(dataset, method, scenario: scenario).refit_share.mean)

#show: report.with(
  title: "Recourse: EBaMl, GAM Coach and DiCE",
  question: [A model rejects a person. Which tool finds a valid change of the person that is close, small and reliable?],
)

= Summary

- *EBaMl and GAM Coach find equally short plans.* Each one solves all #total("ebaml", "people") people of the main scenario. No other method finds a plan that is more than 1 % shorter than that of EBaMl, and GAM Coach is longer for #(total("gam-coach", "people") - total("gam-coach", "shortest")) people. A paper cannot claim shorter plans than GAM Coach on additive models.
- *Both are far ahead of DiCE.* The mean distance of its genetic method is #fixed(calc.min(..ratios("dice-genetic")), 0) to #fixed(calc.max(..ratios("dice-genetic")), 0) times that of EBaMl. This repeats the result of the
  paper of GAM Coach on three more datasets.
- *One plan takes about as long with both tools:* at most #duration(calc.max(..where(rows, scenario: "one-plan", method: "ebaml").map(row => row.median_seconds))) with EBaMl and #duration(calc.max(..where(rows, scenario: "one-plan", method: "gam-coach").map(row => row.median_seconds))) with GAM Coach (medians), and EBaMl computes more facts in that time. For five
  plans, EBaMl takes #fixed(calc.min(..other-times), 1) to #fixed(calc.max(..other-times), 1) times as long as GAM Coach, and the two are level on German Credit.
- *A shortest plan is fragile, for both tools.* Between #percent(1 - calc.max(..datasets.map(((key, _)) => row-of(key, "ebaml").refit_share.mean))) and #percent(1 - calc.min(..datasets.map(((key, _)) => row-of(key, "ebaml").refit_share.mean))) of the refitted models reject the plan of EBaMl. The plans of GAM Coach hold
  about as often. The robust setting of EBaMl raises this share on every dataset, for a longer plan.
- *A shortcut with a stated bound saves time where the exact search is slow.* The robust setting on Taiwan takes #duration(row-of("taiwan", "ebaml-robust").median_seconds) with the exact search
  and #duration(row-of("taiwan", "ebaml-robust-shortcut").median_seconds) with a shortcut of 5 % (medians). On each other dataset, the shortcut saves at most #duration(most-saved-elsewhere).
- *A plan can move a feature to a code of a missing record.* On HELOC, #row-of("heloc", "ebaml").to_missing of #row-of("heloc", "ebaml").people people get such a plan from EBaMl, and #row-of("heloc", "gam-coach").to_missing from GAM Coach. Each tool has an option that prevents it.
- *EBaMl covers more models.* It gives a valid plan for every row of three regressors and of a multiclass classifier. GAM Coach has no
  multiclass models, and DiCE returns invalid plans.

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

*Methods.* GAM Coach 0.1.4, and DiCE with its genetic and its KD-tree method. EBaMl runs in four settings:

- _EBaMl_ minimizes the distance of GAM Coach on the model as it is. This is the like-for-like comparison.
- _EBaMl, fewest changes_ minimizes the number of changed features.
- _EBaMl, robust_ minimizes the distance, but each outer bag of the EBM must accept the plan too
  (`accepted_by_bags`), and it uses only bins with at least 1 % of the training rows.
- _EBaMl, robust, shortcut_ is the robust setting with `MipCover(extra_cost=0.05)`: the solver stops when it proves that the plan
  costs at most 5 % more than the cheapest one. It runs in the scenarios with one plan and with five plans, and @shortcut has its results.

*Distance.* The distance of the paper for this comparison: the change of a continuous feature divided by its median
absolute deviation, and 1 for each changed category.

*Scores.* No score rests on what a method says about its own plan. Each plan is a whole row, and the script asks the
model for the class of that row. The report adds three measures to the paper:

- _Valid_: the share of people who get a plan that the model accepts.
- _Shortest_: the share of people for whom no other method found a valid plan that is more than 1 % shorter. The packages take slightly
  different values inside the same bin, so an exact comparison would count noise.
- _Refit_: the share of 10 models, each fitted on a bootstrap sample of the training rows, that accept the plan too.
  A plan that only one model accepts is fragile, because a lender fits its model again.

*Time limit.* Each call gets 10 seconds, and 120 seconds for a model with pair terms. The genetic method of DiCE has no
limit of its own, and it does not end for some people. A call that reaches the limit counts as a failure, and the tables
name these failures. The solver of EBaMl gets the same limit in place of its default.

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
  caption: [One plan for each person. _Changed_ is the mean number of changed features. _Time_ is the median for one person. The distance, the changes and the refits are means over the solved people.],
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

*EBaMl and GAM Coach.* Both solve an integer program on the same scores, so equal distances are the expected result. The gap on Taiwan
comes from #(row-of("taiwan", "gam-coach").people - row-of("taiwan", "gam-coach").shortest) people for whom GAM Coach gives a longer plan. A likely cause is a shortcut in its code: it drops a bin of a continuous feature
when a closer bin gains almost the same score, and its comments say that it can then miss the shortest plan. The report did not turn the shortcut off to test this.

*DiCE.* Its two methods change #fixed(row-of("compas", "dice-genetic").changed.mean, 0) to #fixed(row-of("heloc", "dice-kdtree").changed.mean, 0) features for a person, where EBaMl changes #fixed(row-of("german", "ebaml").changed.mean, 0) to #fixed(row-of("taiwan", "ebaml").changed.mean, 0). The KD-tree method
solves few people on LendingClub and Taiwan, but #late(row-of("lending-club", "dice-kdtree")) and #late(row-of("taiwan", "dice-kdtree")) of these failures are calls that reach the time limit
of this report. *They are an artefact of the limit and not a failure of the method.* Compare its distances on the other four datasets only.

*Fewest changes.* This setting changes #fixed(row-of("german", "ebaml-fewest").changed.mean, 1) features on German Credit and #fixed(row-of("heloc", "ebaml-fewest").changed.mean, 1) on HELOC, and it ignores the distance. On Adult it
picks a large capital gain. Most people have no capital gain, so the median absolute deviation is 0, the distance uses 1 in its place, and the
number becomes huge. GAM Coach and DiCE use the same rule. A distance on Adult therefore depends on this choice.

*Fragile plans.* A shortest plan stops just past the decision boundary, so a small change of the model undoes it. Two plans can cost the same, and one of them passes
the boundary by more. Among equally short plans, EBaMl takes the one with the most room for a change of the scores. On LendingClub, #refit("lending-club", "ebaml") of the refitted models accept its
plans, and #refit("lending-club", "gam-coach") accept those of GAM Coach. The robust setting
raises the share on Adult to #refit("adult", "ebaml-robust") and on COMPAS to #refit("compas", "ebaml-robust"), for a longer distance. On HELOC the gain is small: #refit("heloc", "ebaml-robust") against #refit("heloc", "ebaml"). An outer bag is a whole model, so
it moves all scores together, as a refit does. The confidence bands of the graphs describe each score alone.
The robust setting costs time and some plans. With the immutable features of COMPAS locked, it gives a plan to #row-of("compas", "ebaml-robust", scenario: "limits").solved of #row-of("compas", "ebaml-robust", scenario: "limits").people people, and the plain setting to
#row-of("compas", "ebaml", scenario: "limits").solved. On Taiwan, one robust plan takes #duration(row-of("taiwan", "ebaml-robust").median_seconds), and #row-of("taiwan", "ebaml-robust", scenario: "five-plans").solved of #row-of("taiwan", "ebaml-robust", scenario: "five-plans").people people get five robust plans inside the time limit.

= Features that a person cannot change

GAM Coach lets a person lock a feature. In this scenario every method must leave the immutable features alone, such as
the age. A plan that changes one counts as invalid. Taiwan has
no names for its columns, so nothing is locked there, and its rows repeat the scenario above.

#figure(
  caption: [One plan, with the immutable features locked. _Errors_ counts the people for whom the method raised an exception, and _Late_ those of them who reached the time limit.],
  table(
    columns: 8, align: (left, left, right, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Valid], [Distance], [Shortest], [Refit], [Errors], [Late]), table.hline(),
    ..datasets.map(((key, name)) => (
      ..methods.enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, scenario: "limits", method: method)
        (
          if position == 0 { name } else [], label, percent(row.solved / row.people), mean(row.distance),
          percent(row.shortest / row.people), share(row.refit_share), str(row.errors.values().sum(default: 0)), str(late(row)),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <limits>

EBaMl and GAM Coach stay equal. On COMPAS both leave out the same number of people, #(row-of("compas", "ebaml", scenario: "limits").people - row-of("compas", "ebaml", scenario: "limits").solved) of #row-of("compas", "ebaml", scenario: "limits").people, and no other method finds a
valid plan for any of those people. The KD-tree method looks for training rows that agree with the person on each locked
feature, so it often finds none: it raises an exception for #(row-of("german", "dice-kdtree", scenario: "limits").errors.values().sum()) of #row-of("german", "dice-kdtree", scenario: "limits").people people on German Credit. The genetic
method fails for #(row-of("compas", "dice-genetic", scenario: "limits").people - row-of("compas", "dice-genetic", scenario: "limits").solved) people on COMPAS, and #late(row-of("compas", "dice-genetic", scenario: "limits")) of them reached the time limit.

= Codes of missing records

HELOC writes -8 for a record that has no value, such as the months since the last delinquency of a person who has none, and -7 for a similar case. A model gives these codes a score of their own, so a
plan can move a feature to a code. No person can do that. This scenario gives each tool the option that prevents it: `missing_codes` of EBaMl, `feature_ranges` of
GAM Coach and `permitted_range` of DiCE.

#figure(
  caption: [One plan for each person of HELOC. _To a code_ counts the people whose plan moves a feature to a code of a missing record.],
  table(
    columns: 7, align: (left, right, right, right, right, right, right),
    table.hline(),
    table.header([], table.cell(colspan: 2)[Default], table.cell(colspan: 4)[With the option], [Method], [To a code], [Distance], [To a code], [Valid], [Distance], [Errors]),
    table.hline(),
    ..methods.map(((method, label)) => {
      let free = row-of("heloc", method)
      let row = row-of("heloc", method, scenario: "missing-codes")
      (
        label, str(free.to_missing), mean(free.distance), str(row.to_missing), percent(row.solved / row.people), mean(row.distance),
        str(row.errors.values().sum(default: 0)),
      )
    }).flatten(),
    table.hline(),
  ),
) <codes>

With the option, EBaMl and GAM Coach still find a plan for everybody, and the plan is longer because the free move to a code is gone. DiCE raises an
exception for a person who has a code now, because the code is outside the permitted range.

= Five plans for each person

The interface of GAM Coach shows five plans, so that a person can choose. The measure of choice is the diversity of
DiCE: the mean distance between two plans of one person. A larger diversity is not better by itself, because two far
plans can both be out of reach.

#figure(
  caption: [Five plans for each person. _Plans_ is the mean number of valid plans. _Distance_ is that of the shortest one, over the solved people. _Late_ counts the calls that reached the time limit.],
  table(
    columns: 7, align: (left, left, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Plans], [Distance], [Diversity], [Late], [Time]), table.hline(),
    ..datasets.map(((key, name)) => (
      ..methods.enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, scenario: "five-plans", method: method)
        (
          if position == 0 { name } else [], label, fixed(row.plans, 1), mean(row.distance),
          mean(row.diversity), str(late(row)), duration(row.median_seconds),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <five-plans>

No method returns an invalid plan in this scenario. EBaMl and GAM Coach give five plans to everybody. Their diversity is about equal. EBaMl is faster on every dataset except
German Credit in two runs of this suite. Its search is exact: a dynamic program finds the plans, and the solver takes over only if that program grows too large. The plans of DiCE are more diverse on most datasets, and also much farther from the
person.

*The time on German Credit is level.* EBaMl takes #german-times.first() times as long as GAM Coach in the earlier run, and #german-times.last() times as long in this one. The earlier run
fits the models with AVX-512 instructions, so its models differ slightly from those of this run. The order of the tools changes with the run. Do not claim a faster or a slower tool from this dataset. EBaMl runs its search again
for each plan, so its time grows with the number of plans.

= An exact search or a shortcut

The searches of EBaMl are exact by default. A model of one margin, which is the main scenario, needs no shortcut: its search is as fast as that of GAM Coach.
The robust setting is harder, because each outer bag adds a margin. There `MipCover(extra_cost=0.05)` lets the solver stop early. GAM Coach takes a
shortcut too, but it gives no bound and does not mark the plan. EBaMl marks the plan with `WITHIN_EXTRA_COST`, and a text for the
person does not call it the cheapest.

#figure(
  caption: [The robust setting with the exact search and with the shortcut of 5 %. _Solved_ counts the people with a full answer. _Distance_ is that of the shortest plan. _Refit_ is a mean over the solved people.],
  table(
    columns: 10, align: (left, left, right, right, right, right, right, right, right, right),
    table.hline(),
    table.header([], [], ..([Solved], [Distance], [Refit], [Time]).map(name => table.cell(colspan: 2, align: center, name)), [Plans], [Dataset], ..range(4).map(_ => ([exact], [shortcut])).flatten()),
    table.hline(),
    ..(("one-plan", "1"), ("five-plans", "5")).map(((scenario, count)) => (
      ..datasets.enumerate().map(((position, (key, name))) => {
        let pair = ("ebaml-robust", "ebaml-robust-shortcut").map(method => row-of(key, method, scenario: scenario))
        (
          if position == 0 { count } else [], name, ..pair.map(row => str(row.solved)), ..pair.map(row => fixed(row.distance.mean, 2)),
          ..pair.map(row => percent(row.refit_share.mean)), ..pair.map(row => duration(row.median_seconds)),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <shortcut>

*What the shortcut saves.* For one plan, it matters on Taiwan, where it saves #saved-by-shortcut("taiwan") of the median time. It saves #saved-by-shortcut("heloc") on HELOC, #saved-by-shortcut("compas") on COMPAS and #saved-by-shortcut("lending-club") on LendingClub,
but the exact search takes less than a second there. On German Credit and Adult it saves nothing.
For five plans, it saves the largest share on HELOC. It does not help more people of Taiwan inside the time limit: it solves #row-of("taiwan", "ebaml-robust-shortcut", scenario: "five-plans").solved of them, and the exact search solves #row-of("taiwan", "ebaml-robust", scenario: "five-plans").solved.

*What it costs.* The mean plan is at most #percent(extra-of-shortcut("one-plan"), digits: 1) longer than that of the exact setting for one plan, and #percent(extra-of-shortcut("five-plans"), digits: 1) for the shortest of five plans. This compares the plans that each setting returns. The solver has half of the time limit for one robust plan, and many
of the people of Taiwan reach that limit with the exact setting, so some of its plans can be longer than the shortest one. The shares of the refits that accept the plan differ by at most
#calc.round(100 * calc.max(..datasets.map(((key, _)) => calc.abs(row-of(key, "ebaml-robust").refit_share.mean - row-of(key, "ebaml-robust-shortcut").refit_share.mean)))) percentage points for one plan.

*What it does not do.* The bound holds only if the solver proves it inside the time limit. For the hardest people of Taiwan,
both settings can reach the time limit. Both then mark their plan as `UNPROVED`, and the plan of the shortcut can be longer than its bound.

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

EBaMl finds the shortest plan for every person. GAM Coach misses it for #(where(rows, scenario: "pair-terms", method: "gam-coach").map(row => row.people - row.shortest).sum()) of #where(rows, scenario: "pair-terms", method: "gam-coach").map(row => row.people).sum() people, and #late(row-of("diabetes", "gam-coach", scenario: "pair-terms")) of them reached the limit of 120 seconds, so its mean
distance on Diabetes leaves out that hard case. EBaMl is faster on all three datasets.

*The limit of this scenario is longer than the default.* The solver of EBaMl stops after 10 seconds by default. A larger model can reach that limit. Its plan then has the mark `UNPROVED`, and the texts for the person do not call it the
cheapest. `MipCover(time_limit=...)` raises the limit.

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

EBaMl and GAM Coach agree on most rows of the regressors too. The genetic method of DiCE gives #where(kinds, dataset: "reg_num/abalone", method: "dice-genetic").first().invalid of #where(kinds, dataset: "reg_num/abalone", method: "dice-genetic").first().people people of Abalone a row whose prediction is not in the asked
range. EBaMl and GAM Coach return no such row. On the wines, only EBaMl and DiCE apply.

= Limits

- The rows of LendingClub are a balanced sample of a public copy of the data. A model of the unbalanced rows rejects
  almost nobody.
- The refits are bootstrap samples of the same data. A lender that fits on new data can move its model more.
- The time of EBaMl covers every local fact, with the sufficient reason. The time of the other tools covers the plan only.
- The robust setting asks the outer bags, which are samples of the training rows. The refits are bootstrap samples of the same rows, so they
  measure something close to it. The other methods
  do not aim at this score.
- *The robust scores for five plans, and those on LendingClub and Taiwan, depend on the speed of the machine.* The solver returns its best plan when its
  time ends, so a faster machine can find shorter plans and solve more people. A second run repeats the other robust scores.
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
