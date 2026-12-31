#import "report.typ": *

#let rows = results("reasons")
#let example = results("reason_example")
#let datasets = (
  ("german", "German Credit"), ("adult", "Adult"), ("taiwan", "Taiwan default"),
  ("heloc", "HELOC"), ("compas", "COMPAS"), ("diabetes", "Diabetes"),
)
#let rankings = (("interpretml", "InterpretML"), ("shap", "SHAP"), ("lime", "LIME"))

// The lowest and the highest mean of a field over the datasets, as "low to high".
#let range-of(method, field, show-value) = {
  let values = where(rows, method: method).filter(row => row.at(field) != none).map(row => row.at(field).mean)
  [#show-value(calc.min(..values)) to #show-value(calc.max(..values))]
}
#let whole = value => percent(value)
#let one = value => fixed(value, 1)
#let abstained = where(rows, method: "ebaml-supported").map(row => row.errors / row.people)

#show: report.with(
  title: "Reasons: EBaMl, InterpretML, SHAP, LIME and Anchors",
  question: [Which features explain a prediction, and does the prediction hold when only those features are fixed?],
)

= Summary

- The sufficient reason of EBaMl fixes the class for every person of every dataset, in the exact worst case. The rules of Anchors do so
  for #range-of("anchors", "guaranteed", whole) of the people, which is not their aim.
- *Most anchors are not enough, and a counterexample proves it.* For #range-of("anchors", "refuted", whole) of the people, there are values of the
  other features that keep the rule and change the class. For #range-of("anchors", "refuted_by_sample", whole) of the people, the values of a real person of the data do so.
- So a sufficient reason is longer than an anchor because the short rule leaves out features that decide the class. A sufficient reason has
  #range-of("ebaml", "size", one) features on average, and an anchor has #range-of("anchors", "size", one). No smaller set has the guarantee.
- The top features of a ranking are seldom enough. With as many features as the sufficient reason, the top of the ranking of
  `interpret` fixes the class for #range-of("interpretml", "same_size_guaranteed", whole) of the people.
- With its default options, EBaMl asks for 95 % confidence first. No set reaches it for #percent(calc.min(..abstained)) to #percent(calc.max(..abstained)) of the people. They get
  a second answer, which holds for the model as it is fitted, and the text says so. No person is left with no reason.
- EBaMl and `interpret` give the same answer in every run. SHAP, LIME and Anchors depend on their samples.

= What the tools answer

The tools answer two different questions, and a comparison must keep them apart.

- *A ranking* gives each feature a contribution. `interpret` @interpretml reads it from the model, because an EBM is a
  sum. SHAP @shap and LIME @lime estimate it from samples. TalkToModel @talktomodel chooses among such estimates.
- *A set* names features that are enough. The sufficient reason of EBaMl fixes the class for _every_ value of the other
  features, as Barceló et al. define it @barcelo. Anchors @anchors gives a rule that keeps the class with a high
  _estimated probability_. The authors ask for a precision of 95 % by default.

A reader of a ranking often takes the top features as "the reason". This report tests that reading.

= The protocol

*Data and models.* Six datasets: the three of TalkToModel (German Credit, COMPAS, Diabetes), Adult, Taiwan credit
default and HELOC. One EBM without pair terms for each. Each method explains the first
#only(rows, dataset: "adult", method: "ebaml").people test rows of a dataset, or every test row if there are fewer.

*Methods.* Each method explains the same EBM. SHAP is the model-agnostic KernelSHAP. An exact method for additive models
exists, and it would give the ranking of `interpret`. LIME has its default settings. Anchors has its default threshold
of 95 %. EBaMl gives the sufficient reason of the model as it is, with no confidence margin.

*Scores.*

- _Guaranteed_: the share of people for whom the features fix the class. The judge adds the worst score of each other
  feature over all its bins, which is the exact worst case of an additive model. A unit test compares the judge with
  a full enumeration on a small model.
- _Precision_: the share of 1000 training rows that keep the class after they take the values of the set. This is what
  Anchors aims at, measured on a common sample.
- _Refuted_: the share of people for whom the judge finds a counterexample. It gives each other feature its worst value among
  the training rows, and it asks the model for the class. The score counts a counterexample only if the class changes.
- _Refuted by a person_: the share of people for whom one of the 1000 training rows changes the class when it takes the values of the set.
- _Stable_: the share of people for whom a second run with another random seed gives the same set.
- _Faithfulness_: the measure of TalkToModel (its equation 3). It adds noise to the top features and sums the change of
  the probability over the sizes up to half of the features. Larger is better.

For a ranking, the _same-size set_ is the top of the ranking with as many features as the sufficient reason of EBaMl.

= Sets of features

#figure(
  caption: [The sets of EBaMl and of Anchors. The interval is a 95 % interval over the people: exact for a share, and a bootstrap interval for a mean.],
  table(
    columns: 8, align: (left, left, right, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Features], [In the set], [Guaranteed], [Precision], [Stable], [Time]), table.hline(),
    ..datasets.map(((key, name)) => (
      ..(("ebaml", "EBaMl"), ("anchors", "Anchors")).enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, method: method)
        (
          if position == 0 [#name (#row.people)] else [], label, if position == 0 { str(row.features) } else [], interval(row.size, digits: 1),
          share(row.guaranteed), share(row.precision, digits: 1), share(row.stable), duration(row.median_seconds),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <sets>

The two columns _Guaranteed_ and _Precision_ show the two aims. EBaMl reaches 100 % in both by definition, and the judge confirms
it. Anchors asks for a precision of 95 %. On the common sample of this report, its mean precision is
#range-of("anchors", "precision", whole). The sample differs from the one that Anchors draws, and its rule on a number is a range,
where this report fixes the exact value. So read a gap to 95 % as a sign, not as a proof that Anchors misses its target.

= Are the short rules enough?

An anchor is a rule with an estimated probability, and its authors do not call it a guarantee. A reader can still take it as "these features decide". So this report looks for a counterexample to each rule.

#let positions = example.rule.map(name => example.names.position(other => other == name))
#let shown = example.reason
#figure(
  caption: [Two people of Adult who agree on the rule of Anchors (#example.rule.map(name => raw(name)).join(", ")), and get different classes. The rows are the features of the sufficient reason.],
  table(
    columns: 3, align: (left, right, right),
    table.hline(), table.header([Feature], [The explained person], [Another person of the data]), table.hline(),
    ..shown.map(name => {
      let position = example.names.position(other => other == name)
      let value(person) = person.at(position).trim(regex("\.0"), at: end)
      (if name in example.rule [#raw(name) (rule)] else { raw(name) }, value(example.person), value(example.other))
    }).flatten(),
    table.hline(),
    [Probability of the high income], ..example.probabilities.map(value => percent(value, digits: 1)),
    table.hline(),
  ),
) <counterexample>

@counterexample shows one case. Of the #example.agreeing people who agree with the explained person on the rule, #example.refuting get the other class.

#figure(
  caption: [The counterexamples to the rules of Anchors. The sufficient reasons of EBaMl have none.],
  table(
    columns: 5, align: (left, right, right, right, right),
    table.hline(), table.header([Dataset], [Features], [Guaranteed], [Refuted], [Refuted by a person]), table.hline(),
    ..datasets.map(((key, name)) => {
      let row = only(rows, dataset: key, method: "anchors")
      (name, interval(row.size, digits: 1), share(row.guaranteed), share(row.refuted), share(row.refuted_by_sample))
    }).flatten(),
    table.hline(),
  ),
) <refuted>

The test is generous to Anchors. A rule on a number is a range, and this report fixes the exact value of the person, so each counterexample also keeps the rule.
A sufficient reason of an additive model with no confidence margin is the smallest set with the guarantee, and a proof covers this claim.
So a rule that is shorter than the sufficient reason always has a counterexample over the bins of the graphs.

= The default options

@defaults shows the default options of EBaMl. They ask that the class holds for the 95 % confidence band of each graph, and
they cover only bins with at least 1 % of the training rows. If no set reaches this, EBaMl says so, and it gives the set that holds for the model as it is
fitted. The share under _Guaranteed_ falls below 100 % because the default leaves out the rare bins, as its documentation says.

#figure(
  caption: [The sufficient reasons of EBaMl with its default options.],
  table(
    columns: 6, align: (left, right, right, right, right, right),
    table.hline(), table.header([Dataset], [None at 95 %], [None at all], [Features], [Guaranteed over every bin], [Precision]), table.hline(),
    ..datasets.map(((key, name)) => {
      let strict = only(rows, dataset: key, method: "ebaml-supported")
      let row = only(rows, dataset: key, method: "ebaml-fitted")
      (name, percent(strict.errors / strict.people), percent(row.errors / row.people), interval(row.size, digits: 1), share(row.guaranteed), share(row.precision, digits: 1))
    }).flatten(),
    table.hline(),
  ),
) <defaults>

= Is the top of a ranking enough?

#let chart(field, title) = datasets.map(((key, name)) => panel(
  name,
  (("ebaml", "EBaMl"), ..rankings).map(((method, label)) => {
    let row = only(rows, dataset: key, method: method)
    (label, if method == "ebaml" { row.guaranteed } else { row.same_size_guaranteed }, method == "ebaml")
  }),
  low: 0, high: 1, ticks: (0, 0.5, 1), show-value: value => percent(value), label-width: 1.8cm,
))
#figure(
  caption: [The share of people whose class is fixed by the sufficient reason (EBaMl), and by the same number of top features of each ranking.],
  grid(columns: (1fr, 1fr), column-gutter: 14pt, row-gutter: 10pt, ..chart("same_size_guaranteed", "")),
) <same-size>

The same number of features, chosen by the ranking, almost never fixes the class on German Credit, HELOC and Taiwan. The reason is not an
error of the ranking. A ranking asks how much a feature moves _this_ prediction from the average, and a guarantee asks how much
_worse_ the feature could be. A feature with a small contribution can have a very bad bin, so the sufficient reason must fix it.

#figure(
  caption: [The rankings. _Needed_ is the size of the shortest top part of the ranking that fixes the class, to compare with the size of the set of EBaMl.],
  table(
    columns: 8, align: (left, left, right, right, right, right, right, right),
    table.hline(), table.header([Dataset], [Method], [Needed], [EBaMl], [Precision, same size], [Faithfulness], [Stable], [Time]), table.hline(),
    ..datasets.map(((key, name)) => (
      ..rankings.enumerate().map(((position, (method, label))) => {
        let row = only(rows, dataset: key, method: method)
        (
          if position == 0 { name } else [], label, mean(row.size, digits: 1),
          if position == 0 { mean(only(rows, dataset: key, method: "ebaml").size, digits: 1) } else [],
          share(row.same_size_precision, digits: 1), mean(row.faithfulness, digits: 3), share(row.stable), duration(row.median_seconds),
        )
      }).flatten(),
      table.hline(stroke: 0.4pt + context-mark),
    )).flatten(),
  ),
) <rankings-table>

The precision of the same-size sets is high (#range-of("interpretml", "same_size_precision", whole) for `interpret`). So the top features are
a good summary for a typical person, and only the guarantee fails. A paper should state which of the two a reader needs.

No ranking wins on faithfulness. `interpret` reads the exact contributions, but SHAP or LIME has a slightly higher value on some
datasets. The measure rewards a feature whose _noise_ moves the probability, which is not the same as its contribution.
So the measure does not rank explainers of an additive model well.

= Limits

- The guarantee of a sufficient reason is strict: it covers values that no person has together. A set with this
  guarantee has up to #calc.round(calc.max(..where(rows, method: "ebaml").map(row => row.size.mean))) features on average, and such a list is long for a reader.
- A counterexample can combine values that no person has together. The column _Refuted by a person_ takes the other values from one real person.
- _Guaranteed_ is the target of EBaMl and not of the other tools. The table gives the precision for this reason.
- The faithfulness of this report uses 1000 draws for each person, and the paper of TalkToModel uses 10,000. The paper
  also chooses the best of several explainers for each person, which this report does not do.
- The models have no pair terms. A pair term makes the worst case harder to compute.
- No reader judged an explanation.

= How to run it again

```bash
uv sync --group comparison
uv run --group comparison python benchmark/run.py comparison reasons
```
