#import "report.typ": *

#let tasks = results("fit_quality")
#let models = (("ebm", "EBM"), ("ebm-main-effects", "EBM, main effects"), ("xgboost", "XGBoost"), ("random-forest", "Random forest"), ("linear", "Linear model"))
#let classification = tasks.filter(task => task.task.starts-with("clf"))
#let regression = tasks.filter(task => task.task.starts-with("reg"))
#let name-of(task) = {
  let name = task.task.split("/").last()
  ("default-of-credit-card-clients": "credit card default", "MiamiHousing2016": "Miami housing").at(name, default: name.replace("_", " ").replace("-", " "))
}

#let best(task) = calc.max(..task.scores.values())
#let differences(group, first, second) = group.map(task => task.scores.at(first) - task.scores.at(second))
#let wins(group, first, second) = differences(group, first, second).filter(value => value > 0).len()
#let gap(group, first, second) = { let values = differences(group, first, second); values.sum() / values.len() }
#let bests(model) = tasks.filter(task => task.scores.at(model) == best(task)).len()
#let task-of(name) = tasks.find(task => task.task.ends-with("/" + name))
#let fit-ratio = tasks.map(task => task.seconds.ebm).sum() / tasks.map(task => task.seconds.xgboost).sum()

#show: report.with(
  title: "Accuracy: the EBM and other models",
  question: [EBaMl explains EBMs only. What accuracy does a user give up with an EBM in place of XGBoost or a random forest?],
)

= Summary

- *Without tuning, the EBM gives up no accuracy on average.* It beats XGBoost on #wins(tasks, "ebm", "xgboost") of #tasks.len() tasks and the
  random forest on #wins(tasks, "ebm", "random-forest"). It is the best model of #bests("ebm") tasks.
- *The gaps are small.* The mean advantage over XGBoost is #fixed(100 * gap(classification, "ebm", "xgboost"), 1) points of accuracy and #fixed(gap(regression, "ebm", "xgboost"), 3) of $R^2$.
- *The pair terms carry that result.* An EBM with main effects only beats XGBoost on #wins(tasks, "ebm-main-effects", "xgboost") of #tasks.len() tasks. Several tools of
  the other reports work best on such a model, so this choice has a price.
- *The price of the EBM is time.* Its fits take about #(calc.round(fit-ratio / 10) * 10) times as long as those of XGBoost on one thread.
- *This is no proof that an EBM beats a tuned XGBoost.* No model is tuned here, and the literature finds that tuned
  tree ensembles do well on these tasks @grinsztajn.

= The protocol

*Tasks.* Twenty tasks with numeric features from the tabular benchmark of Grinsztajn et al. @grinsztajn: ten for classification and ten
for regression. The files come from the published copy of the benchmark, with a checksum for each.

*Models.* An EBM with its default pair terms, an EBM with main effects only, XGBoost, a random forest, and a linear
model (logistic or ridge regression on standardized features). Each has the default settings of its package.

*Training.* At most 5000 training rows and at most 5000 test rows, with three random splits. The paper trains on at most 10,000 rows and tunes
each model with a random search of about 400 steps. This report does not tune, so it shows what a user gets without work.

*Score.* The accuracy for classification and the coefficient of determination ($R^2$) for regression, as in the paper. To
compare tasks, the _normalized score_ gives the best model of a task 1 and the worst one 0.

= Results

#let normalized(task, model) = {
  let values = task.scores.values()
  let (low, high) = (calc.min(..values), calc.max(..values))
  (task.scores.at(model) - low) / calc.max(high - low, 1e-9)
}
#let average(values) = values.sum() / values.len()

#let table-of(group, label) = figure(
  caption: [#label Each number is the mean of three splits. The best model of a task is bold.],
  table(
    columns: (2.8cm, ..models.map(_ => auto), auto, auto), align: (left, ..models.map(_ => right), right, right),
    table.hline(), table.header([Task], ..models.map(((_, name)) => name), [Features], [Rows]), table.hline(),
    ..group.map(task => (
      name-of(task),
      ..models.map(((key, _)) => { let text = fixed(task.scores.at(key), 3); if task.scores.at(key) == best(task) { strong(text) } else { text } }),
      str(task.features), str(task.rows),
    )).flatten(),
    table.hline(),
    [Mean], ..models.map(((key, _)) => fixed(average(group.map(task => task.scores.at(key))), 3)), [], [],
    [Mean normalized score], ..models.map(((key, _)) => fixed(average(group.map(task => normalized(task, key))), 2)), [], [],
    [Mean time of a fit], ..models.map(((key, _)) => duration(average(group.map(task => task.seconds.at(key))))), [], [],
    table.hline(),
  ),
)

#table-of(classification, [Classification: accuracy.]) <classification>

#table-of(regression, [Regression: $R^2$.]) <regression>

*Where the EBM loses.* The largest loss is on wine quality, a regression of a grade: the $R^2$ is #fixed(task-of("wine_quality").scores.ebm, 3) for the EBM and
#fixed(task-of("wine_quality").scores.random-forest, 3) for the random forest. XGBoost is ahead on electricity and on eye movements too. A dataset with
interactions of three or more features is out of reach for an EBM, because its terms hold two features at most. This
report does not test whether that is the cause here.

*Main effects or pairs.* The pair terms raise the mean accuracy by #fixed(100 * gap(classification, "ebm", "ebm-main-effects"), 1) points and the mean $R^2$ by #fixed(gap(regression, "ebm", "ebm-main-effects"), 3). On the
four financial tasks (credit, bank marketing, credit card default and HELOC) the picture differs: the main effects
alone come within one point of the full EBM, or pass it. Those are the kinds of data that the reports on
recourse and on reasons use, so a model without pair terms is a fair choice there. On eye movements and pol the pair
terms add more than two points.

*What the numbers do not say.* The three splits of a task share rows. The standard deviation of the EBM between them is
#fixed(100 * calc.max(..classification.map(task => task.spreads.ebm)), 1) points of accuracy or less, and up to #fixed(calc.max(..regression.map(task => task.spreads.ebm)), 3) of $R^2$. So a gap of less than one point on one task is no evidence. The count over #tasks.len() tasks is stronger, but
the tasks come from one benchmark.

= Limits

- No model is tuned. Tuning helps XGBoost more than a random forest or an EBM, so the gap in a paper can be larger.
- The tasks have numeric features only, and the benchmark removes easy tasks on purpose. On its construction, tree
  ensembles do well.
- Each fit uses one thread. The time of an EBM falls with more threads, because it fits its bags in parallel.
- The explanations of EBaMl are exact for the EBM. For XGBoost, a tool such as SHAP estimates or attributes. This
  report does not put a price on that difference.

= How to run it again

```bash
uv sync --group comparison
uv run --group comparison python benchmark/run.py comparison fit_quality
```
