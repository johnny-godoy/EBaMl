#import "report.typ": *

#let tasks = results("fit_quality")
#let models = (("ebm", "EBM"), ("ebm-main-effects", "EBM, main effects"), ("xgboost", "XGBoost"), ("random-forest", "Random forest"), ("linear", "Linear model"))
#let classification = tasks.filter(task => task.task.starts-with("clf"))
#let regression = tasks.filter(task => task.task.starts-with("reg"))
#let name-of(task) = task.task.split("/").last().replace("_", " ")

#show: report.with(
  title: "Accuracy: the EBM and other models",
  question: [EBaMl explains EBMs only. What accuracy does a user give up with an EBM in place of XGBoost or a random forest?],
)

= Summary

FINDINGS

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
#let best(task) = calc.max(..task.scores.values())

#let table-of(group, label) = figure(
  caption: [#label Each number is the mean of three splits. The best model of a task is bold.],
  table(
    columns: 1 + models.len() + 2, align: (left, ..models.map(_ => right), right, right),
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

DISCUSSION1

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
