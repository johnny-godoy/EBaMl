# Local explanations and recourse

`compute_local_facts(ebm, instance, LocalOptions(...))` returns the facts with no LLM. `explain_instance` takes the same
options as `local=LocalOptions(...)`, and its result has the same facts in `explanation.facts`.

## Contents

- [What each fact lets you claim](#what-each-fact-lets-you-claim)
- [Regressors and multiclass classifiers](#regressors-and-multiclass-classifiers)
- [Recourse: limit what may change](#recourse-limit-what-may-change)
- [Audience and language](#audience-and-language)

## What each fact lets you claim

| Fact | Meaning | Claim |
| --- | --- | --- |
| `counterfactuals` | Plans of changes that move the decision, cheapest first. Empty if the search shows that none exists. | "The fewest changes" only if `plan.minimality.is_optimal`. |
| `sufficient_reason` | Inputs that fix the decision, whatever the others are. `None` if no set does at `confidence_level`. | "The smallest set" only if `minimality.is_optimal`. |
| `fitted_sufficient_reason` | The same for the model as fitted. Set only when `sufficient_reason` is `None`. | "For the model as fitted". The uncertainty of the model can break it, so never call it guaranteed. |
| `completions` | The share of random completions with the same decision, as inputs become known. | Always "about". It is an estimate from samples. |

The facts are about the model, not about the world. A counterfactual says what changes the prediction, and not that the
change causes the outcome. Keep that distinction in text and in names that you write around the result.

Every feature needs a value. A missing value or an unseen category raises `InvalidInstanceError`, so impute the row the
way the training pipeline does, or skip it and report it.

## Regressors and multiclass classifiers

A regressor needs a question about its number. The default asks if the value is above the intercept, which is rarely
what the user means, so pass a `Threshold` or an `Interval`:

```python
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor

from ebaml import LocalOptions, Threshold, compute_local_facts

price = X["age"] * 0.5 + X["fare"] * 0.01
regressor = ExplainableBoostingRegressor(interactions=0).fit(X, price)
instance = X.iloc[0].to_dict()
facts = compute_local_facts(regressor, instance, LocalOptions(decision=Threshold(30.0)))
print(facts.prediction.decision, facts.prediction.output)
```

A classifier accepts no `decision`, because its class is the decision. For a multiclass classifier,
`LocalOptions(target_class=label)` asks for the changes that lead to one chosen class.

## Recourse: limit what may change

A plan that tells a person to be younger is useless. If the plan is for a person, set the limits:

```python
from ebaml import DataCost, RecourseOptions, ValueRange

ebm = ExplainableBoostingClassifier(interactions=0).fit(X, y)
recourse = RecourseOptions(
    immutable=["age"],
    allowed={"fare": ValueRange(high=300, match="inside")},
    costs=DataCost(),
    max_changes=2,
    plans=3,
)
facts = compute_local_facts(ebm, instance, LocalOptions(recourse=recourse))
for plan in facts.counterfactuals:
    print([(change.feature, change.from_value, change.to_value) for change in plan.changes], plan.cost)
```

- If the data has codes for missing records (`-9`, `-999`, `"unknown"`), pass `missing_codes={"income": [-9]}`. Without
  it, a plan can tell a person to move to "no record".
- `Levels([...])` is the form of `ValueRange` for a nominal or ordinal feature.
- With any cost other than the default `UnitCost()`, the first plan is the cheapest, not the one with the fewest changes.
- If the model will be fitted again before the person acts, pass `accepted_by_bags=True`. Each outer bag of the EBM must then
  accept the plan. Call this an estimate, never a guarantee. It needs a model with no pair term.
- The search is exact by default. If such a plan takes too long, pass `search=MipCover(extra_cost=0.05)` to `LocalOptions`: the
  plan then costs at most 5 % more than the cheapest one, and `minimality` is `WITHIN_EXTRA_COST`. Do not call it the cheapest.
- `propose_difficulties` asks an LLM to rate how hard each change is. Show the ratings to the user before you use them.
- Ask the user which features a person cannot change. Do not guess it from the names alone.

## Audience and language

`audience="layperson"` (the default) removes the numbers of the model before the prompt. `audience="data_scientist"`
gives scores and intervals. `language="French"` sets the language. For another reader, subclass one of the two:

```python
from ebaml import ExplainInstanceRequest, Layperson, explain_instance


class Executive(Layperson):
    def guidance(self) -> str:
        return "The reader is an executive with one minute, so open with the result in one sentence."


request = ExplainInstanceRequest(ebm, instance, "The model predicts survival.", audience=Executive(), language="French")
print(explain_instance(request).counterfactual)
```

`facts_to_texts(facts, Executive())` returns the JSON that the LLM gets, with no request. Use it to check a prompt.
