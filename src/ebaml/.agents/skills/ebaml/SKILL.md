---
name: ebaml
description: Write Python code with ebaml, the library that explains and edits Explainable Boosting Machines (EBMs) of interpret/InterpretML in plain words with an LLM. Use this skill whenever code imports ebaml, or when a task is to describe an EBM or one of its graphs in text, explain one prediction of an EBM (counterfactual, sufficient reason, recourse), edit the shape functions of a fitted EBM (monotone, missing bin, remove a feature), check business constraints on an EBM, or serve an EBM to an agent over MCP with ebaml-mcp, even if the user names only interpret or "glass-box model".
---

# Code with ebaml

ebaml works on a fitted `ExplainableBoostingClassifier` or `ExplainableBoostingRegressor`. Python computes every fact
from the scores of the model, and an LLM only puts the facts in words. So half of the library needs no LLM, no key and
no network. Know which half a call is in before you run it, because the other half costs the user money and sends data
to a provider.

| Task | Call | LLM requests |
| --- | --- | --- |
| Describe the graph of one feature | `describe_graph(DescribeGraphRequest(ebm, feature_index))` | 3 |
| Describe the graph of one pair term | `describe_pair_graph(DescribePairGraphRequest(ebm, "age & fare"))` | 3 |
| Describe the whole model | `describe_ebm(DescribeEBMRequest(ebm))` | 3 for each feature, then 2 for the summary |
| Put one prediction in words | `explain_instance(ExplainInstanceRequest(ebm, instance, global_explanation))` | 3 |
| Compute the facts of one prediction | `compute_local_facts(ebm, instance)` | none |
| Get the text or the image of a graph | `EBMGraph.from_ebm(ebm, feature_index).to_text()`, `graph_png(graph)` | none |
| Edit a model, check constraints | `EditSession(ebm)`, `check_constraints(model, constraints)` | none |

## Rules that hold everywhere

- Import every name from `ebaml`, never from a submodule. Only the top-level names are public API, and submodules move.
- Each LLM function takes one request object, not loose arguments: `describe_ebm(DescribeEBMRequest(ebm))`, not
  `describe_ebm(ebm)`. Options go in keyword-only fields of the request: `graph=GraphOptions(...)`,
  `prompt=PromptOptions(...)`, `local=LocalOptions(...)` and `model=...`.
- ebaml checks type hints at run time. A wrong type raises a beartype error at the call, so read the hint in the message
  and convert the value.
- Look up a signature instead of guessing it. The docstrings are complete:
  `python -c "import ebaml; help(ebaml.GraphOptions)"`.
- Ask before you run code that sends LLM requests, unless the user asked for that output. Write and check the rest of the
  code first with the calls that need no LLM.

## Describe a model

```python
from interpret.glassbox import ExplainableBoostingClassifier

from ebaml import (
    DescribeEBMRequest,
    DescribeGraphRequest,
    PromptOptions,
    describe_ebm,
    describe_graph,
)

ebm = ExplainableBoostingClassifier(interactions=0).fit(X, y)

prompt = PromptOptions(dataset_description="Passengers of the Titanic. The target is survival.")
description = describe_ebm(DescribeEBMRequest(ebm, num_sentences=20, prompt=prompt, model="openai/gpt-4o-mini"))
print(description.text)
for failure in description.failed_terms:  # these terms are not in the text
    print(failure.term, failure.error)

age_index = list(ebm.feature_names_in_).index("age")  # a request takes the index, not the name
print(describe_graph(DescribeGraphRequest(ebm, age_index, prompt=prompt)))
```

- `describe_ebm` returns an `EBMDescription`. Use `.text` for the string. `describe_graph` returns a `str`.
- Describe the data in `PromptOptions(dataset_description=...)`. The LLM otherwise sees only feature names and scores.
- `model="provider/model"` selects the LLM. The default is a free OpenRouter model that changes between requests and
  needs `OPENROUTER_API_KEY`, so pin a model when the user needs stable results. See
  [references/llm-calls.md](references/llm-calls.md).

## Explain one prediction

```python
from ebaml import ExplainInstanceRequest, compute_local_facts, explain_instance

instance = X.iloc[0].to_dict()  # a mapping with a value for every feature, not a Series

facts = compute_local_facts(ebm, instance)  # no LLM
print(facts.prediction.decision, facts.prediction.output)
for plan in facts.counterfactuals:  # empty when no change flips the prediction
    print(plan.new_decision, [(change.feature, change.to_value) for change in plan.changes])
if facts.sufficient_reason is not None:
    print(facts.sufficient_reason.features)

explanation = explain_instance(ExplainInstanceRequest(ebm, instance, description.text, audience="layperson"))
print(explanation.counterfactual, explanation.sufficient_reason, explanation.completions)
```

- If the program needs numbers or a decision and not prose, use `compute_local_facts`. It is deterministic and free.
- `describe_ebm` runs once per model. Store its text and pass the same text to each `explain_instance` call.
- `explain_instance` makes three requests, and one more for a text that leaves out how far an input must go. If the LLM
  leaves it out twice, `ebaml` states the computed values itself and lists them in `explanation.added_changes`.
- `explain_instance` sends the feature values of the instance to the LLM provider. If the rows are personal data, tell the
  user, and offer a local model such as `model="ollama/llama3.1"`.

Read [references/local-explanations.md](references/local-explanations.md) for regressors, limits on what may change
(recourse), several plans, custom audiences, and what each guarantee allows you to claim.

## Edit a model

```python
from ebaml import EditSession, MissingBin, Monotone, Monotonize, SetScores, check_constraints

session = EditSession(ebm)  # works on a copy, ebm does not change
edit = Monotonize("age", "decreasing")
print(session.preview(edit).to_text())  # changes nothing
session.apply(edit, "The policy requires that the score does not rise with age")
session.apply(SetScores("age", MissingBin(), 0.0), "A missing age must be neutral")

assert check_constraints(session.model, [Monotone("age", "decreasing")]) == []
edited = session.model  # a fitted EBM, with predict and predict_proba
```

An edit changes real predictions, so preview it, show the user the report, and give the business reason as the message.
`session.save` refuses edits that no person reviewed. That gate is for a person: do not call `session.review()` or pass
`allow_unreviewed=True` on your own to get past it. Read [references/editing.md](references/editing.md) for the edits,
the selections, the constraints, the effect on data and the save.

## Pair terms

`interpret` fits pair terms by default, so `ExplainableBoostingClassifier()` has them. ebaml supports pair terms, with
these effects:

- `describe_ebm` leaves them out, and says so in the text, unless you pass `DescribeEBMRequest(ebm, describe_pairs=True)`.
- Local explanations need an integer program instead of a sort. That can take minutes with many pair terms.
- An edit of a feature changes its main effect only, so a pair term can still break a monotone requirement.

For a new model, suggest `interactions=0` if the user needs fast local explanations or strict monotonicity. Do not refit
a model that the user already has without asking. A term of three or more features raises `UnsupportedModelError`.

## Serve a model to an agent

`ebaml-mcp`, from the extra `ebaml[mcp]`, is an MCP server with tools to read, explain and edit one model. Prefer it to
custom tools around ebaml. Save the model with `skops.io.dump(ebm, "model.skops")`, because loading a pickle or joblib
file runs code from the file. Then start the server:

```bash
ebaml-mcp --model model.skops --data train.parquet
```

`ebaml-chat` takes the same two options and opens a chat about the model in the terminal. It calls an LLM.
Both commands explain a prediction for the realistic values of the features. Add `--min-support 0` to cover every value
of the training data, the rare ones too.

## Full documentation

<https://johnny-godoy.github.io/EBaMl/llms.txt> lists every page of the documentation with one line on each. The site
describes the newest release. This skill ships inside the installed package, so it and the docstrings match the installed
version.
