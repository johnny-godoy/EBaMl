# EBaMl

[![PyPI](https://img.shields.io/pypi/v/ebaml)](https://pypi.org/project/ebaml/)
[![Python versions](https://img.shields.io/pypi/pyversions/ebaml)](https://pypi.org/project/ebaml/)
[![CI](https://github.com/johnny-godoy/EBaMl/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/johnny-godoy/EBaMl/actions/workflows/ci.yml)
[![Docs](https://github.com/johnny-godoy/EBaMl/actions/workflows/docs.yml/badge.svg?branch=main)](https://johnny-godoy.github.io/EBaMl/)
[![Proofs](https://github.com/johnny-godoy/EBaMl/actions/workflows/proofs.yml/badge.svg?branch=main)](https://github.com/johnny-godoy/EBaMl/actions/workflows/proofs.yml)
[![License: MIT](https://img.shields.io/github/license/johnny-godoy/EBaMl)](https://github.com/johnny-godoy/EBaMl/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

<!-- --8<-- [start:intro] -->
EBaMl explains an [Explainable Boosting Machine](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#ebm) (EBM) in plain words. An EBM is a
[glass-box model](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#glass-box-model) for tabular data: it adds one learned
[graph](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#shape-function) for each feature, so a person can read how each feature moves a
prediction. EBaMl gives the graphs and the predictions of an EBM to a large language model (LLM), and returns text that
a data scientist, a customer or a regulator can read.

<img src="https://johnny-godoy.github.io/EBaMl/generated/income-graph.svg" width="640" height="360"
alt="The graph of income in an EBM of synthetic loan data. The score goes up from about -1.6 at low incomes, crosses zero
near 40,000, and stays near +1.3 above 55,000.">

- **Describe a model.** `describe_graph` and `describe_ebm` turn each graph, and the whole model, into a description.
- **Explain one prediction.** `explain_instance` gives a [local explanation](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/#local-explanation):
  what must change to flip the decision, which inputs settle it, and how certain it is. Python computes these facts
  from the scores of the EBM, and the LLM only puts them in words.
- **Edit a model.** `EditSession` changes the graphs to meet a requirement of the business, with a report and a history.
- **Give the model to an agent.** `ebaml-mcp` is an MCP server with tools to read, explain and edit the model.
- **Use any LLM.** The default is the free router of [OpenRouter](https://openrouter.ai). Pass `model=` to use OpenAI,
  Anthropic, Gemini, a local Ollama server or another provider. The LLM gets the graph text and, for a local
  explanation, the values of the input. To keep the data on your machines, use a local model.

EBaMl is based on [TalkToEBM](https://github.com/interpretml/TalkToEBM). Python reads the EBM, and
[BAML](https://docs.boundaryml.com) holds the prompts and the LLM clients.
<!-- --8<-- [end:intro] -->

## Why an EBM, and why EBaMl

**Why an EBM instead of XGBoost?** A model of boosted trees, such as XGBoost, is a black box: tools such as SHAP
estimate why it made a prediction. An EBM is a sum of one score for each feature (and for a few pairs of features), so
the contribution of each term is exact, and a person can find a wrong pattern in a graph and edit it. The InterpretML paper says that an EBM "can be
as accurate as many blackbox models" ([Nori et al., 2019](https://arxiv.org/abs/1909.09223)). The fit is somewhat
slower. [What is an EBM?](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/) has the details and the sources.

**What does EBaMl add to `interpret`?** `interpret` fits the EBM, draws its graphs and gives the contribution of each
feature to a prediction. EBaMl adds the words: a description of each graph and of the model, and a local explanation
that a customer can read. It also adds the counterfactual and the sufficient reason of a prediction, edits of single
bins with a history, and the MCP server. [Why EBaMl?](https://johnny-godoy.github.io/EBaMl/why-ebaml/) shows one example from the model to the words.

## Quick start

<!-- --8<-- [start:quick-start] -->
Install the package, and set a free [OpenRouter key](https://openrouter.ai/settings/keys) in your shell:

```bash
pip install ebaml
export OPENROUTER_API_KEY=sk-or-...
```

Fit an EBM, and ask for a description of the graph of its first feature:

```python
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.datasets import load_breast_cancer

from ebaml import DescribeGraphRequest, describe_graph

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
ebm = ExplainableBoostingClassifier(interactions=0).fit(X, y)
print(describe_graph(DescribeGraphRequest(ebm, feature_index=0)))
```

The free router picks a model for each request, so the text changes from run to run.
<!-- --8<-- [end:quick-start] -->

## Supported models

<!-- --8<-- [start:supported-models] -->
| Feature | Binary classifier | Regressor | Multiclass classifier | Interactions |
| --- | :---: | :---: | :---: | :---: |
| Graph descriptions (`describe_graph`, `describe_pair_graph`) | ✅ | ✅ | ✅ | ✅ |
| Model summary (`describe_ebm`) | ✅ | ✅ | ✅ | ✅ |
| Graph text (`EBMGraph`, `PairGraph`) | ✅ | ✅ | ✅ | ✅ |
| Graph images (`graph_png`, `pair_graph_png`) | ✅ | ✅ | ✅ | ✅ |
| Vision mode (`GraphOptions(mode=...)`) | ✅ | ✅ | ✅ | ✅ |
| Local explanations (`explain_instance`) | ✅ | ✅ | ✅ | ⚠️ |
| Recourse plans (`RecourseOptions`, `propose_difficulties`) | ✅ | ✅ | ✅ | ⚠️ |
| MCP server (`ebaml-mcp`) | ✅ | ✅ | ✅ | ⚠️ |
| Editing (`EditSession`) | ✅ | ✅ | ✅ | ⚠️ |

✅ supported. ⚠️ supported with limits. The limits are in the list below.

The column "Interactions" is for pair terms: terms of two features, as `interactions=N` fits them. A pair term adds a
score for each pair of a bin of the first feature and a bin of the second feature. Every function that reads a model
rejects a term of three or more features with an `UnsupportedModelError` that gives the fix steps. A pair term whose
scores are all zero changes no prediction, so `model_structure` counts the model as additive and names the term.

Each ⚠️ has the same cause: with a pair term, the effect of one feature depends on the value of another feature. The
exact algorithms for a model with no pair term do not apply, and EBaMl uses other methods.

- **Local explanations.** With no pair term, the counterfactual and the sufficient reason come from a sort of the
  features by their effect. A Lean proof shows that this sort is exact. With a pair term, the effects do not add up per
  feature, so each search is an integer program that a solver (HiGHS by default) solves. The solver proves the optimum
  of a program, or the result says that it is not proved (`UNPROVED`) because the time limit ended first. A Lean proof
  covers how the program is written for a pair term (its cell variables). No proof covers the solver or the search for a
  sufficient reason. The tests compare the results with an exhaustive search on small models. A model with many pair
  terms can need minutes: 15 pair terms took about 160 s in the benchmark.
- **Recourse plans.** A recourse plan is a counterfactual with limits: features that must not change, values that a
  feature may take, costs and a cap on the changes. The limits work the same for a model with pair terms, and they become
  constraints of the integer programs. The result has the limits of the local explanations: the solver, not a theorem,
  proves that a plan is the cheapest.
- **Editing.** An edit changes a table of scores, and it works on a pair term too (`SetCells`, and `PurifyPairTerm` to move
  the part of a pair term that belongs to the main effects). A monotone edit or constraint reads the main effect only, so
  a pair term can still break the order. The report names the pair terms of the feature that can do it.
  `save_gamchanger` refuses a model with a scored pair term, because GAM Changer shows main effects only. The error gives
  the fix steps.
- **MCP server.** It reads, describes and explains pair terms, and its edit tools work on them. So it has the limits of the
  explanations and of the editing above.

Graph text, images, descriptions and the model summary cover pair terms fully. `describe_ebm` describes the pair terms
with `DescribeEBMRequest(describe_pairs=True)`. Without it, the summary names the pair terms that it leaves out.
<!-- --8<-- [end:supported-models] -->

## Learn more

The [documentation](https://johnny-godoy.github.io/EBaMl/) holds the guides:

| Page | Read it to |
| --- | --- |
| [What is an EBM?](https://johnny-godoy.github.io/EBaMl/what-is-an-ebm/) | Learn what an EBM is, and why a team uses one. |
| [Why EBaMl?](https://johnny-godoy.github.io/EBaMl/why-ebaml/) | See one graph and one prediction go from the model to the words. |
| [Setup](https://johnny-godoy.github.io/EBaMl/setup/) | Install from PyPI or from a source checkout, set an API key, and fix setup errors. |
| [Usage](https://johnny-godoy.github.io/EBaMl/usage/) | Describe a graph or a model, and read the options and the errors. |
| [Local explanations](https://johnny-godoy.github.io/EBaMl/local-explanations/) | Explain one prediction, and learn what each guarantee means. |
| [Editing a model](https://johnny-godoy.github.io/EBaMl/editing/) | Change the graphs of an EBM to meet a requirement of the business. |
| [Choosing the model](https://johnny-godoy.github.io/EBaMl/providers/) | Use another LLM provider with `model=`. |
| [MCP server](https://johnny-godoy.github.io/EBaMl/mcp/) | Give an EBM to an agent, and chat with it in the terminal (`ebaml-chat`). |
| [Notebooks](https://johnny-godoy.github.io/EBaMl/notebooks/) | Run each feature step by step in a marimo notebook. |
| [API reference](https://johnny-godoy.github.io/EBaMl/api/) | Read every public function and class. |

## Contributing

Read [CONTRIBUTING.md](https://github.com/johnny-godoy/EBaMl/blob/main/CONTRIBUTING.md) and the
[development guide](https://johnny-godoy.github.io/EBaMl/development/). EBaMl is free software under the
[MIT license](https://github.com/johnny-godoy/EBaMl/blob/main/LICENSE).
