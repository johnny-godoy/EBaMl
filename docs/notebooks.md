---
description: "The marimo notebooks of EBaMl: each one shows one feature working, step by step."
---

# All notebooks

The notebooks in `notebooks/` are [marimo](https://marimo.io) notebooks. Each one shows one feature working, step by
step. Each page below shows a notebook with the output of its cells, exported when the docs are built.

The steps that need no API key run first. Each step that sends a request to an LLM waits for a button press, so a
notebook never sends a request by accident. The default model needs `OPENROUTER_API_KEY`: see
[Setup](setup.md#3-set-the-api-key-of-your-llm-provider) and [Choosing the model](providers.md).

| Notebook | What it shows |
| --- | --- |
| [Global explanations](global-notebook.md) | An EBM of the Titanic data: the description of a graph and of the whole model, and the graph and text API (`from_ebm`, `simplify`, `to_text`, `from_text`). |
| [Model providers](providers-notebook.md) | The same request to OpenRouter, OpenAI, Anthropic, Ollama and a gateway with an OpenAI-compatible API, and the errors for an unknown provider and a missing key. |
| [Model kinds](model-kinds-notebook.md) | A binary classifier, a multiclass classifier and a regressor side by side: the graph text and the fields of the local explanations. |
| [Multiclass](multiclass-notebook.md) | An EBM of the iris data with three classes: one series for each class, the centring that keeps the predictions, and the `classes` and `normalization` options. |
| [Pair terms](pair-terms-notebook.md) | A model with the pair term `age & income`: `model_structure`, the table and the heat map of `PairGraph`, the errors and their fix steps, `describe_pair_graph`, `describe_ebm` with `describe_pairs`, and the MCP tools with a `term`. |
| [Vision models](vision-notebook.md) | The image of the graph of each model kind, the text, vision and mixed modes of `describe_graph`, and the two fallback behaviors for a model that reads no images. |
| [Local explanations](local-notebook.md) | One passenger at a time: the facts with no API key, the confidence slider, a check of the guarantees against random completions, and the text for each audience. |
| [Recourse](recourse-notebook.md) | Recourse plans for one loan applicant: immutable features, allowed values, one section for each cost strategy, several diverse plans, and the difficulties that an LLM proposes. |
| [Custom audiences](audiences-notebook.md) | Six audiences for the local explanations: subclasses of `Layperson`, and an `Audience` with its own rules. |
| [Languages](languages-notebook.md) | The local explanations in several languages with `language=`. The facts do not depend on the language. |
| [Model editing](editing-notebook.md) | `EditSession`: smooth a jump, flatten a dip, make a range monotone and neutralize a category, with the report of each edit. |
| [Async API](async-notebook.md) | `describe_ebm_async` with its failed terms, and several predictions explained at the same time in one task group. |
| [MCP server](mcp-notebook.md) | The real `ebaml-mcp` server and a client: read a graph, explain a row, edit the model and save it after a confirmation. |
| [BAML agent](baml-agent-notebook.md) | The BAML agent of the `baml` command, which answers one question with the tools of the server: read the model, explain a row, check a business rule, and preview or apply an edit. |
| [Chat](chat-notebook.md) | A chat box in front of the `ebaml-chat` command, with questions that check a business rule, apply its repair and undo it. |

To open a notebook and run its cells, use `marimo edit` from a source checkout:

```bash
uv run marimo edit notebooks/local_explanations.py   # interactive
uv run marimo run notebooks/global_explanations.py               # as an app
```
