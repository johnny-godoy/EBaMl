---
title: Pair terms notebook
description: "A marimo notebook that shows the pair terms of an EBM: their table, heat map, words, edits and MCP tools."
---

# Pair terms notebook

A [marimo](https://marimo.io) notebook that shows the pair terms of an EBM. It fits a model with the pair term
`age & income` on made-up data, finds the pair terms with `model_structure`, writes the table of `PairGraph`, draws
its heat map, puts it in words, edits and purifies it, explains one prediction, plans a recourse under limits, and serves
it to an agent through `ebaml-mcp`.

- Everything up to "Put a pair term in words" runs without an API key. So do the section on the edits of a pair term, the
  facts and the recourse plans of one prediction, and the section on the MCP server.
- The cells that call the LLM (`describe_pair_graph`, and `describe_ebm` with and without `describe_pairs`) only run
  when you press their button. The default model needs `OPENROUTER_API_KEY`. Pass `model=` to use another model, see
  [Choosing the model](providers.md).
- The heat map needs the extra `vision`, and the MCP section needs the extra `mcp`.

The page below is the notebook with the output of its cells, exported when the docs are built. To run it:

```bash
uv run marimo edit notebooks/pair_terms.py
```

The [guide](usage.md#graphs-of-pair-terms) explains the graphs and the descriptions of pair terms, and
[The MCP server](mcp.md) lists the tools.

<p><a href="notebooks/pair_terms.html">Open the notebook in its own page</a></p>

<iframe
  src="notebooks/pair_terms.html"
  title="The pair terms notebook, exported from marimo"
  loading="lazy"
  style="width: 100%; height: 80vh; border: 1px solid var(--md-default-fg-color--lighter);"
></iframe>
