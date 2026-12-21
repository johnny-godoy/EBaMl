---
title: Supported models
description: "Which EBaMl features work with a binary classifier, a regressor, a multiclass classifier and pair terms, and the limits of each."
---

# Supported models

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
