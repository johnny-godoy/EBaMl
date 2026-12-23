---
title: Explain and edit Explainable Boosting Machines in plain words
description: EBaMl explains and edits an Explainable Boosting Machine in plain words with any LLM, from facts that Python computes.
---

# EBaMl

--8<-- "README.md:intro"

## Start here

Choose the page for what you need:

<div class="grid cards" markdown>

-   **I do not know what an EBM is**

    ---

    Learn what an Explainable Boosting Machine is, how it makes a prediction, and what it costs.

    [What is an EBM?](what-is-an-ebm.md)

-   **I must explain decisions to people**

    ---

    See one prediction go from the model to a text for a layperson, with the facts behind each sentence.

    [Why EBaMl?](why-ebaml.md), then [Local explanations](local-explanations.md)

-   **I know EBMs, and I want the API**

    ---

    Install the package, describe a graph or a model, and choose the LLM.

    [Setup](setup.md), [Usage](usage.md) and [API reference](api.md)

-   **A coding agent writes my code**

    ---

    Install the skill that ships with the package, so that the agent knows the API and its limits.

    [Agent skill](agent-skill.md)

-   **I build an agent**

    ---

    Give an EBM to an agent through the MCP server: tools to read, explain and edit the model.

    [MCP server](mcp.md)

</div>

## Quick start

--8<-- "README.md:quick-start"

The [notebooks](notebooks.md) show each feature step by step, with the output of each step.

## Supported models and other tools

[Supported models](supported-models.md) says which features work with a binary classifier, a regressor, a multiclass
classifier and pair terms. [Why not another tool?](why-not.md) says how EBaMl differs from InterpretML, TalkToEBM,
TalkToModel, GAM Changer and GAM Coach.
