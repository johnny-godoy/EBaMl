# Plan: support EBMs with pair terms in every feature

You are a senior Python engineer with a strong background in generalized additive models (GAM and GA2M), in
combinatorial optimization and in Lean 4 proofs. You will add support for EBMs with interaction terms to every feature
of EBaMl. Read `CLAUDE.md` and every file in `.claude/rules/` first, with special care for `semantic-contracts.md`,
`proofs.md`, `solid.md` and `reuse.md`, because the hooks enforce them and `prek run --all-files` must pass before you
finish.

<goal>
Every feature of the README table "Supported models" gets ✅ in the column "Interactions" for a model with pair terms:
the graph text, the graph images, the descriptions, the local explanations, the recourse plans, the MCP server and
editing. A pair term is a term of two features, as `interpret` fits it with `interactions=N` or `interactions=[(a, b)]`.

The model without interactions keeps its own path. A GAM (one term per feature) is a special case of a GA2M, so code
that is just as simple and just as fast for both becomes general. But the assumption "no interactions" makes the
effects of the features add up, one feature at a time. That gives the exact greedy algorithms of the local
explanations and their proofs, a smaller prompt, a simpler edit and a faster kernel. Where it does, keep the additive
path, and add a second path for pair terms. Do not slow down or weaken the additive path to make one code path.
</goal>

<context>
These facts were true when the plan was written. Check each one again before you act on it.

<current_state>
| Area | What happens to a pair term today | Code |
| --- | --- | --- |
| Structure, graph text, images, descriptions | Done in stages 1 to 3. `model_structure` finds the structure, `PairGraph` holds the table and the heat map of a pair term, and `describe_pair_graph` and `describe_ebm(describe_pairs=True)` describe it. | `graphs/model_structure.py`, `graphs/pair_graph.py`, `llm/graph_conversation.py` (`GraphSubject`), `llm/model_parts.py` |
| Local explanations, recourse | Refused with `UnsupportedModelError` before any LLM call. | `local/fact_features.py` |
| MCP read and explain tools | Done in stage 4. The graph tools take a `term` (`mcp/graph_terms.py`), `get_model_summary` names `pair_terms` and `zero_pair_terms`, and `describe_model` takes `describe_pairs`. `explain_prediction` refuses a pairwise model. | `mcp/graph_terms.py`, `mcp/read_tools.py`, `mcp/server.py` |
| Editing | Done in stage 5a. A main-effect edit changes the main effect only, and the report names the pair terms that still use the feature (`interactions_still_using`). The edits `ShiftCells`, `SetCells`, `ScalePairTerm`, `ZeroPairTerm` and `PurifyPairTerm` change a pair term, with `rows` and `columns` selections. The report of such an edit names the cells (`pair_term`). `RemoveFeature` and the constraint `Unused` reach pair terms too. | `edit/pair_edits.py`, `edit/pair_view.py`, `edit/edit_report.py`, `edit/model_view.py` |
| MCP edit tools | Done in stage 5b. `preview_edit` and `apply_edit` take the edits of a pair term, and `list_bins` takes a `term` and lists the bins of the rows and of the columns of a pair term. | `mcp/bin_lists.py`, `mcp/edit_tools.py` |
| `.gamchanger` files | The reader skips entries of type `interaction`. `save_gamchanger` refuses a model with a scored pair term, with the fix steps. | `edit/gamchanger_files.py`, `edit/gamchanger_export.py` |

- The guards of semantic contract 4 ("Do not omit model parts in silence") are
  `test_each_entry_point_names_or_rejects_a_model_with_an_interaction` and its twin in
  `tests/unit/ebaml/llm/test_descriptors.py`, and `test_the_tools_name_or_reject_a_model_that_they_cover_in_part` in
  `tests/unit/ebaml/mcp/test_server.py`.
- `docs/local-explanations.md` ("No interactions") gives the reason for the refusal: with pair terms the effects no
  longer add up per feature, so the greedy solutions are not exact.
- The papers `local-explanations`, `recourse` and `multiclass-scores` in `proofs/papers/` assume a sum of one score per
  feature.
</current_state>

<interpret>
Measured with `interpret` 0.7.8, as locked in `uv.lock`:

- `term_features_` lists the features of each term, for example `[(0,), (1,), (2,), (3,), (0, 1)]`. The scores of a
  pair term are a 2-D array with one axis per feature, the missing and the unseen bin included.
- A user can pass a term of three or more features (`interactions=[(0, 1, 2)]`). `interpret` fits it, warns that it does
  not graph it, and stores a 3-D array.
- A pair term can use its own cuts. `bins_` holds several levels of cuts for a feature: the main effect reads one
  level, a pair term may read another.
- `interpret.utils.measure_interactions(X, y)` ranks the pairs of a data set by the FAST statistic. It is a heuristic
  ranking, not a test: on `y = x0 * x1 + x2` it ranked `(0, 2)` above `(0, 1)`.
</interpret>
</context>

<decisions>
The user answered these questions. Each answer binds you. If the code shows that an answer no longer fits, ask the user
again, and do not reinterpret it.

1. **Pairs only.** Support terms of two features. A term of three or more features raises `UnsupportedModelError`
   with the fix steps (fit with pairs only, or remove the term with `RemoveTerms`), in every entry point, before any LLM
   call.
2. **No milestone version.** Each stage below is one pull request, and each one releases as a PATCH of the current
   minor version (`changelog-and-versioning.md`). Do not set `version` in `pyproject.toml`.
3. **A zero pair term is absent.** A pair term whose scores are all zero changes no prediction, so the structure counts
   it as absent (`ModelStructure.zero_pair_terms`). Each result that leaves it out names it (contract 4).
4. **Pair terms are described on request.** `DescribeEBMRequest(describe_pairs=True)` describes each pair term with a
   score. By default the summary names the pair terms as left out, because each one costs a conversation of three
   requests. The description of a main effect always names the pair terms of its feature. Text, vision and mixed modes
   all serve pair terms.
5. **A term is named as `interpret` names it.** A pair term is `"a & b"`. A name that holds a feature or a pair term is
   a term: `failed_terms`, `TermFailure.term`. `EBMDescription` has no `skipped_terms`: the summary text and the
   `interactions_skipped` warning name the pair terms that a description leaves out.
6. **The MCP tools take a term.** A tool that reads or describes one graph takes `term`: a feature name or a pair term
   name. `get_graph(term)`, `get_graph_image(term)`, the resource `ebm://graphs/{term}` and `describe_graph(term)`
   (the tool `describe_feature` renamed). `get_model_summary` has `pair_terms` (with a score) and `zero_pair_terms`
   (absent), and `list_features` lists the pair terms with their importance.
</decisions>

<design>
<detection>
One function finds the structure of a model, and every entry point calls it where the model enters `ebaml`. Put it in
`ebaml.graphs` next to `terms.py`, because `local`, `edit`, `llm` and `mcp` all read it. Search the registry first
(`reuse.md`), and register the new contract.

- It returns one of three structures: additive (main effects only), pairwise (at least one pair term), or unsupported
  (a term of three or more features). Name each case by a class with its own methods (`solid.md`, "Tell, don't ask"),
  so that a caller asks the structure for its path and never tests `len(term)` again.
- A pair term whose scores are all zero (after `ZeroTerm`, or after the purification below) changes no prediction.
  Decide with the user whether it counts as present. Whatever the answer, the result names each such term, so no part
  of the model is omitted in silence (contract 4).
- The additive check must stay cheap: it reads `term_features_` only, and never the scores.
- Detection of interactions in data (`measure_interactions`) is not part of this plan. It tells the user which pairs
  to fit, which `interpret` already does. Propose it as a separate plan if a stage needs it.
</detection>

<general_or_separate>
Use this test for each module: if the general code is as simple, as fast and as strong in its guarantee as the
additive code, make it general and delete the additive version. Else keep both, behind the structure classes.

| Area | Expected choice | Reason |
| --- | --- | --- |
| Term lookup (`terms.py`), the score of a row, the effect of an edit on data | General | A sum over terms is a sum over terms. |
| Graph text and images | Separate formats, one pipeline | A pair term is a 2-D table or a heat map. Its token count grows with the product of the bin counts. |
| Local explanations and recourse | Separate algorithms | The greedy algorithms and their proofs need additivity. A pair term needs a search over joint bins. |
| Editing | Shared session and history, new selections and edits for 2-D | The history, the review and the save do not depend on the shape of a term. |
</general_or_separate>

<purification>
A pair term and the main effects of its two features can trade score: the same predictions come from many splits.
Read whether `interpret` 0.7.8 exposes a purification (moving the mean of each row and column of a pair term into the
main effects). If it does, decide with the user where to apply it: before a description, so that the text of a main
effect holds all of the one-feature effect, and before an edit, so that a monotone main effect means what the user
thinks. Never purify in place without a record: a purification is an edit with an entry in the history.
</purification>
</design>

<stages>
Do the stages in order. Each one is a pull request with its own changelog fragment, and each one updates its rows of the
README table "Supported models" and the user docs.

1. **Detect the structure.** Add the detection of `<detection>`, and call it in every entry point. A term of three or
   more features raises `UnsupportedModelError` everywhere (decision 1). Add a unit test for each entry point, and
   a test that the additive path reads no scores. No behavior changes for pair terms yet.
2. **Graph text and images of pair terms.** Add a 2-D graph type next to `EBMGraph`, its text format, its simplification
   (merge rows and columns of nearly equal scores, as the 1-D simplification merges bins) and its token budget. Add the
   heat map image for the vision mode. Measure the token cost on the benchmark data. A pair term with many bins must fit
   the budget or fail with the fix steps.
3. **Descriptions of pair terms.** Add the prompts that describe a pair term and the summary of a model with pair terms
   (`baml_src/talk_to_ebm.baml`), with offline BAML tests and live tests. A description of a main effect says that its
   feature also acts in the pair terms that it names. `interactions_skipped` then holds nothing for a pairwise model.
   Decide with the user whether to rename or remove the field (`renames.md`). Change the guards of contract 4 only with
   the approval of the user (`semantic-contracts.md`, "Evidence", step 4).
4. **MCP read and describe tools, and the notebook of pair terms.** The tools serve pair terms as decision 6 says, and
   `describe_model` takes `describe_pairs` (decision 4), so an agent describes the pair terms when it needs them.
   `explain_prediction` still refuses a pairwise model until stage 6. Update the tool snapshot, `docs/mcp.md`, the
   MCP notebook and the guard `test_the_tools_name_or_reject_a_model_that_they_cover_in_part` (contract 4).
   Add the marimo notebook `notebooks/pair_terms.py` (`notebooks.md`): stage 4 completes the read path of a pair term
   (text, heat map, description, MCP), so a reader can try each step on one model. Run each step without a key first,
   and put each LLM call behind a button. Register the notebook as `notebooks.md` says. Stages 5 to 7 each add a
   section to this notebook for their feature.
5. **Editing of pair terms** (two pull requests: 5a for the edit core, 5b for the MCP edit tools and the notebook section). Add 2-D selections (a rectangle of bins, a row, a column) and the edits that make sense on
   them (`Shift`, `SetScores`, `ZeroTerm`, `Scale`, the purification of `<purification>`). Decided: monotone edits and
   constraints read the main effect only, and the report names the pair terms that can still break the order. Extend the edit effect on data, the history, `.gamchanger` export (decided: it
   refuses a model with a scored pair term, with the fix steps), and the MCP edit tools. Add a section on
   the edits of a pair term to `notebooks/pair_terms.py`.
6. **Local explanations with pair terms.** The facts of a prediction are a margin, a counterfactual and a sufficient
   reason. With pair terms, a change of one feature changes the score of each pair term that holds it, so the effects
   do not add up per feature.
   - Write the exact problems as integer programs over the bins: a binary variable for each bin of each feature, and a
     linearized product for each cell of a pair term that the search can reach. Use the CP-SAT backend that
     `local/ortools_backend.py` uses. Name the guarantee of each result in its type (contract 2): an optimum that the
     solver proved, or the best set found in the time limit.
   - Keep the greedy algorithms for the additive structure. They are exact there and proved.
   - Extend the oracle of `tests/unit/ebaml/local/conftest.py` to pair terms, by exhaustive search on a model with four
     features (contract 1), and test every new path against it.
   - Write the proofs: a new topic in `proofs/` for the integer programs and their link to the model (`proofs.md`). Ask
     the user first, because the proof looks large. Until it exists, say in each docstring and in the docs that the
     result is not proved.
   - `explain_prediction` of the MCP server then serves a pairwise model too. Add a section on the explanation of one
     prediction to `notebooks/pair_terms.py`.
7. **Recourse plans with pair terms.** Extend the costs, the difficulties and the plans of `local/recourse.py` to the
   search of stage 6, with the same guards. Update the `recourse` paper. Add a section on recourse plans to
   `notebooks/pair_terms.py`.
8. **Performance.** Run `benchmark/run.py performance` on an additive and on a pairwise model, before and after the
   plan. The additive path must keep its time within the noise. Report the time of the pairwise path, and add a
   kernel in `rust/kernels` only if a profile shows a hot loop (`docs/float-kernels.md`).
</stages>

<done>
- The README table "Supported models" shows ✅ for pair terms in every row, and a term of three or more features fails
  with the fix steps in every entry point.
- Each result names the strength of its guarantee. A result for pair terms that no Lean theorem covers says so in its
  docstring and in the docs.
- The additive path keeps its algorithms, its proofs and its time.
- Each stage has its changelog fragment, its unit, integration and offline BAML tests, and passes `prek run --all-files`,
  `uv run pytest`, mutation testing of the changed lines and the strict docs build.
</done>
