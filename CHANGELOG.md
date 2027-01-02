# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- scriv-insert-here -->

<a id='changelog-1.0.0'></a>
## [1.0.0] - 2027-01-02

### Added

- The public API is stable. It covers the names that `ebaml` exports (`ebaml.__all__`), the functions and the classes that the files of `baml_src/` declare and `baml_sdk` exposes, the names and the argument schemas of the tools of `ebaml-mcp`, and the flags of `ebaml-mcp` and `ebaml-chat`. A breaking change of it needs a new MAJOR version. The page [Stability](https://johnny-godoy.github.io/EBaMl/stability/) says what can change in any release, and which classes you can extend with a promise.
- A name leaves the public API only after a deprecation. Each use of a deprecated name emits a `DeprecationWarning` that names the replacement and the release that removes the name.
- The [migration guide](https://johnny-godoy.github.io/EBaMl/migration/) says what to change in your code for each MAJOR version. Version 1.0.0 breaks nothing of 0.19.6.
- The package names the systems that it supports: Linux, macOS and Windows. Each release installs on each of them with Python 3.12, 3.13, 3.14 and 3.15 before the upload to PyPI. Two pairs are different: macOS on arm64 has a test each day after the release, and Python 3.15 on Linux arm64 does not work, because OR-Tools has no wheel for it.
- Each page of the documentation names the version that it describes.

<a id='changelog-0.19.6'></a>
## [0.19.6] - 2026-12-30

### Fixed

- `describe_ebm` starts no other graph after an error that stops the whole call, such as a missing or rejected API key. The sync form could send requests for more graphs after the first error.

<a id='changelog-0.19.5'></a>
## [0.19.5] - 2026-12-26

### Added

- `LocalFacts.fitted_sufficient_reason`: if no sufficient reason holds at `confidence_level`, the facts give the set that fixes the prediction of the model as it was fitted. The explanation in words gives both results, and says that the uncertainty of the model can change the second one.

- The tool `get_row_counts` of `ebaml-mcp`: it counts the rows of `--data` that meet some conditions, with the predictions of the model for them. With `--labels`, it also gives the accuracy and the wrong rows. The chat (`ebaml-chat`) can now answer questions such as "how many people over 40 does the model reject?".

- `explain_instance` checks that the counterfactual says how far each input must go. A text that leaves it out, or that shows the name of a field such as `is_optimal`, goes back to the LLM once. If the target is still missing, `ebaml` adds the computed values to the text and lists them in the new field `LocalExplanation.added_changes`.

- `RecourseOptions.missing_codes` names the values that stand for a missing record, such as `-9`. A counterfactual never moves a feature to them. The tool `explain_prediction` of `ebaml-mcp` takes the same argument.

- `ebaml-chat` and `ebaml-mcp` take `--min-support`, the share of the training data that a value needs to count as realistic. By default (0.01), the chat explains a prediction for the realistic values and says so. With `--min-support 0`, the explanation covers every value of the training data, the rare ones too.
- The MCP tool `explain_prediction` takes `min_support` and `accepted_by_bags`.

- `RecourseOptions(accepted_by_bags=True)` returns a plan that each outer bag of the EBM accepts too, so a model that is fitted again accepts it more often. This is an estimate, not a guarantee.

- `MipCover(extra_cost=0.05)` is a shortcut for recourse plans with costs. The search may stop at a plan that costs at most this share more than the cheapest one, and `minimality` says `WITHIN_EXTRA_COST`. The default stays exact.

### Changed

- **BREAKING:** The keys of the fact texts that name the confidence say what the search asked for: `asked_for_a_flip_at_confidence` and `asked_for_a_guarantee_at_confidence` for a data scientist, and `asked_for_a_flip_even_if_the_model_is_somewhat_off` and `asked_for_a_guarantee_even_if_the_model_is_somewhat_off` for a layperson. A subclass of `Audience` that returns the names `flip_holds_...` or `guarantee_holds_...` must use these names.

- The search for a plan with costs is faster, because the solver sees only the bins that a cheapest plan can need. The cost of the plan stays the lowest one.
- Several plans with costs are found faster: the cost strategy runs once for all plans, and the solver starts at once on the small program.

- Among plans of the same cost, `compute_local_facts` returns the one whose scores leave the most room for a new fit of the model. This applies to a plan with costs or with a target class. On the LendingClub data, 84 % of the new fits accept the plan, and 75 % accepted it without this choice.

- `PairGraph.to_text` merges the bins of a pair term by up to 30 % of the range of the scores, so a large term gets a text at a small token budget. Above 10 %, the text says how far a score can be from the model.

- The plans and the sufficient reasons of a model with pair terms are found faster. The solver sees only the bins that a cheapest plan can need, and the worst completion of a sufficient reason needs no solver when the pair terms form a small enough graph. The cost of the plan stays the lowest one.

- The search for a cheapest plan of a target class is faster for a model with many bins.

- Several plans of a model with many bins take less time. A plan of a binary model without pair terms and without a cap on the number of changes comes from an exact search of its own, and not from the MIP solver.

### Fixed

- The default solver of the counterfactuals and the sufficient reasons keeps its time limit. HiGHS could loop with no end in its presolve, most often for a plan that each outer bag must accept, and the call never returned.

- The chat and `explain_with_mcp` give the sufficient reason of the model as fitted when no set has the confidence level, and they name its limit. They name one number when you ask for one new value of a plan, not a range.

- The words of a counterfactual write a range as one value, such as "from 45 to a value between 20 and just below 30". They do not repeat "from" after "to".

- The cost of a counterfactual of a model with pair terms is the exact sum of the costs of its changes. On some platforms, a plan with one change had the cost `0.9999999999999999`.

<a id='changelog-0.19.4'></a>
## [0.19.4] - 2026-12-25

### Fixed

- The counterfactual in words names the new value of each change, such as "from 59 to just below 61.5". The guidance of `Layperson` allowed only the values that the person has, so the LLM often wrote "lower the glucose from 138" and left out how far.
- The tool `explain_prediction` of `ebaml-mcp` tells the agent what a missing sufficient reason means: no set holds at the asked confidence, and `confidence_level=0` asks for a set of the model as fitted. An agent could report that no set exists at all.

<a id='changelog-0.19.3'></a>
## [0.19.3] - 2026-12-24

### Added

- The status `MinimalityStatus.INPUT_OUTSIDE_PROVED_RANGE` marks a counterfactual, a sufficient reason or a cover whose numbers are outside the range that the proofs cover (`EBAML_UNPROVEN_INPUTS=warn`). The explanation then never calls the set the smallest, and it does not report a near tie that does not exist.

- `ebaml` exports the types of a solver backend for models with pair terms: `ProgramBackend`, `BinaryProgram`, `LinearConstraint` and `ProgramResult`. The guide "Your own solver backend" shows both methods that a backend needs.
- `ebaml` exports `TokenLearner`, `TokenEstimator`, `JSONObject`, `Direction`, `MonotoneDirection`, `AlignTarget`, `HistoryKind`, `RevisionInfo`, `RowChanges` and `ClassChange`, so no option, result or custom audience of the guides needs an import from a submodule.
- The docs page "Stability" says what the public API covers and which classes keep a promise for your subclass.

- The package ships an agent skill, so that a coding agent such as Claude Code knows how to write code with `ebaml`. Install it in a project with `uvx library-skills --claude --skill ebaml --no-tool-skill`.

### Changed

- The public Python API is the names that `ebaml` exports. The submodules and `ebaml.benchmark` are internal and can change in any release. The page "API reference" lists each exported name.

### Fixed

- With `EBAML_UNPROVEN_INPUTS=warn`, a search of a covering problem on numbers above 2^900 finishes with a warning. It raised `UnsupportedModelError` at its last step.
- A relative path in `EBAML_BAML_BIN` resolves against the working directory, and not against the source checkout.
- The runtime type checks of `beartype` cover the exception classes of `ebaml`.

### Security

- PyPI gets a PEP 740 attestation of each distribution file, so you can check which workflow and commit built it.
- Each GitHub release has a CycloneDX SBOM of the Rust crates of each wheel.

<a id='changelog-0.19.2'></a>
## [0.19.2] - 2026-12-21

### Added

- Fourteen `EBAML_*` environment variables set the type checks, the SDK generation, the model, the base URL, the retries, the timeout, the concurrency, the progress bar, the token learning, the cache directory, the log level, the log format, the `baml` command and the handling of unproven inputs. See the page "Environment variables".
- `read_settings` and `Settings` expose the variables. A value that EBaMl cannot read raises `InvalidSettingError`, which names the variable.
- `ModelOptions` has the fields `max_retries` and `timeout_seconds`.
- `EBAML_UNPROVEN_INPUTS=warn` lets the threshold search and the cover check accept finite numbers above 2^900. They report `UnprovenInputWarning` and set the certificate to `False`.

### Changed

- The linear model of a covering problem accepts every finite gain, worst case and scale whose quotient is at most
  2^1000 in size, which are the hypotheses of its Lean theorems. It drops the limit of 2^500 on the numbers and the
  limit of 2^-500 on the scales, so a margin of only very small or subnormal numbers no longer raises
  `UnsupportedModelError`.

- **BREAKING:** EBaMl no longer runs `baml generate` or `baml toolchain use` on its own. A missing or skewed `baml_sdk` raises `SDKUnavailableError` with the manual steps. Set `EBAML_AUTO_GENERATE_SDK=on` to restore the automatic repair.
- A request that runs out of time raises `ProviderUnreachableError`.

### Fixed

- The linear model rejects a noise level that is not finite with `UnsupportedModelError`, because its theorems need a
  finite one.

<a id='changelog-0.19.1'></a>
## [0.19.1] - 2026-12-20

### Changed

- The BAML toolchain and `baml-bridge` move to 0.28.0, with updated Python dependencies. A rejected key or image is
  still sent once and not retried.

- The linear model of a covering problem accepts a gain, a worst case or `epsilon` of any size up to 2^500, subnormal
  numbers included, because a Lean proof covers the division of `Float` for a quotient below the smallest subnormal
  number. A scale must be from 2^-500 to 2^500 in size.

<a id='changelog-0.19.0'></a>
## [0.19.0] - 2026-12-20

### Added

- Pair terms (feature interactions) work in every feature of EBaMl: graph text and images, descriptions, local explanations, recourse plans, editing and the MCP server. The table "Supported models" in the README says what each ⚠️ limit means.

<a id='changelog-0.18.4'></a>
## [0.18.4] - 2026-12-20

### Added

- `PairGraph` holds the graph of a pair term (`"a & b"`): a table of scores with the bins of one feature on the rows and the bins of the other on the columns. `PairGraph.from_ebm` reads it from a fitted EBM, `simplify` merges neighbouring rows and columns of a continuous feature, and `to_text` and `from_text` write and read its text.
- `PairTextOptions` sets the text of a pair term. Its default token budget is 16000 tokens, because a table has many cells: with it, a pair term of two continuous features with 62 bins each fits in about 35 by 35 bins.
- `pair_graph_png`, `pair_graph_svg` and `pair_graph_figure` draw the graph of a pair term as a heat map for the vision mode, with one panel for each class of a multiclass classifier and one color scale centred at 0. `PairImageOptions` sets the labels. They need the extra `vision`.

- `describe_pair_graph` and `describe_pair_graph_async` describe the graph of a pair term (`"a & b"`) in plain words, in the text, vision and mixed modes. `DescribePairGraphRequest` holds the model and the name of the term.
- `DescribeEBMRequest(describe_pairs=True)` makes `describe_ebm` describe each pair term whose scores are not all zero, and the summary covers these terms too. It is off by default, because each pair term costs one more conversation with the LLM.
- `GraphOptions(pair_max_tokens=...)` sets the token budget of the table of a pair term. The default is 16000 tokens.
- `ModelStructure.scored_pair_terms` names the pair terms whose scores are not all zero.

- The MCP tools `get_graph`, `get_graph_image` and `describe_graph` read a pair term by its name, such as `"age & income"`: the table, the heat map and the description of the pair term. The graph of a feature names the pair terms of the feature.
- `list_features` of the MCP server lists the pair terms with their importance.
- The MCP tool `describe_model` takes `describe_pairs`, which adds a description of each pair term to the summary.

- The edits `ShiftCells`, `SetCells`, `ScalePairTerm` and `ZeroPairTerm` change the scores of a pair term. `ShiftCells` and `SetCells` select the rows and the columns of the term with the selections of a main effect. A multiclass classifier takes `class_label`.
- The edit `PurifyPairTerm` moves the weighted mean of each row and of each column of a pair term into the main effects of its two features. It changes no prediction.
- The report of an edit of a pair term has `pair_term`, and each change names a cell. A session applies, undoes, replays and measures these edits on data like the other edits.

- The MCP edit tools `preview_edit` and `apply_edit` take the edits of a pair term (`ShiftCells`, `SetCells`, `ScalePairTerm`, `ZeroPairTerm`, `PurifyPairTerm`). The fields `rows` and `columns` select the cells with the same selections as a main effect.
- `list_bins` gives the bins of the rows and of the columns of a pair term, with the training weight of each bin.

- `explain_instance`, `compute_local_facts` and the MCP tool `explain_prediction` explain a model with pair terms. The counterfactual, the sufficient reason and the recourse options are the solutions of integer programs over the finest bins of each feature. `LocalOptions.search` must be a `MipCover`, whose backend and time limit the programs use. The result says if the solver proved the optimum (`SOLVER_PROOF`) or ended at the time limit (`UNPROVED`). A Lean proof covers the cell variables of the programs, and no proof covers the solver.
- `OrToolsBackend.solve_program` solves a binary program. The protocol `ProgramBackend` names it.
- The contributions of a model with pair terms list each pair term with the values of both features.

- `RecourseOptions` works for a model with pair terms: immutable features, allowed values, costs, the cap on the changes and diverse plans become constraints of the integer programs of the counterfactual. Each plan reports if the solver proved it cheapest.

### Changed

- The description of a main effect names the pair terms that its feature also acts in, because the graph of the feature does not show them.
- The summary of `describe_ebm` names the pair terms that it leaves out: each pair term whose scores are all zero, and each other pair term when `describe_pairs` is off. An `interactions_skipped` warning gives the same names with the reason.

- **BREAKING:** The MCP tools `get_graph` and `get_graph_image` take the argument `term` in place of `feature`, and the resource is `ebm://graphs/{term}`. By default, `max_tokens` of `get_graph` is 3000 for a feature and 16000 for a pair term.
- **BREAKING:** The MCP tool `describe_feature` is `describe_graph`, and it takes `term`.
- **BREAKING:** The result of `get_model_summary` names the pair terms with a score in `pair_terms`, and the pair terms whose scores are all zero in `zero_pair_terms`, in place of `skipped_terms`.
- The MCP agent of `ebaml-chat` reads the pair terms of each feature that matters.

- **BREAKING:** `save_gamchanger` raises an `UnsupportedModelError` for a model with a pair term that has a score. The message names the pair terms. Before, the file left them out and the result named them in `left_out`.

- **BREAKING:** The MCP tool `list_bins` takes the argument `term` in place of `feature`.

- A model with a pair term that has a score no longer raises `UnsupportedModelError` in the local explanations. A term of three or more features still does.

### Removed

- **BREAKING:** `EBMDescription.skipped_terms` and the `skipped_terms` field of the result of the MCP tool `describe_model`. The summary text and the `interactions_skipped` warning name the pair terms that a description leaves out.
- **BREAKING:** `EBMDescription.failed_features` is `failed_terms`, and `FeatureFailure` is `TermFailure` with the field `term`, because a failed description can be of a pair term. The result of the MCP tool `describe_model` has `failed_terms`, each with `term`. The log events are `terms_failed`, with the key `terms`, and `truncated_reply`, with the key `term`.

<a id='changelog-0.18.3'></a>
## [0.18.3] - 2026-12-18

### Added

- `model_structure` reads the structure of the terms of an EBM: `Additive` (main effects only) or `Pairwise` (at least one pair term with a score other than zero). It is the first step of the support for pair terms.
- `LocalFacts.zero_pair_terms` names the pair terms whose scores are all zero. Such a term changes no prediction, so the local explanations leave it out and name it.

### Changed

- The BAML agent (`explain_with_mcp`) and the chat (`ebaml-chat`, `chat_with_mcp`) know the edit tools of `ebaml-mcp`. They check business constraints with `check_constraints`, preview a repair before they recommend it, apply an edit only when you ask for it, and then report its effect on the data and on subgroups. They call the tools that ask another language model only on request.
- In the chat, the agent lists the edits of the session with `list_edits` and takes one back with `undo_edit` when you ask.

- **BREAKING:** Every entry point rejects a model with a term of three or more features with an `UnsupportedModelError`, before any LLM call. The message names the terms and the fix steps: fit with pairs only, or remove the terms with `ebm.remove_terms`.
- The local explanations accept a model whose pair terms have zero scores, because such a model predicts as a model without pair terms.

<a id='changelog-0.18.2'></a>
## [0.18.2] - 2026-12-14

### Changed

- `EBMGraph.to_text` writes the JSON keys of a graph once for all its lines, and skips a simplification level whose
  bins are the bins of the level before it. The text is the same, and it is faster on every model. A `check_budget`
  function must give one answer for one text.
- `explain_instance` and `compute_local_facts` draw the bins of the completions once for each model, seed and number of
  samples, so the second and later explanations of one model are faster. The shares are the same.
- `edit_effect` bins the rows once for the models with equal bins, so an edit that keeps the bins
  measures its effect faster. The scores are equal to the scores of `decision_function`.

<a id='changelog-0.18.1'></a>
## [0.18.1] - 2026-12-13

### Changed

- The table of token weights, the file of learned weights and the lines of a graph text are checked against their fields when ebaml reads them. A field of the wrong type gives the same error as a missing field.

### Fixed

- `EditSession.history_table` and the history tools of the MCP server no longer hang on a history with two ids that share their random tail. Each such id gets its whole hex form as its short id.

- The Linux wheels ship the compiled kernels without debug symbols. The release check rejected them, so the versions after 0.17.0 got a tag but no GitHub release and no upload.

### Security

- ebaml writes and reads JSON with msgspec, and no longer depends on orjson. orjson 3.10.6 to 3.13.0 have unpatched vulnerabilities in its parser and writer (Trail of Bits, December 2026).

<a id='changelog-0.18.0'></a>
## [0.18.0] - 2026-12-13

### Added

- The docs page "Float kernels" says which algorithms of the local explanations, the graph simplification and the multiclass graphs run as compiled Rust kernels. It also says what the Lean proofs show and leave out, which platforms have wheels, and what the status `float_near_tie` means for a reader of an explanation.

<a id='changelog-0.17.2'></a>
## [0.17.2] - 2026-12-13

### Changed

- A Lean proof bounds the rounding error of the numbers that the covering search of a counterfactual reads: each gain of a reachable bin is within three units of the exact gain, and the worst case of each margin is within `3 n + 2` units of the exact worst case.

- The local explanations of a classifier with several classes read the scores and the deviations of each margin from a compiled Rust kernel: the score of the winner minus the score of the rival, and the sum of their two deviations. A Lean proof shows that the Rust code computes the Lean kernel, and that each value is within one rounding of the exact value. The rounded sum of the deviations plus that rounding still bounds the deviation of the difference for every correlation between the two classes.

- The covering problems of the sufficient reasons with several margins and of the counterfactuals of a chosen class check each set of picks with a compiled Rust kernel. A Lean proof shows that the Rust code computes the Lean kernel, and that a certified check gives the sign of the exact sum of each margin. `CoveringProblem.check` returns the margins, the check and the flag of the certificate.

- The greedy of a covering problem removes the picks that its set does not need with a compiled Rust kernel, through the new method `CoveringProblem.prune`. A Lean proof shows that the Rust code computes the Lean kernel, that the result passes the check of the set if the picks pass it, and that no pick of the result can be removed when every gain of the picks is at least zero.

- The reduction of a covering problem, which removes the alternatives that no smallest set needs, runs in a compiled Rust kernel. A Lean proof shows that the Rust code keeps exactly the alternatives that the rules of the reduction keep, so the smallest size of a sufficient set does not change. A gain that is not finite raises `UnsupportedModelError`.

- The status of a covering set and the lower bound of the cost of a counterfactual come from a compiled Rust kernel. A Lean proof shows that the status "at the lower bound" gives the fewest changes, and that the cost bound is the exact product rounded once, which no valid plan beats when the product is exact, as it is with unit costs. A cost or a number of changes that is not finite, is negative, or is larger than 2^500 raises `UnsupportedModelError`.

- The coefficients and the needs of the linear model that the MIP solver reads, and the picks that EBaMl reads back from a solution, come from a compiled Rust kernel. A Lean proof shows that dividing a margin by its positive scale keeps its solutions, that each coefficient is the quotient rounded once or zero below `1e-12`, and that each picked variable has a value above `0.5`. A gain, a worst case or a scale that is not zero and is outside 2^-500 to 2^500 in size raises `UnsupportedModelError`.

- The diverse plans of a counterfactual remove the bins of each plan from the reachable bins in a compiled Rust kernel. A Lean proof shows that the reachable bins after each plan are the limits of Theorem 3 of the recourse paper, so the next plan uses no change of an earlier plan and costs at least as much.

- The centring of the scores of a multiclass graph (`EBMGraph.from_ebm`) runs in a compiled Rust kernel. A Lean proof shows that the difference of the scores of two classes in one bin changes only by the rounding of the two subtractions. A score that is not finite, or that is larger than 2^500 in size, raises `UnsupportedModelError`. For 8 classes or more, the last digit of a centred score can differ from the earlier result, because the kernel adds the scores from the first class to the last.

### Fixed

- A covering problem whose returned set has a margin too close to zero for the floating-point arithmetic to decide its sign reports the status `float_near_tie`, so the explanation does not call the set optimal.

- On Linux with aarch64, the package installs OR-Tools 9.15 for Python 3.10 to 3.14, because OR-Tools 10.0.0rc1 has no wheel for that platform. All other platforms keep OR-Tools 10.0.0rc1 or later. Python 3.15 on Linux with aarch64 still has no OR-Tools wheel.
- The wheel of Linux on aarch64 is built and tested in a manylinux 2.34 image, because the native library of `interpret` for that platform needs glibc 2.29.

<a id='changelog-0.17.1'></a>
## [0.17.1] - 2026-12-13

### Added

- **BREAKING:** `MinimalityStatus.FLOAT_NEAR_TIE` marks a counterfactual or a sufficient reason of one margin whose sort met a sum too close to the threshold for the floating-point arithmetic. The set is the answer of the code, but `is_optimal` is false, the lower bound is zero, and the prompts do not call it the smallest.

### Changed

- `ebaml` ships platform wheels for Linux, macOS and Windows that hold compiled Rust kernels. A Lean proof covers each kernel: the Lean translation of the Rust code computes the proved Lean kernel. An install from the source distribution builds the kernels and needs a Rust toolchain.

- The local explanations compute the score of each bin moved by `z` standard deviations with a compiled Rust kernel. A Lean proof bounds the error of each score by two roundings.
- The local explanations reject a model with a NaN or an infinite score or standard deviation with `UnsupportedModelError`, because the error bound of the robust scores holds for finite values only.

- The minimum change and the minimum sufficient reason of one margin come from a compiled Rust kernel. A Lean proof shows that a certified answer of the kernel is the exact minimum of the model, with the floating-point errors bounded. For a regressor or a multiclass classifier, the proof takes the offset of the margin and the differences of the scores as the code rounds them.
- The local explanations reject a model with a score or a standard deviation above 2^900 in size with `UnsupportedModelError`, because the error bound of the threshold search assumes that no sum overflows.

- The counterfactual of a decision with several margins (the answer "inside" of an interval, the class of a multiclass classifier) takes the margin with the fewest changes in a compiled Rust kernel. A Lean proof shows that the choice is the exact minimum change of the decision when the answer of every margin is certified. If one margin has an answer that is not certified, the counterfactual has the status `FLOAT_NEAR_TIE`, because a change of fewer features can exist for that margin.
- The proof of the threshold search covers the rounding of the offset of a margin, `b - t` of a regressor and `b_w - b_j` of a multiclass classifier, so the minimum change and the minimum sufficient reason are proved for the exact offset. The tolerance of the certificate grows by one error unit for this.

- The sufficient reason of a decision with several margins (an interval of a regressor, a multiclass classifier) reads the worst case and the gains of each margin from a compiled Rust kernel. A Lean proof bounds the rounding error of each gain and of each worst case. The worst case adds the lowest scores in order, as the sufficient reason of one margin does, so a decision with one margin gets the same worst case on both paths. Scores, deviations and offsets that are not finite, or larger than 2^900, raise `UnsupportedModelError` on both paths.

- The counterfactuals that use a covering search (a target class, or a cost for each change) read the worst case and the gain of each reachable bin from a compiled Rust kernel. A Lean proof shows that the Rust code computes the Lean kernel. The worst case adds the scores of the instance in order, as the minimum change of one margin does. Scores, deviations and offsets that are not finite, or larger than 2^900, raise `UnsupportedModelError`.

### Fixed

- `EBMGraph.simplify` opens a group at a bin with a NaN score in any class of a multiclass graph. A NaN in a class other than the first joined the open group.

<a id='changelog-0.17.0'></a>
## [0.17.0] - 2026-11-28

### Added

- Support for Python 3.12, 3.13, 3.14 and 3.15. The package installs on Python 3.12 and later, and CI tests each of these
  versions on Linux.

### Changed

- The package requires `ortools` 10.0.0rc1 or later, a release candidate. It is the first release of `ortools` with a
  wheel for Python 3.15.

<a id='changelog-0.16.0'></a>
## [0.16.0] - 2026-11-28

### Added

- `DescribeEBMRequest(render_timing=...)` chooses when `describe_ebm` renders its graphs. `RenderTiming.BEFORE_REQUESTS`, the default, renders every graph before the first request, so a graph that cannot fit the token budget fails before the LLM is paid. `RenderTiming.WITH_REQUESTS` renders each graph while the other requests wait for the LLM, which is 8 % faster on a model with 100 features and 1024 bins when each reply takes 100 ms.

### Changed

- The graph text is 40 to 58 % faster on every model of the performance benchmark, for example 1.31 s to 0.58 s for the 100 graphs of a model with 1024 bins, so `describe_ebm`, `describe_graph` and the graph tools of the MCP server wait less. Each text stays the same.
- `edit_effect` predicts each set of rows once for each model: 0.47 s to 0.22 s for an edit of a model with 100 features, and 69 ms to 49 ms for the `get_edit_effect` tool. The numbers stay the same.
- `explain_instance_async` computes the facts, and `describe_ebm_async` renders the graphs, in a thread, so the event loop serves other work meanwhile. The facts blocked the loop for up to 0.6 s on a model with 500 features.
- `import ebaml` loads skops only at the first save, which is about 0.25 s less at each start of a process.

- The graph text of a model with many bins is 20 to 35 % faster, for example 633 ms to 446 ms for the 100 graphs of a model with 1024 bins, so `describe_ebm`, `describe_graph` and the graph tools of the MCP server wait less. Each text stays the same.
- `edit_effect` scores the rows once for each model: an edit of a model with 100 features and its effect take 153 ms instead of 272 ms. The numbers stay the same.
- `import ebaml` loads OR-Tools only at the first MIP search, which is about 0.1 s less at each start of a process that computes no local explanation.

- EBaMl requires `baml-bridge` 0.26.0 and the BAML toolchain 0.26. A source checkout must run `baml generate` with the toolchain 0.26, because the BAML files use its syntax.

<a id='changelog-0.15.1'></a>
## [0.15.1] - 2026-11-28

### Added

- `uv run python benchmark/run.py performance` measures the time of the work of EBaMl around the LLM requests, with a local fake LLM and no real request: the graph text, the local facts, an edit, each LLM call in its sync and its async form, and each MCP tool. `benchmark/run.py performance compare` compares two runs workload by workload.

### Changed

- **BREAKING:** The benchmark command takes the kind of benchmark as its first argument. `uv run python benchmark/run.py accuracy --task jumps` replaces `uv run python benchmark/run.py --task jumps`, and the questions live in `benchmark/accuracy/data/`.

<a id='changelog-0.15.0'></a>
## [0.15.0] - 2026-11-27

### Added

- `describe_graph_async`, `describe_ebm_async`, `explain_instance_async` and `propose_difficulties_async` await the LLM requests, so an application that runs an event loop serves other work while the LLM answers. Each takes the request of its sync twin and gives the same result.
- `LLMReplyError` is the error of a reply that stays cut off by `max_tokens` after the retries, or does not parse. `describe_ebm` reports it for the feature of that reply.
- `LLMRequestError.affects_every_request` says whether an error stops `describe_ebm` at once (a missing or rejected key, an unreachable provider, a model that reads no images) or concerns one feature (a rate limit, an unreadable reply).

### Changed

- **BREAKING:** `describe_ebm` keeps the descriptions of the other features when the request of one feature fails. `EBMDescription.failed_features` names each feature that failed, with its error, and the summary says that it does not cover them. If every feature fails, `describe_ebm` raises the error of the first feature.

- The LLM tools of `ebaml-mcp` (`describe_feature`, `describe_model`, `propose_difficulties`) await the async form of their LLM call, so the server answers other tool calls and runs several LLM calls at the same time.
- **BREAKING:** `describe_model` of `ebaml-mcp` returns JSON: the description in `text`, the parts that it leaves out in `skipped_terms` and `skipped_features`, and each feature whose description failed in `failed_features`, with its `error_type` and `message`. The server keeps no result with failed features, so the next call asks again.

<a id='changelog-0.14.1'></a>
## [0.14.1] - 2026-11-27

### Fixed

- The monotonicity task of the benchmark reads "Not monotonic", "non-monotone" and "neither increasing nor decreasing" as "not monotone". The parser read no label, or "increasing", for these answers and scored a correct answer as wrong.

- `EBMGraph.to_text`, the graph image and `confidence_factor` raise `OptionRangeError` for a `confidence_level` that is not between 0 and 1. A level of 1 wrote infinite bounds that are not valid JSON, and a level such as 95 failed in SciPy.
- `EBMGraph.from_text` and `parse_graph_text` raise `GraphTextError` for bounds at a confidence level of 0%, and for lower and upper bounds at two different levels. The parser divided by zero for the first, and used the wrong level for the second.

<a id='changelog-0.14.0'></a>
## [0.14.0] - 2026-11-26

### Added

- `benchmark/run.py --mode text|vision|mixed` asks the TalkToEBM questions with the graph as text, as an image, or as both, so the accuracy of the graph modes can be measured. The BAML function `answer_benchmark_question` takes the PNG image of the graph in base64 (`png_base64`).

### Fixed

- `benchmark/run.py` counts an answer that runs out of the token limit as wrong and goes on, instead of stopping the run and losing every result.
- `propose_difficulties` keeps the rating of an input when the model copies the type of the input with its name ("income (continuous)"). The prompt writes each name in quotes and asks for the text between the quotes, and the reader also accepts a name with its quotes or its type. Such a reply lost every rating.

<a id='changelog-0.13.1'></a>
## [0.13.1] - 2026-11-26

### Added

- `graph_png`, `graph_svg` and `graph_figure` draw the graph of a feature as an image: a step line with a confidence band for a continuous feature, bars with error bars for a categorical or boolean feature, and one series for each class of a multiclass classifier. `GraphImageOptions` sets the title, the score axis, the feature format and the confidence level. The image shows the same bins, scores and bounds as the graph text.
- The extra `vision` (`pip install "ebaml[vision]"`) installs matplotlib for the graph images. `MissingExtraError` names the extra when it is missing.
- `ModelKind.score_axis` names the score axis of a graph image for each model kind.
- `EBMGraph.series` splits the scores of a graph into one `GraphSeries` for each output, and `EBMGraph.resolve_format` gives the feature format that the text and the image present.
- `GraphOptions(mode=...)` chooses how each graph reaches the LLM in `describe_graph` and `describe_ebm`: `GraphMode.TEXT` (the default) sends the graph text, `GraphMode.VISION` sends an image of the graph, and `GraphMode.MIXED` sends the text with an image of the same simplified graph. The vision prompt asks the model to call each value that it reads from the image an estimate, and the mixed prompt takes every number from the text.
- `GraphOptions(vision_fallback=...)` chooses what a call in vision or mixed mode does when the model reads no images: `VisionFallback.RAISE` (the default) raises `VisionUnsupportedError`, and `VisionFallback.TEXT` sends the graphs as text and emits one `VisionFallbackWarning`. The first rejection decides for the whole call, and a rejected request is not retried.
- `ModelOptions(vision=False)` says that a model reads no images, so the fallback applies before any request.
- The BAML chain `describe_graph_cot` takes the PNG image of a graph in base64 (`png_base64`) next to the graph text, and the call needs the text, the image or both.
- The MCP tool `get_graph_image` returns the PNG image of the graph of one feature as MCP image content, with a note that names the interaction terms that the image leaves out. An agent that reads images can look at the shape of a graph itself.
- The MCP tools `describe_feature` and `describe_model` take `mode` and `vision_fallback`. The server keeps one description of the model for each mode.

<a id='changelog-0.13.0'></a>
## [0.13.0] - 2026-11-24

### Changed

- The recourse proof covers the counterfactual of a chosen class of a multiclass classifier. Lean shows that its plans are exactly the changes that make the chosen class win, so the guarantees of the costs, the cap and the diverse plans hold for it.

<a id='changelog-0.12.3'></a>
## [0.12.3] - 2026-11-24

### Added

- `RecourseOptions(plans=k)` returns up to `k` diverse plans, cheapest first. As in GAM Coach, each plan after the first uses no pair of a feature and a bin of an earlier plan. The facts list the other plans, and the prompt calls each one the cheapest only without the changes of the earlier plans.

- `propose_difficulties(ProposeDifficultiesRequest(ebm, instance))` asks the LLM how hard the change of each input is, on the scale of `Difficulty`, with a reason for each input. It returns a `DifficultyProposal`, whose `costs` is a `ScaledCost` to pass to `RecourseOptions(costs=...)`. It runs no search, so the caller checks the proposal first.
- `DIFFICULTY_MULTIPLIERS` gives the cost multiplier of each level: each level costs twice the level below it.
- `ScaledCost(proposed_by_model=True)` marks difficulties that a language model proposed, and the facts and the explanation then call them guesses to check.

- The MCP tool `explain_prediction` takes the recourse arguments `immutable`, `allowed`, `difficulty`, `cost_strategy` (`unit` or `data`), `difficulty_from_model`, `max_changes` and `plans`, so an agent can ask for plans that a person can carry out.
- The MCP tool `propose_difficulties` (with `--llm`) asks the LLM how hard each change is, and returns the arguments to pass to `explain_prediction`.

### Changed

- **BREAKING:** The field `LocalFacts.counterfactual` is replaced by the list `LocalFacts.counterfactuals`, which the constructor takes; an empty list means that no plan exists. `LocalFacts.counterfactual` is a read-only property that gives the first plan, or `None`.
- **BREAKING:** `MinimalityStatus.is_smallest` is renamed `is_optimal`, because with costs the claim is the cheapest plan, not the smallest set.
- **BREAKING:** `Counterfactual.lower_bound` (a number of changes) is replaced by `Counterfactual.cost_lower_bound` (a cost that no plan beats).
- **BREAKING:** `Change` has the new required field `to_bin`, the index of the new bin.
- **BREAKING:** The facts of the MCP tool `explain_prediction` hold the list `counterfactuals` in place of `counterfactual`.

- **BREAKING:** The texts of `facts_to_texts` name the claim of a counterfactual and of a sufficient reason `is_optimal`, the name of the field that they render, in place of `is_smallest_set`. The prompts read the new key.

### Removed

- **BREAKING:** `LocalFacts.counterfactual` is removed. Read the list `LocalFacts.counterfactuals`: it is empty when no plan exists, and its first item is the cheapest plan.

<a id='changelog-0.12.2'></a>
## [0.12.2] - 2026-11-22

### Added

- `RecourseOptions(costs=...)` makes the counterfactual the cheapest plan under a cost strategy: `UnitCost` (the default, the fewest changes), `DataCost` (distances in the training data, as GAM Coach computes them), `UserCost` and `ScaledCost`. `CostStrategy` is the protocol of a strategy of your own.
- `RecourseOptions(max_changes=...)` caps the number of changes of the counterfactual.
- `Counterfactual.cost` holds the cost of the plan. With costs that are not all equal, `MipCover` solves the integer program of the plans, and `GreedyCover` and `LocalSearchCover` return a valid plan marked `UNPROVED`.
- The counterfactual facts and prompt name the costs and the cap, so the explanation calls a plan the cheapest under the given difficulties and never the fewest changes.

### Changed

- **BREAKING:** `Counterfactual` has the new required field `cost`. Code that builds a `Counterfactual` by hand must pass it.

### Fixed

- The sufficient reason of a decision with several margins no longer comes back as "none" when a gain is rounding noise of zero (such as `2.8e-17`). The LP solver had called the problem infeasible, so the facts claimed that no set of inputs keeps the decision.

<a id='changelog-0.12.1'></a>
## [0.12.1] - 2026-11-22

### Added

- `LocalOptions(recourse=RecourseOptions(...))` limits the counterfactual to changes that a person can make: `immutable` names the features that must not change, and `allowed` gives the values of a feature as a `ValueRange` or as `Levels`.
- `ValueRange(match=...)` chooses how a range selects the bins of a continuous feature: `RangeMatch.OVERLAP` (the default) or `RangeMatch.INSIDE`.
- `RecourseOptionError` tells that the recourse options name an unknown feature, do not fit the type of a feature, or leave no plausible value.
- The counterfactual facts and prompt name the immutable features and the allowed values, so the explanation claims "smallest" only within these limits.

<a id='changelog-0.12.0'></a>
## [0.12.0] - 2026-11-22

### Changed

- Each page of the documentation has its own description and a title that names it, and the site loads the system fonts and no stylesheet from Google Fonts.
- The site no longer publishes the implementation plans of the milestones. `ROADMAP.md` links them on GitHub.

### Fixed

- The active link of the nav and the labels of the API reference have enough contrast for WCAG 2.2 AA in the light and the dark color scheme.
- A frame that holds the focus, such as an embedded notebook or paper, shows a focus ring, and the hidden "Back to top" button no longer takes the focus.
- The headings of the pages Setup, Usage and Choosing the model no longer skip a level.
- Each embedded paper has a link to its PDF next to the frame, for readers whose browser does not show the frame.
- The graph of income has a fixed size, so the home page does not move when the image loads.

<a id='changelog-0.11.0'></a>
## [0.11.0] - 2026-11-21

### Added

- The documentation has the pages "What is an EBM?", which defines an EBM, a glass-box model, a graph and a local explanation, and "Why EBaMl?", which follows one graph and one prediction from the model to the words.
- The home page of the documentation sends each reader to a first page: a reader new to EBMs, a person who explains decisions, a user of the API and a developer of an agent.

### Changed

- The README is a short introduction with a quick start that runs as written. The setup, the usage, the providers, the notebooks and the development guide are on the documentation site.

<a id='changelog-0.10.0'></a>
## [0.10.0] - 2026-11-21

### Added

- `EditSession` and every edit, constraint and report work on multiclass classifiers. An edit of a graph takes `class_label`: the class to change, or `None` for every class. `Monotonize` serves multiclass models, which `monotonize` of `interpret` refuses.
- The report of an edit names the class of each changed score, and `ClassShift` gives the shift of the weighted mean and of the intercept of each class.
- `edit_effect` gives `MulticlassMetrics` for a multiclass model: accuracy, balanced accuracy, the mean one-versus-rest ROC AUC and the confusion matrix of all classes. The row counts name the moves between classes.
- The MCP edit tools edit multiclass models: `list_bins` gives the score of each class, and the edit and constraint objects take `class_label`.

### Changed

- `load_gamchanger` and `save_gamchanger` raise `UnsupportedModelError` with the fix steps for a multiclass model, because a `.gamchanger` file holds one score in each bin.

<a id='changelog-0.9.1'></a>
## [0.9.1] - 2026-11-21

### Changed

- The options of an edit, a constraint, a history row and a graph are `StrEnum` members: `Direction`,
  `MonotoneDirection`, `AlignTarget`, `HistoryKind`, `BudgetLevel` and `FeatureType`. The functions still accept the
  plain text (`"increasing"`) and turn it into the member. A wrong text raises `InvalidOptionError`.
- The tool `get_graph` and the option `--transport` of the server take the enums `Normalization` and `Transport`. The
  schema of `get_graph` lists the values of `normalization` through a `$ref`.
- The help of the edit tools lists the allowed values of each option.

<a id='changelog-0.9.0'></a>
## [0.9.0] - 2026-11-21

### Added

- The editing notebook shows the tools of 0.9.0: business constraints and their repairs, an empty bin above the data,
  the effect of the edits on the data and on a subgroup, and a `.gamchanger` file that it saves and reads back.
- 0.9.0 completes GAM Changer parity. The releases 0.8.3 to 0.8.6 hold its parts: the business constraints, the edits
  that change the bins, the effect of an edit on data and on subgroups, and `.gamchanger` files.

<a id='changelog-0.8.6'></a>
## [0.8.6] - 2026-11-20

### Added

- `save_gamchanger` writes the original model and the applied edits of a session as a `.gamchanger` file that the GAM
  Changer widget opens. The result names each part of the session that the file cannot hold.

- `load_gamchanger` reads any new bins of a commit, so it reads back the files that `save_gamchanger` writes after
  `SplitBin` and `ExtendRange`. It refuses only a commit that narrows the range of a feature.

<a id='changelog-0.8.5'></a>
## [0.8.5] - 2026-11-19

### Added

- The effect of an edit on rows counts the rows whose class changes in each direction (`rows_to_positive_class` and
  `rows_to_negative_class`), in the edit report of the MCP tools too.

- `edit_effect` measures the effect of the edits on data, as the Metric Panel of GAM Changer does: the metrics of the
  original model, the model before the last edit and the current model, for all rows, the rows that the last edit
  changes, and a `Subgroup`.
- `affected_profile` shows which subgroups the last edit reaches: for each other feature, the mix of its bins among the
  affected rows and among all rows, with the l1 distance.

- The MCP tools `get_edit_effect` and `get_affected_profile` show the effect of the edits on the rows of `--data`. The
  server flag `--labels` names the column with the true outcome, from which the tools compute the metrics.

<a id='changelog-0.8.4'></a>
## [0.8.4] - 2026-11-18

### Added

- The edits `SplitBin`, `Rebin` and `ExtendRange` change the bins of a continuous feature. A split and an extension
  change no prediction, so a later edit can give the new bins their own scores.

- `load_gamchanger` loads the `equal-interpolate` and `equal-regression` commits of GAM Changer as a `Rebin`
  followed by the scores of the commit.

### Fixed

- An edit built from a numpy number, such as a bound of `feature_bounds_`, joins the history. The history JSON
  refused such a number.

<a id='changelog-0.8.3'></a>
## [0.8.3] - 2026-11-18

### Added

- The edits `Clip` and `LimitSteps` keep the scores of a graph in a range and limit the step between neighbour bins.
- The selection `EveryBin` selects the missing bin, every real bin and the unseen bin of a feature.

- Business constraints `Monotone`, `MaxStep`, `Bounded`, `FixedScore` and `Unused`. `check_constraints` finds the
  constraints that a model breaks, names the bins that break each one, and gives the edit that repairs it.

- The MCP tool `check_constraints` finds the business constraints that the model breaks. Each violation holds the edit
  that repairs it, in the form that `preview_edit` and `apply_edit` take.

- The edit `AssignScores` sets each selected score to its own value.

- `load_gamchanger` reads a `.gamchanger` file of GAM Changer and builds the edits of the newest commit of each
  feature. `apply_gamchanger` applies them to an `EditSession`, with the GAM Changer description as the reason. The
  loader refuses a file of another model, and a commit that changes the bin edges.

### Fixed

- The descriptions of the MCP edit tools give the real default of each field. They showed "whole graph" as the
  default of the bounds of `ValueInterval`.

<a id='changelog-0.8.2'></a>
## [0.8.2] - 2026-11-14

### Changed

- EBaMl requires `baml-bridge` 0.25.2 and the BAML toolchain 0.25.

<a id='changelog-0.8.1'></a>
## [0.8.1] - 2026-11-14

### Changed

- The maintenance scripts live in the packages `scripts/architecture`, `ignores`, `release`, `ci`, `mutation`, `docs` and `llm`. Run them as `python -m scripts.<group>.<name>`, for example `python -m scripts.architecture.layout`.

<a id='changelog-0.8.0'></a>
## [0.8.0] - 2026-11-14

### Added

- The MCP server has edit tools: `list_bins`, `preview_edit`, `apply_edit`, `undo_edit`, `redo_edit`, `checkout_edit` and `list_edits`. An agent edits a copy of the model with a written reason for each edit. The tools call no LLM.
- `preview_edit` and `apply_edit` count the rows of `--data` that an edit changes. They say in one field when the server has no data.
- `save_model` saves the edited model and its history after the person confirms the edits through MCP elicitation. If the client cannot ask, it saves and marks each edit as not reviewed by a person. `--output-dir` turns it on.
- `--edits` replays the history file of an earlier session, so the work goes on. The server refuses a history that started from another model.
- The read tools and `explain_prediction` take `revision` (`original`, `current` or the id of a commit) and report the revision that they read and the number of edits that the head holds.
- `EditSession.revision_info`, `EditSession.history_table(pending_only=True)` and the fields `base_revision` and `revision` of `EditReport`.

### Changed

- **BREAKING:** `list_features` returns an object with `session` and `features`, and each JSON result of the read and explain tools has a `session` field. `get_graph` starts with a line that names the revision.
- **BREAKING:** `ModelStore` keeps an `EditSession` in `session`, and the model of the loaded file is `original`. `explain_prediction` of `ebaml.mcp.explain_tools` takes a `PredictionRequest`.
- `describe_model` keeps its text for the revision that it describes, so an edit never leaves a description of the model before the edit.
- The `mcp` extra needs `pydantic`, which the confirmation of a save uses.

<a id='changelog-0.7.2'></a>
## [0.7.2] - 2026-11-13

### Changed

- **BREAKING:** The result classes of the local facts (`Change`, `CompletionStep`, `Counterfactual`, `SufficientReason`, `LocalFacts`, `LocalOptions`, `Prediction`, `Contribution`) moved from `ebaml.local.facts` to `ebaml.local.fact_types`. Import them from `ebaml`, as in `from ebaml import LocalFacts`. `compute_local_facts` stays in `ebaml.local.facts`.

<a id='changelog-0.7.1'></a>
## [0.7.1] - 2026-11-13

### Added

- `ebaml-mcp` and `ebaml-chat` read the `--data` file as Parquet or CSV. They detect the format from the first bytes of the file, not from its extension. Parquet keeps the type of each column, so the docs and examples use it.
- A `--data` file that is empty, is cut off, or is neither Parquet nor UTF-8 CSV raises `DataFileError` with the file name and the fix.

<a id='changelog-0.7.0'></a>
## [0.7.0] - 2026-11-13

### Added

- `EditSession` and the edits `Shift`, `SetScores`, `Align`, `Monotonize`, `Interpolate`, `FitLine`, `Scale`, `ZeroTerm`, `Recenter`, `RemoveTerms` and `RemoveFeature` change the graphs of a fitted binary classifier or regressor, as the tools of GAM Changer do. The edited model keeps its bagged scores and standard deviations in step with the scores, so `predict_with_uncertainty`, `explain_global`, `EBMGraph.from_ebm` and `skops` work on it.
- The selections `Bins`, `Categories`, `ValueInterval`, `WholeGraph`, `MissingBin` and `UnseenBin` name the bins of an edit. An edit reaches the missing bin and the unseen bin too.
- `EditSession` gives a report for each edit (`preview`, `apply`), undo, redo, checkout, a history table with a reason and a review flag for each edit, and a replayable JSON history (`to_json`, `EditSession.replay`).
- `EditSession.save` writes the edited model with `skops.io` and its history next to it. It needs a message, refuses unreviewed edits, and never overwrites a file.
- Several threads can share one session. A call that changes the head takes `expected_revision` and raises `StaleRevisionError` if the head differs.
- The new documentation page "Editing a model" and the notebook `notebooks/model_editing.py`.

<a id='changelog-0.6.9'></a>
## [0.6.9] - 2026-11-11

### Added

- `MinimalityStatus` says why a counterfactual or a sufficient reason is, or is not, known to be the smallest set: `SORTING_PROOF`, `SOLVER_PROOF`, `AT_LOWER_BOUND` or `UNPROVED`. `MinimalityStatus.is_smallest` is false only for `UNPROVED`.
- `EBMDescription` holds the description of an EBM (`text`) and the names of what it leaves out (`skipped_terms` and `skipped_features`).

### Changed

- **BREAKING:** `describe_ebm` returns an `EBMDescription` and not a `str`. Use its field `text` where you used the string, for example as `global_explanation` of `explain_instance`.
- **BREAKING:** `Counterfactual.minimum`, `SufficientReason.minimum` and `Cover.minimum` are now `minimality`, a `MinimalityStatus` and not a `bool`. Read `minimality.is_smallest` for the old meaning. The `is_smallest_set` key of the facts for the prompts is unchanged.

<a id='changelog-0.6.8'></a>
## [0.6.8] - 2026-11-11

### Added

- `LocalFacts` has two new fields, `min_support` and `n_samples`, so the facts carry the options that they hold under.
- `sample_size_word` gives the word (`large`, `moderate`, `small`) that a layperson reads for the size of the sample of the completions.

### Changed

- **BREAKING:** `Audience` has three new abstract methods: `guarantee`, `support` and `sample`. An audience that subclasses `Audience` itself must add them. A subclass of `Layperson` or `DataScientist` needs no change. `LocalFacts` needs `min_support` and `n_samples` when you build it yourself.
- `describe_ebm` and `describe_graph` tell the LLM which parts of the model the description leaves out: the interaction terms, and the features that `exclude` or `remove_terms` left without a graph. The text of the description then names them. `describe_ebm` logs a `features_skipped` warning for such features.
- The BAML functions `describe_graph_cot`, `summarize_ebm` and `describe_ebm` accept `omitted_terms`, and the last two accept `omitted_features`. Both default to an empty list.

### Fixed

- The local explanation prompts claim a condition only when the facts state it. With `confidence_level=0` they do not say that a flip or a guarantee survives the uncertainty of the model. With `min_support=0` they do not say that rare values were left out. They tell the LLM the size of the sample of the completions, and they limit the robust flip to the changed features.
- The docstring of `ebaml.local.facts` and the guide name the uncertainty model of each claim. A counterfactual moves only the scores of the changed features. The text said that every score moves.
- The docstrings of `Counterfactual` and `compute_local_facts`, the guide and the MCP tool text say that a set is the smallest only when `minimum` is true, and that multiclass classifiers work. The guide showed an error for a multiclass classifier that the code does not raise.
- The docstring of `Prediction.score` says that the class score of a multiclass classifier uses the scores centred over the classes, as the graphs do.
- The guide and the docstring of the completions name the assumptions of the estimate: independent inputs, the training weights of every bin, the fitted scores and a fixed seed. A share can fall when an input becomes known.

<a id='changelog-0.6.7'></a>
## [0.6.7] - 2026-11-10

### Added

- `DescribeGraphRequest`, `DescribeEBMRequest` and `ExplainInstanceRequest` hold the input of `describe_graph`, `describe_ebm` and `explain_instance`. Import them from `ebaml`.

### Changed

- **BREAKING:** `describe_graph`, `describe_ebm` and `explain_instance` take one request object and no other argument. Wrap the old arguments in the matching request: `describe_ebm(DescribeEBMRequest(ebm, model="openai/gpt-4o-mini"))`. The fields keep the names, the order and the defaults of the old arguments, and `graph`, `prompt`, `local`, `model` and `language` stay keyword-only.

<a id='changelog-0.6.6'></a>
## [0.6.6] - 2026-11-09

### Added

- `describe_ebm(ebm, progress_bar=True)` shows a progress bar on the error stream, with one step for each feature and one for the summary. If the stream is not a terminal, the bar writes one line for each step.
- `run_task(..., progress=True)` shows a progress bar of the questions of a benchmark task. `benchmark/run.py` shows a bar by default. Use `--no-progress` to turn it off.

<a id='changelog-0.6.5'></a>
## [0.6.5] - 2026-11-09

### Added

- The `ebaml-chat` command: a chat in the terminal with an agent that explains an EBM. Ask about the model or about one row of the data, and ask follow-up questions. The server starts once and stays up for the whole chat.
- `chat_with_mcp` and `chat_with_tools` in BAML, and `ebaml.llm.descriptors.chat_with_mcp` in Python, for the same chat.

<a id='changelog-0.6.4'></a>
## [0.6.4] - 2026-11-09

### Changed

- Internal loops in graph simplification, local explanations and the MCP model summary use `enumerate` and array conversion in place of index loops. The output stays the same.

<a id='changelog-0.6.3'></a>
## [0.6.3] - 2026-11-09

### Added

- `explain_with_mcp` in BAML: an agent that starts `ebaml-mcp`, lets a language model call its tools, and returns the report with the list of tool calls. `explain_with_tools` runs the same loop on tools that you supply.

<a id='changelog-0.6.2'></a>
## [0.6.2] - 2026-11-09

### Changed

- Local explanation prompts no longer overclaim. A failed counterfactual search says that no realistic change flips the prediction. A missing sufficient reason says that the search found none. Completion shares may fall as inputs become known.

<a id='changelog-0.6.1'></a>
## [0.6.1] - 2026-11-09

### Added

- `LocalOptions.search` chooses the algorithm that solves the covering problems of the sufficient reason with several margins and of the counterfactual of a chosen class: `MipCover` (the default: branch and bound in a MIP solver, with `stop=Stop.OPTIMAL` or `Stop.FIRST` and a `time_limit`), `LocalSearchCover` (a seeded local search from the greedy set) or `GreedyCover`. The last two need no MIP solver.
- `MipBackend` is the protocol of the optimization library behind `MipCover` and the lower bound. `OrToolsBackend` runs OR-Tools with HiGHS, SCIP or CP-SAT (`OrToolsSolver`). Another library plugs in as a class with the same `solve` method.
- `SufficientReason.lower_bound` and `Counterfactual.lower_bound` give the fewest inputs that any set needs, from the LP relaxation. A set whose size equals the bound is marked as the smallest set.
- `Audience.lower_bound` decides whether the facts give the lower bound: `DataScientist` writes `smallest_possible_number_of_changes` and `smallest_possible_number_of_features`, and `Layperson` leaves them out. The prompts tell the LLM that it may state the gap when the set is not proved smallest.
- `SearchLimitError` tells that a solver ended with no set of changes for a chosen class and no proof that none exists, and names the fix.

### Changed

- **BREAKING:** `LocalOptions.reason_search` is replaced by `LocalOptions.search`, and `Counterfactual` and `SufficientReason` have the required field `lower_bound`.
- The counterfactual of a chosen class is the smallest set of changes over every choice of bins when the solver proves it, and `is_smallest_set` is then true.
- **BREAKING:** `Audience` has the abstract method `lower_bound`, so a custom audience must define it.
- When `is_smallest_set` is false, the prompts tell the LLM to describe the set without a word about its size, in place of calling it minimal.
- The package depends on `ortools`, and the lock moves `protobuf` to 6.33.

### Removed

- **BREAKING:** `ebaml.local.reason_search` with `ReasonSearch`, `Minimal`, `ExactOrMinimal` and `Selection`. Use a `CoveringSolver` in `LocalOptions.search`.

<a id='changelog-0.6.0'></a>
## [0.6.0] - 2026-11-08

### Added

- `LocalOptions.target_class` asks, for a multiclass classifier, for the changes after which a chosen class is the predicted class. `reason_search` chooses the features. The result is never marked as the smallest set, and it has no proof.

### Changed

- The counterfactual prompt tells the LLM when the set of changes is not the smallest, and that a flip of a class means that another class becomes the predicted class. The counterfactual facts have the key `is_smallest_set`, and the key `minimum_number_of_changes` is now `number_of_changes`.
- `Counterfactual.minimum` is false for the counterfactual of a chosen target class.

<a id='changelog-0.5.2'></a>
## [0.5.2] - 2026-11-08

### Added

- `explain_instance`, `compute_local_facts` and the MCP tool `explain_prediction` explain a prediction of a multiclass classifier without interactions. The decision is the predicted class. The counterfactual is the fewest changes after which another class has a higher score, and the sufficient reason keeps the class against every other class. `LocalOptions.reason_search` chooses the search of the sufficient reason. The Lean proof of these facts is not done yet.
- `OutputKind.CLASS_PROBABILITY` names the output of a multiclass classifier. The texts for the data scientist call the score of the predicted class `class_score`.

<a id='changelog-0.5.1'></a>
## [0.5.1] - 2026-11-07

### Changed

- The `mcp` extra requires `mcp>=2.3.0`, and `ebaml-mcp` runs on the `MCPServer` class of `mcp` 2. The tool names and
  argument schemas are the same.

- The lower bounds of the dependencies are the releases that the tests cover: `narwhals>=2.28.0`, `pandas>=3.1.0`, and,
  for the `mcp` extra, `cyclopts>=5.3.2`, `joblib>=1.6.0` and `polars>=2.1.0`.

### Security

- The `mcp` extra and the project environment hold `mcp` 2.3.0 and the fixed `opentelemetry` releases, because the
  dependency overrides that held semgrep's old pins are gone.

<a id='changelog-0.5.0'></a>
## [0.5.0] - 2026-11-07

### Added

- A Lean proof and a paper cover the local explanations of regressors: the shift of the intercept, the counterfactual of the answer "inside an interval", and the two searches of the sufficient reason (`Minimal` and `ExactOrMinimal`). The "Proof of the local explanations" page states what the proof shows and what it leaves out.

### Fixed

- A fresh `pip install ebaml` no longer installs a `baml-bridge` that rejects the generated `baml_sdk` with a version
  skew error. `ebaml` now requires `baml-bridge==0.23.0`, the version of the toolchain that generates the SDK.

- The wheel and the source distribution no longer contain the `.gitignore` file that `baml generate` writes into
  `baml_sdk`.

- `pip install "ebaml[mcp]"` no longer installs `mcp` 2.x, which has no `FastMCP` and made `ebaml-mcp` fail at start-up.
  The `mcp` extra now requires `mcp>=1.30.0,<2`.

<a id='changelog-0.4.4'></a>
## [0.4.4] - 2026-11-07

### Added

- `explain_instance` and `compute_local_facts` explain a prediction of a regressor. `LocalOptions(decision=...)` sets the question about the predicted value: `Threshold(value)`, or `Interval(low, high)` for a prediction below or above the interval. The default asks whether the value is above the average prediction. The sufficient reason and the counterfactual of a regressor have no proof yet, and an interval that contains the prediction raises `UnsupportedModelError`.
- The MCP tool `explain_prediction` explains a regressor.

- A regressor can explain the answer "inside" of `Interval(low, high)`. `LocalOptions.reason_search` chooses how to find the sufficient reason of such a decision: `Minimal()` (the default) returns a set from which no input can be removed, and `ExactOrMinimal()` returns the smallest set up to a limit on the number of features.
- The sufficient reason text says whether the set is the smallest or only minimal, and the prompt tells the LLM to use the matching word.

### Changed

- **BREAKING:** `Audience.class_output` and `Audience.margin` take the `OutputKind` of the model as a second argument. A custom audience must add it. `Prediction` has two new fields, `threshold` and `output_kind`, and `points_towards` reads the threshold.
- The error for a multiclass classifier says: "Local explanations need a binary classifier or a regressor."
- The local prompts tell the LLM that a prediction can be a number, and the layperson guidance allows the predicted value and the limits of the question.

- **BREAKING:** `Interval` is open at the low end and closed at the high end, as `Threshold` is. The answers are "at most `low`", "above `low` and at most `high`" and "above `high`". `Side` holds a tuple of `Margin` objects in place of one sign and one threshold.

<a id='changelog-0.4.3'></a>
## [0.4.3] - 2026-11-06

### Added

- `ebaml-mcp` takes `--host` and `--port` for the `streamable-http` transport. The defaults are `127.0.0.1` and `8000`.

<a id='changelog-0.4.2'></a>
## [0.4.2] - 2026-11-06

### Fixed

- `ebaml-mcp` writes its log events to stderr. Before, they went to stdout and could corrupt the JSON-RPC stream of the stdio transport.
- The `max_tokens` argument of the `get_graph` tool takes effect. The server merges the bins of a continuous graph until its estimated size fits the budget, and it raises an error if the graph cannot fit.

<a id='changelog-0.4.1'></a>
## [0.4.1] - 2026-11-05

### Added

- `ebaml-mcp --model` loads a skops file as well as a joblib file, and reads the format from the file. The server trusts only the EBM classes, so a skops file runs no code.

### Changed

- The MCP server reads the `--data` CSV file with polars, and `ModelStore` accepts a frame of any library that narwhals supports (pandas, polars, pyarrow). ebaml no longer imports pandas outside the type of `pd.NA`.

- `ebaml-mcp` and `benchmark/run.py` use cyclopts for the command line. The flags stay the same, and the `mcp` extra installs cyclopts. A wrong value now gives a usage error with the list of valid choices.

<a id='changelog-0.4.0'></a>
## [0.4.0] - 2026-11-05

### Added

- The `ebaml-mcp` command serves a fitted EBM as an MCP server (install the `mcp` extra). An agent can read the model and its graphs, and explain one prediction with the exact local facts, with no LLM key. With `--llm`, it can also ask for LLM descriptions.

<a id='changelog-0.3.3'></a>
## [0.3.3] - 2026-11-03

### Added

- `ebaml` now exports the functions, the option classes, the local-explanation facts and the audience helpers that the docs use, so `from ebaml import describe_ebm` works. `import ebaml` still loads no BAML code: `describe_graph`, `describe_ebm`, `explain_instance` and `LocalExplanation` load on first use.

<a id='changelog-0.3.2'></a>
## [0.3.2] - 2026-11-02

### Added

- `TokenEstimator` estimates the tokens of a graph text from its words, bytes and digits, and is a `BudgetCheck`. It can learn its weights from the token counts of real calls with `observe`.
- `GraphOptions(token_learner=TokenLearner(learning=True))` makes `describe_graph` and `describe_ebm` check the token budget with the weights of the model that you chose, and learn the weights of each model that answers. The learned weights persist in `~/.cache/ebaml/token_weights.json`. Learning is off by default.
- A table of token weights for each model ships with the package (`src/ebaml/llm/token_weights.json`), and `scripts/fit_token_weights.py` adds a new model to it.
- `sample_graph_tokens` sends one request with a graph text and returns its token samples, at a small cost.
- `TokenUsage.samples` lists the token samples of the calls of a run. Each sample has the provider, the model, the request body and the input tokens. It never holds a header.
- `TokenFitError` is raised when token weights cannot be fitted or read.

### Changed

- The default token estimate of a graph text is now 4.13 tokens for each word and 0.27 for each digit, with a margin above the fit, and no longer 1 token for 3 characters. The old rule gave 43% too few tokens on real graph texts. Graphs near `max_tokens` are now simplified at a different size, so the text that the LLM reads can differ.

### Removed

- **BREAKING:** The BAML functions `estimate_tokens` and `check_token_budget` and the BAML class `TokenBudget` are gone. Use `ebaml.graphs.token_budget` in Python.
- **BREAKING:** `TokenUsage` has a new required field `samples`, so code that builds a `TokenUsage` must pass it.

<a id='changelog-0.3.1'></a>
## [0.3.1] - 2026-11-01

### Added

- `explain_instance` takes `language=` (default `"English"`), so the three local explanations come in the language of the reader. It works with every audience.

### Changed

- The `Audience` docstring and the guide show an executive audience in place of a French one. Use `language=` to change the language.

<a id='changelog-0.3.0'></a>
## [0.3.0] - 2026-11-01

### Added

- `Audience` is a base class that a user subclasses to explain a prediction to a new kind of reader. A subclass sets the instruction for the LLM (`guidance`) and the keys that the facts of the prompt get. `Layperson` and `DataScientist` are the two built-in audiences, and a subclass of either changes one rule. `explain_instance` and `facts_to_texts` accept an `Audience` object.
- The module `ebaml.local.audience` has the helpers of the built-in audiences: `likelihood_word`, `strength_word`, `round_value` and `points_towards`.

### Changed

- **BREAKING:** `Audience` is no longer an enum. Use `Layperson()` and `DataScientist()` in place of `Audience.LAYPERSON` and `Audience.DATA_SCIENTIST`. The names `"layperson"` and `"data_scientist"` still work as strings.
- **BREAKING:** The BAML functions `explain_local`, `LocalCounterfactual`, `LocalSufficientReason`, `LocalCompletions` and `local_user_msg` take the text `audience_guidance: string` in place of the name of the audience, and `audience_guidance` is no longer a BAML function.

<a id='changelog-0.2.6'></a>
## [0.2.6] - 2026-10-31

### Changed

- The counterfactual facts that the local explanation prompts read put the class after the changes and its likelihood (or probability, for a data scientist) in one object, `after_the_changes`, with the same field names as the prediction. With the probability in a key of its own, a model read it as the probability of the old class.

<a id='changelog-0.2.5'></a>
## [0.2.5] - 2026-10-31

### Added

- `ebaml.graphs.token_budget.check_token_budget` checks the token budget of a graph text in Python, with no LLM and no key. Pass it as `check_budget` to `EBMGraph.to_text`, which then simplifies a graph that is too large. `estimate_tokens` gives the estimate alone. Both follow the rule of the BAML functions of the same name, so you do not need to import the generated `baml_sdk`.

<a id='changelog-0.2.4'></a>
## [0.2.4] - 2026-10-31

### Changed

- The default output limit of a call is 12000 tokens, and 16000 for the first turn of a conversation and for the benchmark. A reasoning model counts its hidden reasoning in this limit, and at 6000 and 8000 tokens some replies ended at the limit with no answer.

- The counterfactual facts that the local explanation prompts read name the class that the prediction changes to (`new_predicted_class`), and the likelihood of that class is `likelihood_of_new_predicted_class` (`probability_of_new_predicted_class` for a data scientist). The LLM no longer has to guess which class the likelihood is about.

<a id='changelog-0.2.3'></a>
## [0.2.3] - 2026-10-30

### Fixed

- A local explanation accepts a row of the training data whose categories are numbers or booleans, such as a `pd.Categorical` of `1, 2, 3` or of `True, False`. interpret keeps these categories as text, so such a row raised `InvalidInstanceError: Unknown category`. A value that cannot be a category, such as a complex number, raises `InvalidInstanceError`.

- A local explanation raises `InvalidInstanceError` when the value of a continuous feature is not a number, such as `"abc"`. It raised a bare `ValueError` or `TypeError`, which `except EBaMlError` did not catch.

- `EBMGraph.to_text` with a boolean format says how many x-axis values the feature has, and that the format needs exactly two. The message said "more than x-axis values", which was also wrong for a feature with one value.

<a id='changelog-0.2.2'></a>
## [0.2.2] - 2026-10-30

### Fixed

- `EBMGraph.from_ebm`, `describe_graph` and `describe_ebm` read the scores of the right feature when `exclude` or `remove_terms` leaves a feature without a term. The graph of a feature showed the scores of another feature, or raised an `IndexError`. A feature without a term raises `UnsupportedModelError`, and `describe_ebm` skips it.
- The feature importances that `describe_ebm` sends to the summary pair each feature with its own importance when a feature has no term.
- The local explanations name the features without a term in their `UnsupportedModelError`, and do not say that the model has interactions.

<a id='changelog-0.2.1'></a>
## [0.2.1] - 2026-10-29

### Added

- A proof page shows that only the differences between the classes of a bin change the predicted probabilities of a multiclass classifier, and that its graphs keep the predictions of the EBM. A Lean proof checks the claims.

<a id='changelog-0.2.0'></a>
## [0.2.0] - 2026-10-29

### Added

- `model_kind(ebm)` reads the kind of a fitted EBM as a `BinaryClassifier`, `MulticlassClassifier` or `Regressor`. Each kind gives the names of the outputs, the meaning of a score and the conversion of scores to the output.

- `EBMGraph.from_ebm` reads the graph of a multiclass classifier: one score per bin and per class, centred over the classes of each bin. `EBMGraph.classes` names the classes, and `to_text` writes one series per class after a `Class:` line. `from_text` reads that text back.
- `GraphOptions.classes` and the `classes` argument of `EBMGraph.from_ebm` select the classes of a multiclass graph, because the text of a model with many classes is long.

- `describe_ebm` and `describe_graph` log an `interactions_skipped` warning that names the interaction terms they skip, because the descriptions cover the main effects only.

- `describe_graph` and `describe_ebm` describe multiclass classifiers. `GraphOptions(classes=[...])` selects the classes to describe.

- `Prediction.margin` is the log-odds of the predicted class: the margin of the decision, which means the same for every model kind.
- `Counterfactual.new_decision` holds the class that the prediction flips to.
- `SufficientReason.minimum` tells whether no smaller set fixes the prediction. It is always true for a binary classifier.
- The proof page of the local explanations defines the counterfactual, the sufficient reason and the completions of regressors and multiclass classifiers.

### Changed

- `EBMGraph.to_text` raises `EBMGraphShapeError` when the scores and the standard deviations do not have the same shape.

- The prompt of `describe_graph` and `describe_ebm` says how to read the graph of a multiclass classifier: one series per class, where only the differences between the classes of a bin change the predicted probabilities. The prompts of binary classifiers and regressors do not change.

- **BREAKING:** The result types of the local explanations have field names that fit every model kind, so the explanations of regressors and multiclass classifiers can come later with no breaking change. The JSON texts for the prompts, and so the explanations of binary classifiers, do not change.

  | Type | Old field | New field |
  | --- | --- | --- |
  | `Prediction` | `label` | `decision` |
  | `Prediction` | `probability` | `output` |
  | `Prediction` | `logit` | `score` |
  | `Prediction` | `logit_std` | `score_std` |
  | `Counterfactual` | `new_probability` | `new_output` |

- The type hints name the real types instead of `object`, so pyrefly and beartype check them: class labels are `ClassLabel`, the values of an instance are `FeatureValue`, and `Contribution.value` and `Change.from_value` are `str`. `ebaml.core.custom_types` defines the aliases.

### Fixed

- The local explanations reject an EBM with two classes whose link is not `logit` with `UnsupportedModelError`, because it is not a binary classifier. Every rejection starts with "Local explanations need a binary classifier."

- A local explanation raises `InvalidInstanceError` for a NaN of a NumPy float type and for `pd.NA`. A NumPy NaN got the last bin, and `pd.NA` raised a `TypeError`. A `Decimal` value is accepted.

<a id='changelog-0.1.1'></a>
## [0.1.1] - 2026-10-27

### Fixed

- `GraphOptions(x_axis_precision=...)` no longer fails on categorical features. The precision rounds interval ends only, and category names stay as they are.

- The graph text escapes the keys as JSON. A category name with a quote or a backslash gave the LLM invalid JSON.

- The simplification of a large graph stops at 10%. It tried 10.1% before it raised the error.

- The completion share of a local explanation counts a completion at a logit of exactly 0 as the negative class. The share was too low for a negative prediction.

- The `usage` log event of `describe_graph` and `describe_ebm` has `truncated_attempts`, the number of attempts that `max_tokens` cut off. The token usage leaves out those attempts, because the provider error carries no count, so it is a lower bound.

<a id='changelog-0.1.0'></a>
## [0.1.0] - 2026-10-26

### Added

- `describe_graph`, `describe_ebm` and `explain_instance` take `model=` to choose the LLM of one call, as `ModelOptions` or
  the `"provider/model"` shorthand. The default model stays OpenRouter's `openrouter/free`.
- `ebaml.llm.options.ModelOptions` sets the provider, the model, the environment variable of the key, the base URL,
  the temperature, the output limit and the headers.
- `benchmark/run.py --model provider/model` runs the benchmark on another model.

- Importing `ebaml.llm.descriptors` runs `baml generate` when the generated `baml_sdk` package is missing. If the package
  was generated by another BAML toolchain than `baml-bridge` expects, the import selects the expected toolchain with
  `baml toolchain use` and generates the package again. If the agent skill check stops `baml generate`, the import runs it
  again with the check off.
- If the import cannot fix the cause, the new `SDKUnavailableError` (also an `ImportError`) lists the steps that fix it:
  install the BAML toolchain, put it on `PATH`, or run `baml generate` in the checkout. It also shows the end of the
  command output.
- `describe_graph`, `describe_ebm` and `explain_instance` raise `MissingAPIKeyError`, `APIKeyRejectedError`,
  `RateLimitedError` or `ProviderUnreachableError` (all `LLMRequestError`) when the provider fails a request for a reason
  that the user can fix. The message names the cause, the environment variable to export where it applies, and the steps
  that fix it. These calls raised the raw `BamlError` for these causes.

### Changed

- The BAML entry points `describe_graph_cot`, `summarize_ebm`, `describe_ebm`, `answer_benchmark_question` and
  `explain_local` take an optional `model: ModelSpec`. The new BAML function `check_model` rejects an unknown provider.
- EBaMl needs the BAML toolchain 0.23 and `baml-bridge` 0.23 or later.

### Fixed

- The benchmark reads a number with no digit before the decimal point (`.5`) as 0.5, not as 5, so `is_correct`
  accepts such an answer.

## [0.0.3] - 2026-10-25

### Added

- The README and the home page of the documentation have a table of the model types that each feature supports:
  binary classifiers, regressors, multiclass classifiers and models with interactions.
- `ebaml.EBaMlError` is the base class of every error that `ebaml` raises on purpose, so `except EBaMlError` catches
  all of them. Every error class of the package derives from it.
- New error classes replace the plain `ValueError` errors: `OptionRangeError`, `InvalidInstanceError`,
  `UnsupportedModelError`, `GraphTextError` and `EBMGraphShapeError`. Each one also derives from `ValueError`. The README section "Errors" lists when each one is raised.
- `EBMGraph.from_text` raises a `GraphTextError` for a line that is not valid JSON. It raised the `JSONDecodeError` of
  `orjson` before, which is also a `ValueError`.

### Fixed

- `explain_instance` raises an `UnsupportedModelError` for a regressor. It raised an `AttributeError` for the missing `classes_`.
- `EBMGraph.to_text` writes the confidence level of the bounds with its decimals, for example `87.5%`. It rounded the
  level to a whole percent before, so `EBMGraph.from_text` computed the standard deviations at the wrong level.
- `EBMGraph.from_ebm` and `EBMGraph.simplify` return an instance of the subclass when you call them on a subclass of
  `EBMGraph`. They returned a plain `EBMGraph` before, so the runtime type check raised an error.
- `parse_str_tuple_to_float_tuple` raises a `ValueError` for a text with more or fewer than two values. It returned a
  tuple of any length before, for example three ends for the interval `"(1, 2, 3)"`.
- `TaskResult.accuracy` is `0.0` for a task with no outcomes. It raised a `ZeroDivisionError` before, and so did
  `format_results`.

### Changed

- **BREAKING:** `facts_to_texts` returns a `FactTexts` object with the fields `prediction`, `counterfactual`,
  `sufficient_reason` and `completions`, instead of a `dict`. `parse_graph_text` returns a `ParsedGraph` object instead of a
  tuple of five values.
- **BREAKING:** The modules of `ebaml` now sit in packages. Change your imports as the table shows. The classes and
  functions are the same.

  | Before | After |
  | --- | --- |
  | `ebaml.custom_types`, `ebaml.exceptions` | `ebaml.core.custom_types`, `ebaml.core.exceptions` |
  | `ebaml.graphs`, `ebaml.graph_text` | `ebaml.graphs.ebm_graph`, `ebaml.graphs.graph_text` |
  | `ebaml.local`, `ebaml.local_text` | `ebaml.local.facts`, `ebaml.local.fact_text` |
  | `ebaml.descriptors`, `ebaml.options`, `ebaml.retry` | `ebaml.llm.descriptors`, `ebaml.llm.options`, `ebaml.llm.retry` |

  The names `ebaml.EBMGraph`, `ebaml.Audience` and the other names in `ebaml.__all__` do not change. The `structlog`
  logger `ebaml.descriptors` is now `ebaml.llm.descriptors`.
- All prompts in `baml_src/` follow the prompting guide. Inputs are in XML tags, long data comes first and the task
  comes last, rules give their reason, and multi-turn requests are in `<instructions>` tags. The default
  `task_description` is now "Describe the general pattern of the graph." Compare results before and after on the
  benchmark.
- **BREAKING:** `ebaml.benchmark` no longer imports `baml_sdk`. `run_task(task, data_dir, limit)` is now
  `run_task(task, questions, ask)`. Load the questions with `load_questions` and cut them with a slice for a limit. Pass
  `baml_sdk.answer_benchmark_question` as `ask`, or any function with the same keyword arguments that returns an object
  with `text` and `usage`. `benchmark/run.py` does this for you.
- **BREAKING:** `describe_graph`, `describe_ebm` and `explain_instance` no longer take `**kwargs`. Three option classes
  replace them, as keyword-only arguments. `graph=GraphOptions(...)` (module `ebaml.llm.options`) holds the options of
  `EBMGraph.from_ebm` and `EBMGraph.to_text`. `prompt=PromptOptions(...)` (module `ebaml.llm.options`) holds
  `expert_description`, `graph_description`, `dataset_description` and `task_description`. `local=LocalOptions(...)`
  (module `ebaml.local.facts`, only for `explain_instance`) holds the options of the local facts. A misspelled option was
  silently ignored before. It now raises a `TypeError`. For example, change `describe_ebm(ebm, dataset_description="x")`
  to `describe_ebm(ebm, prompt=PromptOptions(dataset_description="x"))`.
- **BREAKING:** `ebaml.graphs.ebm_graph` no longer imports `baml_sdk`. `EBMGraph.to_text` takes a new keyword argument,
  `check_budget`, a function that compares the estimated tokens of the text with `max_tokens` and
  `overbudget_percent`. `baml_sdk.check_token_budget` is such a function. If you call `EBMGraph.to_text` yourself and
  pass no `check_budget`, the function checks nothing: it writes the text once, and does not warn or simplify. Pass
  `check_budget=baml_sdk.check_token_budget` to get the old behavior. `describe_graph` and `describe_ebm` pass it for you.
- **BREAKING:** `facts_to_texts` moved from the local facts module to the new module `ebaml.local.fact_text`.
  `ebaml.local.facts` now computes the facts only, and `ebaml.local.fact_text` renders them. Change
  `from ebaml.local import facts_to_texts` to `from ebaml.local.fact_text import facts_to_texts`.

## [0.0.2] - 2026-10-23

### Added

- Live prompt tests in `baml_src/prompt_tests.baml`. Run them with `baml test -i root::Live` and a real key.
- `EBMGraph.to_body_text` returns the graph text without the preamble.
- Runtime type checks with `beartype`. Every function in the `ebaml` package now checks its argument and return types. A call with a wrong type raises a `BeartypeCallHintViolation`.

### Changed

- `InvalidOptionError` takes any `Collection[str]` of valid options, not only a `list[str]`.
- Fixed type hints that did not match the code: `EBMGraph.x_vals` can hold categories, `EBMGraph.scores` can be a NumPy array, and `EBMGraph.from_ebm` and `EBMGraph.to_text` accept plain strings for their enum options.
- **BREAKING:** `ebaml.graph_text.graph_to_text` is now the method `EBMGraph.to_text`. The module `ebaml.graph_text` keeps `xy_to_json`, `parse_str_tuple_to_float_tuple` and `parse_graph_text`.
- Function parameters take abstract types (`Sequence`, `Mapping`, `Iterable`, `str | os.PathLike[str]`), and return values stay concrete.
- The warning for a large graph points at the caller, and not at the `beartype` wrapper.
- A separate `Prompt tests` workflow runs the live prompt tests with the `OPENROUTER_API_KEY` repository secret. It is slow, so the CI workflow does not wait for it.
- The offline BAML tests now run with `baml test -x root::Live`.

## [0.0.1] - 2026-10-23

### Added

- Project base.
