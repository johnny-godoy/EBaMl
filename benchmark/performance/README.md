# Performance benchmark

The performance benchmark measures the time of the work of EBaMl around the LLM requests: the graph text, the facts
of a local explanation, an edit, the LLM calls with a local fake LLM, the MCP tools and the import of the package. The
LLM request itself takes most of the time of a real call, and EBaMl does not control it. The benchmark sends no real
request and needs no key.

## Run it

```bash
uv run python benchmark/run.py performance --output performance.json        # every workload
uv run python benchmark/run.py performance --workload "llm.*" --workload "graphs.render.titanic"
uv run python benchmark/run.py performance compare base.json head.json --markdown report.md
```

The first run fits the models and saves them in `benchmark/performance/.models/`, which takes about a minute. The
Titanic model needs the network once, to download the data from OpenML. Every later run loads the saved files, so two
runs measure the same models.

`--workload` takes a shell pattern of the workload names, and you can repeat it. pytest-benchmark runs one warm-up
round and then the rounds of each workload. The summary JSON has the same shape for every run: the median, the
interquartile range, the minimum and the mean time of each workload, with the commit, the Python version and the
machine.

## Workloads

`benchmark/performance/workloads.py` lists the workloads. A name is `group.call.options`.

| Group | Workloads | It measures |
| --- | --- | --- |
| `import` | `import.ebaml`, `import.ebaml_llm` | A new interpreter that imports `ebaml`, and that also loads the LLM functions and `baml_sdk`. |
| `graphs` | `graphs.render.<model>`, `graphs.pairs.<model>` | The graph text of every feature, as `describe_ebm` renders it before the requests, and the text of every pair term of a model, as it renders them with `describe_pairs`. |
| `local` | `local.facts.<model>` | `compute_local_facts` for the first row, with the default options (the MIP search and 10,000 samples). A model with pair terms solves integer programs. |
| `edit` | `edit.monotonize.<model>` | A new `EditSession`, one `Monotonize` edit and its `edit_effect` on the training data. |
| `llm` | `llm.sync.<call>.<model>`, `llm.async.<call>.<model>` | `describe_ebm`, `explain_instance` and `propose_difficulties` with the fake LLM, in the sync and the async form. |
| `concurrency` | `concurrency.<form>.describe_ebm.max_concurrency-<n>`, `concurrency.<form>.describe_ebm.render-<timing>` | `describe_ebm` of 100 features with 1, 4 and 16 requests at the same time, and with each `RenderTiming` on the model with 100 features and 1024 bins. Each reply waits 10 ms, and 100 ms for the render timing, so the requests overlap. |
| `mcp` | `mcp.<tool>`, `mcp.session` | One call of each MCP tool on the Titanic model, through an in-memory client. `mcp.session` lists the tools only: it measures the start of the session that each call includes. |

The models are in `benchmark/performance/models.py`. Each has a fixed seed. Only the `pairs-*` models have pair terms.

| Model | Kind | Features | Bins |
| --- | --- | --- | --- |
| `titanic` | Binary classifier, the data of the notebooks | 7, two of them categorical | Default |
| `diabetes` | Regressor, the diabetes data of scikit-learn | 10 | Default |
| `multiclass` | Classifier with 5 classes, synthetic | 8 | 32 |
| `categorical` | Binary classifier, synthetic | 3 categorical with 50, 200 and 500 levels, and 3 continuous | Default |
| `features-<n>-bins-<b>` | Binary classifier, synthetic | 10, 100 or 500 | 32 or 1024 |
| `pairs-<n>-terms-<t>` | Binary classifier with `t` pair terms, synthetic | 10 with 5 terms, or 30 with 15 | 32 |

## Compare two runs

`compare` reads the median of each workload. A workload is slower when its median grows by more than the threshold
(25 % by default) and by more than the floor (2 ms by default). The floor keeps the jitter of the workloads that take a
few milliseconds out of the verdict. `--gate` makes the command exit with code 1 when a workload is slower.

## Continuous integration

`.github/workflows/performance.yml` runs the benchmark on a pull request that changes the code, every Monday, and on
demand.

- On a pull request, one job measures the base and the head on the same runner, with the workloads of the head. The
  base runs with its source first on `PYTHONPATH`, in the environment of the head. So the comparison shows the change
  of the code of EBaMl, and not a change of a dependency.
- The job writes the table of the changes to the run summary and to a comment on the pull request. It fails only when
  a workload is slower. It never compares with an absolute time, because a CI runner changes its speed from one job to
  the next.
- Each run keeps its summaries as an artifact for 90 days.
- The base runs the workloads of the head. So a workload calls the public API of `ebaml` where it can, and a workload
  of a new feature names the public name that it needs in `requires`, such as `RenderTiming`. The base run skips it,
  and the comparison lists it under "Only the head measures".

Calibrate the threshold from the first ten runs: read the largest change of a workload between two runs of the same
commit, and set the threshold of `compare` in the workflow to about twice that change, but not below 25 %. Until then,
the check is not a required check of `main`.

## Models with pair terms

One run on 2026-12-20, on a Linux container with Python 3.13, five rounds for each workload. The time is the median.

| Workload | Median |
| --- | --- |
| `graphs.pairs.pairs-10-terms-5` (5 pair terms) | 0.12 s |
| `graphs.pairs.pairs-30-terms-15` (15 pair terms) | 0.35 s |
| `edit.monotonize.pairs-10-terms-5` | 0.03 s |
| `edit.monotonize.pairs-30-terms-15` | 0.06 s |
| `local.facts.pairs-10-terms-5` | 6.3 s |
| `local.facts.pairs-30-terms-15` | 161 s |

The graphs and the edits cost as much as for an additive model of the same size. The facts of a local explanation are the
hotspot: they solve integer programs, and the time grows with the number of pair terms. A profile of
`local.facts.pairs-10-terms-5` shows 18 solves of MathOpt. The solver takes 5.3 s of 13.4 s under the profiler. Most
of the rest is the Python code of MathOpt that builds each program from expression objects (8056 constraints, with
`as_flat_linear_expression` and `fast_sum` as the largest costs). The loops of EBaMl take about 0.9 s (`Layout.build`).
So the hot loop is in the solver and its modeling layer, and a kernel in `rust/kernels` cannot replace it.
`OrToolsBackend.solve_program` writes the sparse matrix of the program into the protocol buffer of MathOpt, and the
times above are those of that build. The build then takes 0.6 s of 8.6 s under the profiler, and the solver takes 5.2 s.
The 30-term model spends nearly all its time in the solver, so only fewer or smaller programs would make it faster.

The additive path keeps its time. The same additive workloads ran at the commit before the structure detection and at
the head, three runs each, and the medians differ by less than the noise between runs: `local.facts.diabetes` 3.0 and
3.0 ms, `local.facts.multiclass` 8.3 and 7.4 ms, `edit.monotonize.titanic` 25.8 and 21.0 ms, and
`edit.monotonize.diabetes` 8.1 and 6.3 ms.

## Profiles and hotspots

One run on 2026-11-27, on a Linux container with 4 cores and Python 3.13, at the commit of the 0.15.0 release. A
sampling profiler (pyinstrument) and a deterministic profiler (cProfile) ran each slow workload, and memray measured
the memory. The share is the part of the time of the workload that the function takes. A profiler adds time to the
Python code, so the table gives the shares that a prototype of the fix confirmed, where one exists.

| # | Function | Share of the time | Workload | Median |
| --- | --- | --- | --- | --- |
| 1 | `TextFeatures.of` (`graphs/token_weights.py`): a Python loop over each character to count the digits | 19 to 29 % | `graphs.render.*` | 0.1 to 1.3 s |
| 2 | `EBMGraph.simplify` (`graphs/ebm_graph.py`): a Python loop over each bin, for each of up to 101 levels | about 50 % after fix 1 | `graphs.render.features-100-bins-1024` | 1.3 s |
| 3 | `confidence_factor` (`graphs/graph_text.py`): `scipy.stats.norm` for each class at each level | 11 to 46 % | `graphs.render.multiclass` | 0.76 s |
| 4 | `xy_to_json` (`graphs/graph_text.py`): one `to_json` call for each value | about 18 % after fix 1 | `graphs.render.*` | |
| 5 | `eval_terms` of `interpret`, through 22 calls of `predict` and `predict_proba`, about half of them repeated | about 75 % | `edit.monotonize.features-100-bins-1024` | 0.47 s |
| 6 | `sample_completions` (`local/completions.py`): the sampled scores are gathered again at each step | about 45 % | `local.facts.features-100-bins-1024` | 0.11 s |
| 7 | The import of `ebaml`: `skops.io`, `pandas` and the metrics of scikit-learn load eagerly | 0.65 s over `interpret`, 0.44 s more for the LLM functions | `import.*` | 1.75 to 2.2 s |
| 8 | The JSON schemas of pydantic for about 20 tools, built at each `create_server` | about 40 % of a tool call | `mcp.*` | 40 ms |
| 9 | The checks of beartype | 15 to 37 % of a call of a few milliseconds, 7 % or less of a slow call | `mcp.*`, `local.facts.*` | |
| 10 | `describe_ebm` renders every graph before its first request | the whole rendering | `llm.*.describe_ebm.*` | |

The memory is not a hotspot. The largest peak is 203 MB, for an edit of the model with 500 features and 1024 bins. The
graph text of that model allocates 9 GB in total, but each text is short-lived, and the peak stays at 77 MB.

beartype stays on for the whole package. A run with the hook off in a scratch copy saves 7 % or less on the slow
workloads, 15 to 37 % on the calls of a few milliseconds (an MCP tool, the local facts of a small model), and 0.4 s on
the first load of the LLM functions.

### Sync and async forms

`describe_ebm` and `describe_ebm_async` take the same time, and so do `explain_instance` and its async form, because
the same pipeline runs in both. With 10 ms of delay in each reply, `describe_ebm` of 100 features takes 3.6 s with
`max_concurrency=1`, 1.0 s with 4 and 0.46 s with 16, in both forms.

The async forms run the CPU steps in the event loop. A task that sleeps 1 ms and records each gap measured how long
the loop is blocked:

| Model | `describe_ebm_async`: longest block | `explain_instance_async`: longest block |
| --- | --- | --- |
| `titanic` | 17 ms | 5 ms |
| `diabetes` | 110 ms | 8 ms |
| `multiclass` | 671 ms | 13 ms |
| `features-100-bins-1024` | 1357 ms | 116 ms |
| `features-500-bins-32` | 325 ms | 284 ms |
| `features-500-bins-1024` | (over the token budget) | 585 ms |

In that run, `describe_ebm_async` rendered every graph in the event loop before its first request, and
`explain_instance_async` computed the facts in the event loop. With the fixes below, both steps run in a thread.

## Fixes

Each fix keeps every fact and every text the same, and a differential test compares its output with the code before
it. The table gives the median of the benchmark at the commit of the 0.15.0 release and with the fixes, on the machine
of the profiles.

| Fix | Module | Workload | Before | After |
| --- | --- | --- | --- | --- |
| Count the digits of an ASCII text with `str.translate` | `graphs/token_weights.py` | `graphs.render.diabetes` | 104.9 ms | 73.0 ms |
| Keep the confidence factor of each level | `graphs/graph_text.py` | `graphs.render.multiclass` | 510.9 ms | 290.6 ms |
| Group the bins of `simplify` in a loop of one column | `graphs/bin_groups.py` | `graphs.render.features-100-bins-1024` | 946.9 ms | 584.1 ms |
| Read the sampled scores of each margin once | `local/completions.py` | `local.facts.features-100-bins-1024` | 106.4 ms | 100.3 ms |
| Predict each set of rows once for each model | `edit/data_effect.py` | `edit.monotonize.features-100-bins-1024` | 474.6 ms | 224.7 ms |
| Import skops at the first save | `edit/edit_session.py` | `python -c "import ebaml"` | 1984 ms | 1739 ms |
| Check the length before the boolean format | `graphs/ebm_graph.py` | `graphs.render.features-100-bins-1024` | 633.0 ms | 445.9 ms |
| Score each set of rows once for each model | `edit/data_effect.py` | `edit.monotonize.features-100-bins-1024` | 272.3 ms | 153.2 ms |
| Import OR-Tools at the first MIP search | `local/covering_solvers.py` | `python -c "import ebaml"` | 2019 ms | 1893 ms |
| Write the JSON keys of a graph once, and skip a level that repeats the bins | `graphs/graph_text.py`, `graphs/ebm_graph.py` | `graphs.render.multiclass` | 313.5 ms | 89.6 ms |
| Draw the bins of the completions once for each model | `local/completions.py` | `local.facts.features-100-bins-1024` | 107.5 ms | 41.5 ms |
| Bin the rows once for the models of an edit with equal bins | `edit/row_bins.py` | `edit.monotonize.features-500-bins-1024` | 813.7 ms | 487.0 ms |

The first three rows chain: each "before" is the result of the row above it. Rows 7 to 9 come from a second round,
measured against the release 0.16.0; the graph workloads of that round call the public `EBMGraph`. Rows 10 to 12
come from a third round, measured against the release 0.18.1, with the smallest time of two runs. In that round the
workloads that no fix changes (`import.*`, most `mcp.*`) were also 11 to 34 % faster, so read a smaller change of the
third round as noise.

The Rust kernels do not change the time of any workload, because the time is in the code around
them. The third round removes that code: about 70 % of the graph text went to the JSON keys, 72 % of the simplification
levels of a multiclass graph repeated the level before them, the draws took about two thirds of the local facts, and
the binning took about two thirds of the time of an edit.

### The event loop of the async forms

- `explain_instance_async` computes the facts in a thread (`asyncio.to_thread`). It blocked the loop for up to 585 ms
  on `features-500-bins-1024`. The thread costs about 1 ms for each call that starts a new event loop, as each round
  of `llm.async.explain_instance.*` does.
- `describe_ebm_async` renders the graphs in a thread. With `RenderTiming.BEFORE_REQUESTS`, the default, it renders
  every graph before the first request, so a graph that cannot fit the token budget fails before the LLM is paid. With
  `RenderTiming.WITH_REQUESTS`, each graph renders in the task of its request, while the other requests wait. With
  100 ms for each reply, that is 8 % faster in the sync form on `features-100-bins-1024`
  (`concurrency.*.describe_ebm.render-*`).

### Not done

- The JSON schemas of the MCP tools take about 20 ms of the 29 ms of `create_server`. The SDK builds them for each tool
  of each new server, and a built `Tool` also holds its resolvers (`head` and `ask_person` of `save_model`), which
  close over the store of its server. So a tool of one server cannot serve another, and only a change inside the MCP
  SDK can share the schemas. A server calls `create_server` once, so the cost is once for each process.
- beartype has no slow hint: one `attrs.evolve` of a `Feature`, with all its checks, takes 2.5 µs. Its cost comes from
  many short calls, and it stays on.
- The draws of the random generator take most of the time of the completions, and they must stay the same.
