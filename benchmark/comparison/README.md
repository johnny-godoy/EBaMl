# Comparison benchmark

<!-- --8<-- [start:intro] -->
The comparison benchmark runs EBaMl next to the projects of the page
[Why not another tool?](https://johnny-godoy.github.io/EBaMl/why-not/), on real datasets. Each suite follows the method
of the paper of the other project where the paper has one, and it adds the scores that the paper lacks.
<!-- --8<-- [end:intro] -->

<!-- --8<-- [start:details] -->
## Suites

| Suite | Compared with | It measures | Real requests |
| --- | --- | --- | --- |
| `recourse` | GAM Coach, DiCE | The validity, distance and robustness of a recourse plan. | No |
| `model_kinds` | GAM Coach, DiCE | The same for regressors and a multiclass classifier. | No |
| `reasons` | Anchors, InterpretML, SHAP, LIME | Whether the named features fix the prediction. | No |
| `editing` | GAM Changer, InterpretML | Whether an edit changes the model as the visual tool does, and what a repair costs. | No |
| `graph_texts` | TalkToEBM | The tokens and the error of the text of a graph. | No |
| `descriptions` | TalkToEBM | What a reader learns from a description of a graph. | Yes |
| `advice` | An LLM alone | Whether recourse in words is right. | Yes |
| `computed_facts_rehearsal` | An LLM alone | The experiment of the plan `computed-facts`, on development cases. | Yes |
| `conversation` | The published results of TalkToModel | The answers of `ebaml-chat` to questions with one right answer. | Yes |

## Run

```bash
uv sync --group comparison                                    # the packages of the other projects
uv run --group comparison python benchmark/run.py comparison  # every suite that sends no real request
uv run --group comparison python benchmark/run.py comparison recourse reasons --workers 2
uv run --group comparison python benchmark/run.py comparison descriptions advice conversation   # needs OPENROUTER_API_KEY; descriptions costs money and needs a plan
```

`advice`, `conversation` and `computed_facts_rehearsal` use free models with fixed names (`chat_client.py`).
`descriptions` names the paid versions of the same models. A run that costs money needs a plan, so `descriptions` can
only replay its replies until it has one. The
suites keep each reply on disk, so a second run asks only for the missing replies. A change of the model, the prompts or
the code behind a text of EBaMl makes that text again. `editing` needs the Chromium of Playwright. Run
`uv run --group comparison playwright install chromium` once, or set `CHROMIUM_PATH` to another browser.

The first run downloads each dataset, checks its SHA-256 and fits the models. On four cores, the fits take about 40
minutes and every suite without real requests takes about an hour. The files `.data/`, `.models/` and `.raw/` hold the datasets, the models and
the answer of each method for each person. They stay out of git.

## Datasets

| Dataset | Source | Used by the paper of |
| --- | --- | --- |
| German Credit, Adult | UCI Machine Learning Repository | GAM Coach, TalkToModel (German) |
| LendingClub | A public copy on Hugging Face | GAM Coach |
| COMPAS | ProPublica | TalkToModel |
| Diabetes | The repository of TalkToModel | TalkToModel |
| Taiwan credit default, HELOC, and four regression tasks | The benchmark of Grinsztajn et al. and its sources | Grinsztajn et al. |

Check the license of a dataset before you publish its rows. The results hold scores only, with no row of a dataset.

## Results and reports

Each suite writes `benchmark/comparison/results/<suite>.json`. The reports in `benchmark/comparison/reports/` are Typst
files that read these results, so a new run changes the numbers. The text around the numbers is written by hand: read it
again after a new run.

`results/pending.json` names each suite whose result is missing or old, with a title and the reason. The reports and the
documentation show that reason as work in progress. A suite removes its own entry when it writes a new result. If you
change what a suite measures, such as a prompt, and you do not run it again, add an entry. Write the title and the reason
for a user of EBaMl: say what the result covers, and not how a run went.

Run `recourse` and `model_kinds` again after a change of the solver, `editing` after a change of the edits, and `conversation`
and `advice` after a change of a prompt. Do not change the score, the people or the questions of a suite in the pull request
that changes the code it measures, because then nobody can tell which change moved the number.

### How the results stay honest

| Check | What it finds | When it runs |
| --- | --- | --- |
| `scripts/evidence/rerun.py` | A score that a second run does not repeat. It leaves out the times, the methods of `UNSTABLE`, and the robust rows of `recourse` whose solver reaches its time limit. | On each pull request for `graph_texts`, `reasons`, `model_kinds` and the replays of the suites with an LLM, and once a week for every suite with no real requests. |
| `check_refusals` and `attempt` of `jobs.py` | A compared package that is broken in this environment. The suite stops and writes no score. | In each run. |
| `check_sdk` of `provenance.py` | A `baml_sdk` with other prompts than `baml_src`. A suite with an LLM does not start with it. | In each run with an LLM. |
| `scripts/evidence/results.py` | A result that somebody edited, or that is older than its prompts or its packages. | In `prek`. |
| `scripts/evidence/experiments.py` | A run that vanished from the log, a result of a run that nobody logged, or a plan that changed after its run. | In `prek`, and against `main` on each pull request that changes the benchmark. |
| `authorization.py` | A request that costs money with no merged plan. | In each run with an LLM. |
| `blind` of `replies.py` | A prompt that tells the reader which tool wrote the text. | In each run with an LLM. |
| `scripts/evidence/numbers.py` | A number that somebody typed into a report with no source. | In `prek`. |

`tables.py` limits `interpret` to the AVX2 instructions of the processor, because AVX-512 rounds differently and gives other
models. Each machine with AVX2 then fits the same models, and a second run can repeat the scores. Import `tables.py` in
each module that fits a model.

A suite writes how it ran to `results/provenance.json`: the commit, the day, the versions of the compared packages, a
fingerprint of the prompts and the hash of the result. Only a second run proves a score.

An LLM answers differently each time, so no second run can prove its scores. A suite with an LLM saves the replies that
it used in `results/replies/<suite>.json`, and `--replay` makes the result again from them with no key and no request:

```bash
uv run --group comparison python benchmark/run.py comparison advice conversation descriptions --replay
```

The replies prove that the score follows from the texts. They do not prove that the LLM wrote the texts. The suites with
no LLM save no raw answers in git, because a second run gives them again. A reply names some values of a person, such as
"Glucose from 140", and never a whole row. `results/earlier/` holds the earlier runs that a report cites.

Choose the function of `estimates.py` by what one value is:

- `share` for a count of successes. Its interval is exact, because a bootstrap of 12 successes in 12 tries has no width.
- `estimate` for a mean of independent people or graphs. Average the repeats of one graph first.
- `paired_difference` for two methods on the same cases. Two intervals that overlap say nothing about the difference.

Do not write that two tools are "level" or "equal" because no difference was found. A small sample hides a real gap.

A report reads each measured number from a result. If you type another number, such as a setting or a number of a paper,
name its source in `reports/numbers.yml`. If a run has no result file, do not report its numbers.

| Report | Question |
| --- | --- |
| `capabilities.typ` | Which capability has a rival, which report measures it, and what is missing for a paper? |
| `recourse.typ` | Which tool finds a valid, close and reliable change? |
| `reasons.typ` | Do the named features fix the prediction? |
| `editing.typ` | Is an edit in code the same as the edit in the visual tool? |
| `graph-reading.typ` | What does an LLM get, and what does its description hold? |
| `conversation.typ` | Which questions does the chat answer? |

Compile one report, or every report:

```bash
uv run python -m benchmark.comparison.build_reports            # writes reports/*.pdf, which stay out of git
typst compile --root . benchmark/comparison/reports/recourse.typ
```

## Explore, or confirm

A suite that runs often enough, or a result with enough scores to choose from, shows a winner by chance. So the benchmark
keeps two kinds of result apart.

| | Exploratory | Confirmatory |
| --- | --- | --- |
| It is for | Finding a hypothesis, and tuning a prompt. | Testing the hypothesis that a plan names. |
| Cases | Development cases, as often as you like. | Held-out cases, once. |
| Models | Free ones. | The ones of the plan, also paid ones. |
| Tests | None. A report shows intervals and claims no winner. | The tests of the plan (`confirmation.py`). |

The guards against a result that somebody chose:

| Practice | Guard |
| --- | --- |
| A hypothesis or a score chosen after the run | The plan names one primary hypothesis. `confirmation.py` runs the tests of the plan only. |
| A second run until the winner is right | `results/runs.jsonl` logs each run before its first request, and each report shows every run. A plan has one finished run. |
| More cases until the result is significant | The plan fixes the number of cases, and `needed_cases` checks it against the power. |
| A prompt tuned on the test cases | `cases.py` splits the rows, and `results/seen_cases.json` lists each row that an LLM answered about. |
| Many tests, and a report of the best one | Holm corrects the secondary hypotheses. |
| A dropped case | An incomplete run gives no result. A failure scores 0, and the result counts it. |
| "Level" because no difference was found | The claim `equivalent` has a test of its own. |

These guards find mistakes and shortcuts. They do not see a run on another machine that nobody commits, and they cannot
judge if a hypothesis makes sense or if a baseline is fair. A reviewer reads the plan for that. The log starts with the
runs whose results are in git, so earlier runs without a commit are missing from it.

### A run that costs money

1. Write `plans/<name>.yml` with `status: draft`. `plans.py` explains each field.
2. Rehearse the suite on development cases with free models, and take the `spread` from the rehearsal. For the plan
   `computed-facts`, run the suite `computed_facts_rehearsal`. Its result has the field `spread_for_plan`.
3. Set `status: ready`, and merge the plan together with the suite, the prompts and the text of the analysis.
4. At OpenRouter, create a key whose credit limit is `most_dollars`. Create a guardrail that allows only the
   `providers` and the models of the plan, and assign it to the key. The requests of EBaMl itself go through BAML, which cannot name
   a provider, so only the guardrail holds them to it.
5. At GitHub, create the environment `paid-llm`. Give it a required reviewer and the branch `main` only, and save the key
   as its secret `OPENROUTER_CONFIRM_KEY`.
6. Start the workflow `Comparison confirm` with the name of the plan. It refuses a second finished run. If it fails in
   the middle, start it again: it reads the replies that it paid for, and asks only for the missing ones.
7. Commit the results that the workflow saves, whatever they show. Then write the report. `--plan <name> --replay` makes
   the result again from the saved replies, with no request.

A suite can run a plan when `PLAN_SUITES` of `command.py` names a module with `collect(plan, seen, workers, progress)`.
That function returns one `Outcome` for each case and method, takes its cases from `cases.choose`, and calls `show_case`
for each one. `ask` holds each request to the provider of the plan.

## Add a method or a dataset

- A method is a row of the table of its suite (`METHODS` of `recourse_methods.py`, `SET_METHODS` and `RANKING_METHODS` of
  `reason_methods.py`). It returns whole rows or positions of features, and the suite scores them against the model.
- A dataset is a row of `DATASETS` in `datasets.py`, with its address, its SHA-256 and its parser.
- Add the package of a method to the group `comparison` in `pyproject.toml`, and to `PACKAGES` in `provenance.py`.
<!-- --8<-- [end:details] -->
