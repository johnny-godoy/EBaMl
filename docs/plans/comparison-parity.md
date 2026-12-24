# Plan: parity with the compared tools

You are a senior Python engineer who also reads the literature on explainable models. You will close the gaps that the
comparison reports found between EBaMl and InterpretML, TalkToEBM, TalkToModel, GAM Changer, GAM Coach, DiCE and
Anchors. Read `CLAUDE.md` and every file in `.claude/rules/` first, because the hooks enforce those rules.

<goal>
1. Fix the bugs of EBaMl that the reports found and that need a design.
2. Reach at least parity with the best compared tool on each measure where the comparison is fair.

Later papers rest on these reports. So a measured tie is a good result, and a claim without a measurement is not.
</goal>

<context>
- The suites are in `benchmark/comparison/`, the results in `benchmark/comparison/results/`, and the reports in
  `benchmark/comparison/reports/`. `benchmark/comparison/README.md` has the commands.
- Each number below comes from those results. "Refit" is the share of 10 bootstrap refits that accept a plan.
- The suites with an LLM use free models, with 1000 requests a day for the account. Ask the user before you use a paid
  model.
- `cached_text` makes a text again when the code or the prompt behind it changes. Name those files in `sources`.
</context>

<gaps>

| # | Measure | EBaMl | Best other tool | Step |
| --- | --- | --- | --- | --- |
| 1 | Valid plans from the words, 36 people | 29 | 35, the LLM alone | 1, 2 |
| 2 | Chat: sufficient reasons | 0 of 4 | TalkToModel has no such question | 3 |
| 3 | People with no sufficient reason, default options | 13 % to 83 % | 0 %, Anchors | 3 |
| 4 | Chat: questions that count rows | 0 of 8 | TalkToModel supports them | 4 |
| 5 | Refit on LendingClub | 74 % | 82 %, GAM Coach | 5 |
| 6 | Refit of the robust setting on HELOC | 70 % | 74 %, the plain setting | 5 |
| 7 | Five plans on Taiwan, solved people | 93 of 100 | 100, GAM Coach | 6 |
| 8 | Five plans on Taiwan, median time | 5.7 s | 0.5 s, GAM Coach | 6 |
| 9 | One plan with pair terms, median time on COMPAS | 2.0 s | 0.2 s, GAM Coach | 6 |
| 10 | Pair terms, default time limit, Diabetes | 2 of 20 plans are not the shortest | – | 6 |
| 11 | Error of a graph text at an equal budget | 0.18 % | 0.16 %, TalkToEBM | 7 |
| 12 | Pair term of 62 by 50 bins | no text | no tool writes it | 7 |
| 13 | Size of a sufficient reason | 4 to 14 features | 2 to 3, Anchors, with no guarantee | 8 |
| 14 | A plan that sets a feature to a missing-value code | possible | not measured | 9 |
| 15 | Quality of the graph descriptions | not measured | not measured | 1 |

EBaMl is at parity or ahead on the rest: the length of one plan, the validity of the plans, the edits, and the graph
texts of pair terms and multiclass models. Keep those results as they are. Rerun `recourse` and `editing` after a
change of the solver or of the edits.
</gaps>

<bugs>

Do steps 1 to 4 first. They change what a user reads.

### 1. Measure the new prompt

The texts of 7 of 36 people named the changed features and left out the target. In all 7, the target was a range of
numbers, such as `[59, 61.5)`. The guidance of the layperson allowed only "values of the person's own inputs" and
called intervals a model number, so the LLM obeyed. The question and the guidance now ask for the new value of each
change, but no run has scored them.

1. Run `benchmark/run.py comparison advice descriptions conversation`. The free quota covers about one run a day.
2. Read each text that fails, and sort the failures: the words, the reader, or the facts.
3. Write the result in `graph-reading.typ` and `conversation.typ`, also if it is not better.

Done when the words give a valid plan as often as the LLM alone (35 of 36), or when the report names each failure.

### 2. Check that a text names each target

A prompt lowers the number of lost targets, but it proves nothing about one text. Python knows each target, so it can
check the text.

1. Add a function in `ebaml.local` that takes the plan and the text, and returns the changes whose target the text does
   not name. Accept the number formats of the live tests (`45,000`, `45 000`, `45k`) and those of other languages.
2. In `llm/pipelines.py`, send one more turn that names the missing targets if the function finds some. Give the retry
   a limit of one, because each turn costs money.
3. If a target is still missing, append the computed changes as a plain sentence. Say in the result that it was
   appended, so that a caller can see it.
4. Test the function on the 7 failed texts. Copy them into the test, because the cache is not in git.

Risk: a wrong format rejects a good text and costs one turn. Measure how often this happens on the 29 good texts.

### 3. Tell "no reason at 95 %" from "no reason"

`{"exists": false, "guarantee_holds_even_if_the_model_is_somewhat_off": true}` reads as a contradiction, and the chat
turned it into "no set exists" for three of four rows. The tool description and the prompt now explain it. The facts
should say it themselves.

1. If the search finds no reason at `confidence_level`, search again with the fitted scores. Keep the two results
   apart: a second field of `LocalFacts`, with its own `minimality`, never in place of the first one.
2. Rename the key of the condition, so that it says what the search asked for and not what holds. Follow `renames.md`.
3. Show both in words: no set holds despite the uncertainty of the model, and this set holds for the model as fitted.
4. Contracts 2 and 7 of `semantic-contracts.md` apply. A weaker result must never look like the stronger one. Ask the
   user before you change a guard of a contract.

Done when the chat answers 4 of 4, and when at most 1 % of the people get neither result.

### 4. Let the chat count rows

The chat cannot answer 8 of the 52 questions, because no tool selects rows. TalkToModel filters, counts and compares.

1. Add one MCP tool that takes conditions on features and returns the number of rows, the predictions of each class and
   the mean output. Use the bins and the row reader of `mcp/model_store.py`. Take conditions as data (feature, operator,
   value), never as code or as a query string.
2. Accept an optional label column, and then return the accuracy and the wrong rows. Without labels, the tool says
   that it has none.
3. Search `architecture/abstractions.yml` for the selections of `ebaml.edit` first. They pick bins, and may be reusable.

Done when the chat answers at least 7 of the 8 questions, and the other answers do not get worse.

</bugs>

<parity>

### 5. Prefer the plan with the larger margin

A shortest plan stops just past the decision boundary. On LendingClub, the plans of GAM Coach survive 8 points more
refits at the same distance. The cause is not known. One candidate is a tie: two plans cost the same, and EBaMl does
not ask which one has the larger margin.

1. Test that candidate first. For each person of LendingClub, compare the cost and the margin of the two plans, and look
   for bins of the same feature with the same cost. Stop here if ties do not explain the 8 points, and look at the
   values that GAM Coach returns inside a bin.
2. If ties explain it, solve in two stages: the lowest cost, then the largest margin at that cost. The claim "cheapest"
   stays true. The Lean proofs cover the choice of the sorting solver, so read `proofs.md` before you touch that one.
3. The robust setting treats the scores as independent, and a refit moves them together. Try the bagged scores that the
   EBM stores (`bagged_scores_`): a plan that most bags accept. Report it as an estimate, not as a guarantee.

Done when the interval of the difference to GAM Coach holds 0 on every dataset, and when the robust setting is at least
as good as the plain one on HELOC.

### 6. Make the solver faster

1. Profile first: five plans on Taiwan, and one plan with pair terms on COMPAS. Time the facts apart from the plan,
   because the suite times all facts of EBaMl and only the plan of GAM Coach. Report both times.
2. Drop each bin that another bin of the same feature beats on cost and on score. The solver then sees fewer bins.
   This keeps the optimum. It needs a proof or a differential test with the full program.
3. Start each later plan of a set from the program of the plan before it. Do not build it again.
4. Decide the default time limit with the user. At 10 s, two plans of Diabetes were three and seven times as long as
   the shortest. A longer limit makes every hard call slower. The `unproved` mark must then reach the words too.

Done when five plans on Taiwan solve 100 of 100 people within the limit, and when the median times are at most twice
those of GAM Coach.

### 7. Spend the tokens of a graph text better

At an equal budget, the strict texts use 6 % fewer tokens than TalkToEBM and have a 12 % larger error. The estimate of
the tokens includes a margin for safety, so the text may stop too early. No run has tested that.

1. Measure how much of the gap the margin explains: give both tools the same number of real tokens.
2. If the rest is the simplification, pick the merged bins by their error times their rows, not by the score alone.
3. For the pair term that has no text, merge the axes further than 10 %, or write the largest cells and say which
   part is left out. Contract 4 asks for that sentence.

Done when the error at equal real tokens is at most that of TalkToEBM, and when every pair term of the suite has a text.

### 8. Offer a short reason with a probability

A guarantee over all values needs 14 of 22 features on HELOC, and nobody can use such a list. Anchors gives three
features and a probability. The completions of EBaMl already estimate that probability.

1. Add an option that asks for the smallest set with a share of completions above a threshold, such as 95 %.
2. Name it apart from the sufficient reason in the types, the facts and the prompt. It is an estimate (contract 6).
3. Search greedily, and do not call the set minimal. Compare the size and the precision with Anchors in `reasons.py`.

Done when the size is at most that of Anchors plus one feature, at a precision that is at least equal.

### 9. Know the codes of missing values

HELOC codes a missing record as -9, -8 or -7. A plan told one person to move the months since an inquiry from 0 to
`[-8, -7.5)`, which no person can do.

1. Let the caller name such codes for a feature (`RecourseOptions`). The search then never moves a feature to one.
2. Keep the code readable in the text of the plan if the person has it now.
3. Use the option in the suites for HELOC, for every method that supports a limit, so that the comparison stays fair.

</parity>

<not_planned>
These gaps are choices of scope, not bugs. Ask the user before you work on them.

- Models that are not additive. The exact facts of EBaMl need an additive model.
- A visual interface like that of GAM Changer or GAM Coach.
- The size of Anchors with a full guarantee. The proofs show that no smaller set has the guarantee.
</not_planned>

<evidence_for_papers>
A paper also needs these, and code alone does not give them:

- A study with people. TalkToModel, GAM Changer and GAM Coach have one. The user decides on it.
- At least one strong LLM next to the free ones. It costs money, so the user decides.
- XGBoost and the EBM with the same search budget in `fit_quality`. Neither model is tuned there.
- TalkToModel itself on the questions of `conversation`.
- The source of the monotone rules of HELOC, which the `editing` report cites from memory.
</evidence_for_papers>

<steps>
Give each step its own pull request, in this order: 1, 3, 2, 4, 5, 6, 9, 7, 8. For each one:

1. Write the guard first, and watch it fail (`bug-fixes.md`).
2. Fix the code. Update the proofs and the papers if the step touches a covered algorithm.
3. Rerun the suite that found the gap, and commit the new results with the report. Do not change the score, the people
   or the questions of a suite in the same pull request as the fix, because then nobody can tell which one moved the
   number.
4. Update the row of this plan, and delete the step when it is done. Then delete its row under "Planned for the next
   version" in `docs/why-not.md`, and its note in the report (`planned`).
</steps>

<done>
- Rows 1 to 12, 14 and 15 are at parity, or the report explains with a measurement why parity is out of reach.
- Row 13 has the option of step 8.
- `capabilities.typ` agrees with the other reports.
- `prek run --all-files`, the `check` task and mutation testing pass.
</done>
