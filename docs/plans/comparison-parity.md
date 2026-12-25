# Plan: parity with the compared tools

You are a senior Python engineer who also reads the literature on explainable models. You will close the gaps that the
comparison reports found between EBaMl and InterpretML, TalkToEBM, TalkToModel, GAM Changer, GAM Coach, DiCE and
Anchors. Read `CLAUDE.md` and every file in `.claude/rules/` first, because the hooks enforce those rules.

<goal>
1. Fix the bugs of EBaMl that the reports found and that need a design.
2. Reach at least parity with the best compared tool on each measure where the comparison is fair.

Keep each search exact by default, and offer a shortcut as an option with a stated bound. The user decided this. Measure
the time that the shortcut saves and the length that it costs, because a paper can cover that tradeoff.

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
| 1 | Chat: sufficient reasons | not scored since the second answer exists | TalkToModel has no such question | 1 |
| 2 | Chat: questions that count rows | not scored since the tool exists | TalkToModel supports them | 1 |
| 3 | Valid plans from the words, 36 people | not scored since the check of the text exists | 35, the LLM alone | 1 |

EBaMl is at parity or ahead on the rest. Keep those results as they are. Rerun `recourse` and `editing` after a change of
the solver or of the edits.
</gaps>

<parity>

### 1. Measure the chat and the words

The code of these three improvements has tests, but no run with an LLM has scored it.

1. Run `benchmark/run.py comparison conversation advice`. The two suites need about 360 requests.
2. Read each wrong answer, and write the result in `conversation.typ` and `graph-reading.typ`, also if it is not better.
3. Delete the entries of the two suites in `results/pending.json`, and correct `docs/why-not.md`.

Done when the chat answers 4 of 4 questions about sufficient reasons and at least 7 of the 8 that count rows, and when the
other answers do not get worse.

</parity>

<not_planned>
These gaps are choices of scope, not bugs. Ask the user before you work on them.

- Models that are not additive. The exact facts of EBaMl need an additive model.
- A visual interface like that of GAM Changer or GAM Coach.
- The size of Anchors. The proofs show that no smaller set has the guarantee, and `reasons.typ` shows a counterexample for
  each shorter rule. So a longer sufficient reason is not a gap.
- A graph text with a smaller error than TalkToEBM. At equal real tokens, the two errors are equal. The strict option
  uses fewer tokens, because the estimate of the tokens has a margin for safety.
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
For each step:

1. Write the guard first, and watch it fail (`bug-fixes.md`).
2. Fix the code. Update the proofs and the papers if the step touches a covered algorithm.
3. Rerun the suite that found the gap, and commit the new results with the report. Do not change the score, the people
   or the questions of a suite in the same pull request as the fix, because then nobody can tell which one moved the
   number.
4. Update the row of this plan, and delete the step when it is done. Then correct `docs/why-not.md`.
</steps>

<done>
- Every row of the table of gaps is at parity, or the report explains with a measurement why parity is out of reach.
- `capabilities.typ` agrees with the other reports.
- `prek run --all-files`, the `check` task and mutation testing pass.
</done>
