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
| 1 | Chat: sufficient reasons that hold for every value | 1 of 4 | TalkToModel has no such question | 1 |
| 2 | Chat: a number where the question asks for one | 2 of 4 | – | 1 |
| 3 | Right class read from the words, 36 people | 30 | 36, the LLM alone | 1 |
| 4 | Refit of the robust setting on HELOC | 70 % | 73 %, the plain setting | 2 |
| 5 | One plan with pair terms, median time on COMPAS | 2.4 s | 0.1 s, GAM Coach | 3 |
| 6 | Five plans on Taiwan, median time | 1.0 s | 0.4 s, GAM Coach | 3 |
| 7 | Pair terms, default time limit, Diabetes | 2 of 20 plans are not the shortest | – | 3 |

EBaMl is at parity or ahead on the rest. Keep those results as they are. Rerun `recourse` and `editing` after a change of
the solver or of the edits.
</gaps>

<parity>

### 1. Say which values a sufficient reason covers

The chat copies the set of the tool. By default the set leaves out the rarest 1 % of the values (`min_support`), and no
answer says so. This breaks contract 3 of `semantic-contracts.md`.

1. Add `min_support` to the tool `explain_prediction`. Say in its description, and in the prompt of the chat, that an
   answer names the values that it covers, and that a question about every value needs `min_support=0`.
2. Fix the phrase "from 140 to from 59 to just below 61.5" and the claim "very likely correct" in the prompt of the
   counterfactual. Begin the text so that a reader does not take the class after the change for the class now.
3. Ask new questions as well. The four rows of the suite are known, so a better score on them alone proves little.

Done when the chat gives a set that holds, or names the values that it covers, for every question, and when the counts
stay at 8 of 8.

### 2. Understand the robust setting on HELOC

The robust setting treats the scores as independent, and a refit moves them together. Try the bagged scores that the
EBM stores (`bagged_scores_`): a plan that most bags accept. Report it as an estimate, not as a guarantee.

Done when the robust setting is at least as good as the plain one on HELOC.

### 3. Make the solver faster for pair terms

The reduction of `cost_reduction.py` covers models without pair terms. With pair terms, almost all the time is spent in
the solver. Five plans of a model with many bins come second: each plan builds its program again.

1. Find a rule that drops bins when a pair term couples two features. It needs a proof or a differential test with the
   full program.
2. Decide the default time limit with the user. At 10 s, two plans of Diabetes were three and seven times as long as
   the shortest. A longer limit makes every hard call slower. The `unproved` mark must then reach the words too.

Done when the median time is at most twice that of GAM Coach.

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
4. Update the row of this plan, and delete the step when it is done. Then delete its row under "Planned for the next
   version" in `docs/why-not.md`.
</steps>

<done>
- Every row of the table of gaps is at parity, or the report explains with a measurement why parity is out of reach.
- `capabilities.typ` agrees with the other reports.
- `prek run --all-files`, the `check` task and mutation testing pass.
</done>
