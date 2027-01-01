// Literature review: a draft for the authors. The documentation site does not publish it.
// Compile from the root of the repository: typst compile --root . docs/papers/computed-facts.typ

#import "/proofs/papers/style.typ": paper

#let review-table = (stroke: 0.4pt + luma(160), inset: 5pt, align: left)
#show table: it => block(breakable: false, it)
#show: paper.with(title: "Does an LLM need computed facts to explain a model?")

#align(center)[
  #text(size: 17pt, weight: "bold")[Does an LLM need computed facts to explain a model?]
  #v(0.4em)
  #text(size: 11pt)[Related work and open points]
]

#v(1em)

This review covers the paper on the LLM pipeline of EBaMl. `README.md` says how much of each source we read.

= LLMs that read an interpretable model

TalkToEBM writes each graph of an EBM as JSON and gives it to an LLM. Lengerich et al. use it to describe a model, to
find surprises and to propose repairs @lengerich2023llms. Bordt et al. test whether an LLM can read such a graph, and
they give the LLM one graph at a time, because a whole model can exceed the context: the graphs of one model have 43,592
tokens @bordt2024datascience. In both papers, the LLM does the reasoning.

Kroeger et al. ask an LLM to explain a model that it sees only through examples of inputs and outputs. The explanations
are about as faithful as those of common post hoc methods @kroeger2023incontext. So an LLM can say something true
about a model with little access. These papers do not test an exact claim, such as the smallest change that flips a
decision.

= LLMs that make counterfactuals

Mayne et al. give the strongest reason to expect errors @mayne2025boundaries. They ask LLMs for counterfactuals of
their own predictions. The counterfactuals are mostly valid but far from minimal. If the prompt asks for a minimal
change, the change is often too small and does not flip the prediction. This is about the LLM as the model that is
explained, so it does not predict the result for an EBM whose graphs the LLM can read.

= LLMs that put computed facts into words

Fredes and Vitrià compute counterfactuals with DiCE and ask an LLM to explain them @fredes2024llmcf. They check
whether an example that the LLM derives has the asked class, and the validity is above 70 % in all their experiments. So
the step from facts to words can lose correct facts too, and the paper must measure this step on its own.

TalkToModel uses the LLM as a parser @slack2023talktomodel. The LLM turns a question into an operation, and code
computes the answer. In its study, health workers answer 91.8 % of the questions correctly with the chat and 66.1 % with
a dashboard. The study compares two interfaces. It does not compare computed facts with the reasoning of an LLM.

_We found no direct comparison_ of an LLM that reasons over the graphs of a model with an LLM that gets computed facts.
This is the gap for the paper.

= People and explanations

- Longer explanations take more time and give lower satisfaction, in experiments of Narayanan et al. with people
  @narayanan2018humans.
- The kind of complexity matters. New concepts cost a reader more than repeated variables @lage2019human.
- Formal explanations are often too large to interpret, according to the authors who compute them @bounia2023approx.
- Reason codes can serve a person as well as a counterfactual @upadhyay2025counterfactual.
- In the study of GAM Coach with 41 people, users prefer plans that they adapt to plans that are the same for everybody
  @wang2023gamcoach.

We found no study with people that varies the size of a sufficient reason.

= What the pilot of EBaMl shows

// The numbers come from the result, so a new run of the suite changes this table.
#let plans(method, field) = {
  let rows = json("/benchmark/comparison/results/advice.json").summaries.filter(row => row.method == method)
  [#rows.map(row => calc.round(row.at(field).mean * row.people)).sum() of #rows.map(row => row.people).sum()]
}

The suite `advice` compares two ways to give recourse in words, for 36 rejected rows of three datasets
(`benchmark/comparison/results/advice.json`):

#table(
  columns: (1fr, 1.1fr, 1.3fr),
  ..review-table,
  table.header([*Way*], [*Plan flips the class*], [*Plan has the fewest changes*]),
  [The LLM alone, with every graph as text], plans("llm-alone", "flips"), plans("llm-alone", "smallest"),
  [EBaMl, computed facts that the LLM puts into words], plans("ebaml", "flips"), plans("ebaml", "smallest"),
)

_The 36 are rows of the datasets and not participants._ No person took part. The pilot shows no advantage of computed
facts for these tasks: small models, no pair terms, and one or two changes for most rows. Two properties of the pilot
limit it. The prompt was changed after a look at texts for the same rows, and one LLM wrote all the texts.

= What the rehearsal shows

// The numbers come from the result, so a new run of the suite changes this text.
#let rehearsal = json("/benchmark/comparison/results/computed_facts_rehearsal.json")
#let valid(method, group: none) = {
  let rows = rehearsal.summaries.filter(row => row.method == method and (group == none or row.group == group))
  [#rows.map(row => calc.round(row.valid.mean * row.valid.count)).sum() of #rows.map(row => row.valid.count).sum()]
}
#let unfinished = rehearsal.summaries.filter(row => row.method == "graphs-only").map(row => row.failures).sum()

The suite `computed_facts` has one group for each condition below. The same reader reads the text of every method, so its
errors do not favor one of them. The rehearsal ran it on development cases with a free model:

#table(
  columns: (1.4fr, 1fr, 1fr),
  ..review-table,
  table.header([*Group*], [*The LLM alone*], [*Computed facts*]),
  ..rehearsal
    .summaries
    .map(row => row.group)
    .dedup()
    .map(group => ([#group], valid("graphs-only", group: group), valid("facts-only", group: group)))
    .flatten(),
  [All], valid("graphs-only"), valid("facts-only"),
)

The facts are ahead, but this is a result of an exploratory run, and it supports no claim. In #unfinished of the cases, the
LLM alone reached its token limit. The plan gives it four times that limit. A stronger model can close the gap, and the plan
has a test for that result too (`benchmark/comparison/plans/computed-facts.yml`).

= Where computed facts can matter

The sources and the structure of an additive model suggest conditions that the pilot did not test. These are hypotheses:

#table(
  columns: (1fr, 1.3fr),
  ..review-table,
  table.header([*Condition*], [*Why the LLM alone can fail*]),
  [Many features or many bins], [The LLM must add many numbers, or the graphs exceed the context.],
  [Pair terms], [A change of one feature moves several terms.],
  [Costs that differ, locked features], [The search is a knapsack problem, not a look at the largest gain.],
  [Several classes], [A change must beat every rival class.],
  [A sufficient reason], [The LLM must find the worst value of each other feature.],
  [A margin near zero], [A small error of a sum changes the class.],
)

If the LLM alone also succeeds here, the result is still worth a paper. The claim is then about cost and about checks:
computed facts take less than a second and can be verified, and the reasoning of the LLM is long and has no guarantee.

= What the paper can claim

#table(
  columns: (1fr, 1.3fr),
  ..review-table,
  table.header([*Claim*], [*State*]),
  [Computed facts give better recourse than an LLM alone], [The pilot does not support it.],
  [Nobody has compared the two directly], [We found no comparison. Write "to our knowledge".],
  [The words keep the computed facts],
  [The pilot supports it for 36 rows, with a check of each text that has no ablation.],
  [Explanations help people], [No evidence. It needs a study with people.],
)

= Work before a submission

- Fix the hypotheses, the conditions and the sample size before the run. Use new rows that no prompt was tuned on.
- Compare three inputs: the graphs only, the facts only, and both. Run EBaMl with and without its check of the text.
- Use several LLMs, with at least one strong one.
- Score the validity, the number of changes, the cost and the tokens with the model, not with an LLM.
- Let people check a sample of the answers of the LLM reader, because some errors of the pilot come from the reader.
- Run TalkToModel on the same questions, if the paper makes a claim about conversation.

#bibliography("references.bib", title: "References", style: "ieee")
