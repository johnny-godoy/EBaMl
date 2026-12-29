#import "report.typ": *

#let yes = text(fill: accent, weight: "bold")[yes]
#let no = text(fill: quiet)[no]
#let part = [part]

#show: report.with(
  title: "Capabilities: what EBaMl measures, and what it does not",
  question: [Which capability of EBaMl has a rival, which report measures it, and which ones have no measurement yet?],
)

= Summary

- Each rival covers a part of EBaMl, and none covers all of it. So a comparison needs one report for each part, with the rival that fits.
- Three rows of @matrix have a "yes" for EBaMl only: the text of a pair term or a multiclass model, the sufficient reason, and the tools for an
  agent.
- Each rival also has something that EBaMl lacks. InterpretML fits the model and works for other models. TalkToModel works for any classifier. GAM Changer and GAM Coach have a visual interface.
- *The main gap is people.* TalkToModel, GAM Changer and GAM Coach have a study with people, and EBaMl has none.

= Who does what

The table uses the papers and the published packages of InterpretML @interpretml, TalkToEBM @talktoebm, TalkToModel @talktomodel,
GAM Changer @gamchanger and GAM Coach @gamcoach. _Part_ means that the tool covers some cases only.

#figure(
  caption: [The capabilities of the six tools. ITM is InterpretML, TTE is TalkToEBM, TTM is TalkToModel, GCh is GAM Changer and GCo is GAM Coach.],
  table(
    columns: 7, align: (left, center, center, center, center, center, center),
    table.hline(), table.header([Capability], [EBaMl], [ITM], [TTE], [TTM], [GCh], [GCo]), table.hline(),
    [Fits the model], no, yes, no, no, no, no,
    [Works for a model that is not additive], no, yes, no, yes, no, no,
    [Pictures of the graphs], yes, yes, no, no, yes, part,
    [Text of a graph for an LLM], yes, no, yes, no, no, no,
    [... of a pair term or a multiclass model], yes, no, no, no, no, no,
    [Description of a graph in words], yes, no, yes, no, no, no,
    [Contributions to one prediction], yes, yes, no, yes, no, part,
    [Sufficient reason], yes, no, no, no, no, no,
    [Counterfactual], yes, no, no, yes, no, yes,
    [Recourse with limits of the person], yes, no, no, no, no, yes,
    [Recourse for a multiclass model], yes, no, no, part, no, part,
    [Explanation of one prediction in words], yes, no, no, yes, no, no,
    [Conversation], yes, no, part, yes, no, no,
    [Questions about groups of rows and errors], yes, part, no, yes, part, no,
    [Edits of the graphs], yes, part, part, no, yes, no,
    [Check and repair of domain rules], yes, part, no, no, part, no,
    [Visual interface for a person], no, yes, no, yes, yes, yes,
    [Tools for an agent (MCP)], yes, no, no, no, no, no,
    [Study with people], no, no, no, yes, yes, yes,
    table.hline(),
  ),
) <matrix>

= What each report measures

#figure(
  caption: [Each capability of EBaMl with its measurement.],
  table(
    columns: (4.6cm, 3.6cm, 1fr), align: (left, left, left),
    table.hline(), table.header([Capability], [Compared with], [Measurement]), table.hline(),
    [Counterfactuals and recourse, one or more plans, limits, pair terms, regressors, multiclass models], [GAM Coach, DiCE], [Report `recourse`],
    [Sufficient reasons], [Anchors, InterpretML, SHAP, LIME], [Report `reasons`],
    [Edits, `.gamchanger` files, constraints and repairs], [GAM Changer, InterpretML], [Report `editing`],
    [Graph texts and their simplification], [TalkToEBM], [Report `graph-reading`, part 1],
    [Descriptions of graphs], [TalkToEBM], [Report `graph-reading`, part 2#if not is-measured("descriptions") [, which has no result yet]],
    [Local explanations in words], [An LLM alone], [Report `graph-reading`, part 3],
    [Chat and MCP tools], [Published results of TalkToModel], [Report `conversation`],
    [The model behind the tool], [XGBoost, random forest, linear model], [Report `accuracy`],
    [How well an LLM reads a graph, as text or as an image], [The tasks of TalkToEBM], [`benchmark/run.py accuracy`],
    [Time of the work around the LLM], [–], [`benchmark/run.py performance`],
    table.hline(),
  ),
) <measured>

= What has no measurement yet

These capabilities have tests, but no benchmark on real data. No other tool of this comparison has them, so a paper needs
a baseline of its own for each.

- *Completions.* No tool counts the completions of a prediction. A baseline is a plain Monte Carlo sample.
- *Sufficient reasons of multiclass models, regressors and models with pair terms.* Anchors is a baseline for a class.
- *Difficulties that an LLM proposes* (`propose_difficulties`). GAM Coach lets the person set them, so people must judge the proposals.
- *Audiences and languages.* A person or a readability measure must judge the text.
- *Edits of pair terms and multiclass models.* GAM Changer shows main effects of binary classifiers and regressors only.
- *Descriptions of a whole model* (`describe_ebm`). The paper of TalkToEBM evaluates them by expert reading.

= What EBaMl leaves out on purpose

These differences are choices of scope, and not gaps that EBaMl plans to close.

- *Models that are not additive.* The exact facts of EBaMl need an additive model.
- *A visual interface.* GAM Changer and GAM Coach have one. EBaMl gives its tools to code and to agents.
- *Reasons as short as the rules of Anchors.* No smaller set has the guarantee of a sufficient reason, and the report `reasons`
  shows a counterexample for each rule of Anchors that does not fix the class.
- *A graph text with a smaller error than that of TalkToEBM at the same length.* With the same number of tokens, the two errors are equal (report
  `graph-reading`).

= What a paper still needs

+ *People.* TalkToModel and GAM Coach rest on studies with people. EBaMl has none, so no report can say that its
  explanations help a person.
+ *A strong LLM.* The reports with an LLM use small open models. The results of a paper need at least one strong model, and
  several models to show that the result does not depend on one.
+ *Tuned models* for the comparison of accuracy.
+ *A TalkToModel system* that runs on the same questions.
+ *The source of the monotone rules of HELOC*, which the report `editing` cites from memory.
