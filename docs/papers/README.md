# Literature reviews for the papers on EBaMl

These reviews say what the literature already has, what each paper can claim, and which work is missing. They are drafts
for the authors, so the documentation site does not publish them.

| Review | Question of the paper | Main result of the review |
| --- | --- | --- |
| [verified-explainer.typ](verified-explainer.typ) | Can a proof reach the code that runs? | The sorting algorithm is known. The multiclass hardness and the proof of the kernels with rounding were not found elsewhere. |
| [robust-recourse.typ](robust-recourse.typ) | Do the bags of an EBM make a plan robust? | GAM Coach has the integer program. The use of the bags is the open part, and it needs a comparison at equal distance. |
| [computed-facts.typ](computed-facts.typ) | When does an LLM need computed facts? | No direct comparison was found. The pilot shows no advantage for easy tasks. |

`references.bib` holds the cited works. A key such as `@wang2023gamcoach` names its entry. Start with the verified
explainer, because it needs no participants and no LLM.

The reviews are Typst files with the style of the proof papers. To make a PDF, run this command from the root of the
repository:

```bash
typst compile --root . docs/papers/verified-explainer.typ
```

## How we checked the sources

A research agent collected a first list on 2026-12-27. We then opened the sources on 2026-12-28, and we corrected that
list where a source says something else. A review states a claim only if one of these rows covers it.

| Level | Works |
| --- | --- |
| The passages of the full text that a review uses | `barcelo2020model`, `bassan2025additive`, `bassan2026nam`, `boumazouza2026fame`, `cooper2021tractability`, `fernandes2026reject`, `forel2022noise`, `fredes2024llmcf`, `hoarau2026optimus`, `kostrzewa2026consensus`, `kostrzewa2026which`, `marquessilva2020naive`, `pawelczyk2023forgotten`, `refaeli2026interactions`, `selsam2017certigrad`, `slack2023talktomodel`, `turbal2025ellice`, `wang2023gamcoach` |
| Abstract, or a few passages | `bampis2022multistage`, `barocas2020hidden`, `bordt2024datascience`, `bounia2023approx`, `dutta2022robx`, `eifler2021exact`, `hojny2025scip`, `jia2021exploiting`, `jin2024around`, `khouna2026cpcf`, `klaus2026rustlean`, `kothari2024reachable`, `kroeger2023incontext`, `lage2019human`, `lengerich2023llms`, `mayne2025boundaries`, `murray2026rounding`, `narayanan2018humans`, `parmentier2021ocean`, `stepka2025betarce`, `upadhyay2025counterfactual`, `zombori2021fooling` |
| Bibliographic data only | `contet2025enumeration`, `ho2022aeneas`, `hurault2023certified`, `ignatiev2019abduction`, `mothilal2020dice`, `ribeiro2018anchors` |

The text about the two Coq papers (`hurault2023certified`, `contet2025enumeration`) rests on the notes of the research
agent, because their sites refused our requests. Read both before a paper cites them. Read each work of the second row
in full before a paper makes a detailed claim about it.

## What "not found" means

"Not found" is the result of a search and not a proof that no such work exists. The searches used a general web search
and the search of arXiv, for these topics:

- the complexity of a smallest abductive explanation for several classes;
- counterfactuals and recourse for EBMs, with bags, retraining or integer programs;
- explainers with a proof in Lean, Rocq, Coq or Isabelle, with floating-point numbers;
- LLMs that explain a tabular model, with or without computed facts.

The searches did not use a citation index such as Semantic Scholar or DBLP. Before a submission, follow the works that
cite the closest sources of each review, and search again, because several of these sources are from 2026.
