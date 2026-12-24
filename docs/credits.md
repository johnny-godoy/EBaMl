---
title: Credits and references
description: "The projects that EBaMl builds on or compares itself with: InterpretML, TalkToEBM, TalkToModel, GAM Changer and GAM Coach, with authors, papers and code."
---

# Credits and references

EBaMl builds on the work of other projects. This page names each project, its authors and its paper. [Why not another
tool?](why-not.md) compares EBaMl with them. Each project is the work of its authors. EBaMl reuses their ideas, and it
includes their code only where [NOTICE](https://github.com/johnny-godoy/EBaMl/blob/main/NOTICE) says so. Please cite
the paper of a project when your work uses it.

| Project | Authors | Paper | Code |
| --- | --- | --- | --- |
| InterpretML | Nori, Jenkins, Koch and Caruana | [arXiv:1909.09223](https://arxiv.org/abs/1909.09223), 2019 | [interpretml/interpret](https://github.com/interpretml/interpret) |
| TalkToEBM | Lengerich, Bordt, Nori, Nunnally, Aphinyanaphongs, Kellis and Caruana | [arXiv:2308.01157](https://arxiv.org/abs/2308.01157), 2023 | [interpretml/TalkToEBM](https://github.com/interpretml/TalkToEBM) |
| TalkToModel | Slack, Krishna, Lakkaraju and Singh | [arXiv:2207.04154](https://arxiv.org/abs/2207.04154), Nature Machine Intelligence, 2023 | [dylan-slack/TalkToModel](https://github.com/dylan-slack/TalkToModel) |
| GAM Changer | Wang, Kale, Nori, Stella, Nunnally, Chau, Vorvoreanu, Wortman Vaughan and Caruana | [arXiv:2112.03245](https://arxiv.org/abs/2112.03245), 2021, and [arXiv:2206.15465](https://arxiv.org/abs/2206.15465), KDD 2022 | [interpretml/gam-changer](https://github.com/interpretml/gam-changer) |
| GAM Coach | Wang, Wortman Vaughan, Caruana and Chau | [arXiv:2302.14165](https://arxiv.org/abs/2302.14165), CHI 2023 | [poloclub/gam-coach](https://github.com/poloclub/gam-coach) |

The [comparison benchmark](benchmark-comparison.md) also runs these projects:

| Project | Authors | Paper | Code |
| --- | --- | --- | --- |
| DiCE | Mothilal, Sharma and Tan | [arXiv:1905.07697](https://arxiv.org/abs/1905.07697), FAT* 2020 | [interpretml/DiCE](https://github.com/interpretml/DiCE) |
| SHAP | Lundberg and Lee | [arXiv:1705.07874](https://arxiv.org/abs/1705.07874), NeurIPS 2017 | [shap/shap](https://github.com/shap/shap) |
| LIME | Ribeiro, Singh and Guestrin | [arXiv:1602.04938](https://arxiv.org/abs/1602.04938), KDD 2016 | [marcotcr/lime](https://github.com/marcotcr/lime) |
| Anchors | Ribeiro, Singh and Guestrin | [AAAI 2018](https://ojs.aaai.org/index.php/AAAI/article/view/11491) | [marcotcr/anchor](https://github.com/marcotcr/anchor) |

## What EBaMl takes from each project

- **InterpretML.** EBaMl reads the EBM that `interpret` fits, so it needs the package.
- **TalkToEBM.** The idea that an LLM can read the graph text of an EBM. EBaMl also runs the accuracy tasks of the
  paper: see [Benchmark](benchmark.md).
- **TalkToModel.** The idea of a conversation about a model. `ebaml-chat` gives such a conversation about an EBM.
- **GAM Changer.** The idea of an edit of single bins and ranges of a graph. `save_gamchanger` writes a model that GAM
  Changer reads.
- **GAM Coach.** The idea of recourse as an integer program, with limits that the person sets.

## References

- Nori, H., Jenkins, S., Koch, P. and Caruana, R. (2019). InterpretML: A Unified Framework for Machine Learning
  Interpretability. [arXiv:1909.09223](https://arxiv.org/abs/1909.09223).
- Lengerich, B. J., Bordt, S., Nori, H., Nunnally, M. E., Aphinyanaphongs, Y., Kellis, M. and Caruana, R. (2023). LLMs
  Understand Glass-Box Models, Discover Surprises, and Suggest Repairs.
  [arXiv:2308.01157](https://arxiv.org/abs/2308.01157).
- Slack, D., Krishna, S., Lakkaraju, H. and Singh, S. (2023). Explaining machine learning models with interactive natural
  language conversations using TalkToModel. Nature Machine Intelligence.
  [arXiv:2207.04154](https://arxiv.org/abs/2207.04154).
- Wang, Z. J., Kale, A., Nori, H., Stella, P., Nunnally, M., Chau, D. H., Vorvoreanu, M., Wortman Vaughan, J. and
  Caruana, R. (2021). GAM Changer: Editing Generalized Additive Models with Interactive Visualization.
  [arXiv:2112.03245](https://arxiv.org/abs/2112.03245). The extended version is "Interpretability, Then What?
  Editing Machine Learning Models to Reflect Human Knowledge and Values", KDD 2022,
  [arXiv:2206.15465](https://arxiv.org/abs/2206.15465).
- Wang, Z. J., Wortman Vaughan, J., Caruana, R. and Chau, D. H. (2023). GAM Coach: Towards Interactive and
  User-centered Algorithmic Recourse. CHI 2023. [arXiv:2302.14165](https://arxiv.org/abs/2302.14165).
