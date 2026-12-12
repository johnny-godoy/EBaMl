---
title: Proof of the multiclass scores
description: What the Lean proof shows about the scores of a multiclass EBM and the text of its graphs.
---

# Proof of the multiclass scores

The graph of a multiclass classifier has one series of scores for each class. The text of the graph and the prompt
say that only the differences between the classes of a bin change the predicted probabilities. This page states what
a proof shows, and where to read it.

<p><a href="proofs/multiclass-scores.pdf">Read the paper (PDF)</a></p>

## What is proved

The proof covers a multiclass EBM: the score of each class is the intercept plus one score for each term, and softmax
turns the scores into probabilities. A term is a feature or an interaction.

- **Only the differences count.** Two score vectors give the same probabilities if and only if they differ by one
  constant for all the classes.
- **Same mean.** In every bin of every graph that `EBMGraph.from_ebm` reads, the scores have the same mean over all
  the classes of the model. The mean is zero when the normalization is `NONE`.
- **Same differences.** In every bin, the graph keeps the difference between the scores of two classes.
- **Same predictions.** A model with the scores of the graphs predicts the same probabilities as the EBM.

- **The centring in floating point.** The Rust functions `row_means` and `centre_rows` (kernel K13) compute the centred
  scores. A Lean proof shows that the code returns the scores minus the mean of their bin. It also shows that the
  difference of the scores of two classes in one bin changes only by the rounding of two subtractions, whatever the
  mean.

The claims about the mean, the differences and the predictions come from one result: if you lower the scores of all the classes of a bin by one number, the
predictions do not change. The centring and the normalization of `EBMGraph.from_ebm` both lower the scores in this way.

## What is not proved

- Floating point, except the centring of the scores. The other claims work over the real numbers. The mean of a
  centred bin is zero only up to a rounding error, and the proof gives no bound of that error. The softmax of the
  prediction is at the real numbers too.
- The standard deviations. The graph keeps the standard deviations of the EBM, and the claims say nothing about them.
- The prediction of `interpret`. The proof assumes that the EBM predicts the softmax of its scores. It does not check
  the code of `interpret`.
- The text. The LLM reads rounded scores. The proof is about the numbers before the rounding.

## How the proof is checked

A Lean 4 library checks each statement with the Mathlib library. The paper names the Lean theorem of each statement.
Its appendix gives the commands to repeat the check. A CI job repeats it when the Lean files change.

- [Lean files](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/EBaMlProofs/MulticlassScores)
- [Typst source of the paper](https://github.com/johnny-godoy/EBaMl/tree/main/proofs/papers/multiclass-scores)

<p><a href="proofs/multiclass-scores.pdf">Open the paper (PDF) in its own page</a></p>

<iframe
  src="proofs/multiclass-scores.pdf"
  title="The proof of the multiclass scores, as a PDF"
  loading="lazy"
  style="width: 100%; height: 80vh; border: 1px solid var(--md-default-fg-color--lightest, #ccc);"
></iframe>
