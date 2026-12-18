### Added

- `PairGraph` holds the graph of a pair term (`"a & b"`): a table of scores with the bins of one feature on the rows and the bins of the other on the columns. `PairGraph.from_ebm` reads it from a fitted EBM, `simplify` merges neighbouring rows and columns of a continuous feature, and `to_text` and `from_text` write and read its text.
- `PairTextOptions` sets the text of a pair term. Its default token budget is 16000 tokens, because a table has many cells: with it, a pair term of two continuous features with 62 bins each fits in about 35 by 35 bins.
- `pair_graph_png`, `pair_graph_svg` and `pair_graph_figure` draw the graph of a pair term as a heat map for the vision mode, with one panel for each class of a multiclass classifier and one color scale centred at 0. `PairImageOptions` sets the labels. They need the extra `vision`.

### Changed

- `EBMGraph.to_text` takes about 0.3 ms more for each graph, because it shares the token budget loop of the pair terms. The run-time type check of beartype wraps a helper function that each call defines, and that wrapper takes about half of the time of the call. A graph with few bins shows the largest change: for 10 features with 32 bins, the graph text of the model takes 5.3 ms, not 2.2 ms (+145 %). A model with 500 features takes 299 ms, not 133 ms. A graph with many bins changes by 9 to 21 %. `describe_ebm` takes 1 to 15 % more, and an LLM request takes much longer than this, so a description shows no change that a user sees.
