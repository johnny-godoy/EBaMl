### Added

- `PairGraph` holds the graph of a pair term (`"a & b"`): a table of scores with the bins of one feature on the rows and the bins of the other on the columns. `PairGraph.from_ebm` reads it from a fitted EBM, `simplify` merges neighbouring rows and columns of a continuous feature, and `to_text` and `from_text` write and read its text.
- `PairTextOptions` sets the text of a pair term. Its default token budget is 16000 tokens, because a table has many cells: with it, a pair term of two continuous features with 62 bins each fits in about 35 by 35 bins.
