### Changed

- The centring of the scores of a multiclass graph (`EBMGraph.from_ebm`) runs in a compiled Rust kernel. A Lean proof shows that the difference of the scores of two classes in one bin changes only by the rounding of the two subtractions. A score that is not finite, or that is larger than 2^500 in size, raises `UnsupportedModelError`. For 8 classes or more, the last digit of a centred score can differ from the earlier result, because the kernel adds the scores from the first class to the last.
