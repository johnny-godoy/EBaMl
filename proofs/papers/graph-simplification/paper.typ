// Paper: the greedy merge of neighbouring bins, at the real numbers and in the floating-point code that runs.
// Compile from proofs/ with: typst compile --root papers papers/graph-simplification/paper.typ

#import "/style.typ": *
#show: paper.with(title: "The Merge of Neighbouring Bins in Floating Point")

// ---- Title ----------------------------------------------------------------------------------------------------

#align(center)[
  #text(size: 17pt, weight: "bold")[The Merge of Neighbouring Bins in Floating Point]
  #v(0.4em)
  #text(size: 11pt)[A proof checked in Lean 4]
]

#v(1em)

*Summary.* `EBMGraph.simplify` makes a graph shorter before an LLM reads it. It merges neighbouring bins greedily:
the first bin opens a group, and each next bin joins the open group if its scores are close to the scores of the first
bin of the group. The merge runs as kernel K1, a Rust function that Python calls. Aeneas @aeneas translates the Rust
function to Lean 4 @lean4. This paper proves which lists of groups the merge makes, for every closeness test. It then
proves how the floating-point test of the code relates to the test on the real numbers: the floating-point test accepts
each pair of bins that is close, and a pair that it accepts is close up to half a unit in the last place. Last, it
proves that the translation of the Rust function computes this merge. A Lean 4 library checks every statement, and the
appendix tells the reader how to repeat the check.

= Claims and scope <sec-claims>

The proof covers the Rust function `group_starts` of `rust/kernels`, which is the code that runs, through its Aeneas
translation `ebaml_kernels.group_starts`, and the Lean function `groupStarts` that the translation refines. A graph has
$n$ bins, and each bin has a row of $w$ scores, one for each class.

*Claim 1 (structure).* For every closeness test, the merge returns the one list of starts that has these properties:
the starts increase, the first bin is a start, and a later bin is a start exactly when it is not close to the first
bin of the open group.

*Claim 2 (no split of close bins).* If the scores are finite, a bin that opens a group differs from the first bin of
the group before it by more than the threshold in at least one column, in exact arithmetic on the scores.

*Claim 3 (no merge of far bins).* If the scores are finite, a bin that joins a group differs from the first bin of the
group in each column by at most the threshold plus half a unit in the last place of the difference.

*Claim 4 (the Rust code).* If the slice that Python passes holds $n w$ scores, the translation of the Rust function does
not fail, and it returns the list of the merge with the `Float` test on the rows of the slice. Row $i$ holds the scores
at the positions $i w$ to $i w + w - 1$.

Claims 2 and 3 also need differences below the overflow threshold of binary64, about $1.8 dot 10^308$. @sec-limits
lists what the proof does not cover.

= Model <sec-model>

This section fixes the model and the glossary. The glossary gives one term to each concept, and the text uses this
term everywhere.

*Glossary.*
#table(
  columns: (auto, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Term*], [*Meaning*],
  [row], [The scores of one bin, one for each column. A graph with one score per bin has one column.],
  [test], [A function $c$ that says if a row is close to another row.],
  [start], [The index of the first bin of a group.],
  [anchor], [The last start before a bin: the first bin of the group that is open when the merge reaches the bin.],
  [value], [The real number $v(a)$ of a finite floating-point number $a$. A NaN or an infinity has no value.],
  [rounding], [The map $"rd"$ from a real number to the nearest binary64 number, with ties to even @ieee754.],
  [ulp], [The unit in the last place $q(x)$ of the binary64 numbers near $x$: the gap between two neighbours.],
)

#definition("greedy merge", [
  Let $c$ be a test and $r_0, ..., r_(n-1)$ be rows. If $n = 0$, the merge returns the empty list. Else it returns
  $0$ followed by the result of a scan of $r_1, ..., r_(n-1)$ with the anchor row $r_0$. At bin $i$, the scan keeps the
  anchor row if $c(a, r_i)$ holds; else it adds $i$ to the list, and $r_i$ becomes the anchor row.
], lean: ("kernels/EBaMlKernels/GroupStarts.lean", "startsAfter", "groupStarts"))

#definition("anchor", [
  For a list $S$ of indices, $a$ is an anchor of $i$ in $S$ if $a in S$, $a < i$ and $s <= a$ for each $s in S$ with
  $s < i$.
], lean: ("EBaMlProofs/GraphSimplification/Greedy.lean", "Greedy.IsAnchor"))

#definition("greedy conditions", [
  A list $S$ satisfies the greedy conditions for $c$ and $r_0, ..., r_(n-1)$ if: (i) $S$ increases strictly;
  (ii) each $s in S$ has $s < n$; (iii) $0 in S$ if $n > 0$; (iv) for all $i < n$ and each anchor $a$ of $i$ in $S$,
  $i in S$ if and only if $c(r_a, r_i)$ is false.
], lean: ("EBaMlProofs/GraphSimplification/Greedy.lean", "Greedy.IsGreedy"))

#definition("closeness test", [
  For a number type with subtraction and order, and a threshold $t$, the row $r$ is close to the anchor row $a$ if
  $a_k - r_k <= t$ and $r_k - a_k <= t$ for each column $k$ of both rows. The code computes the two subtractions and the
  two comparisons of each column in this order. The test at $RR$ is the closeness of this paper. The test at `Float` is
  the code that runs: each subtraction is rounded, so it computes $"rd"(v(a_k) - v(r_k))$.
], lean: ("kernels/EBaMlKernels/GroupStarts.lean", "rowsClose"))

#definition("values", [
  The value $v(a)$ of a finite `Float` is the real number that its bits encode. A finite number has a value; a NaN and an
  infinity have none. $"rd"(x)$ rounds $x$ to the nearest number of the form $m dot 2^e$ with $|m| < 2^53$ and
  $e >= -1074$, with ties to even, and $q(x) = 2^(max(-1022, floor(log_2 |x|)) - 52)$.
], lean: ("vendor/lean-ieee754/FP/Native/Bridge.lean", "FP.Native.floatValue", "FP.IEEE.Format.roundFinite", "FP.IEEE.Format.quantum"))

*Correspondence of symbols to the code.* The table names the function that computes each symbol.

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Symbol*], [*Computed by*], [*Function*],
  [$r_0, ..., r_(n-1)$], [`scores.reshape(len(self.x_vals), -1)`], [`EBMGraph.simplify`],
  [$t$], [`float(np.max(scores) - np.min(scores)) * min_variation_per_cent`], [`EBMGraph.simplify`],
  [flat array], [`np.asarray(score_rows, dtype=np.float64)`, then `array.as_standard_layout()`], [`kernels.group_starts`, `group_starts` in `rust/binding`],
  [rows of the flat array], [`row scores width bin` for each `bin < bin_count`], [`Kernels.GroupStarts.rowsFrom`],
  [merge with the `Float` test], [the loops of `rows_close` and `group_starts`], [`group_starts` in `rust/kernels`],
  [starts], [the `Vec<usize>` that `group_starts` returns], [`group_starts` in `bin_groups.py`],
)

= The abstract result <sec-abstract>

This section knows nothing about numbers. The test $c$ is any function of two rows.

#lemma("an anchor exists", [
  If $0 in S$ and $0 < i$, then $i$ has an anchor in $S$.
], lean: ("EBaMlProofs/GraphSimplification/Greedy.lean", "Greedy.exists_anchor"))

#proof[
  #qed[the largest element of the finite set ${s in S : s < i}$, which holds $0$]
]

#lemma("the anchor of the next bin", [
  Let $a in P$ with $a < k$ and $s <= a$ for each $s in P$, and let each element of $L$ be at least $k$. Then each anchor
  of $k$ in the concatenation $P L$ is $a$.
], lean: ("EBaMlProofs/GraphSimplification/Greedy.lean", "Greedy.anchor_eq"))

#proof[
  #step(1, "1", [Let $b$ be an anchor of $k$. Then $b < k$, so $b in.not L$ and $b in P$. Thus $b <= a$.])
  #step(1, "2", [$a in P L$ and $a < k$, so $a <= b$ by the definition of an anchor.])
  #step(1, "3", qed[$chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$])
]

#lemma("invariant of the scan", [
  Let the scan start at bin $k$ with the anchor row $r_a$, where $a < k$, after the earlier starts $P$, with $a in P$ and
  $s <= a$ for each $s in P$. Let $L$ be the list that the scan adds. Then each element of $L$ is in $[k, n)$, $L$
  increases strictly, and for each $i$ with $k <= i < n$ and each anchor $b$ of $i$ in $P L$, $i in L$ if and only if
  $c(r_b, r_i)$ is false.
], lean: ("EBaMlProofs/GraphSimplification/Greedy.lean", "Greedy.startsAfter_spec"))

#proof[
  #step(1, "1", [The proof is by induction on the rows that remain. If no row remains, then $k = n$, $L$ is empty and no
    $i$ exists.])
  #step(1, "2", [Assume that $c(r_a, r_k)$ holds. Then $L$ is the list of the scan from $k + 1$ with the same anchor
    and the same $P$. The induction hypothesis gives the claim for $i > k$. For $i = k$: $k in.not L$, the anchor of
    $k$ is $a$ by Lemma 2, and $c(r_a, r_k)$ is true.])
  #step(1, "3", [Assume that $c(r_a, r_k)$ is false. Then $L = k L'$, where $L'$ is the list of the scan from $k + 1$
    with the anchor $k$ and the earlier starts $P k$. The induction hypothesis gives the claim for $i > k$, because
    $P L = (P k) L'$. For $i = k$: $k in L$, the anchor of $k$ is $a$ by Lemma 2, and $c(r_a, r_k)$ is false.])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$])
]

#theorem("the merge meets the conditions", [
  For every test $c$ and all rows, the list of the greedy merge satisfies the greedy conditions.
], lean: ("EBaMlProofs/GraphSimplification/Greedy.lean", "Greedy.groupStarts_isGreedy"))

#proof[
  #step(1, "1", [If $n = 0$, the list is empty and the conditions hold.])
  #step(1, "2", [Else the list is $0 L$, where $L$ is the scan from $1$ with the anchor $0$ and $P = (0)$. Lemma 3
    gives (i), (ii) and (iv) for the bins $i >= 1$. A bin with an anchor has $i > 0$.])
  #step(1, "3", qed[$chevron.l 1 chevron.r 1$ and $chevron.l 1 chevron.r 2$])
]

#theorem("the conditions fix the list", [
  If two lists satisfy the greedy conditions for the same test and the same rows, they are equal. So the list of the
  merge is the one list that satisfies them.
], lean: ("EBaMlProofs/GraphSimplification/Greedy.lean", "Greedy.isGreedy_unique", "Greedy.isGreedy_iff"))

#proof[
  #step(1, "1", [Let $S$ and $S'$ satisfy the conditions. By strong induction on $i$, $i in S$ if and only if
    $i in S'$.])
  #step(2, "1", [If $i >= n$, then $i in.not S$ and $i in.not S'$ by (ii). If $i = 0 < n$, both hold $i$ by (iii).])
  #step(2, "2", [If $0 < i < n$, let $a$ be an anchor of $i$ in $S$ (Lemma 1). The elements below $i$ of $S$ and $S'$
    agree by the induction hypothesis, so $a$ is an anchor of $i$ in $S'$ too. Condition (iv) for $S$ and $S'$ gives
    the same answer.])
  #step(1, "2", qed[$chevron.l 1 chevron.r 1$, because two strictly increasing lists with the same elements are equal])
]

Theorems 1 and 2 hold for every test, so they hold for the `Float` test as it is. This proves Claim 1.

= The order and the subtraction of Float <sec-float>

Core Lean defines `Float` through a logical model: an unpacked number with a sign, a mantissa $m$ and an exponent $e$,
of the value $plus.minus m dot 2^e$. The comparison of the model is lexicographic: the sign, then the exponent, then
the mantissa. A canonical number has $m < 2^53$, $e >= -1074$, and $m >= 2^52$ unless $e = -1074$. The library
lean-ieee754 @leanieee754 proves that the unpacked form of each finite `Float` is canonical, and it proves the bridge
theorem below. This paper uses a vendored copy of 17 of its files.

#theorem("subtraction (lean-ieee754)", [
  If $v(a) = x$, $v(b) = y$ and $|x - y|$ is less than the overflow threshold, then $v(a - b) = "rd"(x - y)$.
], lean: ("vendor/lean-ieee754/FP/Native/Subtraction.lean", "FP.Native.float_sub_equiv"))

#lemma("exponent order", [
  For two canonical finite numbers with $e_1 < e_2$, $m_1 2^(e_1) < m_2 2^(e_2)$.
], lean: ("EBaMlProofs/GraphSimplification/FloatOrder.lean", "FloatOrder.size_lt_of_exponent_lt"))

#proof[
  #step(1, "1", [$e_2 > e_1 >= -1074$, so $e_2 != -1074$ and $m_2 >= 2^52$.])
  #step(1, "2", qed[$m_1 2^(e_1) < 2^53 dot 2^(e_1) = 2^52 dot 2^(e_1 + 1) <= 2^52 dot 2^(e_2) <= m_2 2^(e_2)$])
]

#theorem("order", [
  If $v(a) = x$ and $v(b) = y$, then the test $a <= b$ of `Float` is true if and only if $x <= y$.
], lean: ("EBaMlProofs/GraphSimplification/FloatOrder.lean", "FloatOrder.lexicographic_isLE_iff", "FloatOrder.unpacked_le_iff", "FloatOrder.float_le_iff"))

#proof[
  #step(1, "1", [Two positive numbers: if $e_1 != e_2$, Lemma 4 orders them as the exponents do. If $e_1 = e_2$, the
    comparison of the mantissas orders them.])
  #step(1, "2", [Two negative numbers: the model swaps the result of $chevron.l 1 chevron.r 1$, and negation reverses the
    order of the values.])
  #step(1, "3", [A zero, or two numbers of different signs: the model compares the signs, which order the values.])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$, with the canonical form of each finite
    `Float`])
]

#lemma("representable values", [
  The value of a finite `Float` is a binary64 number: $"rd"$ maps it to itself.
], lean: ("EBaMlProofs/GraphSimplification/FloatOrder.lean", "FloatOrder.representable_of_floatValue"))

#proof[
  #qed[the decoding of the bits, whose mantissa and exponent are within the limits of binary64]
]

= The application <sec-application>

In this section the rows of floating-point scores $a$ and $r$ have the values $x$ and $y$, the threshold $t$ has the
value $tau$, and the differences of the values are below the overflow threshold.

#theorem("closeness at R", [
  At $RR$, the row $y$ is close to the anchor row $x$ with the threshold $tau$ if and only if $|x_k - y_k| <= tau$ for
  each column $k$ of both rows.
], lean: ("EBaMlProofs/GraphSimplification/Model.lean", "Model.rowsClose_real_iff", "Model.rowsClose_real_iff_columns"))

#proof[
  #qed[$x_k - y_k <= tau$ and $y_k - x_k <= tau$ if and only if $|x_k - y_k| <= tau$]
]

#lemma("rounding below a number", [
  If $z$ is a binary64 number and $x <= z$, then $"rd"(x) <= z$.
], lean: ("EBaMlProofs/GraphSimplification/Model.lean", "Model.roundFinite_le_of_le"))

#proof[
  #qed[the definition of nearest rounding: if $"rd"(x) > z >= x$, then $z$ is nearer to $x$ than $"rd"(x)$]
]

#theorem("one column", [
  (a) If $|x_k - y_k| <= tau$, then the `Float` test accepts column $k$.
  (b) If the `Float` test accepts column $k$, then $|x_k - y_k| <= tau + q(x_k - y_k) \/ 2$.
], lean: ("EBaMlProofs/GraphSimplification/Model.lean", "Model.column_float_of_real", "Model.column_bound_of_float"))

#proof[
  #step(1, "1", [The test compares $v(a_k - r_k) = "rd"(x_k - y_k)$ and $v(r_k - a_k) = "rd"(y_k - x_k)$ with $tau$, by
    Theorem 3, and it computes the comparisons exactly, by Theorem 4.])
  #step(1, "2", [(a) holds. $x_k - y_k <= tau$ and $y_k - x_k <= tau$, and $tau$ is a binary64 number by Lemma 5, so
    Lemma 6 gives $"rd"(x_k - y_k) <= tau$ and $"rd"(y_k - x_k) <= tau$.])
  #step(1, "3", [(b) holds. The rounding error is at most $q(x) \/ 2$ (lean-ieee754, `roundFinite_abs_error`), and
    $q(y_k - x_k) = q(x_k - y_k)$. So $x_k - y_k <= tau + q(x_k - y_k) \/ 2$, and the same for $y_k - x_k$.])
  #step(1, "4", qed[$chevron.l 1 chevron.r 2$ and $chevron.l 1 chevron.r 3$])
]

#theorem("rows", [
  (a) If $y$ is close to $x$ at $RR$ with the threshold $tau$, then the `Float` test accepts $r$ with the anchor row $a$.
  (b) If the `Float` test accepts $r$ with the anchor row $a$, then $|x_k - y_k| <= tau + q(x_k - y_k) \/ 2$ for each
  column $k$.
], lean: ("EBaMlProofs/GraphSimplification/Model.lean", "Model.rowsClose_float_of_real", "Model.rowsClose_float_bound"))

#proof[
  #qed[Theorem 6, by induction on the columns]
]

#theorem("groups", [
  Let the `Float` merge of the rows of finite scores return the list $S$. Then $S$ satisfies the greedy conditions for
  the `Float` test. For each bin $i$ and each anchor $a$ of $i$ in $S$: (a) if $i in.not S$, then
  $|x_(a,k) - x_(i,k)| <= tau + q(x_(a,k) - x_(i,k)) \/ 2$ for each column $k$; (b) if $i in S$, then row $i$ is not
  close to row $a$ at $RR$, so $|x_(a,k) - x_(i,k)| > tau$ for some column $k$.
], lean: ("EBaMlProofs/GraphSimplification/Model.lean", "Model.float_groups"))

#proof[
  #step(1, "1", [$S$ satisfies the conditions by Theorem 1.])
  #step(1, "2", [(a) holds. If $i in.not S$, condition (iv) says that the `Float` test accepts row $i$ with the anchor
    row $a$. Theorem 7 (b) gives the bound.])
  #step(1, "3", [(b) holds. If $i in S$, condition (iv) says that the `Float` test rejects row $i$. If row $i$ were close
    at $RR$, Theorem 7 (a) would make the test accept it.])
  #step(1, "4", qed[$chevron.l 1 chevron.r 1$ to $chevron.l 1 chevron.r 3$, with Theorem 5 for the column])
]

The Rust function `group_starts` reads a slice of `f64` scores and returns a `Vec<usize>`. Aeneas translates it to a
Lean function in the monad `Result`, in which each overflow of a `usize`, each index out of bounds and each failed
`Vec.push` is a failure. The translation maps `f64` to `Float`, so each subtraction and each comparison of the Rust code
is the `Float` operation of the model. A triple $f space {x => P(x)}$ says that $f$ does not fail and that its value
$x$ satisfies $P$.

#theorem("the Rust code", [
  Let the slice $s$ hold at least $n w$ scores, and let $r_i$ be the list of the scores of $s$ at the positions $i w$ to
  $i w + w - 1$. Then the translation of `group_starts` $(s, n, w, t)$ does not fail, and its value, read as a list of
  natural numbers, is `groupStarts (rowsClose t)` $(r_0, ..., r_(n-1))$.
], lean: ("EBaMlProofs/Kernels/GroupStarts.lean", "Kernels.GroupStarts.group_starts_spec"))

#proof[
  #step(1, "1", [The inner loop of `rows_close`, from column $k$ on, returns the conjunction of the column tests of the
    columns $k$ to $w - 1$, and it does not fail. The proof is by induction on $w - k$. Each index is below
    $(i + 1) w <= n w$, so it is in bounds, and no sum overflows, because the length of a slice is at most the largest
    `usize`. (`rows_close_loop_spec`)])
  #step(1, "2", [`rows_close` returns `rowsClose t` of the two rows: the zip of the two rows is the list of the column
    pairs. (`rows_close_spec`)])
  #step(1, "3", [The outer loop, from bin $b$ on with anchor $a < b$, appends `startsAfter` of the anchor row and of the
    rows $r_b, ..., r_(n-1)$ to the starts found so far, and it does not fail. The proof is by induction on $n - b$.
    The invariant $|"starts"| <= a + 1$ keeps each `Vec.push` below the largest `usize`.
    (`group_starts_loop_spec`)])
  #step(1, "4", qed[$chevron.l 1 chevron.r 3$ with $a = 0$ and $b = 1$, and Definition 1 for the first start])
]

#corollary("the groups of the Rust code", [
  Under the hypotheses of Theorem 8, the value of the translation of `group_starts` satisfies the conclusions (a) and
  (b) of Theorem 8, and the greedy conditions for the `Float` test.
], lean: ("EBaMlProofs/Kernels/GroupStarts.lean", "Kernels.GroupStarts.rust_float_groups"))

#proof[
  #qed[Theorem 9, which makes the value equal to the list of Theorem 8]
]

Claims 2 and 3 of @sec-claims are Theorem 8 (b) and (a), and Corollary 1 states them for the Rust code. Claim 4 is
Theorem 9.

= Limits <sec-limits>

The proof does not cover the following points.

- *The threshold.* `EBMGraph.simplify` computes $t$ in Python with rounding. The theorems are about the threshold that
  the kernel receives, not about the exact product $(max - min) dot p$.
- *NaN and infinity.* The theorems assume finite scores. A unit test checks that a NaN in any column opens a group. No
  theorem covers it.
- *Overflow.* Claims 2 and 3 assume that each difference of two scores of one column is below the overflow threshold.
  A score of a fitted EBM is far smaller.
- *The size of the ulp.* $q(x) \/ 2 <= 2^(-53) |x|$ when $|x| >= 2^(-1022)$, and $q(x) \/ 2 = 2^(-1075)$ below. The
  proof states the bound with $q$, and does not prove this relative form.
- *The translation.* Theorem 9 is about the Lean translation of the Rust code. The proof trusts that Charon and Aeneas
  @aeneas translate the Rust code faithfully. The authors of Aeneas argue the soundness of its core, but the tool
  itself has no machine-checked proof. The model of `f64` comes from a fork of Aeneas that is not merged upstream. Its Lean
  library is vendored in `proofs/vendor/aeneas`.
- *The compiled code.* The proofs are about the logical model of `Float` in core Lean. The compiled Rust code uses the
  `f64` operations of the platform. The proof trusts that they follow IEEE 754 with rounding to nearest, that rustc and
  LLVM do not contract or reorder them (Rust does neither without an explicit `mul_add`), and that the binding
  `rust/binding`, PyO3 and the crate `numpy` pass the scores of the array without change.
- *The bridge.* Theorem 3 comes from lean-ieee754 @leanieee754, a library of one author that no journal has reviewed.
  Lean checks its proofs, and `Axioms.lean` checks that they use only the standard axioms. The copy has one local
  change, which `proofs/vendor/lean-ieee754/README.md` describes. The vendored directory also holds one file of EBaMl,
  `FP/Native/Division.lean`, with the division theorems `float_div_equiv` and `float_div_tiny`. They hold for every
  finite quotient below the overflow threshold, also below the smallest subnormal number. This paper does not use
  them.

= Computer check <sec-computer>

The Lean 4 library in `proofs/` states each definition, lemma and theorem of @sec-model to @sec-application, and
proves it with the Mathlib library @mathlib2020. The file `kernels/EBaMlKernels/GroupStarts.lean` holds the Lean
kernel. The file `EBaMlProofs/GraphSimplification/Greedy.lean` holds the abstract part, `FloatOrder.lean` holds the
order of `Float`, and `Model.lean` holds the application. The script `translate.sh` writes
`EBaMlProofs/Kernels/Rust.lean`, the translation of `rust/kernels`, and `EBaMlProofs/Kernels/GroupStarts.lean` holds
Theorem 9 and Corollary 1. The files `Axioms.lean` of both directories print the axioms of the main theorems. The proof
has no `sorry`, no `admit` and no new `axiom`.

A continuous integration job runs `lake build` when the Lean files, the kernels, the vendored files or the pins change.
A second job translates `rust/kernels` again and fails if the result differs from `Rust.lean`.
A reader can also run the check by hand. @sec-appendix gives the exact commands, the versions, the expected output and
a table from each statement to its Lean name.

= References <sec-references>

#bibliography("references.yml", title: none, style: "ieee")

#pagebreak()

#set heading(numbering: "A.1")
#counter(heading).update(0)

= Appendix: how to repeat the check <sec-appendix>

*Versions.*
#table(
  columns: (auto, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Item*], [*Value*],
  [Repository], [`https://github.com/johnny-godoy/EBaMl`],
  [Lean sources checked at commit], [`a9c2c33812d0e9984ad15993362347333109ca96`],
  [Lean], [`leanprover/lean4:v4.35.0` (commit `eb6cafb7290e`)],
  [Mathlib], [tag `v4.35.0` (commit `56a005855ea17e0b0958f73ec801ae140b0a1679`)],
  [lean-ieee754], [commit `529ed78d9b8cda5592e3cad3849ecfff52c7ece3`, 17 files vendored],
  [Aeneas], [fork `michaeljancsy/aeneas`, commit `5433b0974205f917f8393ea8c03d9683d9e464e3`, Lean library vendored],
  [Charon], [commit `de8736f7c995ac54dc490345cef9ea5143c06c62`, with Rust `nightly-2026-09-17`],
  [Typst], [`0.15.0`],
)

The files in `proofs/EBaMlProofs/GraphSimplification/`, `proofs/EBaMlProofs/Kernels/`, `proofs/kernels/`,
`proofs/vendor/`, `rust/`, `proofs/lakefile.toml`, `proofs/lean-toolchain` and `proofs/lake-manifest.json` are the same
at the commit above and at the commit of this paper. The functions of @sec-model are in
`src/ebaml/graphs/ebm_graph.py`, `src/ebaml/graphs/bin_groups.py`, `src/ebaml/core/kernels.py`,
`rust/binding/src/lib.rs` and `rust/kernels/src/lib.rs`. Read the paper together with the version of these files at the
commit of this paper.

*Commands from a clean clone.*

```sh
# install elan, then restart the shell
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
git clone https://github.com/johnny-godoy/EBaMl && cd EBaMl
git checkout a9c2c33812d0e9984ad15993362347333109ca96
cd proofs
lake exe cache get        # download the compiled Mathlib
lake build                # check every proof
typst compile --root papers papers/graph-simplification/paper.typ
```

The last command needs the commit of this paper, because the commit above has no paper. To check the translation too,
build Charon and Aeneas at the commits of the table, and run `CHARON=<charon> AENEAS=<aeneas> proofs/translate.sh`
from the root of the clone. `git diff` then shows no change. If `lake exe cache get`
cannot reach its server, `lake build` compiles the imported part of Mathlib from source. This takes tens of minutes,
and the result is the same.

*Expected output of `lake build`.* The build ends with `Build completed successfully` and no line that starts
with `error`. The files `EBaMlProofs/GraphSimplification/Axioms.lean` and `EBaMlProofs/Kernels/Axioms.lean` print one
line for each of these theorems, in this order, and each line ends with
`depends on axioms: [propext, Classical.choice, Quot.sound]`:

```text
FP.Native.float_sub_equiv
EBaMlProofs.GraphSimplification.Greedy.groupStarts_isGreedy
EBaMlProofs.GraphSimplification.Greedy.isGreedy_unique
EBaMlProofs.GraphSimplification.Greedy.isGreedy_iff
EBaMlProofs.GraphSimplification.FloatOrder.float_le_iff
EBaMlProofs.GraphSimplification.FloatOrder.representable_of_floatValue
EBaMlProofs.GraphSimplification.Model.rowsClose_real_iff
EBaMlProofs.GraphSimplification.Model.rowsClose_real_iff_columns
EBaMlProofs.GraphSimplification.Model.rowsClose_float_of_real
EBaMlProofs.GraphSimplification.Model.rowsClose_float_bound
EBaMlProofs.GraphSimplification.Model.float_groups
FP.Native.float_div_equiv
FP.Native.float_div_tiny
EBaMlProofs.GraphSimplification.FloatOrder.div_value
EBaMlProofs.Kernels.GroupStarts.group_starts_spec
EBaMlProofs.Kernels.GroupStarts.rust_float_groups
```

The build may print warnings that Mathlib modules are "designed for use with the module system", and warnings of
deprecated names in the vendored files. These warnings are expected, and they do not affect the result. The line
breaks of long lines may differ. The word `sorryAx` must not appear. To search for it, run
`lake build 2>&1 | grep -c sorry`. The expected result is `0`.

The last command writes `papers/graph-simplification/paper.pdf` and prints nothing.

#par(justify: false)[*Statements and Lean names.* The directory is `proofs/EBaMlProofs/GraphSimplification/`, except
for the Lean kernel in `proofs/kernels/`, the bridge in `proofs/vendor/lean-ieee754/` and the Rust code in
`proofs/EBaMlProofs/Kernels/`. In the table, the prefixes `Greedy.`, `FloatOrder.` and `Model.` stand for the
namespaces of the same name under `EBaMlProofs.GraphSimplification`, and `Kernels.` stands for `EBaMlProofs.Kernels`.]

#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Statement*], [*Lean name*], [*File*],
  [Definition 1 (greedy merge)], [`EBaMlKernels.GroupStarts.startsAfter`, `EBaMlKernels.GroupStarts.groupStarts`], [`GroupStarts.lean`],
  [Definition 2 (anchor)], [`Greedy.IsAnchor`], [`Greedy.lean`],
  [Definition 3 (greedy conditions)], [`Greedy.IsGreedy`], [`Greedy.lean`],
  [Definition 4 (closeness test)], [`EBaMlKernels.GroupStarts.rowsClose`], [`GroupStarts.lean`],
  [Definition 5 (values)], [`FP.Native.floatValue`, `FP.IEEE.Format.roundFinite`, `FP.IEEE.Format.quantum`], [`Bridge.lean`, `Format.lean`],
  [Lemma 1 (an anchor exists)], [`Greedy.exists_anchor`], [`Greedy.lean`],
  [Lemma 2 (the anchor of the next bin)], [`Greedy.anchor_eq`], [`Greedy.lean`],
  [Lemma 3 (invariant of the scan)], [`Greedy.startsAfter_spec`], [`Greedy.lean`],
  [Theorem 1 (the merge meets the conditions)], [`Greedy.groupStarts_isGreedy`], [`Greedy.lean`],
  [Theorem 2 (the conditions fix the list)], [`Greedy.isGreedy_unique`, `Greedy.isGreedy_iff`], [`Greedy.lean`],
  [Theorem 3 (subtraction)], [`FP.Native.float_sub_equiv`], [`Subtraction.lean`],
  [Lemma 4 (exponent order)], [`FloatOrder.size_lt_of_exponent_lt`], [`FloatOrder.lean`],
  [Theorem 4 (order)], [`FloatOrder.lexicographic_isLE_iff`, `FloatOrder.unpacked_le_iff`, `FloatOrder.float_le_iff`], [`FloatOrder.lean`],
  [Lemma 5 (representable values)], [`FloatOrder.representable_of_floatValue`], [`FloatOrder.lean`],
  [Theorem 5 (closeness at R)], [`Model.rowsClose_real_iff`, `Model.rowsClose_real_iff_columns`], [`Model.lean`],
  [Lemma 6 (rounding below a number)], [`Model.roundFinite_le_of_le`], [`Model.lean`],
  [Theorem 6 (one column)], [`Model.column_float_of_real`, `Model.column_bound_of_float`], [`Model.lean`],
  [Theorem 7 (rows)], [`Model.rowsClose_float_of_real`, `Model.rowsClose_float_bound`], [`Model.lean`],
  [Theorem 8 (groups)], [`Model.float_groups`], [`Model.lean`],
  [Theorem 9 (the Rust code)], [`Kernels.GroupStarts.group_starts_spec`, with `rows_close_loop_spec`, `rows_close_spec` and `group_starts_loop_spec`], [`Kernels/GroupStarts.lean`],
  [Corollary 1 (the groups of the Rust code)], [`Kernels.GroupStarts.rust_float_groups`], [`Kernels/GroupStarts.lean`],
)
