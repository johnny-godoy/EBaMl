// Paper: the cell variables of the integer programs for a pair term.
// Compile from proofs/ with: typst compile --root papers papers/pair-programs/paper.typ

#import "/style.typ": *
#show: paper.with(title: "The Cell Variables of a Pair Term")

#align(center)[
  #text(size: 17pt, weight: "bold")[The Cell Variables of a Pair Term]
  #v(0.4em)
  #text(size: 11pt)[A proof checked in Lean 4]
]

#v(1em)

*Summary.* An Explainable Boosting Machine (EBM) @nori2019 with a pair term adds the score of one cell of a table to
its prediction. EBaMl finds the counterfactual and the sufficient reason of such a model with integer programs. A
program has one binary variable for each atom of each feature, and one binary variable for each cell of each pair
term. Linear equations tie the two kinds of variable. This paper proves that these equations make the cell variables
the indicator of the cell of the chosen atoms, so that a linear expression in the variables is the score of the
model. A Lean 4 file @lean4 checks every statement. The paper does not prove that a solver finds the optimum, and it
does not prove the search for a sufficient reason.

= Claims and scope <sec-claims>

*Claim 1 (one atom).* If the binary atom variables of a feature add up to one, they pick exactly one atom.

*Claim 2 (every assignment is a solution).* For every choice of one atom for each of the two features of a pair term,
the indicator of the atoms and of their cell satisfies the equations.

*Claim 3 (every solution is an assignment).* If the variables satisfy the equations, the cell variables are the
indicator of the cell that holds the chosen atoms.

*Claim 4 (the score).* For every solution, the sum of the cell variables times the scores of the cells is the score
of the cell of the chosen atoms.

@sec-limits lists what the claims do not cover.

= Model <sec-model>

*Glossary.*
#table(
  columns: (auto, 1fr, auto),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Term*], [*Meaning*], [*Code*],
  [atom], [An element of the finite sets $A$ and $B$: the finest bin of the first and of the second feature.], [`Atoms`],
  [row bin, column bin], [The bin of the pair table that holds an atom. The maps are $rho : A -> R$ and
    $gamma : B -> C$.], [`PairTable.first_bins`, `second_bins`],
  [atom variable], [The natural numbers $x_a$ and $y_b$ of each atom.], [`Layout.atom_variables`],
  [cell variable], [The natural number $z_(r,c)$ of each cell.], [`Layout.cell_variables`],
)

*Definition 1 (feasible).* The variables are feasible if each $x_a$ and each $y_b$ is at most 1, the sum of the $x_a$
is 1, the sum of the $y_b$ is 1, and

$ sum_c z_(r,c) = sum_(a : rho(a) = r) x_a "for each row bin" r, quad
  sum_r z_(r,c) = sum_(b : gamma(b) = c) y_b "for each column bin" c. $

These are the constraints that `Layout.build` writes for each pair table.

= Result <sec-result>

*Lemma 1 (one atom).* If $x_a <= 1$ for each $a$ and the sum of the $x_a$ is 1, then there is an atom $a_0$ with
$x_(a_0) = 1$ and $x_a = 0$ for each other atom.

_Proof._ Some $x_(a_0)$ is not zero, because the sum is not zero. It is at most 1, so it is 1. The other atoms add up
to $1 - 1 = 0$, so each of them is 0. #h(1fr) $square$

*Theorem 1 (every assignment is a solution).* For atoms $a_0$ and $b_0$, set $x_a = 1$ if $a = a_0$, $y_b = 1$ if
$b = b_0$, and $z_(r,c) = 1$ if $r = rho(a_0)$ and $c = gamma(b_0)$. All other values are 0. The variables are
feasible.

_Proof._ The first four conditions are immediate. The sum of row $r$ of $z$ is 1 if $r = rho(a_0)$ and 0 otherwise.
The atoms of row bin $r$ hold $a_0$ if and only if $r = rho(a_0)$, so the right side is the same. The columns follow in
the same way. #h(1fr) $square$

*Theorem 2 (every solution is an assignment).* If the variables are feasible, there are atoms $a_0$ and $b_0$ such
that $x$ and $y$ are as in Theorem 1, and $z_(r,c) = 1$ if $r = rho(a_0)$ and $c = gamma(b_0)$, and 0 otherwise.

_Proof._ Lemma 1 gives $a_0$ and $b_0$. If $r != rho(a_0)$, no atom of row bin $r$ is $a_0$, so the sum of row $r$ is 0
and each $z_(r,c)$ is 0. If $c != gamma(b_0)$, the same argument on the column gives $z_(r,c) = 0$. The sum of the row
$rho(a_0)$ is 1, and its only possible non-zero cell is $c = gamma(b_0)$, so that cell is 1. #h(1fr) $square$

*Theorem 3 (the score).* For feasible variables and scores $s_(r,c)$, the sum of $z_(r,c) s_(r,c)$ is
$s_(rho(a_0), gamma(b_0))$.

_Proof._ Replace $z$ by the indicator of Theorem 2. #h(1fr) $square$

Together, Theorems 1 and 2 say that the feasible points are the assignments, one to one. A minimum of a linear
objective over the feasible points that also satisfy more constraints is then a minimum over the assignments that
satisfy them.

= Application <sec-application>

`Layout.build` writes the variables and the equations of Definition 1. `Layout.expression` writes the margin of an
assignment as a linear expression with the coefficient of each atom and of each cell. The unit test
`test_the_expression_of_a_margin_equals_the_margin_of_every_assignment` checks, on samples, that the expression
equals `PairwiseModel.margin`. The unit test `test_a_solution_of_the_structure_is_an_assignment_with_the_cells_of_its_atoms`
checks Theorem 2 on solutions of the solver.

= Limits <sec-limits>

- *The solver.* The paper does not prove that HiGHS, SCIP or CP-SAT returns an optimum. The result of a search names
  what the solver proved (`SOLVER_PROOF`) or says that the time limit ended the search (`UNPROVED`).
- *The sufficient reason.* The search for a sufficient reason is a loop that adds one cut for each counterexample. The
  paper does not prove that this loop ends or that its cuts are sound.
- *The pruning of atoms.* `undominated_atoms` drops an atom that another atom beats. The paper does not prove it.
- *The margin constraints.* A margin must be strictly positive or negative. The programs ask for a small distance
  from zero, and then the code checks the strict inequality in Python. The paper does not prove this step.
- *More than one pair term of a feature.* The theorems are about one pair term. `Layout.build` writes the equations
  of each pair term in the same way, and they share the atom variables.
- *The units.* The code uses floating-point scores. The proof is over the real numbers.

= Computer check <sec-computer>

The file `EBaMlProofs/PairPrograms/Linearization.lean` states and proves Lemma 1 and Theorems 1 to 3 with the Mathlib
library @mathlib2020. The file `EBaMlProofs/PairPrograms/Axioms.lean` prints the axioms of the main theorems. The proof
has no `sorry`, no `admit` and no new `axiom`. @sec-appendix gives the commands and a table from each statement to
its Lean name.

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
  [Lean sources checked at commit], [`cc87cd0b736cd53cb5c7318b8fe16bae39631550`],
  [Lean], [`leanprover/lean4:v4.35.0` (commit `eb6cafb7290e`)],
  [Mathlib], [tag `v4.35.0` (commit `56a005855ea17e0b0958f73ec801ae140b0a1679`)],
  [Typst], [`0.15.0`],
)

*Commands from a clean clone.*

```sh
curl https://elan.lean-lang.org/elan-init.sh -sSf | sh
git clone https://github.com/johnny-godoy/EBaMl && cd EBaMl
git checkout cc87cd0b736cd53cb5c7318b8fe16bae39631550
cd proofs
lake exe cache get        # download the compiled Mathlib
lake build EBaMlProofs.PairPrograms.Axioms
typst compile --root papers papers/pair-programs/paper.typ
```

The last command needs the commit of this paper, because the commit above has no paper.

*Expected output.* The build ends with `Build completed successfully`. The file `Axioms.lean` prints, in this order:

```text
info: EBaMlProofs/PairPrograms/Axioms.lean:10:0: 'EBaMlProofs.PairPrograms.one_hot_of_sum_one' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/PairPrograms/Axioms.lean:11:0: 'EBaMlProofs.PairPrograms.feasible_assignment' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/PairPrograms/Axioms.lean:12:0: 'EBaMlProofs.PairPrograms.cell_indicator' depends on axioms: [propext, Classical.choice, Quot.sound]
info: EBaMlProofs/PairPrograms/Axioms.lean:13:0: 'EBaMlProofs.PairPrograms.cell_score_sum' depends on axioms: [propext, Classical.choice, Quot.sound]
```

*Statements and Lean names.* The prefix is `EBaMlProofs.PairPrograms.`, in `proofs/EBaMlProofs/PairPrograms/Linearization.lean`.

#table(
  columns: (auto, 1fr),
  stroke: 0.4pt + luma(160),
  inset: 5pt,
  [*Statement*], [*Lean name*],
  [Definition 1 (feasible)], [`Feasible`],
  [Lemma 1 (one atom)], [`one_hot_of_sum_one`],
  [Theorem 1 (every assignment is a solution)], [`assignmentVars`, `feasible_assignment`],
  [Theorem 2 (every solution is an assignment)], [`cell_indicator`],
  [Theorem 3 (the score)], [`cell_score_sum`],
)
