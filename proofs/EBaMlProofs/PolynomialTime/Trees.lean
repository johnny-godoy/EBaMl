import Mathlib.Data.List.Basic
import Mathlib.Tactic.Ring

/-!
# Binary trees as the data of the programs

The programs of this topic compute with one type of data: a binary tree. A pair, a list and a number in binary notation
are trees, so one type is enough. The word of a tree is its preorder: `true` for an inner node, and `false` for a leaf.
No word is a proper prefix of another one, so a machine finds the end of a tree on a stack without a separator.

* `Tree.word` is the word, and `Tree.size` is its length (`Tree.length_word`).
* `Tree.word_append_inj` and `Tree.word_injective` say that the word gives the tree back.
-/

namespace EBaMlProofs.PolynomialTime

/-- A binary tree with no data at its nodes. -/
inductive Tree
  /-- A leaf. -/
  | nil
  /-- An inner node with two subtrees. -/
  | cons (first rest : Tree)

namespace Tree

/-- The preorder of the tree: `true` for an inner node, `false` for a leaf. -/
def word : Tree → List Bool
  | nil => [false]
  | cons first rest => true :: (word first ++ word rest)

/-- The number of nodes. -/
def size : Tree → ℕ
  | nil => 1
  | cons first rest => 1 + size first + size rest

theorem length_word (tree : Tree) : tree.word.length = tree.size := by
  induction tree with
  | nil => rfl
  | cons first rest hfirst hrest =>
    simp only [word, size, List.length_cons, List.length_append, hfirst, hrest]
    ring

theorem size_pos (tree : Tree) : 0 < tree.size := by
  cases tree <;> simp only [size] <;> omega

/-- The word of a tree shows where the tree ends. -/
theorem word_append_inj {first second : Tree} {rest rest' : List Bool}
    (h : first.word ++ rest = second.word ++ rest') : first = second ∧ rest = rest' := by
  induction first generalizing second rest rest' with
  | nil =>
    cases second with
    | nil => simpa [word] using h
    | cons _ _ => simp [word] at h
  | cons left right hleft hright =>
    cases second with
    | nil => simp [word] at h
    | cons left' right' =>
      simp only [word, List.cons_append, List.cons.injEq, true_and, List.append_assoc] at h
      obtain ⟨rfl, hrest⟩ := hleft h
      obtain ⟨rfl, hrest'⟩ := hright hrest
      exact ⟨rfl, hrest'⟩

theorem word_injective : Function.Injective word := by
  intro first second h
  exact (word_append_inj (rest := []) (rest' := []) (by simpa using h)).1

end Tree

end EBaMlProofs.PolynomialTime
