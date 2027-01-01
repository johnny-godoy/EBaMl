import EBaMlProofs.PolynomialTime.Bounds
import EBaMlProofs.PolynomialTime.Programs
import Mathlib.Tactic.FunProp

/-!
# Functions with a polynomial running time

`Data` gives each type of this topic a tree, and `PolyTime f` says that a program computes `f` on these trees in a
time that a power of the size bounds. The file proves the closure of this class under the constructions that a
functional program needs: composition, pairs, constants, the choice by a Boolean, the cases of a list (`list_cases`) and
the left fold (`foldl`). With them, a proof that a function has a polynomial running time reads as a program.

* `PolyTime.comp`, `PolyTime.prodMk`, `PolyTime.fst`, `PolyTime.snd` and `PolyTime.const` are the plumbing. The tactic
  `fun_prop` uses them.
* `PolyTime.choice` runs one of two programs, and `PolyTime.ite` and `PolyTime.list_cases` are its two uses.
* `PolyTime.foldl` needs a polynomial bound for the size of each value of the accumulator.
-/

namespace EBaMlProofs.PolynomialTime

/-- A type whose values are trees. Different values have different trees. -/
class Data (Value : Type) where
  /-- The tree of a value. -/
  toTree : Value → Tree
  injective : Function.Injective toTree

open Data

/-- The number of nodes of the tree of a value. This is also the length of its word. -/
def dataSize {Value : Type} [Data Value] (x : Value) : ℕ := (toTree x).size

instance : Data Tree := ⟨id, Function.injective_id⟩

instance {First Second : Type} [Data First] [Data Second] : Data (First × Second) where
  toTree x := .cons (toTree x.1) (toTree x.2)
  injective := by
    rintro ⟨a, b⟩ ⟨a', b'⟩ h
    simp only [Tree.cons.injEq] at h
    rw [injective h.1, injective h.2]

instance : Data Unit := ⟨fun _ => .nil, fun _ _ _ => rfl⟩

instance : Data Bool where
  toTree x := if x then .cons .nil .nil else .nil
  injective := by
    intro x y
    cases x <;> cases y <;> simp

/-- The tree of a list: a leaf, or the pair of the head and the tail. -/
def listTree {Value : Type} [Data Value] : List Value → Tree
  | [] => .nil
  | head :: tail => .cons (toTree head) (listTree tail)

instance {Value : Type} [Data Value] : Data (List Value) where
  toTree := listTree
  injective := by
    intro x
    induction x with
    | nil => intro y h; cases y <;> simp_all [listTree]
    | cons head tail ih =>
      intro y h
      cases y with
      | nil => simp [listTree] at h
      | cons head' tail' =>
        simp only [listTree, Tree.cons.injEq] at h
        rw [injective h.1, ih h.2]

instance {Value : Type} [Data Value] {p : Value → Prop} : Data {x // p x} :=
  ⟨fun x => toTree x.1, fun _ _ h => Subtype.ext (injective h)⟩

/-- The holding between two programs: `main` and `save` hold values, and the others are empty. -/
def holding (main save : List Bool) : Contents
  | .main => main
  | .save => save
  | _ => []

section Basic

variable {First Second Third : Type} [Data First] [Data Second] [Data Third]

/-- The program replaces the word of `x` on top of `main` by the word of `f x`, and it changes nothing below. -/
def Computes (program : Program) (time : First → ℕ) (f : First → Second) : Prop :=
  ∀ x main save, Runs program (time x) (holding ((toTree x).word ++ main) save)
      (holding ((toTree (f x)).word ++ main) save)

/-- A program computes the function, and powers of the size bound its time and the size of its result. -/
@[fun_prop]
def PolyTime (f : First → Second) : Prop :=
  Bounded dataSize (fun x => dataSize (f x)) ∧ ∃ program time, Computes program time f ∧ Bounded dataSize time

theorem PolyTime.size {f : First → Second} (hf : PolyTime f) : Bounded dataSize fun x => dataSize (f x) := hf.1

theorem Computes.comp {program program' : Program} {time : First → ℕ} {time' : Second → ℕ} {f : First → Second}
    {f' : Second → Third} (h' : Computes program' time' f') (h : Computes program time f) :
    Computes (seq program program') (fun x => time x + time' (f x)) (f' ∘ f) :=
  fun x main save => (h x main save).seq (h' (f x) main save)

@[fun_prop]
theorem PolyTime.comp {f' : Second → Third} {f : First → Second} (h' : PolyTime f') (h : PolyTime f) :
    PolyTime fun x => f' (f x) := by
  obtain ⟨hsize, program, time, hcomputes, htime⟩ := h
  obtain ⟨hsize', program', time', hcomputes', htime'⟩ := h'
  exact ⟨hsize'.comp hsize, _, _, hcomputes'.comp hcomputes, htime.add (htime'.comp hsize)⟩

/-- A function that keeps the tree, such as the change of a pair into a list that is not empty. -/
theorem PolyTime.of_tree {f : First → Second} (h : ∀ x, toTree (f x) = toTree x) : PolyTime f := by
  refine ⟨Bounded.self.mono fun x => (congrArg Tree.size (h x)).le, pour .spare [], fun _ => 1, ?_, .const 1⟩
  intro x main save
  rw [h]
  exact Runs.pour (symbols := []) List.nodup_nil (by simp) rfl (by funext stack; cases stack <;> simp [holding])

@[fun_prop]
theorem PolyTime.id : PolyTime fun x : First => x := .of_tree fun _ => rfl

end Basic

/-! ### Parts of the programs -/

/-- Remove the tree on `main`. -/
def drop : Program := seq (scan .main .scratch) (pour .scratch [])

theorem Runs.drop (tree : Tree) (main save : List Bool) :
    Runs drop (2 * tree.size + 1) (holding (tree.word ++ main) save) (holding main save) := by
  refine ((Runs.scan (by decide) (by decide) (by decide) rfl rfl rfl).seq
    (Runs.pour List.nodup_nil (by simp) rfl ?_)).mono ?_
  · funext stack
    cases stack <;> simp [holding, scanned]
  · simp only [scanned, holding, List.length_append, List.length_reverse, Tree.length_word, reduceCtorEq, ite_false,
      ite_true, List.length_nil]
    omega

/-- Push the symbols, the first one last. -/
def pushWord : List Bool → Program
  | [] => pour .spare []
  | symbol :: symbols => seq (pushWord symbols) (pushSymbol .main symbol)

theorem Runs.pushWord (symbols main save : List Bool) :
    Runs (pushWord symbols) (symbols.length + 1) (holding main save) (holding (symbols ++ main) save) := by
  induction symbols with
  | nil =>
    exact Runs.pour (symbols := []) List.nodup_nil (by simp) rfl (by funext stack; cases stack <;> simp [holding])
  | cons symbol symbols ih =>
    exact ih.seq (Runs.pushSymbol (by funext stack; cases stack <;> simp [holding]))

/-- Put a second copy of the tree on `main` on the stack `save`. -/
def copy : Program := seq (scan .main .scratch) (pour .scratch [.main, .save])

theorem Runs.copy (tree : Tree) (main save : List Bool) :
    Runs copy (2 * tree.size + 1) (holding (tree.word ++ main) save)
        (holding (tree.word ++ main) (tree.word ++ save)) := by
  refine ((Runs.scan (by decide) (by decide) (by decide) rfl rfl rfl).seq
    (Runs.pour (by decide) (by decide) rfl ?_)).mono ?_
  · funext stack
    cases stack <;> simp [holding, scanned]
  · simp only [scanned, holding, List.length_append, List.length_reverse, Tree.length_word, reduceCtorEq, ite_false,
      ite_true, List.length_nil]
    omega

/-- Exchange the tree on `main` and the tree on `save`. -/
def swap : Program :=
  seq (scan .main .scratch) (seq (scan .save .spare) (seq (pour .scratch [.save]) (pour .spare [.main])))

theorem Runs.swap (first second : Tree) (main save : List Bool) :
    Runs swap (2 * first.size + 2 * second.size + 2) (holding (first.word ++ main) (second.word ++ save))
      (holding (second.word ++ main) (first.word ++ save)) := by
  refine ((Runs.scan (by decide) (by decide) (by decide) rfl rfl rfl).seq
    ((Runs.scan (tree := second) (rest := save) (by decide) (by decide) (by decide) rfl rfl rfl).seq
      ((Runs.pour (by decide) (by decide) rfl rfl).seq (Runs.pour (by decide) (by decide) rfl ?_)))).mono ?_
  · funext stack
    cases stack <;> simp [holding, scanned]
  · simp only [scanned, holding, List.length_append, List.length_reverse, Tree.length_word, reduceCtorEq, ite_false,
      ite_true, List.length_nil, List.mem_singleton]
    omega

/-- Move the tree on `save` to `main`, and make it the first part of a pair with the tree on `main`. -/
def joinPair : Program := seq (scan .save .scratch) (seq (pour .scratch [.main]) (pushSymbol .main true))

theorem Runs.joinPair (first second : Tree) (main save : List Bool) :
    Runs joinPair (2 * first.size + 2) (holding (second.word ++ main) (first.word ++ save))
      (holding ((Tree.cons first second).word ++ main) save) := by
  refine ((Runs.scan (by decide) (by decide) (by decide) rfl rfl rfl).seq
    ((Runs.pour (by decide) (by decide) rfl rfl).seq (Runs.pushSymbol ?_))).mono ?_
  · funext stack
    cases stack <;> simp [holding, scanned, Tree.word]
  · simp only [scanned, holding, List.length_append, List.length_reverse, Tree.length_word, reduceCtorEq, ite_false,
      ite_true, List.length_nil]
    omega

/-! ### The closure of the class -/

section Closure

variable {Input First Second : Type} [Data Input] [Data First] [Data Second]

theorem dataSize_prod (x : First × Second) : dataSize x = 1 + dataSize x.1 + dataSize x.2 := rfl

@[fun_prop]
theorem PolyTime.const (value : Second) : PolyTime fun _ : Input => value := by
  refine ⟨.const _, seq drop (pushWord (toTree value).word), fun x => 2 * dataSize x + 1 +
      ((toTree value).word.length + 1),
    fun x main save => (Runs.drop _ _ _).seq (Runs.pushWord _ _ _), ?_⟩
  exact (((Bounded.const 2).mul .self).add (.const 1)).add (.const _)

@[fun_prop]
theorem PolyTime.prodMk {f : Input → First} {g : Input → Second} (hf : PolyTime f) (hg : PolyTime g) :
    PolyTime fun x => (f x, g x) := by
  obtain ⟨hsize, program, time, hcomputes, htime⟩ := hf
  obtain ⟨hsize', program', time', hcomputes', htime'⟩ := hg
  refine ⟨((Bounded.const 1).add hsize).add hsize', seq copy (seq program (seq swap (seq program' joinPair))), fun x =>
    (2 * dataSize x + 1) + (time x + ((2 * dataSize (f x) + 2 * dataSize x + 2) +
        (time' x + (2 * dataSize (f x) + 2)))),
    fun x main save => ?_, ?_⟩
  · exact (Runs.copy _ _ _).seq ((hcomputes x _ _).seq ((Runs.swap _ _ _ _).seq
      ((hcomputes' x _ _).seq (Runs.joinPair _ _ _ _))))
  · have h₁ : Bounded (dataSize (Value := Input)) fun x => 2 * dataSize x := (Bounded.const 2).mul .self
    have h₂ : Bounded (dataSize (Value := Input)) fun x => 2 * dataSize (f x) := (Bounded.const 2).mul hsize
    exact (h₁.add (.const 1)).add (htime.add (((h₂.add h₁).add (.const 2)).add (htime'.add (h₂.add (.const 2)))))

theorem PolyTime.fst' : PolyTime fun x : First × Second => x.1 := by
  refine ⟨Bounded.self.mono fun x => by simp only [dataSize_prod]; omega,
    seq (popSymbol .main) (seq (scan .main .scratch)
        (seq (scan .main .spare) (seq (pour .spare []) (pour .scratch [.main])))),
    fun x => 3 * dataSize x + 3, fun x main save => ?_, ((Bounded.const 3).mul .self).add (.const 3)⟩
  refine ((Runs.popSymbol rfl).seq ((Runs.scan (tree := toTree x.1) (rest := (toTree x.2).word ++ main) (by decide)
    (by decide) (by decide) ?_ rfl rfl).seq ((Runs.scan (tree := toTree x.2) (rest := main) (by decide)
      (by decide) (by decide) ?_ rfl rfl).seq ((Runs.pour (by decide) (by decide) rfl rfl).seq
        (Runs.pour (by decide) (by decide) rfl ?_))))).mono ?_
  · simp [holding, toTree, Tree.word]
  · simp [scanned]
  · funext stack
    cases stack <;> simp [holding, scanned]
  · simp only [scanned, holding, List.length_append, List.length_reverse, Tree.length_word, reduceCtorEq, ite_false,
      ite_true, List.length_nil, Function.update_apply, List.not_mem_nil]
    have := dataSize_prod x
    simp only [dataSize] at *
    omega

theorem PolyTime.snd' : PolyTime fun x : First × Second => x.2 := by
  refine ⟨Bounded.self.mono fun x => by simp only [dataSize_prod]; omega, seq (popSymbol .main) drop,
    fun x => 2 * dataSize x + 2, fun x main save => ?_, ((Bounded.const 2).mul .self).add (.const 2)⟩
  refine ((Runs.popSymbol (after := holding ((toTree x.1).word ++ ((toTree x.2).word ++ main)) save) ?_).seq
    (Runs.drop _ _ _)).mono ?_
  · funext stack
    cases stack <;> simp [holding, toTree, Tree.word]
  · have := dataSize_prod x
    simp only [dataSize] at *
    omega

@[fun_prop]
theorem PolyTime.fst {f : Input → First × Second} (hf : PolyTime f) : PolyTime fun x => (f x).1 := PolyTime.fst'.comp hf

@[fun_prop]
theorem PolyTime.snd {f : Input → First × Second} (hf : PolyTime f) : PolyTime fun x => (f x).2 := PolyTime.snd'.comp hf

/-- Two functions, one for the inputs whose key is a leaf and one for the other inputs, give one function. -/
theorem PolyTime.choice {key : Input → First} (hkey : PolyTime key) {f : Input → Second}
    (hleaf : PolyTime fun x : {x // toTree (key x) = .nil} => f x.1)
    (hinner : PolyTime fun x : {x // toTree (key x) ≠ .nil} => f x.1) : PolyTime f := by
  obtain ⟨-, pairing, pairingTime, hpairing, hpairingTime⟩ := hkey.prodMk PolyTime.id
  obtain ⟨⟨power, hpower⟩, leaf, leafTime, hleaf, ⟨leafPower, hleafTime⟩⟩ := hleaf
  obtain ⟨⟨power', hpower'⟩, inner, innerTime, hinner, ⟨innerPower, hinnerTime⟩⟩ := hinner
  have hpow : ∀ (x : Input) (p q : ℕ), (dataSize x + 2) ^ p ≤ (dataSize x + 2) ^ (p + q) ∧
      (dataSize x + 2) ^ q ≤ (dataSize x + 2) ^ (p + q) := fun x p q =>
    ⟨Nat.pow_le_pow_right (by omega) (by omega), Nat.pow_le_pow_right (by omega) (by omega)⟩
  refine ⟨⟨power + power', fun x => ?_⟩, seq pairing (seq (popSymbol .main) (choose (seq drop leaf) (seq drop inner))),
    fun x => pairingTime x + (1 + (1 + ((2 * dataSize (key x) + 1) + (dataSize x + 2) ^ (leafPower + innerPower)))),
    fun x main save => ?_, ?_⟩
  · by_cases h : toTree (key x) = .nil
    · exact (hpower ⟨x, h⟩).trans (hpow x _ _).1
    · exact (hpower' ⟨x, h⟩).trans (hpow x _ _).2
  · refine (hpairing x main save).seq ((Runs.popSymbol
      (after := holding ((toTree (key x)).word ++ ((toTree x).word ++ main)) save) ?_).seq ?_)
    · funext stack
      cases stack <;> simp [holding, toTree, Tree.word]
    · by_cases h : toTree (key x) = .nil
      · exact Runs.choose_leaf (rest := (toTree x).word ++ main) (by simp [holding, h, Tree.word])
          ((Runs.drop _ _ _).seq ((hleaf ⟨x, h⟩ main save).mono ((hleafTime ⟨x, h⟩).trans (hpow x _ _).1)))
      · obtain ⟨first, second, hcons⟩ : ∃ first second, toTree (key x) = .cons first second := by
          cases hkey : toTree (key x) with
          | nil => exact absurd hkey h
          | cons first second => exact ⟨first, second, rfl⟩
        exact Runs.choose_inner (rest := first.word ++ second.word ++ ((toTree x).word ++ main))
          (by simp [holding, hcons, Tree.word])
          ((Runs.drop _ _ _).seq ((hinner ⟨x, h⟩ main save).mono ((hinnerTime ⟨x, h⟩).trans (hpow x _ _).2)))
  · have hkeySize : Bounded (dataSize (Value := Input)) fun x => 2 * dataSize (key x) + 1 :=
      ((Bounded.const 2).mul hkey.size).add (.const 1)
    exact hpairingTime.add ((Bounded.const 1).add ((Bounded.const 1).add (hkeySize.add ⟨_, fun _ => le_rfl⟩)))

theorem PolyTime.val {p : Input → Prop} : PolyTime fun x : {x // p x} => x.1 := .of_tree fun _ => rfl

@[fun_prop]
theorem PolyTime.ite {test : Input → Bool} (htest : PolyTime test) {f g : Input → Second} (hf : PolyTime f)
    (hg : PolyTime g) : PolyTime fun x => if test x = true then f x else g x := by
  refine PolyTime.choice htest ?_ ?_
  · convert hg.comp PolyTime.val using 2 with x
    have h := x.2
    cases hx : test x.1 <;> simp_all [toTree]
  · convert hf.comp PolyTime.val using 2 with x
    have h := x.2
    cases hx : test x.1 <;> simp_all [toTree]

/-- The two cases of a list. -/
theorem PolyTime.list_cases {Item : Type} [Data Item] {list : Input → List Item} (hlist : PolyTime list)
    {f : Input → Second} {g : Input → Item → List Item → Second} (hf : PolyTime f)
    (hg : PolyTime fun x : Input × Item × List Item => g x.1 x.2.1 x.2.2) :
    PolyTime fun x => match list x with
      | [] => f x
      | head :: tail => g x head tail := by
  refine PolyTime.choice hlist ?_ ?_
  · convert hf.comp PolyTime.val using 2 with x
    have h := x.2
    cases hx : list x.1 <;> simp_all [toTree, listTree]
  · have hne : ∀ x : {x // toTree (list x) ≠ .nil}, ∃ split : Item × List Item, list x.1 = split.1 :: split.2 := by
      intro x
      have h := x.2
      cases hx : list x.1 with
      | nil => simp [hx, toTree, listTree] at h
      | cons head tail => exact ⟨(head, tail), rfl⟩
    choose split hsplit using hne
    have hsplitTime : PolyTime split := by
      obtain ⟨hsize, program, time, hcomputes, htime⟩ := hlist.comp
          (PolyTime.val (p := fun x => toTree (list x) ≠ .nil))
      have htree : ∀ x, toTree (split x) = toTree (list x.1) := fun x => by rw [hsplit]; rfl
      refine ⟨hsize.mono fun x => (congrArg Tree.size (htree x)).le, program, time, fun x main save => ?_, htime⟩
      rw [htree]
      exact hcomputes x main save
    convert hg.comp (PolyTime.val.prodMk hsplitTime) using 2 with x
    rw [hsplit]

@[fun_prop]
theorem PolyTime.cons {Item : Type} [Data Item] {head : Input → Item} {tail : Input → List Item} (hhead : PolyTime head)
    (htail : PolyTime tail) : PolyTime fun x => head x :: tail x :=
  (PolyTime.of_tree (f := fun x : Item × List Item => x.1 :: x.2) fun _ => rfl).comp (hhead.prodMk htail)

theorem length_le_dataSize {Item : Type} [Data Item] (list : List Item) : list.length ≤ dataSize list := by
  induction list with
  | nil => exact Nat.zero_le _
  | cons head tail ih =>
    change tail.length + 1 ≤ 1 + dataSize head + dataSize tail
    omega

/-- The left fold. Each value of the accumulator needs a polynomial bound for its size. -/
theorem PolyTime.foldl {Item : Type} [Data Item] {list : Input → List Item} (hlist : PolyTime list)
    {init : Input → Second} (hinit : PolyTime init) {step : Input → Second → Item → Second}
    (hstep : PolyTime fun x : Input × Second × Item => step x.1 x.2.1 x.2.2)
    (hbound : ∃ bound, Bounded dataSize bound ∧
      ∀ x done, done <+: list x → dataSize (done.foldl (step x) (init x)) ≤ bound x) :
    PolyTime fun x => (list x).foldl (step x) (init x) := by
  obtain ⟨bound, hbounded, hbound⟩ := hbound
  have hbody : PolyTime fun state : (Item × List Item) × Input × Second =>
      (state.1.2, state.2.1, step state.2.1 state.2.2 state.1.1) :=
    PolyTime.snd'.comp PolyTime.fst' |>.prodMk ((PolyTime.fst'.comp PolyTime.snd').prodMk
      (hstep.comp ((PolyTime.fst'.comp PolyTime.snd').prodMk
        ((PolyTime.snd'.comp PolyTime.snd').prodMk (PolyTime.fst'.comp PolyTime.fst')))))
  obtain ⟨-, body, bodyTime, hbody, ⟨power, hbodyTime⟩⟩ := hbody
  obtain ⟨-, opening, openingTime, hopening, hopeningTime⟩ := hlist.prodMk (PolyTime.id.prodMk hinit)
  obtain ⟨-, closing, closingTime, hclosing, ⟨power', hclosingTime⟩⟩ :=
    (PolyTime.snd'.comp PolyTime.snd' : PolyTime fun state : List Item × Input × Second => state.2.2)
  set stateSize : Input → ℕ := fun x => 2 + dataSize (list x) + dataSize x + bound x with hstateSize
  have hstateBounded : Bounded dataSize stateSize :=
    (((Bounded.const 2).add hlist.size).add .self).add hbounded
  set round : Input → ℕ := fun x => (stateSize x + 2) ^ power with hround
  have hloop : ∀ x (rest done : List Item), list x = done ++ rest → ∀ main save,
      Runs (loop body) (rest.length * (1 + round x) + 1)
        (holding ((toTree (rest, x, done.foldl (step x) (init x))).word ++ main) save)
        (holding ((toTree (([] : List Item), x, (list x).foldl (step x) (init x))).word ++ main) save) := by
    intro x rest
    induction rest with
    | nil =>
      intro done h main save
      rw [h, List.append_nil]
      refine (Runs.loop_end (rest := (toTree (x, done.foldl (step x) (init x))).word ++ main) ?_).mono (by omega)
      simp [holding, toTree, listTree, Tree.word]
    | cons head tail ih =>
      intro done h main save
      have hnext := ih (done ++ [head]) (by simp [h]) main save
      rw [List.foldl_append] at hnext
      have hrun := hbody ((head, tail), x, done.foldl (step x) (init x)) main save
      have hsize : dataSize ((head, tail), x, done.foldl (step x) (init x)) ≤ stateSize x := by
        have h₁ := hbound x done ⟨_, h.symm⟩
        have h₂ : dataSize (head :: tail) ≤ dataSize (list x) := by
          rw [h]
          clear * -
          induction done with
          | nil => exact le_rfl
          | cons first done ih =>
            change _ ≤ 1 + dataSize first + dataSize (done ++ head :: tail)
            omega
        have h₃ : dataSize ((head, tail), x, done.foldl (step x) (init x)) =
          1 + dataSize (head :: tail) + (1 + dataSize x + dataSize (done.foldl (step x) (init x))) := rfl
        simp only [hstateSize]
        omega
      refine (Runs.loop_step (rest := (toTree head).word ++ ((toTree tail).word ++
        ((toTree (x, done.foldl (step x) (init x))).word ++ main))) ?_
        (hrun.mono ((hbodyTime _).trans (Nat.pow_le_pow_left (Nat.add_le_add_right hsize 2) _))) hnext).mono ?_
      · simp [holding, toTree, Tree.word]
      · simp only [List.length_cons, hround]
        ring_nf
        omega
  have hfinal : ∀ x, dataSize (([] : List Item), x, (list x).foldl (step x) (init x)) ≤ stateSize x := by
    intro x
    have h₁ := hbound x (list x) (List.prefix_refl _)
    have h₂ : dataSize (([] : List Item), x, (list x).foldl (step x) (init x)) =
      1 + 1 + (1 + dataSize x + dataSize ((list x).foldl (step x) (init x))) := rfl
    have h₃ : 0 < dataSize (list x) := Tree.size_pos _
    simp only [hstateSize]
    omega
  refine ⟨hbounded.mono fun x => hbound x _ (List.prefix_refl _), seq opening (seq (loop body) closing), fun x =>
    openingTime x + ((dataSize (list x) * (1 + round x) + 1) + (stateSize x + 2) ^ power'), fun x main save => ?_, ?_⟩
  · refine (hopening x main save).seq (((hloop x (list x) [] rfl main save).mono ?_).seq
      ((hclosing (([] : List Item), x, (list x).foldl (step x) (init x)) main save).mono ?_))
    · exact Nat.add_le_add_right (Nat.mul_le_mul_right _ (length_le_dataSize _)) 1
    · exact (hclosingTime _).trans (Nat.pow_le_pow_left (Nat.add_le_add_right (hfinal x) 2) _)
  · have hpower : ∀ p, Bounded dataSize fun x => (stateSize x + 2) ^ p := fun p => (hstateBounded.add (.const 2)).pow p
    exact hopeningTime.add (((hlist.size.mul ((Bounded.const 1).add (hpower _))).add (.const 1)).add (hpower _))

end Closure

end EBaMlProofs.PolynomialTime
