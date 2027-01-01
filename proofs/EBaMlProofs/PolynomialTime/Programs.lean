import EBaMlProofs.PolynomialTime.Trees
import Mathlib.Computability.TuringMachine.StackTuringMachine
import Mathlib.Data.Fintype.Option
import Mathlib.Data.Fintype.Sum
import Mathlib.Tactic.Linarith

/-!
# Programs for a machine with five stacks

A `Program` is a part of a Turing machine of the kind `TM2` of Mathlib: a finite set of labels, a start, and the code of
each label. The code gets the place of its labels in the whole machine and the label to go to at the end. So a program
runs inside each machine that holds its code, and a proof about it needs no renaming of labels.

* `Runs program time before after` says that the program takes the stacks `before` to the stacks `after` in at most
  `time` steps, in every machine that holds it.
* `scan` moves one tree from a stack to another one, and `pour` empties a stack into others. Both reverse the symbols.
* `seq`, `choose` and `loop` are the sequence, the choice by the root of a tree and the loop.
-/

open Turing

namespace EBaMlProofs.PolynomialTime

/-- The stacks of the machine. -/
inductive Stack
  /-- The input and the output. -/
  | main
  /-- Values that a program needs later. -/
  | save
  /-- Empty between two programs. -/
  | scratch
  /-- Empty between two programs. -/
  | spare
  /-- The number of trees that `scan` must still read, in unary notation. Empty between two programs. -/
  | count
  deriving DecidableEq

instance : Fintype Stack := ⟨{.main, .save, .scratch, .spare, .count}, fun stack => by cases stack <;> decide⟩

/-- The register of the machine holds the last symbol that it read, or `none` for an empty stack. -/
abbrev Register : Type := Option Bool

/-- The contents of the stacks. -/
abbrev Contents : Type := Stack → List Bool

/-- The statements of a machine with the labels `Label`. -/
abbrev StackCode (Label : Type) : Type := TM2.Stmt (fun _ : Stack => Bool) Label Register

/-- The configurations of a machine with the labels `Label`. -/
abbrev Config (Label : Type) : Type := TM2.Cfg (fun _ : Stack => Bool) Label Register

/-- The machine goes from one configuration to another one in at most `time` steps. -/
def Within {Label : Type} (machine : Label → StackCode Label) (time : ℕ) (before after : Config Label) : Prop :=
  ∃ steps ≤ time, (flip bind (TM2.step machine))^[steps] (some before) = some after

namespace Within

variable {Label : Type} {machine : Label → StackCode Label} {time time' : ℕ} {first second third : Config Label}

theorem refl (config : Config Label) : Within machine 0 config config := ⟨0, le_rfl, rfl⟩

theorem trans (h : Within machine time first second) (h' : Within machine time' second third) :
    Within machine (time + time') first third := by
  obtain ⟨steps, hsteps, hrun⟩ := h
  obtain ⟨steps', hsteps', hrun'⟩ := h'
  exact ⟨steps' + steps, by omega, by rw [Function.iterate_add_apply, hrun, hrun']⟩

theorem mono (h : Within machine time first second) (hle : time ≤ time') : Within machine time' first second :=
  h.imp fun _ h => ⟨h.1.trans hle, h.2⟩

theorem congr_after {label : Option Label} {register : Register} {contents contents' : Contents}
    (h : Within machine time first ⟨label, register, contents⟩) (heq : contents = contents') :
    Within machine time first ⟨label, register, contents'⟩ := heq ▸ h

theorem step {label : Label} {register : Register} {contents : Contents}
    (h : TM2.stepAux (machine label) register contents = second) :
    Within machine 1 ⟨some label, register, contents⟩ second :=
  ⟨1, le_rfl, by simp [flip, TM2.step, h]⟩

end Within

/-- A part of a machine. -/
structure Program where
  /-- The labels of the part. -/
  Label : Type
  /-- The labels are finite. -/
  [finite : Fintype Label]
  /-- The first label. -/
  start : Label
  /-- The code of each label, for the places of the labels in the whole machine and the label after the end. -/
  code : ∀ {Whole : Type}, (Label → Whole) → Whole → Label → StackCode Whole

attribute [instance] Program.finite

/-- The program takes the stacks `before` to the stacks `after` in at most `time` steps. -/
structure Runs (program : Program) (time : ℕ) (before after : Contents) : Prop where
  /-- The run from the first label to the exit, in each machine that holds the program. -/
  run : ∀ {Whole : Type} (machine : Whole → StackCode Whole) (place : program.Label → Whole) (exit : Whole),
    (∀ label, machine (place label) = program.code place exit label) → ∀ register, ∃ register',
      Within machine time ⟨some (place program.start), register, before⟩ ⟨some exit, register', after⟩

theorem Runs.mono {program : Program} {time time' : ℕ} {before after : Contents} (h : Runs program time before after)
    (hle : time ≤ time') : Runs program time' before after :=
  ⟨fun machine place exit hcode register =>
    (h.run machine place exit hcode register).imp fun _ hrun => hrun.mono hle⟩

/-! ### One tree from a stack to another one -/

/-- Move one tree from `source` to `target`. The word of the tree arrives in the reverse order. -/
def scan (source target : Stack) : Program where
  Label := Unit
  start := ()
  code place exit _ :=
    .pop source (fun _ symbol => symbol) <| .branch (fun register => register == some true)
      (.push target (fun _ => true) <| .push .count (fun _ => true) <| .goto fun _ => place ())
      (.push target (fun _ => false) <| .pop .count (fun _ symbol => symbol) <|
        .goto fun register => if register.isSome then place () else exit)

/-- The stacks after one tree went from `source` to `target`, when `count` lost one symbol. -/
def scanned (source target : Stack) (tree : Tree) (rest : List Bool) (contents : Contents) : Contents := fun stack =>
  if stack = source then rest else if stack = target then tree.word.reverse ++ contents target
  else if stack = .count then (contents .count).tail else contents stack

theorem scan_loop {source target : Stack} (hne : source ≠ target) (hsource : source ≠ .count)
    (htarget : target ≠ .count)
    {Whole : Type} {machine : Whole → StackCode Whole} {place : Unit → Whole} {exit : Whole}
    (hcode : machine (place ()) = (scan source target).code place exit ()) (tree : Tree) :
    ∀ (rest : List Bool) (contents : Contents) (register : Register), contents source = tree.word ++ rest →
      ∃ register', Within machine tree.size ⟨some (place ()), register, contents⟩
        ⟨some (if contents .count = [] then exit else place ()), register',
          scanned source target tree rest contents⟩ := by
  induction tree with
  | nil =>
    intro rest contents register h
    refine ⟨(contents .count).head?, Within.step ?_⟩
    rw [hcode]
    simp only [scan, TM2.stepAux, h, Tree.word, List.cons_append, List.nil_append, List.head?_cons, List.tail_cons]
    simp only [Function.update_apply, hsource.symm, htarget.symm, hne.symm, ite_false, Option.some.injEq,
      Bool.false_eq_true, beq_iff_eq, cond_eq_ite]
    congr 1
    · cases contents .count <;> simp
    · funext stack
      simp only [scanned, Function.update_apply, Tree.word, List.reverse_singleton, List.singleton_append]
      split_ifs <;> simp_all
  | cons first rest' hfirst hrest =>
    intro rest contents register h
    set pushed : Contents := fun stack => if stack = source then first.word ++ (rest'.word ++ rest)
      else if stack = target then true :: contents target
      else if stack = .count then true :: contents .count else contents stack with hpushed
    have hstep : Within machine 1 ⟨some (place ()), register, contents⟩ ⟨some (place ()), some true, pushed⟩ := by
      refine Within.step ?_
      rw [hcode]
      simp only [scan, TM2.stepAux, h, Tree.word, List.cons_append, List.head?_cons, List.tail_cons, beq_self_eq_true,
        Bool.cond_true]
      congr 1
      funext stack
      simp only [hpushed, Function.update_apply]
      split_ifs <;> simp_all
    obtain ⟨register₁, h₁⟩ := hfirst (rest'.word ++ rest) pushed (some true) (by simp [hpushed])
    obtain ⟨register₂, h₂⟩ := hrest rest (scanned source target first (rest'.word ++ rest) pushed) register₁
      (by simp [scanned])
    refine ⟨register₂, ?_⟩
    have hcount : pushed .count = true :: contents .count := by simp [hpushed, hsource.symm, htarget.symm]
    have hcount' : scanned source target first (rest'.word ++ rest) pushed .count = contents .count := by
      simp [scanned, hcount, hsource.symm, htarget.symm]
    rw [hcount, ite_eq_right (List.cons_ne_nil _ _)] at h₁
    rw [hcount'] at h₂
    have hfinal : scanned source target rest' rest (scanned source target first (rest'.word ++ rest) pushed) =
        scanned source target (first.cons rest') rest contents := by
      funext stack
      simp only [scanned, hpushed, Tree.word, hsource.symm, htarget.symm, hne.symm, ite_true, ite_false]
      split_ifs <;> simp
    rw [hfinal] at h₂
    exact (hstep.trans (h₁.trans h₂)).mono (by simp only [Tree.size]; omega)

theorem Runs.scan {source target : Stack} (hne : source ≠ target) (hsource : source ≠ .count)
    (htarget : target ≠ .count)
    {tree : Tree} {rest : List Bool} {before after : Contents} (h : before source = tree.word ++ rest)
    (hcount : before .count = []) (hafter : after = scanned source target tree rest before) :
    Runs (scan source target) tree.size before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  have := scan_loop hne hsource htarget (hcode ()) tree rest before register h
  rwa [hcount, ite_eq_left rfl, ← hafter] at this

/-! ### One stack into others -/

/-- Empty the stack `source` into each stack of `targets`. The symbols arrive in the reverse order. -/
def pour (source : Stack) (targets : List Stack) : Program where
  Label := Unit
  start := ()
  code place exit _ :=
    .pop source (fun _ symbol => symbol) <| .branch (fun register => register.isSome)
      (targets.foldr (fun target code => .push target (fun register => register.getD false) code)
        (.goto fun _ => place ()))
      (.goto fun _ => exit)

theorem stepAux_pushes {Whole : Type} (next : Whole) (symbol : Bool) (targets : List Stack) (hnodup : targets.Nodup) :
    ∀ contents : Contents, TM2.stepAux (targets.foldr
      (fun target code => .push target (fun register => register.getD false) code)
      (.goto fun _ => next) : StackCode Whole) (some symbol) contents =
        ⟨some next, some symbol, fun stack => if stack ∈ targets then symbol :: contents stack
          else contents stack⟩ := by
  induction targets with
  | nil => intro contents; simp
  | cons target targets ih =>
    intro contents
    obtain ⟨hnotMem, hnodup'⟩ := List.nodup_cons.1 hnodup
    simp only [List.foldr_cons, TM2.stepAux, ih hnodup', Option.getD_some]
    congr 1
    funext stack
    by_cases hstack : stack = target
    · subst hstack
      simp [hnotMem]
    · simp [hstack]

theorem Runs.pour {source : Stack} {targets : List Stack} (hnodup : targets.Nodup) (hsource : source ∉ targets)
    {symbols : List Bool} {before after : Contents} (h : before source = symbols)
    (hafter : after = fun stack => if stack = source then [] else
      if stack ∈ targets then symbols.reverse ++ before stack else before stack) :
    Runs (pour source targets) (symbols.length + 1) before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  refine ⟨none, ?_⟩
  subst hafter
  have hcode := hcode ()
  change machine (place ()) = _ at hcode
  change Within machine _ ⟨some (place ()), _, _⟩ _
  induction symbols generalizing before register with
  | nil =>
    refine Within.step ?_
    rw [hcode]
    simp only [PolynomialTime.pour, TM2.stepAux, h, List.head?_nil, Option.isSome_none, Bool.cond_false, List.tail_nil]
    congr 1
    funext stack
    by_cases hstack : stack = source <;> simp [hstack]
  | cons symbol symbols ih =>
    have hstep : Within machine 1 ⟨some (place ()), register, before⟩ ⟨some (place ()), some symbol, fun stack =>
        if stack = source then symbols else if stack ∈ targets then symbol :: before stack else before stack⟩ := by
      refine Within.step ?_
      rw [hcode]
      simp only [PolynomialTime.pour, TM2.stepAux, h, List.head?_cons, Option.isSome_some, Bool.cond_true,
          List.tail_cons]
      rw [stepAux_pushes _ _ _ hnodup]
      congr 1
      funext stack
      by_cases hstack : stack = source <;> simp [hstack, hsource]
    have hrest := ih (register := some symbol) (before := fun stack =>
        if stack = source then symbols else if stack ∈ targets then symbol :: before stack else before stack)
      (by simp)
    refine ((hstep.trans hrest).mono (by simp only [List.length_cons]; omega)).congr_after ?_
    funext stack
    by_cases hstack : stack = source
    · simp [hstack]
    · by_cases hmem : stack ∈ targets <;> simp [hstack, hmem]

/-! ### The other parts -/

/-- Push one symbol. -/
def pushSymbol (stack : Stack) (symbol : Bool) : Program where
  Label := Unit
  start := ()
  code _ exit _ := .push stack (fun _ => symbol) <| .goto fun _ => exit

theorem Runs.pushSymbol {stack : Stack} {symbol : Bool} {before after : Contents}
    (hafter : after = Function.update before stack (symbol :: before stack)) :
    Runs (pushSymbol stack symbol) 1 before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  refine ⟨register, Within.step ?_⟩
  rw [hcode, hafter]
  rfl

/-- Pop one symbol. -/
def popSymbol (stack : Stack) : Program where
  Label := Unit
  start := ()
  code _ exit _ := .pop stack (fun _ symbol => symbol) <| .goto fun _ => exit

theorem Runs.popSymbol {stack : Stack} {before after : Contents}
    (hafter : after = Function.update before stack (before stack).tail) :
    Runs (popSymbol stack) 1 before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  refine ⟨(before stack).head?, Within.step ?_⟩
  rw [hcode, hafter]
  rfl

/-- Run one program, then another one. -/
def seq (first second : Program) : Program where
  Label := first.Label ⊕ second.Label
  start := .inl first.start
  code place exit := Sum.elim (first.code (place ∘ .inl) (place (.inr second.start)))
    (second.code (place ∘ .inr) exit)

theorem Runs.seq {first second : Program} {time time' : ℕ} {before middle after : Contents}
    (h : Runs first time before middle) (h' : Runs second time' middle after) :
    Runs (seq first second) (time + time') before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  obtain ⟨register₁, h₁⟩ := h.run machine (place ∘ .inl) (place (.inr second.start)) (fun label => hcode (.inl label))
    register
  obtain ⟨register₂, h₂⟩ := h'.run machine (place ∘ .inr) exit (fun label => hcode (.inr label)) register₁
  exact ⟨register₂, h₁.trans h₂⟩

/-- Run one program if the tree on `main` is a leaf, and another one if it is an inner node. -/
def choose (leaf inner : Program) : Program where
  Label := Option (leaf.Label ⊕ inner.Label)
  start := none
  code place exit label := label.elim
    (.peek .main (fun _ symbol => symbol) <| .branch (fun register => register == some true)
      (.goto fun _ => place (some (.inr inner.start))) (.goto fun _ => place (some (.inl leaf.start))))
    (Sum.elim (leaf.code (place ∘ some ∘ .inl) exit) (inner.code (place ∘ some ∘ .inr) exit))

theorem Runs.choose_leaf {leaf inner : Program} {time : ℕ} {before after : Contents} {rest : List Bool}
    (hmain : before .main = false :: rest) (h : Runs leaf time before after) :
    Runs (choose leaf inner) (1 + time) before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  obtain ⟨register', h'⟩ := h.run machine (place ∘ some ∘ .inl) exit (fun label => hcode (some (.inl label)))
      (some false)
  refine ⟨register', (Within.step ?_).trans h'⟩
  rw [show (choose leaf inner).start = none from rfl, hcode none]
  simp [choose, hmain]
  rfl

theorem Runs.choose_inner {leaf inner : Program} {time : ℕ} {before after : Contents} {rest : List Bool}
    (hmain : before .main = true :: rest) (h : Runs inner time before after) :
    Runs (choose leaf inner) (1 + time) before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  obtain ⟨register', h'⟩ := h.run machine (place ∘ some ∘ .inr) exit (fun label => hcode (some (.inr label)))
      (some true)
  refine ⟨register', (Within.step ?_).trans h'⟩
  rw [show (choose leaf inner).start = none from rfl, hcode none]
  simp [choose, hmain]
  rfl

/-- Run the program again and again, while the tree on `main` is a pair whose first part is an inner node. -/
def loop (body : Program) : Program where
  Label := Option body.Label
  start := none
  code place exit label := label.elim
    (.pop .main (fun _ symbol => symbol) <| .branch (fun register => register == some true)
      (.peek .main (fun _ symbol => symbol) <| .push .main (fun _ => true) <|
        .branch (fun register => register == some true) (.goto fun _ => place (some body.start)) (.goto fun _ => exit))
      (.push .main (fun _ => false) <| .goto fun _ => exit))
    (body.code (place ∘ some) (place none))

theorem Runs.loop_end {body : Program} {contents : Contents} {rest : List Bool}
    (hmain : contents .main = true :: false :: rest) : Runs (loop body) 1 contents contents := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  refine ⟨some false, Within.step ?_⟩
  rw [show (loop body).start = none from rfl, hcode none]
  have hsame : Function.update contents .main (true :: false :: rest) = contents := by
    rw [← hmain, Function.update_eq_self]
  simp [loop, hmain, hsame]

theorem Runs.loop_step {body : Program} {time time' : ℕ} {before middle after : Contents} {rest : List Bool}
    (hmain : before .main = true :: true :: rest) (h : Runs body time before middle)
    (h' : Runs (loop body) time' middle after) : Runs (loop body) (1 + time + time') before after := by
  refine ⟨fun {Whole} machine place exit hcode register => ?_⟩
  obtain ⟨register₁, h₁⟩ := h.run machine (place ∘ some) (place none) (fun label => hcode (some label)) (some true)
  obtain ⟨register₂, h₂⟩ := h'.run machine place exit hcode register₁
  refine ⟨register₂, ((Within.step ?_).trans h₁).trans h₂⟩
  rw [show (loop body).start = none from rfl, hcode none]
  have hsame : Function.update before .main (true :: true :: rest) = before := by
    rw [← hmain, Function.update_eq_self]
  simp [loop, hmain, hsame]
  rfl

end EBaMlProofs.PolynomialTime
