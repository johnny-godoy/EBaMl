import EBaMlProofs.LocalExplanations.EfficientFunctions
import EBaMlProofs.PolynomialTime.Composition
import EBaMlProofs.PolynomialTime.Lists

/-!
# Polynomial time and NP

This file joins the programs of this topic to the Turing machines of Mathlib, and it gives the class of efficient
functions of `EfficientFunctions.lean` its intended meaning.

* `polynomialTime` is the class of the functions that a machine of the kind `TM2` computes in polynomial time
  (`Turing.TM2ComputableInPolyTime`).
* `treeCode` is the word of the tree of a value, and `PolyTime.efficient` says that each function with the property
  `PolyTime` is in the class for these codes.
* `NP` is the class of the questions with a certificate: a word of polynomial length that a function of the class
  checks. `mem_NP` proves the membership of a question from a function on trees.
-/

open Turing Computability EBaMlProofs.LocalExplanations.Hardness

namespace EBaMlProofs.PolynomialTime

open Data

/-- The functions that a Turing machine computes in polynomial time. -/
def polynomialTime : EfficientFunctions where
  Efficient source target f := Nonempty (TM2ComputableInPolyTime source.encoding.encode target.encoding.encode f)
  identity code := letI := code.finite; ⟨idComputableInPolyTime _⟩
  composition {_ _ _ _ middle _ _ _} := by
    rintro ⟨first⟩ ⟨second⟩
    let := middle.finite
    exact Composition.comp_nonempty first second

open scoped Classical in
/-- The code of a value is the word of its tree. -/
noncomputable def treeCode (Value : Type) [Data Value] : Code Value where
  Symbol := Bool
  finite := inferInstance
  encoding := {
    encode := fun x => (toTree x).word
    decode := fun word => if h : ∃ x : Value, (toTree x).word = word then some h.choose else none
    decode_encode := fun x => by
      have h : ∃ y : Value, (toTree y).word = (toTree x).word := ⟨x, rfl⟩
      rw [dite_eq_left h]
      exact congrArg some (injective (Tree.word_injective h.choose_spec)) }

theorem length_treeCode {Value : Type} [Data Value] (x : Value) :
    ((treeCode Value).encoding.encode x).length = dataSize x := Tree.length_word _

/-- The machine that runs a program and stops. -/
def Program.machine (program : Program) : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Bool
  Λ := Option program.Label
  main := some program.start
  σ := Register
  initialState := none
  m label := label.elim (.load (fun _ => none) .halt) (program.code some none)

theorem initList_machine (program : Program) (word : List Bool) :
    initList program.machine word = ⟨some (some program.start), none, holding word []⟩ := by
  refine congrArg (TM2.Cfg.mk _ _) (funext fun stack => ?_)
  cases stack <;> rfl

theorem haltList_machine (program : Program) (word : List Bool) :
    haltList program.machine word = ⟨none, none, holding word []⟩ := by
  refine congrArg (TM2.Cfg.mk _ _) (funext fun stack => ?_)
  cases stack <;> rfl

/-- A function that a program computes in polynomial time is a function that a Turing machine computes in polynomial
time. -/
theorem PolyTime.efficient {Source Target : Type} [Data Source] [Data Target] {f : Source → Target} (hf : PolyTime f) :
    polynomialTime.Efficient (treeCode Source) (treeCode Target) f := by
  obtain ⟨-, program, time, hcomputes, ⟨power, htime⟩⟩ := hf
  refine ⟨{
    tm := program.machine
    inputAlphabet := Equiv.refl Bool
    outputAlphabet := Equiv.refl Bool
    time := (.X + 2) ^ power + 1
    outputsFun := fun x => ?_ }⟩
  have hrun : ∃ steps ≤ (dataSize x + 2) ^ power + 1,
      (flip bind program.machine.step)^[steps] (some (initList program.machine (toTree x).word)) =
        some (haltList program.machine (toTree (f x)).word) := by
    obtain ⟨register, steps, hsteps, hrun⟩ :=
      (hcomputes x [] []).run program.machine.m some none (fun _ => rfl) none
    refine ⟨1 + steps, by have := htime x; omega, ?_⟩
    rw [initList_machine, haltList_machine, Function.iterate_add_apply]
    rw [List.append_nil, List.append_nil] at hrun
    erw [hrun]
    rfl
  choose steps hsteps hrun using hrun
  refine ⟨⟨steps, ?_⟩, ?_⟩
  · exact (congrArg₂ (fun source target => (flip bind program.machine.step)^[steps]
      (some (initList program.machine source)) = some (haltList program.machine target)) (List.map_id _)
        (List.map_id _)).mpr hrun
  · rw [length_treeCode]
    simpa using hsteps

/-! ### Questions with a certificate -/

/-- The code of a pair: the two words, each with its own symbols. -/
def pairCode {First Second : Type} (first : Code First) (second : Code Second) : Code (First × Second) where
  Symbol := first.Symbol ⊕ second.Symbol
  finite := letI := first.finite; letI := second.finite; inferInstance
  encoding := encodingProd first.encoding second.encoding

/-- The code of a word is the word. -/
def wordCode : Code (List Bool) where
  Symbol := Bool
  finite := inferInstance
  encoding := encodingList Bool

/-- The class NP: a question has the answer yes iff some word of polynomial length passes a check that runs in
polynomial time. The certificates are all words, so the check must also reject each word that means nothing. -/
def NP : Set Question := {question | ∃ (bound : Polynomial ℕ) (check : question.Instance × List Bool → Bool),
  polynomialTime.Efficient (pairCode question.code wordCode) (treeCode Bool) check ∧
    ∀ x, question.Yes x ↔ ∃ certificate : List Bool,
      certificate.length ≤ bound.eval (question.code.encoding.encode x).length ∧ check (x, certificate) = true}

/-- The stacks of the machine that changes the code of a pair. -/
inductive PairStack
  /-- The input. -/
  | source
  /-- The symbols of the result in the reverse order. -/
  | middle
  /-- The output. -/
  | target
  deriving DecidableEq

instance : Fintype PairStack := ⟨{.source, .middle, .target}, fun stack => by cases stack <;> decide⟩

/-- The symbols of each stack. -/
abbrev PairSymbols : PairStack → Type
  | .source => Bool ⊕ Bool
  | _ => Bool

/-- The code of the machine. The first loop reads the input. A symbol of the first word stays, and a symbol of the
second word becomes an item of a list. The second loop puts the symbols in order. -/
def pairMachineCode : Bool → TM2.Stmt PairSymbols Bool (Option (Bool ⊕ Bool))
  | true => .pop .source (fun _ symbol => symbol) <| .branch (fun register => register.isSome)
      (.branch (fun register => register.any Sum.isLeft)
        (.push .middle (fun register => (register.bind Sum.getLeft?).getD false) <| .goto fun _ => true)
        (.push .middle (fun _ => true) <| .branch (fun register => (register.bind Sum.getRight?).getD false)
          (.push .middle (fun _ => true) <| .push .middle (fun _ => false) <| .push .middle (fun _ => false) <|
            .goto fun _ => true)
          (.push .middle (fun _ => false) <| .goto fun _ => true)))
      (.push .middle (fun _ => false) <| .goto fun _ => false)
  | false => .pop .middle (fun _ symbol => symbol.map .inl) <| .branch (fun register => register.isSome)
      (.push .target (fun register => (register.bind Sum.getLeft?).getD false) <| .goto fun _ => false)
      (.push .target (fun _ => true) .halt)

/-- The machine that changes the code of a pair. -/
def pairMachine : FinTM2 where
  K := PairStack
  k₀ := .source
  k₁ := .target
  Γ := PairSymbols
  Λ := Bool
  main := true
  σ := Option (Bool ⊕ Bool)
  initialState := none
  Γk₀Fin := inferInstanceAs (Fintype (Bool ⊕ Bool))
  m := pairMachineCode

/-- The contents of the three stacks. -/
def pairStacks (source : List (Bool ⊕ Bool)) (middle target : List Bool) : ∀ stack, List (PairSymbols stack)
  | .source => source
  | .middle => middle
  | .target => target

@[simp] theorem update_source (source source' : List (Bool ⊕ Bool)) (middle target : List Bool) :
    Function.update (pairStacks source middle target) .source source' = pairStacks source' middle target := by
  funext stack; cases stack <;> rfl

@[simp] theorem update_middle (source : List (Bool ⊕ Bool)) (middle middle' target : List Bool) :
    Function.update (pairStacks source middle target) .middle middle' = pairStacks source middle' target := by
  funext stack; cases stack <;> rfl

@[simp] theorem update_target (source : List (Bool ⊕ Bool)) (middle target target' : List Bool) :
    Function.update (pairStacks source middle target) .target target' = pairStacks source middle target' := by
  funext stack; cases stack <;> rfl

/-- The symbols of the result for one symbol of the input. -/
def pairImage : Bool ⊕ Bool → List Bool
  | .inl symbol => [symbol]
  | .inr symbol => true :: (toTree symbol).word

theorem pairMachine_read (source : List (Bool ⊕ Bool)) : ∀ register middle,
    (flip bind (TM2.step pairMachineCode))^[source.length + 1]
      (some ⟨some true, register, pairStacks source middle []⟩) =
        some ⟨some false, none, pairStacks [] (false :: ((source.flatMap pairImage).reverse ++ middle)) []⟩ := by
  induction source with
  | nil =>
    intro register middle
    have h : ∀ holding', holding' = pairStacks [] middle [] → holding' .source = [] := by rintro _ rfl; rfl
    simp [flip, TM2.step, pairMachineCode, h _ rfl, pairStacks.eq_2]
  | cons symbol source ih =>
    intro register middle
    have h : pairStacks (symbol :: source) middle [] .source = symbol :: source := rfl
    rw [List.length_cons, Function.iterate_succ_apply]
    have hmiddle : ∀ content, pairStacks source content [] .middle = content := fun _ => rfl
    rcases symbol with symbol | symbol
    · convert ih (some (.inl symbol)) (symbol :: middle) using 2
      · simp [flip, TM2.step, pairMachineCode, h, hmiddle]
      · simp [pairImage]
    · cases symbol
      · convert ih (some (.inr false)) (false :: true :: middle) using 2
        · simp [flip, TM2.step, pairMachineCode, h, hmiddle]
        · simp [pairImage, toTree, Tree.word]
      · convert ih (some (.inr true)) (false :: false :: true :: true :: middle) using 2
        · simp [flip, TM2.step, pairMachineCode, h, hmiddle]
        · simp [pairImage, toTree, Tree.word]

theorem pairMachine_write (middle : List Bool) : ∀ register target,
    (flip bind (TM2.step pairMachineCode))^[middle.length + 1]
      (some ⟨some false, register, pairStacks [] middle target⟩) =
        some ⟨none, none, pairStacks [] [] (true :: (middle.reverse ++ target))⟩ := by
  induction middle with
  | nil =>
    intro register target
    have h : pairStacks [] [] target .middle = [] := rfl
    have h' : pairStacks [] [] target .target = target := rfl
    simp [flip, TM2.step, pairMachineCode, h, h']
  | cons symbol middle ih =>
    intro register target
    have h : pairStacks [] (symbol :: middle) target .middle = symbol :: middle := rfl
    have h' : pairStacks [] middle target .target = target := rfl
    rw [List.length_cons, Function.iterate_succ_apply]
    convert ih (some (.inl symbol)) (symbol :: target) using 2
    · simp [flip, TM2.step, pairMachineCode, h, h']
    · simp

theorem flatMap_pairImage (first : Tree) (second : List Bool) :
    true :: ((first.word.map Sum.inl ++ second.map Sum.inr).flatMap pairImage ++ [false]) =
      (Tree.cons first (toTree second)).word := by
  have h₁ : ∀ word : List Bool, (word.map Sum.inl).flatMap pairImage = word := by
    intro word; induction word <;> simp_all [pairImage]
  have h₂ : (second.map Sum.inr).flatMap pairImage ++ [false] = (toTree second).word := by
    induction second with
    | nil => rfl
    | cons head tail ih =>
      rw [List.map_cons, List.flatMap_cons, List.append_assoc, ih]
      rfl
  rw [List.flatMap_append, h₁, List.append_assoc, h₂]
  rfl

/-- The code of a pair of a tree and a word becomes the code of one tree in polynomial time. -/
theorem pair_efficient (Value : Type) [Data Value] :
    polynomialTime.Efficient (pairCode (treeCode Value) wordCode) (treeCode (Value × List Bool)) id := by
  refine ⟨{
    tm := pairMachine
    inputAlphabet := Equiv.refl _
    outputAlphabet := Equiv.refl Bool
    time := 5 * .X + 3
    outputsFun := fun x => ?_ }⟩
  set source : List (Bool ⊕ Bool) := (toTree x.1).word.map Sum.inl ++ x.2.map Sum.inr with hsource
  have hinput : List.map (Equiv.refl _).invFun ((pairCode (treeCode Value) wordCode).encoding.encode x) = source :=
    List.map_id _
  have houtput : List.map (Equiv.refl Bool).invFun ((treeCode (Value × List Bool)).encoding.encode (id x)) =
      true :: (source.flatMap pairImage ++ [false]) := by
    rw [hsource, flatMap_pairImage]
    exact List.map_id _
  have hlength : (source.flatMap pairImage).length ≤ 4 * source.length := by
    have : ∀ symbol, (pairImage symbol).length ≤ 4 := by decide
    generalize source = word
    induction word with
    | nil => simp
    | cons head tail ih =>
      have := this head
      simp only [List.flatMap_cons, List.length_append, List.length_cons]
      omega
  have hread := pairMachine_read source none []
  have hwrite := pairMachine_write (false :: ((source.flatMap pairImage).reverse ++ [])) none []
  refine ⟨⟨(false :: ((source.flatMap pairImage).reverse ++ [])).length + 1 + (source.length + 1), ?_⟩, ?_⟩
  · have hstart : initList pairMachine source = ⟨some true, none, pairStacks source [] []⟩ := by
      refine congrArg (TM2.Cfg.mk _ _) (funext fun stack => ?_)
      cases stack <;> rfl
    have hfinish : haltList pairMachine (true :: (source.flatMap pairImage ++ [false])) =
        ⟨none, none, pairStacks [] [] (true :: (source.flatMap pairImage ++ [false]))⟩ := by
      refine congrArg (TM2.Cfg.mk _ _) (funext fun stack => ?_)
      cases stack <;> rfl
    erw [hinput, houtput]
    change _ = some (haltList pairMachine (true :: (source.flatMap pairImage ++ [false])))
    rw [hstart, hfinish, Function.iterate_add_apply]
    erw [hread, hwrite]
    simp
    rfl
  · have hlen : ((pairCode (treeCode Value) wordCode).encoding.encode x).length = source.length := rfl
    rw [hlen]
    simp only [List.length_cons, List.length_append, List.length_reverse, List.length_nil, Polynomial.eval_add,
      Polynomial.eval_mul, Polynomial.eval_X, Polynomial.eval_ofNat]
    omega

/-- A question about trees is in NP if a function with a polynomial running time accepts only right certificates, and if
each instance with the answer yes has a certificate whose length a power of the size bounds. -/
theorem mem_NP {Instance : Type} [Data Instance] {Yes : Instance → Prop} {check : Instance × List Bool → Bool}
    (hcheck : PolyTime check) {bound : Instance → ℕ} (hbound : Bounded dataSize bound)
    (hsound : ∀ x certificate, check (x, certificate) = true → Yes x)
    (hcomplete : ∀ x, Yes x → ∃ certificate : List Bool,
      certificate.length ≤ bound x ∧ check (x, certificate) = true) :
    (⟨Instance, treeCode Instance, Yes⟩ : Question) ∈ NP := by
  obtain ⟨power, hpower⟩ := hbound
  refine ⟨(.X + 2) ^ power, check, polynomialTime.composition (pair_efficient Instance) hcheck.efficient, fun x =>
    ⟨fun h => ?_, fun ⟨certificate, _, h⟩ => hsound x certificate h⟩⟩
  obtain ⟨certificate, hlength, h⟩ := hcomplete x h
  refine ⟨certificate, hlength.trans ((hpower x).trans_eq ?_), h⟩
  change _ = Polynomial.eval ((treeCode Instance).encoding.encode x).length _
  rw [length_treeCode]
  simp

end EBaMlProofs.PolynomialTime
