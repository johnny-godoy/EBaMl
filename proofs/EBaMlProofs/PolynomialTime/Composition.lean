import EBaMlProofs.PolynomialTime.Bounds
import Mathlib.Computability.TuringMachine.Computable
import Mathlib.Algebra.Polynomial.Eval.Degree

/-!
# The composition of two machines with a polynomial running time

Mathlib defines the functions that a machine of the kind `TM2` computes in polynomial time (`TM2ComputableInPolyTime`),
and it proves only that the identity is one of them. This file proves that the composition of two such functions is one.

* `composed` is the machine. It has the stacks of both machines and one more stack, `middle`. It runs the first machine,
  moves the output to the input of the second machine through `middle`, and runs the second machine.
* `pushes` bounds the symbols that one step adds to a stack, so the output of a machine is at most linear in its time.
* `comp_nonempty` is the result.
-/

open Turing

namespace EBaMlProofs.PolynomialTime.Composition

variable (first second : FinTM2) (Symbol : Type) (output : first.Γ first.k₁ ≃ Symbol)
  (input : second.Γ second.k₀ ≃ Symbol)

/-- The stacks of the composed machine. -/
abbrev Stacks : Type := first.K ⊕ second.K ⊕ Unit

/-- The symbols of each stack of the composed machine. -/
abbrev Symbols : Stacks first second → Type
  | .inl stack => first.Γ stack
  | .inr (.inl stack) => second.Γ stack
  | .inr (.inr _) => Symbol

/-- The labels: the ones of both machines, and two loops that move the output of the first machine. -/
abbrev Labels : Type := first.Λ ⊕ second.Λ ⊕ Bool

/-- The registers: the ones of both machines, and the symbol that a loop moves. -/
abbrev Registers : Type := first.σ × second.σ × Option Symbol

/-- The statements of the composed machine. -/
abbrev Statement : Type := TM2.Stmt (Symbols first second Symbol) (Labels first second) (Registers first second Symbol)

variable {first second Symbol}

/-- A statement of the first machine. At the end, it goes to the loop that moves the output. -/
def liftFirst : TM2.Stmt first.Γ first.Λ first.σ → Statement first second Symbol
  | .push stack symbol next => .push (.inl stack) (fun register => symbol register.1) (liftFirst next)
  | .peek stack read next => .peek (.inl stack) (fun register symbol => (read register.1 symbol, register.2))
      (liftFirst next)
  | .pop stack read next => .pop (.inl stack) (fun register symbol => (read register.1 symbol, register.2))
      (liftFirst next)
  | .load change next => .load (fun register => (change register.1, register.2)) (liftFirst next)
  | .branch test yes no => .branch (fun register => test register.1) (liftFirst yes) (liftFirst no)
  | .goto label => .goto fun register => .inl (label register.1)
  | .halt => .goto fun _ => .inr (.inr false)

/-- A statement of the second machine. -/
def liftSecond : TM2.Stmt second.Γ second.Λ second.σ → Statement first second Symbol
  | .push stack symbol next => .push (.inr (.inl stack)) (fun register => symbol register.2.1) (liftSecond next)
  | .peek stack read next => .peek (.inr (.inl stack))
      (fun register symbol => (register.1, read register.2.1 symbol, register.2.2)) (liftSecond next)
  | .pop stack read next => .pop (.inr (.inl stack))
      (fun register symbol => (register.1, read register.2.1 symbol, register.2.2)) (liftSecond next)
  | .load change next => .load (fun register => (register.1, change register.2.1, register.2.2)) (liftSecond next)
  | .branch test yes no => .branch (fun register => test register.2.1) (liftSecond yes) (liftSecond no)
  | .goto label => .goto fun register => .inr (.inl (label register.2.1))
  | .halt => .halt

/-- Push the symbol in the register on a stack. A symbol in the register shows that the alphabet is not empty. -/
noncomputable def pushMoved (stack : Stacks first second) (toStack : Symbol → Symbols first second Symbol stack)
    (next : Statement first second Symbol) : Statement first second Symbol := by
  classical
  exact if h : Nonempty Symbol then .push stack (fun register => toStack (register.2.2.getD h.some)) next else next

/-- The code of the composed machine. -/
noncomputable def code : Labels first second → Statement first second Symbol
  | .inl label => liftFirst (first.m label)
  | .inr (.inl label) => liftSecond (second.m label)
  | .inr (.inr false) =>
      .pop (.inl first.k₁) (fun register symbol => (register.1, register.2.1, symbol.map output)) <|
        .branch (fun register => register.2.2.isSome)
          (pushMoved (.inr (.inr ())) (fun symbol => symbol) (.goto fun _ => .inr (.inr false)))
          (.goto fun _ => .inr (.inr true))
  | .inr (.inr true) =>
      .pop (.inr (.inr ())) (fun register symbol => (register.1, register.2.1, symbol)) <|
        .branch (fun register => register.2.2.isSome)
          (pushMoved (.inr (.inl second.k₀)) input.symm (.goto fun _ => .inr (.inr true)))
          (.goto fun _ => .inr (.inl second.main))

/-- The contents of the stacks of the composed machine. -/
def join (stacks₁ : ∀ k, List (first.Γ k)) (stacks₂ : ∀ k, List (second.Γ k)) (middle : List Symbol) :
    ∀ k, List (Symbols first second Symbol k)
  | .inl stack => stacks₁ stack
  | .inr (.inl stack) => stacks₂ stack
  | .inr (.inr ()) => middle

theorem update_join_inl (stacks₁ : ∀ k, List (first.Γ k)) (stacks₂ : ∀ k, List (second.Γ k)) (middle : List Symbol)
    (stack : first.K) (content : List (first.Γ stack)) :
    Function.update (join stacks₁ stacks₂ middle) (.inl stack) content =
      join (Function.update stacks₁ stack content) stacks₂ middle := by
  funext k
  rcases k with k | k | k
  · by_cases h : k = stack
    · subst h; simp [join]
    · rw [Function.update_of_ne (by simpa using h)]; simp [join, h]
  · rw [Function.update_of_ne (by simp)]; rfl
  · rw [Function.update_of_ne (by simp)]; rfl

theorem update_join_inr (stacks₁ : ∀ k, List (first.Γ k)) (stacks₂ : ∀ k, List (second.Γ k)) (middle : List Symbol)
    (stack : second.K) (content : List (second.Γ stack)) :
    Function.update (join stacks₁ stacks₂ middle) (.inr (.inl stack)) content =
      join stacks₁ (Function.update stacks₂ stack content) middle := by
  funext k
  rcases k with k | k | k
  · rw [Function.update_of_ne (by simp)]; rfl
  · by_cases h : k = stack
    · subst h; simp [join]
    · rw [Function.update_of_ne (by simpa using h)]; simp [join, h]
  · rw [Function.update_of_ne (by simp)]; rfl

theorem update_join_middle (stacks₁ : ∀ k, List (first.Γ k)) (stacks₂ : ∀ k, List (second.Γ k))
    (middle content : List Symbol) :
    Function.update (join stacks₁ stacks₂ middle) (.inr (.inr ())) content = join stacks₁ stacks₂ content := by
  funext k
  rcases k with k | k | k
  · rw [Function.update_of_ne (by simp)]; rfl
  · rw [Function.update_of_ne (by simp)]; rfl
  · simp [join]

/-- The configuration of the composed machine while the first machine runs. -/
def duringFirst (register₂ : second.σ) (moved : Option Symbol) (stacks₂ : ∀ k, List (second.Γ k)) (middle : List Symbol)
    (config : first.Cfg) : TM2.Cfg (Symbols first second Symbol) (Labels first second)
        (Registers first second Symbol) :=
  ⟨some (config.l.elim (.inr (.inr false)) .inl), (config.var, register₂, moved), join config.stk stacks₂ middle⟩

/-- The configuration of the composed machine while the second machine runs. -/
def duringSecond (register₁ : first.σ) (moved : Option Symbol) (stacks₁ : ∀ k, List (first.Γ k)) (middle : List Symbol)
    (config : second.Cfg) :
    TM2.Cfg (Symbols first second Symbol) (Labels first second) (Registers first second Symbol) :=
  ⟨config.l.map fun label => .inr (.inl label), (register₁, config.var, moved), join stacks₁ config.stk middle⟩

theorem stepAux_liftFirst (statement : TM2.Stmt first.Γ first.Λ first.σ) (register₂ : second.σ) (moved : Option Symbol)
    (stacks₂ : ∀ k, List (second.Γ k)) (middle : List Symbol) :
    ∀ (register : first.σ) (stacks₁ : ∀ k, List (first.Γ k)),
      TM2.stepAux (liftFirst statement) (register, register₂, moved) (join stacks₁ stacks₂ middle) =
        duringFirst register₂ moved stacks₂ middle (TM2.stepAux statement register stacks₁) := by
  induction statement with
  | push stack symbol next ih =>
    intro register stacks₁
    simp only [liftFirst, TM2.stepAux]
    rw [update_join_inl]
    exact ih _ _
  | peek stack read next ih => intro register stacks₁; exact ih _ _
  | pop stack read next ih =>
    intro register stacks₁
    simp only [liftFirst, TM2.stepAux]
    rw [update_join_inl]
    exact ih _ _
  | load change next ih => intro register stacks₁; exact ih _ _
  | branch test yes no hyes hno =>
    intro register stacks₁
    simp only [liftFirst, TM2.stepAux]
    cases test register
    · exact hno _ _
    · exact hyes _ _
  | goto label => intro register stacks₁; rfl
  | halt => intro register stacks₁; rfl

theorem stepAux_liftSecond (statement : TM2.Stmt second.Γ second.Λ second.σ) (register₁ : first.σ)
    (moved : Option Symbol) (stacks₁ : ∀ k, List (first.Γ k)) (middle : List Symbol) :
    ∀ (register : second.σ) (stacks₂ : ∀ k, List (second.Γ k)),
      TM2.stepAux (liftSecond statement) (register₁, register, moved) (join stacks₁ stacks₂ middle) =
        duringSecond register₁ moved stacks₁ middle (TM2.stepAux statement register stacks₂) := by
  induction statement with
  | push stack symbol next ih =>
    intro register stacks₂
    simp only [liftSecond, TM2.stepAux]
    rw [update_join_inr]
    exact ih _ _
  | peek stack read next ih => intro register stacks₂; exact ih _ _
  | pop stack read next ih =>
    intro register stacks₂
    simp only [liftSecond, TM2.stepAux]
    rw [update_join_inr]
    exact ih _ _
  | load change next ih => intro register stacks₂; exact ih _ _
  | branch test yes no hyes hno =>
    intro register stacks₂
    simp only [liftSecond, TM2.stepAux]
    cases test register
    · exact hno _ _
    · exact hyes _ _
  | goto label => intro register stacks₂; rfl
  | halt => intro register stacks₂; rfl

variable (first second) in
/-- The step function of the composed machine. -/
noncomputable def composedStep := TM2.step (code (first := first) (second := second) output input)

theorem iterate_none {Config : Type} (step : Config → Option Config) (steps : ℕ) :
    (flip bind step)^[steps] none = none := Function.iterate_fixed rfl steps

/-- A run of the first machine to its end is a run of the composed machine with the same number of steps. -/
theorem run_first (register₂ : second.σ) (moved : Option Symbol) (stacks₂ : ∀ k, List (second.Γ k))
    (middle : List Symbol) (steps : ℕ) : ∀ (config config' : first.Cfg), config'.l = none →
      (flip bind first.step)^[steps] (some config) = some config' →
        (flip bind (composedStep first second output input))^[steps]
          (some (duringFirst register₂ moved stacks₂ middle config)) =
            some (duringFirst register₂ moved stacks₂ middle config') := by
  induction steps with
  | zero =>
    intro config config' _ h
    simp only [Function.iterate_zero, id_eq, Option.some.injEq] at h
    rw [h]
    rfl
  | succ steps ih =>
    intro config config' hend h
    rw [Function.iterate_succ_apply] at h ⊢
    obtain ⟨label, register, contents⟩ := config
    cases label with
    | none =>
      change (flip bind first.step)^[steps] none = _ at h
      rw [iterate_none] at h
      exact absurd h (by simp)
    | some label =>
      have hstep := ih (TM2.stepAux (first.m label) register contents) config' hend h
      rw [← stepAux_liftFirst] at hstep
      exact hstep

/-- A run of the second machine is a run of the composed machine with the same number of steps. -/
theorem run_second (register₁ : first.σ) (moved : Option Symbol) (stacks₁ : ∀ k, List (first.Γ k))
    (middle : List Symbol) (steps : ℕ) : ∀ (config config' : second.Cfg),
      (flip bind second.step)^[steps] (some config) = some config' →
        (flip bind (composedStep first second output input))^[steps]
          (some (duringSecond register₁ moved stacks₁ middle config)) =
            some (duringSecond register₁ moved stacks₁ middle config') := by
  induction steps with
  | zero =>
    intro config config' h
    simp only [Function.iterate_zero, id_eq, Option.some.injEq] at h
    rw [h]
    rfl
  | succ steps ih =>
    intro config config' h
    rw [Function.iterate_succ_apply] at h ⊢
    obtain ⟨label, register, contents⟩ := config
    cases label with
    | none =>
      change (flip bind second.step)^[steps] none = _ at h
      rw [iterate_none] at h
      exact absurd h (by simp)
    | some label =>
      have hstep := ih (TM2.stepAux (second.m label) register contents) config' h
      rw [← stepAux_liftSecond] at hstep
      exact hstep

theorem stepAux_pushMoved (stack : Stacks first second) (toStack : Symbol → Symbols first second Symbol stack)
    (next : Statement first second Symbol) (register₁ : first.σ) (register₂ : second.σ) (symbol : Symbol)
    (contents : ∀ k, List (Symbols first second Symbol k)) :
    TM2.stepAux (pushMoved stack toStack next) (register₁, register₂, some symbol) contents =
      TM2.stepAux next (register₁, register₂, some symbol)
        (Function.update contents stack (toStack symbol :: contents stack)) := by
  have h : Nonempty Symbol := ⟨symbol⟩
  simp [pushMoved, h]

/-- The first loop moves the output of the first machine to the stack `middle`. -/
theorem run_out (register₁ : first.σ) (register₂ : second.σ) (stacks₂ : ∀ k, List (second.Γ k))
    (symbols : List (first.Γ first.k₁)) : ∀ (moved : Option Symbol) (stacks₁ : ∀ k, List (first.Γ k))
      (middle : List Symbol), stacks₁ first.k₁ = symbols →
        (flip bind (composedStep first second output input))^[symbols.length + 1]
          (some ⟨some (.inr (.inr false)), (register₁, register₂, moved), join stacks₁ stacks₂ middle⟩) =
            some ⟨some (.inr (.inr true)), (register₁, register₂, none),
              join (Function.update stacks₁ first.k₁ []) stacks₂ ((symbols.map output).reverse ++ middle)⟩ := by
  induction symbols with
  | nil =>
    intro moved stacks₁ middle h
    have hjoin : join stacks₁ stacks₂ middle (.inl first.k₁) = [] := h
    simp only [List.length_nil, zero_add, Function.iterate_one, flip, Option.bind_eq_bind, Option.bind_some,
      composedStep, TM2.step, code, TM2.stepAux, hjoin]
    simp [update_join_inl]
  | cons symbol symbols ih =>
    intro moved stacks₁ middle h
    have hjoin : join stacks₁ stacks₂ middle (.inl first.k₁) = symbol :: symbols := h
    have hrest := ih (some (output symbol)) (Function.update stacks₁ first.k₁ symbols) (output symbol :: middle)
      (by simp)
    rw [Function.update_idem] at hrest
    rw [List.length_cons, Function.iterate_succ_apply]
    convert hrest using 2
    · simp only [flip, Option.bind_eq_bind, Option.bind_some, composedStep, TM2.step, code, TM2.stepAux, hjoin,
        List.head?_cons, Option.map_some, Option.isSome_some, Bool.cond_true, stepAux_pushMoved, List.tail_cons]
      rw [update_join_inl]
      congr 2
      exact update_join_middle _ _ _ _
    · simp

/-- The second loop moves the stack `middle` to the input of the second machine. -/
theorem run_in (register₁ : first.σ) (register₂ : second.σ) (stacks₁ : ∀ k, List (first.Γ k))
    (symbols : List Symbol) : ∀ (moved : Option Symbol) (stacks₂ : ∀ k, List (second.Γ k)),
        (flip bind (composedStep first second output input))^[symbols.length + 1]
          (some ⟨some (.inr (.inr true)), (register₁, register₂, moved), join stacks₁ stacks₂ symbols⟩) =
            some ⟨some (.inr (.inl second.main)), (register₁, register₂, none),
              join stacks₁ (Function.update stacks₂ second.k₀ ((symbols.map input.symm).reverse ++ stacks₂ second.k₀))
                []⟩ := by
  induction symbols with
  | nil =>
    intro moved stacks₂
    have hjoin : join stacks₁ stacks₂ ([] : List Symbol) (.inr (.inr ())) = [] := rfl
    simp only [List.length_nil, zero_add, Function.iterate_one, flip, Option.bind_eq_bind, Option.bind_some,
      composedStep, TM2.step, code, TM2.stepAux, hjoin]
    simp [update_join_middle]
  | cons symbol symbols ih =>
    intro moved stacks₂
    have hjoin : join stacks₁ stacks₂ (symbol :: symbols) (.inr (.inr ())) = symbol :: symbols := rfl
    have hrest := ih (some symbol) (Function.update stacks₂ second.k₀ (input.symm symbol :: stacks₂ second.k₀))
    rw [Function.update_idem] at hrest
    rw [List.length_cons, Function.iterate_succ_apply]
    convert hrest using 2
    · simp only [flip, Option.bind_eq_bind, Option.bind_some, composedStep, TM2.step, code, TM2.stepAux, hjoin,
        List.head?_cons, Option.isSome_some, Bool.cond_true, stepAux_pushMoved, List.tail_cons]
      rw [update_join_middle, update_join_inr]
      rfl
    · simp

/-! ### The length of the output -/

/-- The most symbols that a statement pushes. -/
def pushes {K : Type} {Γ : K → Type} {Λ σ : Type} : TM2.Stmt Γ Λ σ → ℕ
  | .push _ _ next => pushes next + 1
  | .peek _ _ next => pushes next
  | .pop _ _ next => pushes next
  | .load _ next => pushes next
  | .branch _ yes no => pushes yes + pushes no
  | .goto _ => 0
  | .halt => 0

theorem length_stepAux {K : Type} [DecidableEq K] {Γ : K → Type} {Λ σ : Type} (stack : K) (statement : TM2.Stmt Γ Λ σ) :
    ∀ (register : σ) (contents : ∀ k, List (Γ k)),
      ((TM2.stepAux statement register contents).stk stack).length ≤ (contents stack).length + pushes statement := by
  induction statement with
  | push other symbol next ih =>
    intro register contents
    refine (ih _ _).trans ?_
    by_cases h : stack = other
    · subst h; simp only [Function.update_self, List.length_cons, pushes]; omega
    · rw [Function.update_of_ne h]; simp only [pushes]; omega
  | peek other read next ih => intro register contents; exact ih _ _
  | pop other read next ih =>
    intro register contents
    refine (ih _ _).trans ?_
    by_cases h : stack = other
    · subst h; simp only [Function.update_self, List.length_tail, pushes]; omega
    · rw [Function.update_of_ne h]; simp only [pushes]; omega
  | load change next ih => intro register contents; exact ih _ _
  | branch test yes no hyes hno =>
    intro register contents
    simp only [TM2.stepAux, pushes]
    cases test register
    · exact (hno _ _).trans (by omega)
    · exact (hyes _ _).trans (by omega)
  | goto label => intro register contents; simp [TM2.stepAux, pushes]
  | halt => intro register contents; simp [TM2.stepAux, pushes]

theorem length_run (machine : FinTM2) (stack : machine.K) (steps : ℕ) : ∀ (config config' : machine.Cfg),
    (flip bind machine.step)^[steps] (some config) = some config' →
      (config'.stk stack).length ≤ (config.stk stack).length +
        steps * (letI := machine.ΛFin; ∑ label, pushes (machine.m label)) := by
  let := machine.ΛFin
  induction steps with
  | zero =>
    intro config config' h
    simp only [Function.iterate_zero, id_eq, Option.some.injEq] at h
    simp [h]
  | succ steps ih =>
    intro config config' h
    rw [Function.iterate_succ_apply] at h
    obtain ⟨label, register, contents⟩ := config
    cases label with
    | none =>
      change (flip bind machine.step)^[steps] none = _ at h
      rw [iterate_none] at h
      exact absurd h (by simp)
    | some label =>
      have h₁ := ih (TM2.stepAux (machine.m label) register contents) config' h
      have h₂ := length_stepAux stack (machine.m label) register contents
      have h₃ : pushes (machine.m label) ≤ ∑ label, pushes (machine.m label) :=
        Finset.single_le_sum (f := fun label => pushes (machine.m label)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ _)
      change _ ≤ (contents stack).length + _
      rw [Nat.succ_mul]
      omega

/-! ### The composition -/

variable [Fintype Symbol]

variable (first second) in
/-- The composed machine. -/
noncomputable def composed : FinTM2 :=
  letI := first.kFin
  letI := second.kFin
  letI := first.ΛFin
  letI := second.ΛFin
  letI := first.σFin
  letI := second.σFin
  { K := Stacks first second
    k₀ := .inl first.k₀
    k₁ := .inr (.inl second.k₁)
    Γ := Symbols first second Symbol
    Λ := Labels first second
    main := .inl first.main
    σ := Registers first second Symbol
    initialState := (first.initialState, second.initialState, none)
    Γk₀Fin := first.Γk₀Fin
    m := code output input }

theorem composed_run {word : List (first.Γ first.k₀)} {middle : List Symbol} {result : List (second.Γ second.k₁)}
    {steps steps' : ℕ}
    (h : (flip bind first.step)^[steps] (some (initList first word)) =
      some (haltList first (middle.map output.symm)))
    (h' : (flip bind second.step)^[steps'] (some (initList second (middle.map input.symm))) =
      some (haltList second result)) :
    (flip bind (composed first second output input).step)^[steps' + (middle.length + 1) + (middle.length + 1) + steps]
      (some (initList (composed first second output input) word)) =
        some (haltList (composed first second output input) result) := by
  have hstart : initList (composed first second output input) word =
      duringFirst second.initialState none (fun _ => []) [] (initList first word) := by
    refine congrArg (TM2.Cfg.mk _ _) (funext fun k => ?_)
    rcases k with k | k | k
    · by_cases hk : k = first.k₀
      · subst hk
        simp [join, initList, composed]
        rfl
      · simp [join, initList, composed, hk]
    · simp [join, composed]
    · simp [join, composed]
  have hfinish : haltList (composed first second output input) result =
      duringSecond first.initialState none (fun _ => []) [] (haltList second result) := by
    refine congrArg (TM2.Cfg.mk _ _) (funext fun k => ?_)
    rcases k with k | k | k
    · simp [join, composed]
    · by_cases hk : k = second.k₁
      · subst hk
        simp [join, haltList, composed]
        rfl
      · simp [join, haltList, composed, hk]
    · simp [join, composed]
  have h₁ := run_first output input second.initialState none (fun _ => []) [] steps _ _ rfl h
  have h₂ := run_out output input first.initialState second.initialState (fun _ => []) (middle.map output.symm) none
    (haltList first (middle.map output.symm)).stk [] (by simp [haltList])
  have h₃ := run_in output input first.initialState second.initialState (fun _ => []) middle.reverse none (fun _ => [])
  have h₄ := run_second output input first.initialState none (fun _ => []) [] steps' _ _ h'
  have hempty : Function.update (haltList first (middle.map output.symm)).stk first.k₁ [] = fun _ => [] := by
    funext k
    by_cases hk : k = first.k₁
    · subst hk; simp
    · simp [haltList, hk]
  have hinput : Function.update (fun _ => []) second.k₀
      ((middle.reverse.map input.symm).reverse ++ []) = (initList second (middle.map input.symm)).stk := by
    funext k
    by_cases hk : k = second.k₀
    · subst hk; simp [initList]
    · simp [initList, hk]
  rw [hempty] at h₂
  rw [hinput] at h₃
  simp only [List.map_map, Equiv.self_comp_symm, List.map_id, List.append_nil, List.length_map, List.length_reverse]
    at h₂ h₃
  rw [hstart, hfinish]
  have hadd := Function.iterate_add_apply (flip bind (composedStep first second output input))
  refine (hadd _ _ _).trans ((congrArg (flip bind (composedStep first second output input))^[_] h₁).trans ?_)
  refine (hadd _ _ _).trans ((congrArg (flip bind (composedStep first second output input))^[_] h₂).trans ?_)
  refine (hadd _ _ _).trans ((congrArg (flip bind (composedStep first second output input))^[_] h₃).trans ?_)
  exact h₄

theorem eval_mono (polynomial : Polynomial ℕ) {small large : ℕ} (h : small ≤ large) :
    polynomial.eval small ≤ polynomial.eval large := by
  rw [Polynomial.eval_eq_sum_range, Polynomial.eval_eq_sum_range]
  exact Finset.sum_le_sum fun _ _ => Nat.mul_le_mul_left _ (Nat.pow_le_pow_left h _)

/-- The composition of two functions with a polynomial running time has a polynomial running time. -/
theorem comp_nonempty {Source Middle Target SourceSymbol MiddleSymbol TargetSymbol : Type} [Finite MiddleSymbol]
    {sourceWord : Source → List SourceSymbol} {middleWord : Middle → List MiddleSymbol}
    {targetWord : Target → List TargetSymbol} {f : Source → Middle} {g : Middle → Target}
    (hf : TM2ComputableInPolyTime sourceWord middleWord f) (hg : TM2ComputableInPolyTime middleWord targetWord g) :
    Nonempty (TM2ComputableInPolyTime sourceWord targetWord (g ∘ f)) := by
  have := Fintype.ofFinite MiddleSymbol
  set growth : ℕ := letI := hf.tm.ΛFin; ∑ label, pushes (hf.tm.m label) with hgrowth
  set lengthBound : Polynomial ℕ := .X + hf.time * .C growth with hlengthBound
  refine ⟨{
    tm := composed hf.tm hg.tm hf.outputAlphabet hg.inputAlphabet
    inputAlphabet := hf.inputAlphabet
    outputAlphabet := hg.outputAlphabet
    time := hg.time.comp lengthBound + (lengthBound + 1) + (lengthBound + 1) + hf.time
    outputsFun := fun a => ?_ }⟩
  obtain ⟨⟨steps, hsteps⟩, hle⟩ := hf.outputsFun a
  obtain ⟨⟨steps', hsteps'⟩, hle'⟩ := hg.outputsFun (f a)
  change steps ≤ _ at hle
  change steps' ≤ _ at hle'
  have hlength : (middleWord (f a)).length ≤ lengthBound.eval (sourceWord a).length := by
    have h := length_run hf.tm hf.tm.k₁ steps _ _ hsteps
    change _ ≤ _ + steps * growth at h
    have hout : ((haltList hf.tm ((middleWord (f a)).map hf.outputAlphabet.invFun)).stk hf.tm.k₁).length =
        (middleWord (f a)).length := by simp [haltList]
    have hin : ((initList hf.tm ((sourceWord a).map hf.inputAlphabet.invFun)).stk hf.tm.k₁).length ≤
        (sourceWord a).length := by
      by_cases hk : hf.tm.k₁ = hf.tm.k₀
      · simp only [initList, hk, dite_true]
        generalize_proofs proof
        have hcast : ∀ (k : hf.tm.K) (hk : k = hf.tm.k₀) (proof : List (hf.tm.Γ hf.tm.k₀) = List (hf.tm.Γ k))
            (word : List (hf.tm.Γ hf.tm.k₀)), (cast proof word).length = word.length := by
          intro k hk proof word
          subst hk
          rfl
        refine (hcast _ hk proof.symm _).le.trans (by simp)
      · simp [initList, hk]
    rw [hout] at h
    have hgrow := Nat.mul_le_mul_right growth hle
    simp only [hlengthBound, Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_mul, Polynomial.eval_C]
    omega
  refine ⟨⟨_, composed_run hf.outputAlphabet hg.inputAlphabet hsteps hsteps'⟩, ?_⟩
  have htime := hle'.trans (eval_mono hg.time hlength)
  simp only [Polynomial.eval_add, Polynomial.eval_comp, Polynomial.eval_one]
  omega

end EBaMlProofs.PolynomialTime.Composition
