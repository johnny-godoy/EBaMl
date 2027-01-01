import EBaMlProofs.PolynomialTime.Functions

/-!
# Functions on lists with a polynomial running time

Each function of this file is a fold, so `PolyTime.foldl` gives its running time. The work is the bound for the size of
the accumulator.

* `dataSize_cons`, `dataSize_append` and `dataSize_le_of_forall` give the size of a list.
* `PolyTime.reverse`, `PolyTime.append`, `PolyTime.map`, `PolyTime.foldr`, `PolyTime.zip` and `PolyTime.all` are the
  functions.
* `transduce` reads a list with a state and writes one item for each item. The arithmetic of binary numbers uses it.
-/

namespace EBaMlProofs.PolynomialTime

open Data

variable {Input Item Other Output : Type} [Data Input] [Data Item] [Data Other] [Data Output]

theorem dataSize_pos (x : Item) : 0 < dataSize x := Tree.size_pos _

@[simp]
theorem dataSize_nil : dataSize ([] : List Item) = 1 := rfl

@[simp]
theorem dataSize_cons (head : Item) (tail : List Item) :
    dataSize (head :: tail) = 1 + dataSize head + dataSize tail := rfl

theorem dataSize_append (first second : List Item) :
    dataSize (first ++ second) + 1 = dataSize first + dataSize second := by
  induction first with
  | nil => simp [Nat.add_comm]
  | cons head tail ih => simp only [List.cons_append, dataSize_cons]; omega

theorem dataSize_reverse (list : List Item) : dataSize list.reverse = dataSize list := by
  induction list with
  | nil => rfl
  | cons head tail ih =>
    have := dataSize_append tail.reverse [head]
    simp only [List.reverse_cons, dataSize_cons, dataSize_nil] at this ⊢
    omega

theorem dataSize_prefix {first second : List Item} (h : first <+: second) : dataSize first ≤ dataSize second := by
  obtain ⟨rest, rfl⟩ := h
  have := dataSize_append first rest
  have := dataSize_pos rest
  omega

theorem dataSize_mem {item : Item} {list : List Item} (h : item ∈ list) : dataSize item ≤ dataSize list := by
  induction list with
  | nil => simp at h
  | cons head tail ih =>
    simp only [dataSize_cons]
    rcases List.mem_cons.1 h with rfl | h
    · omega
    · have := ih h
      omega

theorem dataSize_le_of_forall {list : List Item} {bound : ℕ} (h : ∀ item ∈ list, dataSize item ≤ bound) :
    dataSize list ≤ 1 + list.length * (1 + bound) := by
  induction list with
  | nil => simp
  | cons head tail ih =>
    have h₁ := ih fun item hitem => h item (List.mem_cons_of_mem _ hitem)
    have h₂ := h head List.mem_cons_self
    simp only [dataSize_cons, List.length_cons, Nat.succ_mul]
    omega

/-- A function whose tree is the tree of another function. -/
theorem PolyTime.congr_tree {f : Input → Output} {g : Input → Other} (hf : PolyTime f)
    (h : ∀ x, toTree (g x) = toTree (f x)) : PolyTime g := by
  obtain ⟨hsize, program, time, hcomputes, htime⟩ := hf
  refine ⟨hsize.mono fun x => (congrArg Tree.size (h x)).le, program, time, fun x main save => ?_, htime⟩
  rw [h]
  exact hcomputes x main save

/-- A Boolean input has two cases. -/
theorem PolyTime.bool_cases {f : Bool × Input → Output} (hfalse : PolyTime fun x => f (false, x))
    (htrue : PolyTime fun x => f (true, x)) : PolyTime f := by
  have h : f = fun x => if x.1 = true then f (true, x.2) else f (false, x.2) := by
    funext ⟨flag, x⟩
    cases flag <;> rfl
  rw [h]
  exact PolyTime.ite PolyTime.fst' (htrue.comp PolyTime.snd') (hfalse.comp PolyTime.snd')

@[fun_prop]
theorem PolyTime.reverse {list : Input → List Item} (h : PolyTime list) : PolyTime fun x => (list x).reverse := by
  have hfold : ∀ (items start : List Item), items.foldl (fun done item => item :: done) start =
      items.reverse ++ start := by
    intro items
    induction items with
    | nil => intro start; rfl
    | cons head tail ih => intro start; simp [ih]
  have := PolyTime.foldl (step := fun _ done item => item :: done) h (PolyTime.const ([] : List Item)) (by fun_prop)
    ⟨_, h.size, fun x done hdone => by
      rw [hfold, List.append_nil, dataSize_reverse]
      exact dataSize_prefix hdone⟩
  simpa [hfold] using this

/-- The right fold. Each value of the accumulator needs a polynomial bound for its size. -/
theorem PolyTime.foldr {list : Input → List Item} (hlist : PolyTime list) {init : Input → Output}
    (hinit : PolyTime init)
    {step : Input → Item → Output → Output} (hstep : PolyTime fun x : Input × Item × Output => step x.1 x.2.1 x.2.2)
    (hbound : ∃ bound, Bounded dataSize bound ∧
      ∀ x done, done <:+ list x → dataSize (done.foldr (step x) (init x)) ≤ bound x) :
    PolyTime fun x => (list x).foldr (step x) (init x) := by
  obtain ⟨bound, hbounded, hbound⟩ := hbound
  have hstep' : PolyTime fun x : Input × Output × Item => step x.1 x.2.2 x.2.1 :=
    hstep.comp (f := fun x : Input × Output × Item => (x.1, x.2.2, x.2.1)) (by fun_prop)
  have := PolyTime.foldl (step := fun x done item => step x item done) hlist.reverse hinit hstep'
    ⟨bound, hbounded, fun x done hdone => by
      have h := hbound x done.reverse (by rw [← List.reverse_prefix, List.reverse_reverse]; exact hdone)
      rwa [List.foldr_reverse] at h⟩
  simpa only [List.foldl_reverse] using this

@[fun_prop]
theorem PolyTime.append {first second : Input → List Item} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => first x ++ second x := by
  have hfold : ∀ items start : List Item, items.foldr (fun item done => item :: done) start = items ++ start := by
    intro items start
    induction items with
    | nil => rfl
    | cons head tail ih => simp [ih]
  have := PolyTime.foldr (step := fun _ item done => item :: done) hfirst hsecond (by fun_prop)
    ⟨_, hfirst.size.add hsecond.size, fun x done hdone => by
      obtain ⟨before, hbefore⟩ := hdone
      have h₁ := dataSize_append done (second x)
      have h₂ := dataSize_append before done
      have h₃ := dataSize_pos before
      rw [hbefore] at h₂
      rw [hfold]
      omega⟩
  simpa only [hfold] using this

theorem PolyTime.map {list : Input → List Item} (hlist : PolyTime list) {f : Input → Item → Output}
    (hf : PolyTime fun x : Input × Item => f x.1 x.2) : PolyTime fun x => (list x).map (f x) := by
  have hfold : ∀ x (items : List Item), items.foldr (fun item done => f x item :: done) [] = items.map (f x) := by
    intro x items
    induction items with
    | nil => rfl
    | cons head tail ih => simp [ih]
  obtain ⟨power, hpower⟩ := hf.size
  have := PolyTime.foldr (step := fun x item done => f x item :: done) hlist (PolyTime.const ([] : List Output))
    (((hf.comp (f := fun x : Input × Item × List Output => (x.1, x.2.1)) (by fun_prop)).cons (by fun_prop)))
    ⟨fun x => 1 + dataSize (list x) * (1 + (1 + dataSize x + dataSize (list x) + 2) ^ power),
      (Bounded.const 1).add (hlist.size.mul ((Bounded.const 1).add
        (((((Bounded.const 1).add .self).add hlist.size).add (.const 2)).pow power))), fun x done hdone => by
      rw [hfold]
      refine (dataSize_le_of_forall (bound := (1 + dataSize x + dataSize (list x) + 2) ^ power) ?_).trans ?_
      · intro item hitem
        obtain ⟨source, hsource, rfl⟩ := List.mem_map.1 hitem
        refine (hpower (x, source)).trans (Nat.pow_le_pow_left ?_ _)
        have := dataSize_mem (hdone.subset hsource)
        rw [dataSize_prod]
        simp only
        omega
      · rw [List.length_map]
        exact Nat.add_le_add_left (Nat.mul_le_mul_right _
          (hdone.length_le.trans (length_le_dataSize _))) 1⟩
  simpa only [hfold] using this

/-- One step of `List.zip`: take the head of the second list. -/
def zipStep (state : List Other × List (Item × Other)) (item : Item) : List Other × List (Item × Other) :=
  match state.1 with
  | [] => ([], state.2)
  | head :: tail => (tail, (item, head) :: state.2)

omit [Data Item] [Data Other] in
theorem foldl_zipStep (items : List Item) : ∀ (others : List Other) (done : List (Item × Other)),
    items.foldl zipStep (others, done) = (others.drop items.length, (items.zip others).reverse ++ done) := by
  induction items with
  | nil => intro others done; simp
  | cons head tail ih =>
    intro others done
    cases others with
    | nil => simp [zipStep, ih]
    | cons head' tail' => simp [zipStep, ih]

theorem dataSize_zip (items : List Item) : ∀ others : List Other,
    dataSize (items.zip others) ≤ dataSize items + dataSize others := by
  induction items with
  | nil => intro others; simp
  | cons head tail ih =>
    intro others
    cases others with
    | nil => simp
    | cons head' tail' =>
      have := ih tail'
      simp only [List.zip_cons_cons, dataSize_cons, dataSize_prod]
      omega

theorem PolyTime.zip {first : Input → List Item} {second : Input → List Other} (hfirst : PolyTime first)
    (hsecond : PolyTime second) : PolyTime fun x => (first x).zip (second x) := by
  have hstep : PolyTime fun x : Input × (List Other × List (Item × Other)) × Item => zipStep x.2.1 x.2.2 :=
    PolyTime.list_cases (list := fun x : Input × (List Other × List (Item × Other)) × Item => x.2.1.1) (by fun_prop)
      (f := fun x => ([], x.2.1.2)) (g := fun x head tail => (tail, (x.2.2, head) :: x.2.1.2)) (by fun_prop)
          (by fun_prop)
      |>.congr_tree fun x => by rcases x with ⟨x, ⟨others, done⟩, item⟩; cases others <;> rfl
  have hfold := PolyTime.foldl (step := fun _ => zipStep) hfirst
      (hsecond.prodMk (PolyTime.const ([] : List (Item × Other))))
    hstep ⟨fun x => 1 + dataSize (second x) + (dataSize (first x) + dataSize (second x)),
      ((Bounded.const 1).add hsecond.size).add (hfirst.size.add hsecond.size), fun x done hdone => by
      rw [foldl_zipStep, dataSize_prod, List.append_nil, dataSize_reverse]
      have h₁ := dataSize_zip done (second x)
      have h₂ := dataSize_prefix hdone
      have h₃ := dataSize_append ((second x).take done.length) ((second x).drop done.length)
      have h₄ := dataSize_pos ((second x).take done.length)
      rw [List.take_append_drop] at h₃
      simp only
      omega⟩
  have := hfold.snd.reverse
  simpa only [foldl_zipStep, List.append_nil, List.reverse_reverse] using this

theorem dataSize_bool (flag : Bool) : dataSize flag ≤ 3 := by cases flag <;> decide

@[fun_prop]
theorem PolyTime.and {first second : Input → Bool} (hfirst : PolyTime first) (hsecond : PolyTime second) :
    PolyTime fun x => first x && second x := by
  have := hfirst.ite hsecond (PolyTime.const false)
  refine this.congr_tree fun x => ?_
  cases first x <;> simp

@[fun_prop]
theorem PolyTime.not {test : Input → Bool} (h : PolyTime test) : PolyTime fun x => !test x := by
  refine (h.ite (PolyTime.const false) (PolyTime.const true)).congr_tree fun x => ?_
  cases test x <;> rfl

/-- A test of each item of a list. -/
theorem PolyTime.all {list : Input → List Item} (hlist : PolyTime list) {test : Input → Item → Bool}
    (htest : PolyTime fun x : Input × Item => test x.1 x.2) : PolyTime fun x => (list x).all (test x) := by
  have hfold : ∀ x (items : List Item), items.foldr (fun item done => test x item && done) true =
      items.all (test x) := by
    intro x items
    induction items with
    | nil => rfl
    | cons head tail ih => simp [ih]
  have := PolyTime.foldr (step := fun x item done => test x item && done) hlist (PolyTime.const true)
    ((htest.comp (f := fun x : Input × Item × Bool => (x.1, x.2.1)) (by fun_prop)).and (by fun_prop))
    ⟨fun _ => 3, .const 3, fun _ _ _ => dataSize_bool _⟩
  simpa only [hfold] using this

/-- Read a list with a state, and write one item for each item. -/
def transduce {State : Type} (step : State → Item → State × Output) : State → List Item → List Output
  | _, [] => []
  | state, head :: tail => (step state head).2 :: transduce step (step state head).1 tail

/-- The state after a list. -/
def stateAfter {State : Type} (step : State → Item → State × Output) : State → List Item → State :=
  List.foldl fun state item => (step state item).1

omit [Data Item] [Data Output] in
theorem foldl_transduce {State : Type} (step : State → Item → State × Output) (items : List Item) :
    ∀ (state : State) (done : List Output), items.foldl
      (fun state item => ((step state.1 item).1, (step state.1 item).2 :: state.2)) (state, done) =
        (stateAfter step state items, (transduce step state items).reverse ++ done) := by
  induction items with
  | nil => intro state done; rfl
  | cons head tail ih => intro state done; simp [transduce, stateAfter, ih]

omit [Data Item] [Data Output] in
theorem length_transduce {State : Type} (step : State → Item → State × Output) (items : List Item) :
    ∀ state, (transduce step state items).length = items.length := by
  induction items with
  | nil => intro state; rfl
  | cons head tail ih => intro state; simp [transduce, ih]

/-- The state and the output of a reader with Boolean states and Boolean outputs. -/
theorem PolyTime.transduce {list : Input → List Item} (hlist : PolyTime list) {step : Bool → Item → Bool × Bool}
    (hstep : PolyTime fun x : Bool × Item => step x.1 x.2) (state : Bool) :
    PolyTime fun x => (stateAfter step state (list x), PolynomialTime.transduce step state (list x)) := by
  have hstep' : PolyTime fun x : Input × (Bool × List Bool) × Item => step x.2.1.1 x.2.2 :=
    hstep.comp (f := fun x : Input × (Bool × List Bool) × Item => (x.2.1.1, x.2.2)) (by fun_prop)
  have hfold := PolyTime.foldl (step := fun _ (state : Bool × List Bool) item =>
      ((step state.1 item).1, (step state.1 item).2 :: state.2)) hlist (PolyTime.const (state, ([] : List Bool)))
    (hstep'.fst.prodMk (hstep'.snd.cons (by fun_prop)))
    ⟨fun x => 1 + 3 + (1 + dataSize (list x) * (1 + 3)), (Bounded.const (1 + 3)).add
      ((Bounded.const 1).add (hlist.size.mul (.const (1 + 3)))), fun x done hdone => by
      rw [foldl_transduce, dataSize_prod, List.append_nil, dataSize_reverse]
      have h₁ := dataSize_le_of_forall (list := PolynomialTime.transduce step state done)
        fun flag _ => dataSize_bool flag
      have h₂ := dataSize_bool (stateAfter step state done)
      rw [length_transduce] at h₁
      have h₃ := hdone.length_le.trans (length_le_dataSize (list x))
      simp only
      omega⟩
  have := hfold.fst.prodMk hfold.snd.reverse
  simpa only [foldl_transduce, List.append_nil, List.reverse_reverse] using this

end EBaMlProofs.PolynomialTime
