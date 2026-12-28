import EBaMlProofs.LocalExplanations.Hardness
import Mathlib.Computability.Encoding

/-!
# Hardness with an abstract class of efficient functions

The hardness results of the paper combine a reduction with a published result on another problem. This file holds the
logic of that step. It knows nothing about covering problems, and it fixes no model of computation: polynomial time on
a Turing machine is one instance of `EfficientFunctions`.

* `Code` is an encoding of a type as words over a finite alphabet, and `EfficientFunctions` is a class of functions
  between encoded types that holds the identity and is closed under composition.
* `Question` is a question with the answer yes or no about encoded instances. `Reduces` is a many-one reduction, and
  `Hard` says that each question of a class reduces to a question. `Hard.of_reduces` carries the hardness along a
  reduction.
* `SearchProblem` asks for a small set with a property. `Approximates` is the guarantee of an approximation algorithm
  whose ratio depends on the size of the instance.
* `approximable_of_map` turns an approximation algorithm for one problem into one for another.
  `HardToApproximate` says that such an algorithm gives an algorithm for each question of a class.
* `not_isApprox_of_ratio_lt_one` shows why a ratio must be at least `1`: no set meets a smaller ratio.
-/

open Finset

namespace EBaMlProofs.LocalExplanations.Hardness

/-- An encoding of the values of a type as words over a finite alphabet. -/
structure Code (Value : Type) where
  /-- The symbols of the words. -/
  Symbol : Type
  /-- The alphabet is finite. -/
  finite : Fintype Symbol
  /-- The word of each value, and the value of each word. -/
  encoding : Computability.Encoding Value Symbol

/-- A class of functions between encoded types that holds the identity and is closed under composition. The class of
the functions with a polynomial running time is the intended one. -/
structure EfficientFunctions where
  /-- The function is in the class for the two encodings. -/
  Efficient : ∀ {Source Target : Type}, Code Source → Code Target → (Source → Target) → Prop
  identity : ∀ {Source : Type} (code : Code Source), Efficient code code id
  composition : ∀ {Source Middle Target : Type} {source : Code Source} {middle : Code Middle} {target : Code Target}
    {first : Source → Middle} {second : Middle → Target},
    Efficient source middle first → Efficient middle target second → Efficient source target (second ∘ first)

/-- A question with the answer yes or no about the encoded values of a type. -/
structure Question where
  /-- The instances. -/
  Instance : Type
  /-- The encoding of the instances. -/
  code : Code Instance
  /-- The answer is yes. -/
  Yes : Instance → Prop

/-- A problem that asks for a small set of numbers with a property. Each answer is a set of natural numbers, so that
one type holds the answers of every instance. -/
structure SearchProblem where
  /-- The instances. -/
  Instance : Type
  /-- The size that the ratio of an approximation depends on. -/
  size : Instance → ℕ
  /-- The set is an answer of the instance. -/
  Answer : Instance → Finset ℕ → Prop

/-- The function returns an answer with at most `ratio` times the fewest elements for each instance that has an
answer. It promises nothing for an instance without an answer. -/
def SearchProblem.Approximates (problem : SearchProblem) (ratio : ℕ → ℝ) (algorithm : problem.Instance → Finset ℕ) :
    Prop :=
  ∀ x opt, IsOptimum (problem.Answer x) opt → IsApprox (problem.Answer x) (ratio (problem.size x)) opt (algorithm x)

/-- A property of sets that some set has also has an optimum. So `Approximates` covers each instance with an answer. -/
theorem exists_isOptimum {ι : Type} {ok : Finset ι → Prop} (h : ∃ F, ok F) : ∃ opt, IsOptimum ok opt := by
  obtain ⟨F, hF, hmin⟩ := (measure (Finset.card : Finset ι → ℕ)).wf.has_min {F | ok F} h
  exact ⟨F.card, ⟨F, hF, rfl⟩, fun G hG => not_lt.1 (hmin G hG)⟩

/-- No set meets a ratio below `1`, unless the optimum is `0`. So a claim that a ratio below `1` is hard to reach says
nothing, and each ratio of a hardness result must be at least `1`. -/
theorem not_isApprox_of_ratio_lt_one {ι : Type} {ok : Finset ι → Prop} {opt : ℕ} (hopt : IsOptimum ok opt)
    (hpos : 0 < opt) {ratio : ℝ} (hratio : ratio < 1) (F : Finset ι) : ¬ IsApprox ok ratio opt F := by
  rintro ⟨hF, hcard⟩
  have hle : (opt : ℝ) ≤ F.card := by exact_mod_cast hopt.2 F hF
  have hpos' : (0 : ℝ) < opt := by exact_mod_cast hpos
  nlinarith

namespace EfficientFunctions

variable (C : EfficientFunctions)

/-- A many-one reduction in the class: it maps each instance to an instance with the same answer. -/
def Reduces (first second : Question) : Prop :=
  ∃ f, C.Efficient first.code second.code f ∧ ∀ x, first.Yes x ↔ second.Yes (f x)

/-- Each question of the class `NP` reduces to the question. For the questions in NP and the functions with a
polynomial running time, this is NP-hardness. -/
def Hard (NP : Set Question) (question : Question) : Prop := ∀ source ∈ NP, C.Reduces source question

/-- A function of the class answers the question. -/
def Decides (bool : Code Bool) (question : Question) : Prop :=
  ∃ f, C.Efficient question.code bool f ∧ ∀ x, question.Yes x ↔ f x = true

/-- The class holds an approximation algorithm with the ratio. -/
def Approximable (problem : SearchProblem) (code : Code problem.Instance) (answers : Code (Finset ℕ))
    (ratio : ℕ → ℝ) : Prop :=
  ∃ algorithm, C.Efficient code answers algorithm ∧ problem.Approximates ratio algorithm

/-- It is hard to approximate the problem within the ratio: an approximation algorithm of the class gives an
algorithm of the class for each question of `NP`. For the functions with a polynomial running time, the algorithm
gives P = NP. -/
def HardToApproximate (NP : Set Question) (bool : Code Bool) (problem : SearchProblem) (code : Code problem.Instance)
    (answers : Code (Finset ℕ)) (ratio : ℕ → ℝ) : Prop :=
  C.Approximable problem code answers ratio → ∀ question ∈ NP, C.Decides bool question

variable {C}

theorem Reduces.trans {first second third : Question} (h₁ : C.Reduces first second) (h₂ : C.Reduces second third) :
    C.Reduces first third := by
  obtain ⟨f, hf, hfyes⟩ := h₁
  obtain ⟨g, hg, hgyes⟩ := h₂
  exact ⟨g ∘ f, C.composition hf hg, fun x => (hfyes x).trans (hgyes (f x))⟩

/-- A reduction from a hard question gives a hard question. -/
theorem Hard.of_reduces {NP : Set Question} {first second : Question} (hhard : C.Hard NP first)
    (hreduces : C.Reduces first second) : C.Hard NP second :=
  fun source hsource => (hhard source hsource).trans hreduces

/-- A function of the class that answers a hard question gives one for each question of `NP`. -/
theorem Hard.decides {NP : Set Question} {question : Question} (hhard : C.Hard NP question) {bool : Code Bool}
    (hdecides : C.Decides bool question) : ∀ source ∈ NP, C.Decides bool source := by
  intro source hsource
  obtain ⟨f, hf, hfyes⟩ := hhard source hsource
  obtain ⟨g, hg, hgyes⟩ := hdecides
  exact ⟨g ∘ f, C.composition hf hg, fun x => (hfyes x).trans (hgyes (f x))⟩

/-- A map in the class that keeps the size and the answers turns an approximation algorithm for the second problem into
one for the first, with the same ratio. The map must keep the answers only for an instance that has one. So the hardness
of approximation of the first problem holds for the second. -/
theorem approximable_of_map {first second : SearchProblem} {firstCode : Code first.Instance}
    {secondCode : Code second.Instance} {answers : Code (Finset ℕ)} {f : first.Instance → second.Instance}
    (hf : C.Efficient firstCode secondCode f) (hsize : ∀ x, second.size (f x) = first.size x)
    (hanswer : ∀ x, (∃ F, first.Answer x F) → second.Answer (f x) = first.Answer x) {ratio : ℕ → ℝ}
    (happrox : C.Approximable second secondCode answers ratio) : C.Approximable first firstCode answers ratio := by
  obtain ⟨algorithm, hefficient, halgorithm⟩ := happrox
  refine ⟨algorithm ∘ f, C.composition hf hefficient, fun x opt hopt => ?_⟩
  have heq := hanswer x (hopt.1.imp fun _ hF => hF.1)
  have h := halgorithm (f x) opt (heq ▸ hopt)
  rwa [heq, hsize] at h

end EfficientFunctions

end EBaMlProofs.LocalExplanations.Hardness
