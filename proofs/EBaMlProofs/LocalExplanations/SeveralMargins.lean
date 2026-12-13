import Mathlib
import EBaMlKernels.SmallestMargin
import EBaMlProofs.LocalExplanations.Regressor
import EBaMlProofs.LocalExplanations.Multiclass

/-!
# The choice of the margin (kernel K5)

A decision with several margins fails when one margin fails: the answer "inside" of a regressor fails when the margin
of the low end or of the high end fails (`Model.canFlipInside_iff`), and the class of a multiclass classifier changes
when the margin against one rival fails (`Multiclass.canFlipClass_iff`). If the answer of each margin is the minimum
of that margin, the margin that `smallestMargin` chooses has the minimum of the decision:

* `smallestMargin_some` and `smallestMargin_none`: the choice has an answer, and no margin has an answer with fewer
  features; or no margin has an answer.
* `smallest_minimum`: the minimum over the margins, for any property of each margin.
* `smallest_inside` and `smallest_class`: the minimum change of "inside" and of the class.
-/

open EBaMlKernels.SmallestMargin

namespace EBaMlProofs.LocalExplanations.SeveralMargins

/-! ## The choice -/

section Choice

variable (found : List Bool) (counts : List Nat)

theorem chooseStep_of_improves {choice : Option Nat} {margin : Nat}
    (himproves : improves found counts choice margin = true) : chooseStep found counts choice margin = some margin := by
  simp [chooseStep, himproves]

theorem chooseStep_of_not_improves {choice : Option Nat} {margin : Nat}
    (himproves : improves found counts choice margin = false) : chooseStep found counts choice margin = choice := by
  simp [chooseStep, himproves]

theorem found_of_improves {choice : Option Nat} {margin : Nat}
    (himproves : improves found counts choice margin = true) : found[margin]! = true := by
  unfold improves at himproves
  simp only [Bool.and_eq_true] at himproves
  exact himproves.1

theorem le_of_improves {best margin : Nat} (himproves : improves found counts (some best) margin = true) :
    counts[margin]! ≤ counts[best]! := by
  simp only [improves, Bool.and_eq_true, decide_eq_true_eq] at himproves
  exact himproves.2

theorem lt_of_not_improves {best margin : Nat} (himproves : improves found counts (some best) margin = false)
    (hfound : found[margin]! = true) : counts[best]! < counts[margin]! := by
  simpa [improves, hfound] using himproves

theorem not_found_of_not_improves {margin : Nat} (himproves : improves found counts none margin = false) :
    found[margin]! = false := by
  simpa [improves] using himproves

/-- The facts of a fold of `chooseStep` over the margins `margins` from the choice `choice`: the result is a margin of
the list or the choice, it has an answer, and no margin of the list or the choice has an answer with fewer features;
or no margin of the list has an answer. -/
theorem foldl_chooseStep (margins : List Nat) (choice : Option Nat)
    (hchoice : ∀ best, choice = some best → found[best]! = true) :
    (∀ margin, margins.foldl (chooseStep found counts) choice = some margin →
      (margin ∈ margins ∨ choice = some margin) ∧ found[margin]! = true ∧
        (∀ other ∈ margins, found[other]! = true → counts[margin]! ≤ counts[other]!) ∧
        ∀ best, choice = some best → counts[margin]! ≤ counts[best]!) ∧
    (margins.foldl (chooseStep found counts) choice = none →
      choice = none ∧ ∀ other ∈ margins, found[other]! = false) := by
  induction margins generalizing choice with
  | nil =>
    refine ⟨fun margin hmargin => ?_, fun hnone => ⟨hnone, by simp⟩⟩
    simp only [List.foldl_nil] at hmargin
    exact ⟨Or.inr hmargin, hchoice margin hmargin, by simp, fun best hbest => by simp_all⟩
  | cons head tail ih =>
    simp only [List.foldl_cons]
    cases himproves : improves found counts choice head with
    | true =>
      rw [chooseStep_of_improves found counts himproves]
      obtain ⟨hsome, hnone⟩ := ih (some head) fun best hbest => by
        cases hbest
        exact found_of_improves found counts himproves
      refine ⟨fun margin hmargin => ?_, fun hresult => absurd (hnone hresult).1 (by simp)⟩
      obtain ⟨hmem, hfound, hothers, hbefore⟩ := hsome margin hmargin
      have hhead := hbefore head rfl
      refine ⟨?_, hfound, fun other hother hother_found => ?_, fun best hbest => ?_⟩
      · rcases hmem with hmem | hmem
        · exact Or.inl (List.mem_cons_of_mem _ hmem)
        · cases hmem
          exact Or.inl List.mem_cons_self
      · rcases List.mem_cons.1 hother with rfl | hother
        · exact hhead
        · exact hothers other hother hother_found
      · subst hbest
        exact hhead.trans (le_of_improves found counts himproves)
    | false =>
      rw [chooseStep_of_not_improves found counts himproves]
      obtain ⟨hsome, hnone⟩ := ih choice hchoice
      refine ⟨fun margin hmargin => ?_, fun hresult => ?_⟩
      · obtain ⟨hmem, hfound, hothers, hbefore⟩ := hsome margin hmargin
        refine ⟨hmem.imp_left (List.mem_cons_of_mem _), hfound, fun other hother hother_found => ?_, hbefore⟩
        rcases List.mem_cons.1 hother with rfl | hother
        · cases choice with
          | none => simp [not_found_of_not_improves found counts himproves] at hother_found
          | some best =>
            exact (hbefore best rfl).trans (lt_of_not_improves found counts himproves hother_found).le
        · exact hothers other hother hother_found
      · obtain ⟨hchosen, hrest⟩ := hnone hresult
        refine ⟨hchosen, fun other hother => ?_⟩
        rcases List.mem_cons.1 hother with rfl | hother
        · subst hchosen
          exact not_found_of_not_improves found counts himproves
        · exact hrest other hother

/-- The chosen margin is one of the first `marginCount` margins, it has an answer, and no margin has an answer with
fewer features. -/
theorem smallestMargin_some {marginCount margin : Nat}
    (hchoice : smallestMargin found counts marginCount = some margin) :
    margin < marginCount ∧ found[margin]! = true ∧
      ∀ other < marginCount, found[other]! = true → counts[margin]! ≤ counts[other]! := by
  obtain ⟨hmem, hfound, hothers, -⟩ :=
    (foldl_chooseStep found counts (List.range marginCount).reverse none (by simp)).1 margin hchoice
  refine ⟨?_, hfound, fun other hother => hothers other (by simpa using hother)⟩
  rcases hmem with hmem | hmem
  · simpa using hmem
  · cases hmem

/-- Without a choice, no margin has an answer. -/
theorem smallestMargin_none {marginCount : Nat} (hchoice : smallestMargin found counts marginCount = none) :
    ∀ other < marginCount, found[other]! = false := fun other hother =>
  (foldl_chooseStep found counts (List.range marginCount).reverse none (by simp)).2 hchoice |>.2 other
    (by simpa using hother)

end Choice

/-! ## The minimum over the margins -/

variable {ι : Type}

/-- The answer of one margin: if `found`, some set of at most `count` features has the property `property`, and each
set with it has at least `count` features; else no set has it. A certified answer of K3 has this form. -/
def MinimumOf (property : Finset ι → Prop) (found : Bool) (count : Nat) : Prop :=
  (found = true → (∃ features, property features ∧ features.card ≤ count) ∧
    ∀ features, property features → count ≤ features.card) ∧
  (found = false → ∀ features, ¬property features)

variable {found : List Bool} {counts : List Nat} {marginCount : Nat} {property : Nat → Finset ι → Prop}

/-- If the answer of each margin is its minimum, the chosen margin has the minimum over the margins: some set of at
most its `count` features has its property, and each set with the property of some margin has at least `count`
features. Without a choice, no set has the property of any margin. -/
theorem smallest_minimum (hminimum : ∀ margin < marginCount, MinimumOf
    (property margin) found[margin]! counts[margin]!) :
    (∀ margin, smallestMargin found counts marginCount = some margin →
      (∃ features, property margin features ∧ features.card ≤ counts[margin]!) ∧
        ∀ other < marginCount, ∀ features, property other features → counts[margin]! ≤ features.card) ∧
    (smallestMargin found counts marginCount = none → ∀ other < marginCount, ∀ features, ¬property other features) := by
  refine ⟨fun margin hchoice => ?_, fun hchoice other hother => ?_⟩
  · obtain ⟨hmargin, hfound, hothers⟩ := smallestMargin_some found counts hchoice
    refine ⟨((hminimum margin hmargin).1 hfound).1, fun other hother features hfeatures => ?_⟩
    cases hother_found : found[other]!
    · exact absurd hfeatures ((hminimum other hother).2 hother_found features)
    · exact (hothers other hother hother_found).trans (((hminimum other hother).1 hother_found).2 features hfeatures)
  · exact (hminimum other hother).2 (smallestMargin_none found counts hchoice other hother)

/-! ## The decisions with several margins -/

variable [Fintype ι] [DecidableEq ι] {B : ι → Type}

/-- The answer "inside" of a regressor, with the margin `0` of the low end and the margin `1` of the high end. If the
answer of each margin is its minimum change, the chosen margin has the minimum change of "inside". -/
theorem smallest_inside (model : Model ι B) {low high : ℝ}
    (hlow : MinimumOf (model.shift low).CanFlip found[0]! counts[0]!)
    (hhigh : MinimumOf (model.shift high).CanFlip found[1]! counts[1]!) :
    (∀ margin, smallestMargin found counts 2 = some margin →
      ∀ features, model.CanFlipInside low high features → counts[margin]! ≤ features.card) ∧
    (smallestMargin found counts 2 = none → ∀ features, ¬model.CanFlipInside low high features) := by
  have hminimum : ∀ margin < 2, MinimumOf (fun features => (model.shift (if margin = 0 then low else high)).CanFlip
      features) found[margin]! counts[margin]! := by
    intro margin hmargin
    interval_cases margin
    · exact hlow
    · exact hhigh
  obtain ⟨hsome, hnone⟩ := smallest_minimum hminimum
  refine ⟨fun margin hchoice features hfeatures => ?_, fun hchoice features hfeatures => ?_⟩
  · rcases (model.canFlipInside_iff low high features).1 hfeatures with hflip | hflip
    · exact (hsome margin hchoice).2 0 (by norm_num) features (by simpa using hflip)
    · exact (hsome margin hchoice).2 1 (by norm_num) features (by simpa using hflip)
  · rcases (model.canFlipInside_iff low high features).1 hfeatures with hflip | hflip
    · exact hnone hchoice 0 (by norm_num) features (by simpa using hflip)
    · exact hnone hchoice 1 (by norm_num) features (by simpa using hflip)

/-- The class of a multiclass classifier, with one margin for each rival `rival margin`. If the rivals are the classes
other than the predicted class, and the answer of each margin is its minimum change, the chosen margin has the minimum
change of the class. -/
theorem smallest_class {κ : Type} (model : Multiclass ι B κ) (rival : Nat → κ)
    (hrivals : ∀ other, other ≠ model.w → ∃ margin < marginCount, rival margin = other)
    (hminimum : ∀ margin < marginCount,
      MinimumOf (model.marginModel (rival margin)).CanFlip found[margin]! counts[margin]!) :
    (∀ margin, smallestMargin found counts marginCount = some margin →
      ∀ features, model.CanFlipClass features → counts[margin]! ≤ features.card) ∧
    (smallestMargin found counts marginCount = none → ∀ features, ¬model.CanFlipClass features) := by
  obtain ⟨hsome, hnone⟩ := smallest_minimum hminimum
  refine ⟨fun margin hchoice features hfeatures => ?_, fun hchoice features hfeatures => ?_⟩
  · obtain ⟨other, hother, hflip⟩ := (model.canFlipClass_iff features).1 hfeatures
    obtain ⟨index, hindex, rfl⟩ := hrivals other hother
    exact (hsome margin hchoice).2 index hindex features hflip
  · obtain ⟨other, hother, hflip⟩ := (model.canFlipClass_iff features).1 hfeatures
    obtain ⟨index, hindex, rfl⟩ := hrivals other hother
    exact hnone hchoice index hindex features hflip

end EBaMlProofs.LocalExplanations.SeveralMargins
