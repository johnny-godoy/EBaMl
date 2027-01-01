import EBaMlProofs.LocalExplanations.Model
import EBaMlProofs.LocalExplanations.Regressor
import EBaMlProofs.LocalExplanations.Multiclass
import EBaMlProofs.LocalExplanations.FixedMargins
import EBaMlProofs.LocalExplanations.HardnessNP
import EBaMlProofs.LocalExplanations.VertexRounding
import EBaMlProofs.LocalExplanations.SmallNumbers
import EBaMlProofs.LocalExplanations.GreedyRatio
import EBaMlProofs.LocalExplanations.RobustScores

/-!
# Axiom check

`lake build` prints the axioms of the main theorems, and of the theorems of the vendored lean-ieee754 bridge that
the floating-point refinement uses.
The expected output for each is only `propext`, `Classical.choice` and `Quot.sound`.
-/

#print axioms EBaMlProofs.LocalExplanations.Greedy.threshold_minimal
#print axioms EBaMlProofs.LocalExplanations.Model.min_change
#print axioms EBaMlProofs.LocalExplanations.Model.min_change_none
#print axioms EBaMlProofs.LocalExplanations.Model.chosen_bin_differs
#print axioms EBaMlProofs.LocalExplanations.Model.min_sufficient_reason
#print axioms EBaMlProofs.LocalExplanations.Model.min_sufficient_reason_none
#print axioms EBaMlProofs.LocalExplanations.Model.shift_eps
#print axioms EBaMlProofs.LocalExplanations.Model.shift_margin_eq
#print axioms EBaMlProofs.LocalExplanations.Model.shift_robustMargin_neg_iff
#print axioms EBaMlProofs.LocalExplanations.Model.canFlipInside_iff
#print axioms EBaMlProofs.LocalExplanations.Model.min_change_inside
#print axioms EBaMlProofs.LocalExplanations.Model.min_change_inside_none
#print axioms EBaMlProofs.LocalExplanations.problemOfModels_sufficient
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.sufficient_mono
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.prune_minimal
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.exact_minimum
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.card_search_space
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.minimum_of_card_le_one
#print axioms EBaMlProofs.LocalExplanations.Multiclass.logit_marginModel
#print axioms EBaMlProofs.LocalExplanations.Multiclass.winner_iff
#print axioms EBaMlProofs.LocalExplanations.Multiclass.marginModel_eps
#print axioms EBaMlProofs.LocalExplanations.Multiclass.canFlipClass_iff
#print axioms EBaMlProofs.LocalExplanations.Multiclass.min_change_class
#print axioms EBaMlProofs.LocalExplanations.Multiclass.min_change_class_none
#print axioms EBaMlProofs.LocalExplanations.Multiclass.sufficient_class_iff
#print axioms EBaMlProofs.LocalExplanations.sd_sum_bound
#print axioms EBaMlProofs.LocalExplanations.Hardness.SetCover.half_lt_sum_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.SetCover.sufficient_iff_cover
#print axioms EBaMlProofs.LocalExplanations.Hardness.SetCover.min_size_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.sufficient_of_shape
#print axioms EBaMlProofs.LocalExplanations.Hardness.sufficient_reason_iff_cover
#print axioms EBaMlProofs.LocalExplanations.Hardness.SetCover.isOptimum_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.SetCover.isApprox_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.multiclass_isOptimum_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.multiclass_isApprox_iff
#print axioms EBaMlProofs.LocalExplanations.Model.canFlipOn_iff
#print axioms EBaMlProofs.LocalExplanations.Model.min_changeOn
#print axioms EBaMlProofs.LocalExplanations.Model.min_changeOn_none
#print axioms EBaMlProofs.LocalExplanations.Model.chosen_bin_differsOn
#print axioms EBaMlProofs.LocalExplanations.Model.dropOn_mono
#print axioms EBaMlProofs.LocalExplanations.Model.canFlipOn_mono
#print axioms EBaMlProofs.LocalExplanations.Model.dropOn_P
#print axioms EBaMlProofs.LocalExplanations.Model.canFlipOn_P
#print axioms EBaMlProofs.LocalExplanations.Model.isLowest_beta
#print axioms EBaMlProofs.LocalExplanations.Model.canFlip_of_canFlipOn
#print axioms EBaMlProofs.LocalExplanations.Model.canFlipInsideOn_iff
#print axioms EBaMlProofs.LocalExplanations.Model.min_change_insideOn
#print axioms EBaMlProofs.LocalExplanations.Model.min_change_insideOn_none
#print axioms EBaMlProofs.LocalExplanations.Model.canFlipInsideOn_P
#print axioms EBaMlProofs.LocalExplanations.Multiclass.canFlipClassOn_iff
#print axioms EBaMlProofs.LocalExplanations.Multiclass.min_change_classOn
#print axioms EBaMlProofs.LocalExplanations.Multiclass.min_change_classOn_none
#print axioms EBaMlProofs.LocalExplanations.Multiclass.canFlipClassOn_P
#print axioms FP.Native.float_add_equiv
#print axioms FP.Native.float_mul_equiv
#print axioms EBaMlProofs.GraphSimplification.FloatOrder.abs_lt_overflow_of_representable
#print axioms EBaMlProofs.LocalExplanations.RobustScores.robustScore_real_g
#print axioms EBaMlProofs.LocalExplanations.RobustScores.robustScore_real_p
#print axioms EBaMlProofs.LocalExplanations.RobustScores.robustScore_float_value
#print axioms EBaMlProofs.LocalExplanations.RobustScores.robustScore_float_error
#print axioms EBaMlProofs.LocalExplanations.RobustScores.robustScore_float_mixed_error
#print axioms EBaMlProofs.LocalExplanations.Hardness.classifier_sufficient_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.Partition.sufficient_iff_half
#print axioms EBaMlProofs.LocalExplanations.Hardness.Partition.small_sufficient_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.Partition.all_sufficient
#print axioms EBaMlProofs.LocalExplanations.Hardness.Partition.classifier_small_sufficient_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.exists_isOptimum
#print axioms EBaMlProofs.LocalExplanations.Hardness.not_isApprox_of_ratio_lt_one
#print axioms EBaMlProofs.LocalExplanations.Hardness.EfficientFunctions.Hard.of_reduces
#print axioms EBaMlProofs.LocalExplanations.Hardness.EfficientFunctions.Hard.decides
#print axioms EBaMlProofs.LocalExplanations.Hardness.EfficientFunctions.approximable_of_map
#print axioms EBaMlProofs.LocalExplanations.Hardness.coverTable_problem
#print axioms EBaMlProofs.LocalExplanations.Hardness.classifier_reason_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.Partition.small_sufficient_iff_hasHalf
#print axioms EBaMlProofs.LocalExplanations.Hardness.partitionTable_small_iff
#print axioms EBaMlProofs.LocalExplanations.Hardness.covering_hard
#print axioms EBaMlProofs.LocalExplanations.Hardness.classifier_hard
#print axioms EBaMlProofs.LocalExplanations.Hardness.fixed_covering_hard
#print axioms EBaMlProofs.LocalExplanations.Hardness.fixed_classifier_hard
#print axioms EBaMlProofs.LocalExplanations.Hardness.covering_approximation
#print axioms EBaMlProofs.LocalExplanations.Hardness.classifier_approximation
#print axioms EBaMlProofs.LocalExplanations.Hardness.covering_hard_to_approximate
#print axioms EBaMlProofs.LocalExplanations.Hardness.classifier_hard_to_approximate
#print axioms EBaMlProofs.LocalExplanations.Hardness.covering_complete
#print axioms EBaMlProofs.LocalExplanations.Hardness.classifier_complete
#print axioms EBaMlProofs.LocalExplanations.Hardness.fixed_covering_complete
#print axioms EBaMlProofs.LocalExplanations.Hardness.fixed_classifier_complete
#print axioms EBaMlProofs.LocalExplanations.Hardness.covering_ratio
#print axioms EBaMlProofs.LocalExplanations.Hardness.classifier_ratio
#print axioms EBaMlProofs.LocalExplanations.Hardness.elements_le_length
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.card_fractional_le
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.support_card_le
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.exists_optimal_vertex
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.meets_of_integers
#print axioms EBaMlProofs.LocalExplanations.Covering.fewest_le_iff_sufficient
#print axioms EBaMlProofs.LocalExplanations.Covering.sub_mem_remaining
#print axioms EBaMlProofs.LocalExplanations.Covering.card_remaining
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.rise_antitone
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.exists_reached_sufficient
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.reached_card_le
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.greedy_ratio
#print axioms EBaMlProofs.LocalExplanations.Covering.Problem.greedy_ratio_scale
#print axioms EBaMlProofs.LocalExplanations.Hardness.SetCover.greedy_ratio_cover
