import EBaMlProofs.Kernels.GroupStarts
import EBaMlProofs.Kernels.RobustScores
import EBaMlProofs.Kernels.StableSort
import EBaMlProofs.Kernels.FeatureValues
import EBaMlProofs.Kernels.ThresholdSearch
import EBaMlProofs.Kernels.ThresholdCertified
import EBaMlProofs.Kernels.SmallestMargin
import EBaMlProofs.Kernels.GainTable
import EBaMlProofs.Kernels.Alternatives
import EBaMlProofs.Kernels.AlternativesError
import EBaMlProofs.Kernels.MarginView
import EBaMlProofs.Kernels.CoverCheckError
import EBaMlProofs.Kernels.CoverPruneMinimal
import EBaMlProofs.Kernels.CoverReduceKept
import EBaMlProofs.Kernels.CoverBounds
import EBaMlProofs.Kernels.MipEncodingError
import EBaMlProofs.Kernels.DiversePlansLimits
import EBaMlProofs.Kernels.MulticlassCentringError
import EBaMlProofs.Kernels.Witnesses

/-!
# Axiom check

`lake build` prints the axioms of the refinement theorem of each Rust kernel and of its corollary. The expected output
for each is only `propext`, `Classical.choice` and `Quot.sound`.
-/

#print axioms EBaMlProofs.Kernels.GroupStarts.group_starts_spec
#print axioms EBaMlProofs.Kernels.GroupStarts.rust_float_groups
#print axioms EBaMlProofs.Kernels.RobustScores.robust_scores_spec
#print axioms EBaMlProofs.Kernels.RobustScores.rust_robust_scores_error
#print axioms EBaMlProofs.Kernels.StableSort.sort_descending_spec
#print axioms EBaMlProofs.Kernels.StableSort.sort_descending_eq
#print axioms EBaMlProofs.Kernels.FeatureValues.feature_values_spec
#print axioms EBaMlProofs.Kernels.ThresholdSearch.threshold_search_spec
#print axioms EBaMlProofs.Kernels.ThresholdCertified.rust_change
#print axioms EBaMlProofs.Kernels.ThresholdCertified.rust_no_change
#print axioms EBaMlProofs.Kernels.ThresholdCertified.rust_sufficient
#print axioms EBaMlProofs.Kernels.ThresholdCertified.rust_no_sufficient
#print axioms EBaMlProofs.Kernels.ThresholdCertified.rust_minimum
#print axioms EBaMlProofs.LocalExplanations.SeveralMargins.smallest_inside
#print axioms EBaMlProofs.LocalExplanations.SeveralMargins.smallest_class
#print axioms EBaMlProofs.Kernels.SmallestMargin.smallest_margin_spec
#print axioms EBaMlProofs.Kernels.GainTable.gain_table_spec
#print axioms EBaMlProofs.Kernels.GainTable.rust_gain_table_error
#print axioms EBaMlProofs.Kernels.Alternatives.alternative_gains_spec
#print axioms EBaMlProofs.Kernels.AlternativesError.table_match
#print axioms EBaMlProofs.Kernels.AlternativesError.rust_alternatives_error
#print axioms EBaMlProofs.Kernels.MarginView.margin_view_spec
#print axioms EBaMlProofs.Kernels.MarginView.margin_view_eq
#print axioms EBaMlProofs.Kernels.MarginView.rust_margin_view_error
#print axioms EBaMlProofs.Kernels.CoverCheck.cover_check_spec
#print axioms EBaMlProofs.Kernels.CoverCheckError.rounded_certified
#print axioms EBaMlProofs.Kernels.CoverCheckError.rust_cover_check_certified
#print axioms EBaMlProofs.Kernels.CoverPrune.prune_cover_spec
#print axioms EBaMlProofs.Kernels.CoverPruneMinimal.rounded_sufficient_mono
#print axioms EBaMlProofs.Kernels.CoverPruneMinimal.round_mono
#print axioms EBaMlProofs.Kernels.CoverPruneMinimal.rust_prune_cover_minimal
#print axioms EBaMlProofs.Kernels.CoverReduce.reduce_cover_spec
#print axioms EBaMlProofs.Kernels.CoverReduceKept.reduceCover_eq_kept
#print axioms EBaMlProofs.Kernels.CoverReduceKept.rust_reduce_cover_kept
#print axioms EBaMlProofs.Kernels.CoverBounds.cover_status_spec
#print axioms EBaMlProofs.Kernels.CoverBounds.smallest_of_status
#print axioms EBaMlProofs.Kernels.CoverBounds.cost_bound_spec
#print axioms EBaMlProofs.Kernels.CoverBounds.rust_cost_bound_error
#print axioms EBaMlProofs.Kernels.CoverBounds.rust_cost_bound_exact
#print axioms EBaMlProofs.Kernels.CoverBounds.rust_cost_bound_one
#print axioms EBaMlProofs.Kernels.MipEncoding.scaled_rows_spec
#print axioms EBaMlProofs.Kernels.MipEncoding.scaled_needs_spec
#print axioms EBaMlProofs.Kernels.MipEncoding.picked_spec
#print axioms EBaMlProofs.Kernels.MipEncodingError.scaled_margin_iff
#print axioms EBaMlProofs.Kernels.MipEncodingError.row_close
#print axioms EBaMlProofs.Kernels.MipEncodingError.coefficient_error
#print axioms EBaMlProofs.Kernels.MipEncodingError.rust_scaled_rows_value
#print axioms EBaMlProofs.Kernels.MipEncodingError.rust_scaled_needs_value
#print axioms EBaMlProofs.Kernels.MipEncodingError.rust_picked_eq
#print axioms EBaMlProofs.Kernels.DiversePlans.exclude_bins_spec
#print axioms EBaMlProofs.Kernels.DiversePlansLimits.rust_exclude_bins_limits
#print axioms EBaMlProofs.Kernels.DiversePlansLimits.rust_exclude_bins_after
#print axioms EBaMlProofs.Kernels.MulticlassCentring.sum_scores_spec
#print axioms EBaMlProofs.Kernels.MulticlassCentring.row_means_spec
#print axioms EBaMlProofs.Kernels.MulticlassCentring.centre_rows_spec
#print axioms EBaMlProofs.Kernels.MulticlassCentring.centre_scores_spec
#print axioms EBaMlProofs.Kernels.MulticlassCentringError.centred_difference_error
#print axioms EBaMlProofs.Kernels.MulticlassCentringError.rust_centre_rows_value
#print axioms EBaMlProofs.Kernels.MulticlassCentringError.rust_centre_scores_difference
#print axioms EBaMlProofs.Kernels.Witnesses.change_witness
#print axioms EBaMlProofs.Kernels.Witnesses.sufficient_witness
#print axioms EBaMlProofs.Kernels.Witnesses.gain_table_witness
#print axioms EBaMlProofs.Kernels.Witnesses.cover_check_witness
#print axioms EBaMlProofs.Kernels.Witnesses.prune_cover_witness
