//! The Python module `ebaml.core._kernels`. It reads the NumPy arrays and calls the kernels of `ebaml-kernels`.
//!
//! This crate is not translated to Lean, so it does no arithmetic: it only passes the shape and the scores of an array
//! to a kernel. The checks of the inputs and the loops that cut the output of a kernel into rows are in `ebaml-guards`,
//! whose contracts Verus proves. `ebaml.core.kernels` is the one Python module that calls this crate.
// PyO3 extracts each argument of a Python function as an owned value (`PyReadonlyArray1`, `PyRef`, `Vec`), and it
// accepts no reference to such a value, so the arguments of the functions below must stay owned.
#![expect(
    clippy::needless_pass_by_value,
    reason = "PyO3 extracts each argument of a Python function as an owned value"
)]

use ebaml_guards::FeatureBoundError;
use numpy::ndarray::{CowArray, Dimension};
use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// The values of an array in the standard layout, as one slice. An array in the standard layout is contiguous, so the
/// error is a defect of this crate, and it reaches Python as a `ValueError` with a message, not as a panic.
fn contiguous<'array, Element, Shape: Dimension>(
    array: &'array CowArray<'_, Element, Shape>,
) -> PyResult<&'array [Element]> {
    array.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("The binding of the kernels got an array that is not contiguous.")
    })
}

/// Kernel K1: the index of the first bin of each group of the greedy merge, for rows of scores of shape
/// `(bin_count, width)`. The slice that the kernel reads holds `bin_count * width` scores, which is the precondition
/// of the refinement theorem `group_starts_spec`.
#[pyfunction]
fn group_starts(score_rows: PyReadonlyArray2<'_, f64>, threshold: f64) -> PyResult<Vec<usize>> {
    let array = score_rows.as_array();
    let (bin_count, width) = array.dim();
    let rows = array.as_standard_layout();
    Ok(ebaml_kernels::group_starts(contiguous(&rows)?, bin_count, width, threshold))
}

/// Kernel K2: the score of each bin moved by `deviation_weight` standard deviations.
///
/// The score is `sign * score - deviation_weight * deviation` with `towards_outcome` and
/// `sign * score + deviation_weight * deviation` without it. The two arrays must have the same length, which is the
/// precondition of the refinement theorem `robust_scores_spec`.
#[pyfunction]
fn robust_scores<'py>(
    python: Python<'py>,
    scores: PyReadonlyArray1<'py, f64>,
    deviations: PyReadonlyArray1<'py, f64>,
    sign: f64,
    deviation_weight: f64,
    towards_outcome: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let score_array = scores.as_array();
    let deviation_array = deviations.as_array();
    let bin_count = score_array.len();
    if deviation_array.len() != bin_count {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the robust scores needs one deviation for each score, but it got {} scores and {} \
             deviations.",
            bin_count,
            deviation_array.len()
        )));
    }
    let score_values = score_array.as_standard_layout();
    let deviation_values = deviation_array.as_standard_layout();
    let robust = ebaml_kernels::robust_scores(
        contiguous(&score_values)?,
        contiguous(&deviation_values)?,
        bin_count,
        sign,
        deviation_weight,
        towards_outcome,
    );
    Ok(PyArray1::from_vec(python, robust))
}

/// The answer of kernels K3 and K4: the order, the lowest bins, whether a prefix passes, its length, the total and the
/// flag of the certificate.
type ThresholdAnswer = (Vec<usize>, Vec<usize>, bool, usize, f64, bool);

/// Fail with a `ValueError` that names the broken bound of the inputs.
fn bound_error(message: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!("The kernel {message}"))
}

/// Check the bounds that the refinement theorems of K3, K4 and K6 assume (`Bounds` of
/// `EBaMlProofs.Kernels.FeatureValues`), so that a kernel reads no entry out of bounds and does not fail.
/// `ebaml_guards::check_feature_bounds` does the check, and Verus proves that it accepts exactly the inputs that meet
/// `Bounds`.
fn check_bounds(
    bin_count: usize,
    deviation_count: usize,
    allowed_count: usize,
    starts: &[usize],
    instance_bins: &[usize],
) -> PyResult<()> {
    ebaml_guards::check_feature_bounds(bin_count, deviation_count, allowed_count, starts, instance_bins).map_err(
        |error| match error {
            FeatureBoundError::NoStart => {
                bound_error("needs the first bin of each feature and the end, but it got no start.")
            }
            FeatureBoundError::InstanceCount { feature_count, instance_count } => bound_error(&format!(
                "needs one bin of the instance for each of the {feature_count} features, but it got {instance_count}."
            )),
            FeatureBoundError::ReadsPast { last } => bound_error(&format!(
                "reads {last} bins, but it got {bin_count} scores, {deviation_count} deviations and {allowed_count} \
                 flags."
            )),
            FeatureBoundError::InstanceOutside { feature, start, end, instance_bin } => bound_error(&format!(
                "needs the bin of the instance inside each feature, but feature {feature} starts at {start} and ends \
                 at {end} and the bin of the instance is {instance_bin}."
            )),
        },
    )
}

/// The flat arrays of the features of kernels K3, K4 and K6, in the standard layout. Feature `i` has the bins
/// `starts[i]` to `starts[i + 1] - 1`, so `starts` has one entry more than `instance_bins`. The constructor checks the
/// bounds that the refinement theorems assume, so a kernel that reads the arrays reads no entry out of bounds.
#[pyclass(frozen)]
struct Features {
    /// The score of each bin of each feature.
    scores: Vec<f64>,
    /// The standard deviation of the score of each bin.
    deviations: Vec<f64>,
    /// Whether each bin may be the bin of a change.
    allowed: Vec<bool>,
    /// The index of the first bin of each feature, and then the count of all bins.
    starts: Vec<usize>,
    /// The bin of the instance in each feature, counted from the first bin of the feature.
    instance_bins: Vec<usize>,
}

#[pymethods]
impl Features {
    /// Read the arrays in any order of their memory, and check the bounds of `Bounds`.
    #[new]
    fn new(
        scores: PyReadonlyArray1<'_, f64>,
        deviations: PyReadonlyArray1<'_, f64>,
        allowed: PyReadonlyArray1<'_, bool>,
        starts: PyReadonlyArray1<'_, usize>,
        instance_bins: PyReadonlyArray1<'_, usize>,
    ) -> PyResult<Self> {
        let features = Self {
            scores: scores.as_array().as_standard_layout().to_vec(),
            deviations: deviations.as_array().as_standard_layout().to_vec(),
            allowed: allowed.as_array().as_standard_layout().to_vec(),
            starts: starts.as_array().as_standard_layout().to_vec(),
            instance_bins: instance_bins.as_array().as_standard_layout().to_vec(),
        };
        check_bounds(
            features.scores.len(),
            features.deviations.len(),
            features.allowed.len(),
            &features.starts,
            &features.instance_bins,
        )?;
        Ok(features)
    }
}

/// Kernels K3 and K4: the threshold search of the minimum change (K3) and of the minimum sufficient reason (K4).
/// `Features` holds the bounds of the refinement theorem `threshold_search_spec`.
#[expect(clippy::too_many_arguments, reason = "one argument for each input of the kernel, as the theorem names them")]
#[pyfunction]
fn threshold_search(
    features: PyRef<'_, Features>,
    sign: f64,
    deviation_weight: f64,
    offset: f64,
    towards_outcome: bool,
    first: usize,
    slack: f64,
    floor: f64,
) -> ThresholdAnswer {
    let answer = ebaml_kernels::threshold_search(
        &features.scores,
        &features.deviations,
        &features.allowed,
        &features.starts,
        &features.instance_bins,
        features.instance_bins.len(),
        sign,
        deviation_weight,
        offset,
        towards_outcome,
        first,
        slack,
        floor,
    );
    (answer.order, answer.bins, answer.found, answer.count, answer.total, answer.certified)
}

/// Kernel K6: the worst case, the gains and the largest size of one margin of the covering problem of a sufficient
/// reason. `Features` holds the bounds of the refinement theorem `gain_table_spec`.
#[pyfunction]
fn gain_table(features: PyRef<'_, Features>, sign: f64, deviation_weight: f64, offset: f64) -> (f64, Vec<f64>, f64) {
    let table = ebaml_kernels::gain_table(
        &features.scores,
        &features.deviations,
        &features.allowed,
        &features.starts,
        &features.instance_bins,
        features.instance_bins.len(),
        sign,
        deviation_weight,
        offset,
    );
    (table.worst, table.gains, table.largest)
}

/// Kernel K6 of a counterfactual: the worst case of one margin, and the gain of each allowed bin other than the bin
/// of the instance, feature by feature. `Features` holds the bounds of the refinement theorem `alternative_gains_spec`.
#[pyfunction]
fn alternative_gains(
    features: PyRef<'_, Features>,
    sign: f64,
    deviation_weight: f64,
    offset: f64,
    towards_outcome: bool,
) -> (f64, Vec<f64>, f64) {
    let table = ebaml_kernels::alternative_gains(
        &features.scores,
        &features.deviations,
        &features.allowed,
        &features.starts,
        &features.instance_bins,
        features.instance_bins.len(),
        sign,
        deviation_weight,
        offset,
        towards_outcome,
    );
    (table.worst, table.gains, table.largest)
}

/// The view of a margin of kernel K6: the difference of the scores and the sum of the deviations of each bin.
type MarginView<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// Kernel K6 of a margin of a model with several classes: for each bin, the score of the winner minus the score of
/// the rival, and the sum of their deviations. The four arrays must have one length, which is the precondition of the
/// refinement theorem `margin_view_eq`.
#[pyfunction]
fn margin_view<'py>(
    python: Python<'py>,
    winner_scores: PyReadonlyArray1<'py, f64>,
    rival_scores: PyReadonlyArray1<'py, f64>,
    winner_deviations: PyReadonlyArray1<'py, f64>,
    rival_deviations: PyReadonlyArray1<'py, f64>,
) -> PyResult<MarginView<'py>> {
    let arrays =
        [winner_scores.as_array(), rival_scores.as_array(), winner_deviations.as_array(), rival_deviations.as_array()];
    let bin_count = arrays[0].len();
    if arrays.iter().any(|array| array.len() != bin_count) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the view of a margin needs four arrays of one length, but it got the lengths {}, {}, {} \
             and {}.",
            arrays[0].len(),
            arrays[1].len(),
            arrays[2].len(),
            arrays[3].len()
        )));
    }
    let [winner_score_values, rival_score_values, winner_deviation_values, rival_deviation_values] =
        arrays.each_ref().map(|array| array.as_standard_layout());
    let view = ebaml_kernels::margin_view(
        contiguous(&winner_score_values)?,
        contiguous(&rival_score_values)?,
        contiguous(&winner_deviation_values)?,
        contiguous(&rival_deviation_values)?,
        bin_count,
    );
    Ok((PyArray1::from_vec(python, view.scores), PyArray1::from_vec(python, view.deviations)))
}

/// Kernel K5: the first margin whose answer has the fewest changes, among the margins with an answer, and whether
/// the answer of every margin is certified. The three lists hold one entry for each margin, which is the precondition
/// of the refinement theorem `smallest_margin_spec`.
#[pyfunction]
fn smallest_margin(found: Vec<bool>, counts: Vec<usize>, certified: Vec<bool>) -> PyResult<(bool, usize, bool)> {
    let margin_count = found.len();
    if counts.len() != margin_count || certified.len() != margin_count {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the choice of the margin needs one count and one flag for each margin, but it got {} \
             margins, {} counts and {} flags.",
            margin_count,
            counts.len(),
            certified.len()
        )));
    }
    let choice = ebaml_kernels::smallest_margin(&found, &counts, &certified, margin_count);
    Ok((choice.found, choice.margin, choice.certified))
}

/// The worst cases, the gains in one slice, and the count of margins of a covering problem, after the checks of the
/// preconditions of the refinement theorems of kernels K7 and K8: `worst` holds one value for each column of the gains,
/// and each choice is a row of the gains.
struct CoverInputs {
    /// The worst case of each margin.
    worst: Vec<f64>,
    /// The gains of each choice in each margin, one row for each choice.
    gains: Vec<f64>,
    /// The count of the margins, which is the width of a row of the gains.
    margin_count: usize,
}

/// Read the worst cases and the gains of a covering problem, and check the preconditions of kernels K7 and K8.
fn cover_inputs(
    worst: &PyReadonlyArray1<'_, f64>,
    gains: &PyReadonlyArray2<'_, f64>,
    choices: &[usize],
) -> PyResult<CoverInputs> {
    let gain_rows = gains.as_array();
    let (row_count, margin_count) = gain_rows.dim();
    let worst_values = worst.as_array();
    if worst_values.len() != margin_count {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "A kernel of a cover needs one worst case for each column of the gains, but it got {} worst cases and {} \
             columns.",
            worst_values.len(),
            margin_count
        )));
    }
    if let Some(choice) = ebaml_guards::first_choice_outside(choices, row_count) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "A kernel of a cover needs a row of the gains for each choice, but the choice {choice} is not one of \
             the {row_count} rows."
        )));
    }
    Ok(CoverInputs {
        worst: worst_values.iter().copied().collect(),
        gains: gain_rows.as_standard_layout().iter().copied().collect(),
        margin_count,
    })
}

/// Kernel K7: each margin of a covering problem when the rows `choices` of the gains are picked, whether every margin
/// is above zero, whether every margin is clear of zero by the tolerance, and the largest size of the run. The gains
/// have one row for each alternative and one column for each margin. `cover_inputs` checks the preconditions of the
/// refinement theorem `cover_check_spec`.
#[pyfunction]
fn cover_check<'py>(
    python: Python<'py>,
    worst: PyReadonlyArray1<'py, f64>,
    gains: PyReadonlyArray2<'py, f64>,
    choices: Vec<usize>,
    slack: f64,
    floor: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, bool, bool, f64)> {
    let inputs = cover_inputs(&worst, &gains, &choices)?;
    let check = ebaml_kernels::cover_check(&inputs.worst, &inputs.gains, inputs.margin_count, &choices, slack, floor);
    Ok((PyArray1::from_vec(python, check.margins), check.sufficient, check.certified, check.largest))
}

/// Kernel K8: the removal pass of the greedy. From the last choice to the first, it removes each choice whose removal
/// keeps the set sufficient for the test of kernel K7. `cover_inputs` checks the preconditions of the refinement
/// theorem `prune_cover_spec`.
#[pyfunction]
fn prune_cover(
    worst: PyReadonlyArray1<'_, f64>,
    gains: PyReadonlyArray2<'_, f64>,
    choices: Vec<usize>,
) -> PyResult<Vec<usize>> {
    let inputs = cover_inputs(&worst, &gains, &choices)?;
    Ok(ebaml_kernels::prune_cover(&inputs.worst, &inputs.gains, inputs.margin_count, &choices))
}

/// Kernel K9: the rows of a covering problem that are useful and that no useful row of their group dominates. The
/// group `group` holds the rows from `bounds[group]` to `bounds[group + 1]`.
#[pyfunction]
fn reduce_cover(gains: PyReadonlyArray2<'_, f64>, bounds: Vec<usize>) -> PyResult<Vec<usize>> {
    let gain_rows = gains.as_array();
    let (row_count, margin_count) = gain_rows.dim();
    if !ebaml_guards::group_bounds_valid(&bounds, row_count) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the reduction needs bounds of the groups that do not decrease and that are at most the \
             {row_count} rows, but it got {bounds:?}."
        )));
    }
    let values: Vec<f64> = gain_rows.as_standard_layout().iter().copied().collect();
    Ok(ebaml_kernels::reduce_cover(&values, margin_count, &bounds))
}

/// Kernel K10: the status of a cover, as a code. `0`: at the lower bound of a search by size. `1`: proved by the
/// solver. `2`: no proof. `3`: kernel K7 did not certify the check of the set.
#[pyfunction]
#[pyo3(signature = (size, lower_bound, *, by_size, proved, certified))]
const fn cover_status(size: usize, lower_bound: usize, by_size: bool, proved: bool, certified: bool) -> u8 {
    ebaml_kernels::cover_status(size, lower_bound, by_size, proved, certified)
}

/// Kernel K10: a number of changes times the cheapest cost of a change.
#[pyfunction]
fn cost_bound(count: f64, cheapest: f64) -> f64 {
    ebaml_kernels::cost_bound(count, cheapest)
}

/// Kernel K11: the coefficients of the linear model, one row for each margin. `gains` holds one row for each choice
/// and one column for each margin, and `scales` holds the scale of each margin.
#[pyfunction]
fn scaled_rows(gains: PyReadonlyArray2<'_, f64>, scales: Vec<f64>, noise: f64) -> PyResult<Vec<Vec<f64>>> {
    let gain_rows = gains.as_array();
    let (choice_count, margin_count) = gain_rows.dim();
    if scales.len() != margin_count {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the linear model needs one scale for each of the {} margins, but it got {} scales.",
            margin_count,
            scales.len()
        )));
    }
    let values: Vec<f64> = gain_rows.as_standard_layout().iter().copied().collect();
    let coefficients = ebaml_kernels::scaled_rows(&values, &scales, noise);
    ebaml_guards::columns(&coefficients, choice_count, margin_count).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the linear model returned {} coefficients for {} choices and {} margins.",
            coefficients.len(),
            choice_count,
            margin_count
        ))
    })
}

/// Kernel K11: the least value of each scaled margin, `epsilon` minus the worst case divided by the scale.
#[pyfunction]
fn scaled_needs(worst: Vec<f64>, scales: Vec<f64>, epsilon: f64) -> PyResult<Vec<f64>> {
    if scales.len() != worst.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the linear model needs one scale for each of the {} margins, but it got {} scales.",
            worst.len(),
            scales.len()
        )));
    }
    Ok(ebaml_kernels::scaled_needs(&worst, &scales, epsilon))
}

/// Kernel K11: the positions of the values of a solution that are above `threshold`.
#[pyfunction]
fn picked(values: Vec<f64>, threshold: f64) -> Vec<usize> {
    ebaml_kernels::picked(&values, threshold)
}

/// Kernel K12: the reachable bins of a feature after a plan that moves the feature to the bins `used`.
#[pyfunction]
fn exclude_bins(reachable: Vec<bool>, used: Vec<usize>) -> Vec<bool> {
    ebaml_kernels::exclude_bins(&reachable, &used)
}

/// Kernel K13: the centred scores of a multiclass graph, each score minus the mean of its bin. `scores` holds one row
/// for each bin and one column for each class.
#[pyfunction]
fn centre_scores(scores: PyReadonlyArray2<'_, f64>) -> PyResult<Vec<Vec<f64>>> {
    let score_rows = scores.as_array();
    let (bin_count, width) = score_rows.dim();
    if width == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "The kernel of the centring needs at least one class for each bin, but the scores have no column.",
        ));
    }
    let values: Vec<f64> = score_rows.as_standard_layout().iter().copied().collect();
    // The count of the classes as a float, which the mean of a row divides by. `f64` holds every `u32` exactly.
    let class_count = u32::try_from(width).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the centring takes at most {} classes, but the scores have {width} columns.",
            u32::MAX
        ))
    })?;
    let centred = ebaml_kernels::centre_scores(&values, width, f64::from(class_count));
    ebaml_guards::rows(&centred, bin_count, width).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the centring returned {} scores for {} bins and {} classes.",
            centred.len(),
            bin_count,
            width
        ))
    })
}

/// The Python module `ebaml.core._kernels`, with the class `Features` and one function for each kernel.
#[pymodule(name = "_kernels")]
fn kernels(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Features>()?;
    module.add_function(wrap_pyfunction!(group_starts, module)?)?;
    module.add_function(wrap_pyfunction!(robust_scores, module)?)?;
    module.add_function(wrap_pyfunction!(threshold_search, module)?)?;
    module.add_function(wrap_pyfunction!(gain_table, module)?)?;
    module.add_function(wrap_pyfunction!(alternative_gains, module)?)?;
    module.add_function(wrap_pyfunction!(margin_view, module)?)?;
    module.add_function(wrap_pyfunction!(cover_check, module)?)?;
    module.add_function(wrap_pyfunction!(prune_cover, module)?)?;
    module.add_function(wrap_pyfunction!(reduce_cover, module)?)?;
    module.add_function(wrap_pyfunction!(cover_status, module)?)?;
    module.add_function(wrap_pyfunction!(cost_bound, module)?)?;
    module.add_function(wrap_pyfunction!(scaled_rows, module)?)?;
    module.add_function(wrap_pyfunction!(scaled_needs, module)?)?;
    module.add_function(wrap_pyfunction!(picked, module)?)?;
    module.add_function(wrap_pyfunction!(exclude_bins, module)?)?;
    module.add_function(wrap_pyfunction!(centre_scores, module)?)?;
    module.add_function(wrap_pyfunction!(smallest_margin, module)?)
}
