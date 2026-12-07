//! The Python module `ebaml.core._kernels`. It reads the NumPy arrays and calls the kernels of `ebaml-kernels`.
//!
//! This crate is not translated to Lean, so it does no arithmetic: it only passes the shape and the scores of an array
//! to a kernel. `ebaml.core.kernels` is the one Python module that calls it.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// Kernel K1: the index of the first bin of each group of the greedy merge, for rows of scores of shape
/// `(bin_count, width)`. The slice that the kernel reads holds `bin_count * width` scores, which is the precondition
/// of the refinement theorem `group_starts_spec`.
#[pyfunction]
fn group_starts(score_rows: PyReadonlyArray2<'_, f64>, threshold: f64) -> Vec<usize> {
    let array = score_rows.as_array();
    let (bin_count, width) = array.dim();
    let rows = array.as_standard_layout();
    let scores = rows.as_slice().expect("an array in standard layout is contiguous");
    ebaml_kernels::group_starts(scores, bin_count, width, threshold)
}

/// Kernel K2: the score of each bin moved by `z` standard deviations, `sign * score - z * deviation` with
/// `towards_outcome` and `sign * score + z * deviation` without it. The two arrays must have the same length, which is
/// the precondition of the refinement theorem `robust_scores_spec`.
#[pyfunction]
fn robust_scores<'py>(
    python: Python<'py>,
    scores: PyReadonlyArray1<'py, f64>,
    deviations: PyReadonlyArray1<'py, f64>,
    sign: f64,
    z: f64,
    towards_outcome: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let score_array = scores.as_array();
    let deviation_array = deviations.as_array();
    let bin_count = score_array.len();
    if deviation_array.len() != bin_count {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "The kernel of the robust scores needs one deviation for each score, but it got {} scores and {} deviations.",
            bin_count,
            deviation_array.len()
        )));
    }
    let score_values = score_array.as_standard_layout();
    let deviation_values = deviation_array.as_standard_layout();
    let robust = ebaml_kernels::robust_scores(
        score_values.as_slice().expect("an array in standard layout is contiguous"),
        deviation_values.as_slice().expect("an array in standard layout is contiguous"),
        bin_count,
        sign,
        z,
        towards_outcome,
    );
    Ok(PyArray1::from_vec(python, robust))
}

#[pymodule]
fn _kernels(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(group_starts, module)?)?;
    module.add_function(wrap_pyfunction!(robust_scores, module)?)
}
