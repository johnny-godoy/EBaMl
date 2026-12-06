//! The Python binding of the verified kernels. This crate is not translated to Lean: it only reads the NumPy array
//! and calls the verified function of `ebaml-kernels-core`.

use numpy::PyReadonlyArray2;
use pyo3::prelude::*;

/// The index of the first bin of each group that the greedy merge makes, for rows of scores of shape
/// `(bin_count, width)`.
#[pyfunction]
fn group_starts(score_rows: PyReadonlyArray2<'_, f64>, threshold: f64) -> PyResult<Vec<usize>> {
    let array = score_rows.as_array();
    let (bin_count, width) = array.dim();
    let contiguous = array.as_standard_layout();
    let scores = contiguous
        .as_slice()
        .expect("an array in standard layout is contiguous");
    Ok(ebaml_kernels_core::group_starts(scores, bin_count, width, threshold))
}

#[pymodule]
fn _kernels(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(group_starts, module)?)
}
