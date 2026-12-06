//! The Python module `ebaml.core._kernels`. It reads the NumPy arrays and calls the kernels of `ebaml-kernels`.
//!
//! This crate is not translated to Lean, so it does no arithmetic: it only passes the shape and the scores of an array
//! to a kernel. `ebaml.core.kernels` is the one Python module that calls it.

use numpy::PyReadonlyArray2;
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

#[pymodule]
fn _kernels(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(group_starts, module)?)
}
