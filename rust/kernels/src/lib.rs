//! The kernels of ebaml, in the subset of Rust that Charon and Aeneas translate to Lean.
//!
//! Each public function is a kernel. `proofs/EBaMlProofs/Kernels/Rust.lean` is the Lean translation of this crate,
//! which `proofs/translate.sh` writes. For each kernel, a refinement theorem in `proofs/EBaMlProofs/Kernels/` says that
//! the translation does not fail on the inputs that the binding passes, and that it returns what the Lean kernel of
//! `proofs/kernels` returns. The theorems of the proof papers then hold for the Rust code.
//!
//! Keep each function in the subset that Aeneas accepts: loops with indices, slices, `Vec`, `f64` arithmetic and
//! comparisons, and no early return inside a loop.
//!
//! Kernel K1 is `group_starts`. The scores of a graph are a flat slice of `bin_count * width` values, one row of
//! `width` values for each bin. `group_starts` is the greedy merge of `EBaMlKernels.GroupStarts.groupStarts` with the
//! closeness test `rowsClose`: the first bin opens a group, and each next bin joins the open group if it is close to
//! the first bin of the group.

/// Tests if the row `row` is close to the row `anchor`: in every column, `anchor - row` and `row - anchor` are both
/// at most `threshold`. A NaN makes the rows not close, because a comparison with a NaN is false.
pub fn rows_close(scores: &[f64], width: usize, anchor: usize, row: usize, threshold: f64) -> bool {
    let anchor_start = anchor * width;
    let row_start = row * width;
    let mut close = true;
    let mut column = 0;
    while column < width {
        let anchor_score = scores[anchor_start + column];
        let row_score = scores[row_start + column];
        let difference = anchor_score - row_score;
        let reverse_difference = row_score - anchor_score;
        if !(difference <= threshold && reverse_difference <= threshold) {
            close = false;
        }
        column += 1;
    }
    close
}

/// The index of the first bin of each group, in order. The first entry is `0` when `bin_count` is not zero.
pub fn group_starts(scores: &[f64], bin_count: usize, width: usize, threshold: f64) -> Vec<usize> {
    let mut starts = Vec::new();
    if bin_count == 0 {
        return starts;
    }
    starts.push(0);
    let mut anchor = 0;
    let mut bin = 1;
    while bin < bin_count {
        if !rows_close(scores, width, anchor, bin, threshold) {
            starts.push(bin);
            anchor = bin;
        }
        bin += 1;
    }
    starts
}

#[cfg(test)]
mod tests {
    use super::group_starts;

    #[test]
    fn the_example_of_the_docstring_has_two_groups() {
        assert_eq!(group_starts(&[0.0, 0.1, 1.0, 1.05], 4, 1, 0.2), vec![0, 2]);
    }

    #[test]
    fn a_nan_opens_a_group_and_the_next_bin_opens_one_too() {
        assert_eq!(group_starts(&[0.0, f64::NAN, 0.0], 3, 1, 1.0), vec![0, 1, 2]);
    }

    #[test]
    fn no_bins_give_no_groups() {
        assert_eq!(group_starts(&[], 0, 2, 1.0), Vec::<usize>::new());
    }
}
