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
//!
//! Kernel K2 is `robust_scores`. It moves the score of each bin by `z` standard deviations, in the direction of the
//! outcome: `sign * score - z * deviation` for the scores that are guaranteed in favour of the outcome, and
//! `sign * score + z * deviation` for the pessimistic scores. It is `EBaMlKernels.RobustScores.robustScores`.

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

/// The score of one bin moved by `z` standard deviations: `sign * score - z * deviation` with `towards_outcome`, and
/// `sign * score + z * deviation` without it. The two products are rounded first, then the sum or the difference.
pub fn robust_score(sign: f64, z: f64, towards_outcome: bool, score: f64, deviation: f64) -> f64 {
    let signed = sign * score;
    let moved = z * deviation;
    if towards_outcome {
        signed - moved
    } else {
        signed + moved
    }
}

/// The robust score of each of the first `bin_count` bins, in order.
pub fn robust_scores(
    scores: &[f64],
    deviations: &[f64],
    bin_count: usize,
    sign: f64,
    z: f64,
    towards_outcome: bool,
) -> Vec<f64> {
    let mut robust = Vec::with_capacity(bin_count);
    let mut bin = 0;
    while bin < bin_count {
        robust.push(robust_score(sign, z, towards_outcome, scores[bin], deviations[bin]));
        bin += 1;
    }
    robust
}

#[cfg(test)]
mod tests {
    use super::{group_starts, robust_scores};

    #[test]
    fn the_robust_scores_move_by_z_deviations() {
        let scores = [1.0, -1.0];
        let deviations = [0.5, 0.25];
        assert_eq!(robust_scores(&scores, &deviations, 2, 1.0, 2.0, true), vec![0.0, -1.5]);
        assert_eq!(robust_scores(&scores, &deviations, 2, 1.0, 2.0, false), vec![2.0, -0.5]);
        assert_eq!(robust_scores(&scores, &deviations, 2, -1.0, 2.0, true), vec![-2.0, 0.5]);
    }

    #[test]
    fn no_bins_give_no_robust_scores() {
        assert_eq!(robust_scores(&[], &[], 0, 1.0, 1.0, true), Vec::<f64>::new());
    }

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
