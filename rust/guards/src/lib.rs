//! The checks and the index arithmetic of the binding `ebaml.core._kernels`, with contracts that Verus proves.
//!
//! The Lean refinement theorems of `proofs/EBaMlProofs/Kernels/` hold for the inputs that meet their hypotheses:
//! `Bounds` of `FeatureValues.lean`, `Fits` of `CoverCheck.lean`, and `Sorted` and `BoundsFit` of `CoverReduce.lean`.
//! The binding checks the inputs from Python before it calls a kernel. This crate holds those checks, and Verus proves
//! that each check accepts an input exactly when the input meets the hypotheses. It also holds the loops that cut the
//! flat output of a kernel into rows or columns, and Verus proves that they put each value at its place.
//!
//! The binding is not verified, so no function of this crate has a precondition: each one returns an error for an input
//! that it cannot use, and never panics, overflows or reads out of bounds. A plain build erases the contracts, so the
//! binding runs the code that Verus proves. `scripts/verification/verus.py` runs Verus on the crate.
#![expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "Verus proves that no index of this crate is out of bounds and that no arithmetic overflows"
)]

use vstd::prelude::*;

verus! {

/// The flat arrays of the features of kernels K3, K4 and K6 meet `Bounds` of `FeatureValues.lean`: one bin of the
/// instance for each feature, starts that do not decrease, the bins of each feature inside the scores, the deviations
/// and the flags, and the bin of the instance inside its feature.
pub open spec fn feature_bounds(
    score_count: nat,
    deviation_count: nat,
    allowed_count: nat,
    starts: Seq<usize>,
    instance_bins: Seq<usize>,
) -> bool {
    &&& starts.len() == instance_bins.len() + 1
    &&& forall|feature: int| 0 <= feature < instance_bins.len() ==> {
        &&& starts[feature] <= starts[feature + 1]
        &&& starts[feature] + instance_bins[feature] < starts[feature + 1]
        &&& starts[feature + 1] <= score_count
        &&& starts[feature + 1] <= deviation_count
        &&& starts[feature + 1] <= allowed_count
    }
}

/// The inputs that `check_feature_bounds` accepts: `feature_bounds`, and the end of the last feature inside the three
/// arrays. The second part adds a condition only when there is no feature.
pub open spec fn features_accepted(
    score_count: nat,
    deviation_count: nat,
    allowed_count: nat,
    starts: Seq<usize>,
    instance_bins: Seq<usize>,
) -> bool {
    &&& feature_bounds(score_count, deviation_count, allowed_count, starts, instance_bins)
    &&& starts.last() <= score_count
    &&& starts.last() <= deviation_count
    &&& starts.last() <= allowed_count
}

/// The bound that `check_feature_bounds` found broken, with the values that the binding names in its error.
pub enum FeatureBoundError {
    /// The starts are empty, so not even the end of the last feature is known.
    NoStart,
    /// The number of bins of the instance is not the number of features.
    InstanceCount {
        /// The number of features, one less than the number of starts.
        feature_count: usize,
        /// The number of bins of the instance.
        instance_count: usize,
    },
    /// The end of the last feature is past one of the three arrays.
    ReadsPast {
        /// The end of the last feature.
        last: usize,
    },
    /// The starts of a feature decrease, or the bin of the instance is not inside the feature.
    InstanceOutside {
        /// The index of the feature.
        feature: usize,
        /// The first bin of the feature.
        start: usize,
        /// The end of the feature: the first bin of the next feature.
        end: usize,
        /// The bin of the instance, counted from the first bin of the feature.
        instance_bin: usize,
    },
}

/// Starts that do not decrease up to `count` end each feature at most at the start `count`.
proof fn lemma_starts_reach(starts: Seq<usize>, count: int, feature: int)
    requires
        0 <= feature <= count < starts.len(),
        forall|position: int| 0 <= position < count ==> #[trigger] starts[position] <= starts[position + 1],
    ensures
        starts[feature] <= starts[count],
    decreases count - feature,
{
    if feature < count {
        lemma_starts_reach(starts, count, feature + 1);
    }
}

/// Check the bounds that the refinement theorems of K3, K4 and K6 assume.
///
/// The result is `Ok` exactly for `features_accepted`.
///
/// # Errors
///
/// The first broken bound: the count of the bins of the instance, then the end of the last feature, then the features
/// in order.
pub const fn check_feature_bounds(
    score_count: usize,
    deviation_count: usize,
    allowed_count: usize,
    starts: &[usize],
    instance_bins: &[usize],
) -> (result: Result<(), FeatureBoundError>)
    ensures
        result is Ok <==> features_accepted(
            score_count as nat,
            deviation_count as nat,
            allowed_count as nat,
            starts@,
            instance_bins@,
        ),
        result matches Err(FeatureBoundError::InstanceOutside { feature, .. }) ==> {
            &&& feature < instance_bins.len()
            &&& !(starts[feature as int] <= starts[feature + 1] && starts[feature as int]
                + instance_bins[feature as int] < starts[feature + 1])
        },
{
    if starts.is_empty() {
        return Err(FeatureBoundError::NoStart);
    }
    let feature_count = starts.len() - 1;
    if instance_bins.len() != feature_count {
        return Err(FeatureBoundError::InstanceCount { feature_count, instance_count: instance_bins.len() });
    }
    let last = starts[feature_count];
    if last > score_count || last > deviation_count || last > allowed_count {
        return Err(FeatureBoundError::ReadsPast { last });
    }
    let mut feature: usize = 0;
    while feature < feature_count
        invariant
            feature <= feature_count,
            feature_count == instance_bins.len(),
            starts.len() == feature_count + 1,
            last == starts[feature_count as int],
            last <= score_count && last <= deviation_count && last <= allowed_count,
            forall|earlier: int| 0 <= earlier < feature ==> {
                &&& #[trigger] starts[earlier] <= starts[earlier + 1]
                &&& starts[earlier] + instance_bins[earlier] < starts[earlier + 1]
            },
        decreases feature_count - feature,
    {
        let start = starts[feature];
        let end = starts[feature + 1];
        let instance_bin = instance_bins[feature];
        if start > end || instance_bin >= end - start {
            return Err(FeatureBoundError::InstanceOutside { feature, start, end, instance_bin });
        }
        assert(starts[feature as int] <= starts[feature + 1] && starts[feature as int] + instance_bins[feature as int]
            < starts[feature + 1]);
        feature += 1;
    }
    assert forall|position: int| 0 <= position < feature_count implies {
        &&& #[trigger] starts[position + 1] <= score_count
        &&& starts[position + 1] <= deviation_count
        &&& starts[position + 1] <= allowed_count
    } by {
        lemma_starts_reach(starts@, feature_count as int, position + 1);
    }
    Ok(())
}

/// Each choice of a covering problem names a row of the gains, `Fits` of `CoverCheck.lean`: the gains of the choice
/// end inside the `row_count * margin_count` values of the gains.
pub open spec fn choices_fit(choices: Seq<usize>, row_count: nat, margin_count: nat) -> bool {
    forall|position: int|
        0 <= position < choices.len() ==> choices[position] * margin_count + margin_count <= row_count * margin_count
}

/// Find the first choice that is not a row of the gains. `None` exactly when every choice is below `row_count`, and
/// then the choices meet `Fits` for every count of margins.
#[must_use]
pub const fn first_choice_outside(choices: &[usize], row_count: usize) -> (result: Option<usize>)
    ensures
        result is None <==> forall|position: int| 0 <= position < choices.len() ==> choices[position] < row_count,
        result is None ==> forall|margin_count: nat| choices_fit(choices@, row_count as nat, margin_count),
        result matches Some(choice) ==> row_count <= choice && choices@.contains(choice),
{
    let mut position: usize = 0;
    while position < choices.len()
        invariant
            position <= choices.len(),
            forall|earlier: int| 0 <= earlier < position ==> choices[earlier] < row_count,
        decreases choices.len() - position,
    {
        if choices[position] >= row_count {
            return Some(choices[position]);
        }
        position += 1;
    }
    assert forall|margin_count: nat| choices_fit(choices@, row_count as nat, margin_count) by {
        assert forall|position: int| 0 <= position < choices.len() implies choices[position] * margin_count
            + margin_count <= row_count * margin_count by {
            vstd::arithmetic::mul::lemma_mul_inequality(choices[position] + 1, row_count as int, margin_count as int);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
                margin_count as int,
                choices[position] as int,
                1,
            );
        }
    }
    None
}

/// The bounds of the groups of a covering problem do not decrease, `Sorted` of `CoverReduce.lean`.
pub open spec fn bounds_sorted(bounds: Seq<usize>) -> bool {
    forall|group: int| 0 <= group && group + 1 < bounds.len() ==> #[trigger] bounds[group] <= bounds[group + 1]
}

/// The rows below each bound have their gains inside the `row_count * margin_count` values of the gains, `BoundsFit`
/// of `CoverReduce.lean`.
pub open spec fn bounds_fit(bounds: Seq<usize>, row_count: nat, margin_count: nat) -> bool {
    forall|group: int| 0 <= group < bounds.len() ==> bounds[group] * margin_count <= row_count * margin_count
}

/// Check the bounds of the groups of kernel K9: true exactly when they do not decrease and the last one is at most
/// `row_count`. Then they meet `Sorted` and `BoundsFit` for every count of margins.
#[must_use]
pub const fn group_bounds_valid(bounds: &[usize], row_count: usize) -> (result: bool)
    ensures
        result <==> (bounds_sorted(bounds@) && (bounds.len() > 0 ==> bounds@.last() <= row_count)),
        result ==> forall|margin_count: nat| bounds_fit(bounds@, row_count as nat, margin_count),
{
    if bounds.is_empty() {
        return true;
    }
    let mut group: usize = 0;
    while group + 1 < bounds.len()
        invariant
            bounds.len() > 0,
            group < bounds.len(),
            forall|earlier: int| 0 <= earlier < group ==> #[trigger] bounds[earlier] <= bounds[earlier + 1],
        decreases bounds.len() - group,
    {
        if bounds[group] > bounds[group + 1] {
            return false;
        }
        group += 1;
    }
    if bounds[bounds.len() - 1] > row_count {
        return false;
    }
    assert forall|margin_count: nat| bounds_fit(bounds@, row_count as nat, margin_count) by {
        assert forall|position: int| 0 <= position < bounds.len() implies bounds[position] * margin_count
            <= row_count * margin_count by {
            lemma_starts_reach(bounds@, bounds.len() - 1, position);
            vstd::arithmetic::mul::lemma_mul_inequality(bounds[position] as int, row_count as int, margin_count as int);
        }
    }
    true
}

/// The value at row `row` and column `column` of `values`, read as rows of `column_count` values.
pub open spec fn at<T>(values: Seq<T>, column_count: nat, row: nat, column: nat) -> T {
    values[(row * column_count + column) as int]
}

/// A position inside a table of `row_count` rows of `column_count` values is inside the flat array of the table.
proof fn lemma_cell_inside(row_count: nat, column_count: nat, row: nat, column: nat)
    requires
        row < row_count,
        column < column_count,
    ensures
        row * column_count + column < row_count * column_count,
{
    vstd::arithmetic::mul::lemma_mul_inequality(row as int + 1, row_count as int, column_count as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(column_count as int, row as int, 1);
}

/// The size of a table, or `None` if it overflows `usize`.
const fn table_size(row_count: usize, column_count: usize) -> (result: Option<usize>)
    ensures
        result matches Some(size) ==> size == row_count * column_count,
        result is None ==> row_count * column_count > usize::MAX,
{
    row_count.checked_mul(column_count)
}

/// Cut the flat array of a table into its rows, as kernel K13 needs for `centre_scores`.
///
/// `None` exactly when the array does not hold `row_count * column_count` values. Row `row` then holds the values
/// from `row * column_count`.
pub fn rows<T: Copy>(values: &[T], row_count: usize, column_count: usize) -> (result: Option<Vec<Vec<T>>>)
    ensures
        result is None <==> values.len() != row_count * column_count,
        result matches Some(table) ==> {
            &&& table.len() == row_count
            &&& forall|row: int| 0 <= row < row_count ==> #[trigger] table[row].len() == column_count
            &&& forall|row: int, column: int|
                0 <= row < row_count && 0 <= column < column_count ==> table[row][column] == at(
                    values@,
                    column_count as nat,
                    row as nat,
                    column as nat,
                )
        },
{
    match table_size(row_count, column_count) {
        None => {
            return None;
        },
        Some(size) => {
            if values.len() != size {
                return None;
            }
        },
    }
    let mut table: Vec<Vec<T>> = Vec::with_capacity(row_count);
    let mut row: usize = 0;
    while row < row_count
        invariant
            row <= row_count,
            values.len() == row_count * column_count,
            table.len() == row,
            forall|earlier: int| 0 <= earlier < row ==> #[trigger] table[earlier].len() == column_count,
            forall|earlier: int, column: int|
                0 <= earlier < row && 0 <= column < column_count ==> table[earlier][column] == at(
                    values@,
                    column_count as nat,
                    earlier as nat,
                    column as nat,
                ),
        decreases row_count - row,
    {
        let mut cells: Vec<T> = Vec::with_capacity(column_count);
        let mut column: usize = 0;
        while column < column_count
            invariant
                row < row_count,
                column <= column_count,
                values.len() == row_count * column_count,
                cells.len() == column,
                forall|earlier: int| 0 <= earlier < column ==> cells[earlier] == at(
                    values@,
                    column_count as nat,
                    row as nat,
                    earlier as nat,
                ),
            decreases column_count - column,
        {
            proof {
                lemma_cell_inside(row_count as nat, column_count as nat, row as nat, column as nat);
            }
            cells.push(values[row * column_count + column]);
            column += 1;
        }
        table.push(cells);
        row += 1;
    }
    Some(table)
}

/// Cut the flat array of a table into its columns, as kernel K11 needs for `scaled_rows`.
///
/// `None` exactly when the array does not hold `row_count * column_count` values. Column `column` then holds the value
/// of each row at the column.
pub fn columns<T: Copy>(values: &[T], row_count: usize, column_count: usize) -> (result: Option<Vec<Vec<T>>>)
    ensures
        result is None <==> values.len() != row_count * column_count,
        result matches Some(table) ==> {
            &&& table.len() == column_count
            &&& forall|column: int| 0 <= column < column_count ==> #[trigger] table[column].len() == row_count
            &&& forall|column: int, row: int|
                0 <= column < column_count && 0 <= row < row_count ==> table[column][row] == at(
                    values@,
                    column_count as nat,
                    row as nat,
                    column as nat,
                )
        },
{
    match table_size(row_count, column_count) {
        None => {
            return None;
        },
        Some(size) => {
            if values.len() != size {
                return None;
            }
        },
    }
    let mut table: Vec<Vec<T>> = Vec::with_capacity(column_count);
    let mut column: usize = 0;
    while column < column_count
        invariant
            column <= column_count,
            values.len() == row_count * column_count,
            table.len() == column,
            forall|earlier: int| 0 <= earlier < column ==> #[trigger] table[earlier].len() == row_count,
            forall|earlier: int, row: int|
                0 <= earlier < column && 0 <= row < row_count ==> table[earlier][row] == at(
                    values@,
                    column_count as nat,
                    row as nat,
                    earlier as nat,
                ),
        decreases column_count - column,
    {
        let mut cells: Vec<T> = Vec::with_capacity(row_count);
        let mut row: usize = 0;
        while row < row_count
            invariant
                column < column_count,
                row <= row_count,
                values.len() == row_count * column_count,
                cells.len() == row,
                forall|earlier: int| 0 <= earlier < row ==> cells[earlier] == at(
                    values@,
                    column_count as nat,
                    earlier as nat,
                    column as nat,
                ),
            decreases row_count - row,
        {
            proof {
                lemma_cell_inside(row_count as nat, column_count as nat, row as nat, column as nat);
            }
            cells.push(values[row * column_count + column]);
            row += 1;
        }
        table.push(cells);
        column += 1;
    }
    Some(table)
}

} // verus!
