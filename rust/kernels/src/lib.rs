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
//! Kernel K2 is `robust_scores`. It moves the score of each bin by `deviation_weight` standard deviations, in the
//! direction of the outcome: `sign * score - deviation_weight * deviation` for the scores that are guaranteed in favour
//! of the outcome, and `sign * score + deviation_weight * deviation` for the pessimistic scores. It is
//! `EBaMlKernels.RobustScores.robustScores`.
//!
//! `sort_descending` is the stable sort of the kernels K3 and K4. It sorts the indices of the first `count` keys from
//! the largest key to the smallest, and keeps the order of the indices of equal keys. It is the insertion sort of
//! Mathlib, `List.insertionSort`, which inserts each index from the last to the first. For keys with no NaN it is
//! `EBaMlKernels.StableSort.sortDescending`, the merge sort of the Lean core library.
//!
//! Kernels K3 and K4 are `threshold_search`. For each feature, it finds the allowed bin with the lowest robust score
//! (`lowest_bin`), and the value of the feature: the drop of K3 (`sign * score - lowest`, the robust scores raised) or
//! the gain of K4 (`guaranteed - lowest`, the robust scores lowered). It sorts the features by value with
//! `sort_descending`, adds the values in that order, and finds the first prefix whose sum is above the threshold. The
//! threshold of K3 is the margin, and the threshold of K4 is minus the worst case. It also checks that each tested sum
//! is further than a tolerance from the threshold. The tolerance bounds the rounding errors of the whole run, so a
//! checked answer is the answer of the exact arithmetic (`EBaMlProofs.LocalExplanations.ThresholdFloat`).
#![expect(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "the refinement theorems prove that no index is out of bounds and that no arithmetic overflows"
)]
#![expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "the negated test `!(a <= b)` is the order of the proofs, which decide `<=` only, and a NaN fails it"
)]
#![expect(clippy::too_many_arguments, reason = "one argument for each input of the kernel, as the theorem names them")]
#![expect(
    clippy::suboptimal_flops,
    reason = "the proofs round each product and each sum on its own, and a fused multiply-add rounds once"
)]

/// Tests if the row `row` is close to the row `anchor`: in every column, `anchor - row` and `row - anchor` are both at
/// most `threshold`.
///
/// A NaN makes the rows not close, because a comparison with a NaN is false.
#[must_use]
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
#[must_use]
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

/// The score of one bin moved by `deviation_weight` standard deviations.
///
/// The score is `sign * score - deviation_weight * deviation` with `towards_outcome`, and
/// `sign * score + deviation_weight * deviation` without it. The two products are rounded first, then the sum or the
/// difference.
#[must_use]
pub fn robust_score(sign: f64, deviation_weight: f64, towards_outcome: bool, score: f64, deviation: f64) -> f64 {
    let signed = sign * score;
    let moved = deviation_weight * deviation;
    if towards_outcome {
        signed - moved
    } else {
        signed + moved
    }
}

/// The robust score of each of the first `bin_count` bins, in order.
#[must_use]
pub fn robust_scores(
    scores: &[f64],
    deviations: &[f64],
    bin_count: usize,
    sign: f64,
    deviation_weight: f64,
    towards_outcome: bool,
) -> Vec<f64> {
    let mut robust = Vec::with_capacity(bin_count);
    let mut bin = 0;
    while bin < bin_count {
        robust.push(robust_score(sign, deviation_weight, towards_outcome, scores[bin], deviations[bin]));
        bin += 1;
    }
    robust
}

/// The indices of `sorted` with `index` inserted before the first index whose key is at most the key of `index`, or at
/// the end if no such index exists.
///
/// A NaN key is never at most another key, and no key is at most a NaN key.
#[must_use]
pub fn ordered_insert(keys: &[f64], sorted: &[usize], index: usize) -> Vec<usize> {
    let key = keys[index];
    let mut inserted = Vec::new();
    let mut placed = false;
    let mut position = 0;
    while position < sorted.len() {
        let other = sorted[position];
        if !placed && keys[other] <= key {
            inserted.push(index);
            placed = true;
        }
        inserted.push(other);
        position += 1;
    }
    if !placed {
        inserted.push(index);
    }
    inserted
}

/// The indices `0` to `count - 1`, from the largest key to the smallest. Indices of equal keys keep their order.
#[must_use]
pub fn sort_descending(keys: &[f64], count: usize) -> Vec<usize> {
    let mut sorted = Vec::new();
    let mut index = count;
    while index > 0 {
        index -= 1;
        sorted = ordered_insert(keys, &sorted, index);
    }
    sorted
}

/// The size of a value: `0 - value` for a negative value, and the value otherwise.
///
/// The float comparisons of the threshold search use `<=` only, because the float bridge of the proofs decides `<=`
/// (`float_le_iff`).
#[must_use]
pub fn magnitude(value: f64) -> f64 {
    if 0.0 <= value {
        value
    } else {
        0.0 - value
    }
}

/// The larger of `largest` and the size of `value`.
#[must_use]
pub fn widen(largest: f64, value: f64) -> f64 {
    let size = magnitude(value);
    if size <= largest {
        largest
    } else {
        size
    }
}

/// The allowed bin with the lowest robust score in the bins `start` to `end - 1` of one feature, and the largest size
/// of a value that the search computes.
pub struct LowestBin {
    /// The first allowed bin with the lowest robust score, counted from `start`, or `0` if no bin is allowed.
    pub bin: usize,
    /// The robust score of `bin`, or `0` if no bin is allowed.
    pub score: f64,
    /// The largest size of a product `deviation_weight * deviation` and of a robust score of the bins.
    pub largest: f64,
}

/// Finds the first allowed bin with the lowest robust score among the bins `start` to `end - 1`.
// A kernel reads plain slices and numbers, because Aeneas translates no struct of slices.
#[must_use]
pub fn lowest_bin(
    scores: &[f64],
    deviations: &[f64],
    allowed: &[bool],
    start: usize,
    end: usize,
    sign: f64,
    deviation_weight: f64,
    towards_outcome: bool,
) -> LowestBin {
    let mut bin_of_lowest = start;
    let mut lowest = 0.0;
    let mut found = false;
    let mut largest = 0.0;
    let mut bin = start;
    while bin < end {
        let robust = robust_score(sign, deviation_weight, towards_outcome, scores[bin], deviations[bin]);
        largest = widen(widen(largest, deviation_weight * deviations[bin]), robust);
        if allowed[bin] && (!found || !(lowest <= robust)) {
            bin_of_lowest = bin;
            lowest = robust;
            found = true;
        }
        bin += 1;
    }
    LowestBin { bin: bin_of_lowest - start, score: lowest, largest }
}

/// The value of each feature, its lowest bin, the sum that the threshold adds, and the largest size of a value.
pub struct FeatureValues {
    /// The drop (K3) or the gain (K4) of each feature.
    pub values: Vec<f64>,
    /// The lowest bin of each feature, counted from its first bin.
    pub bins: Vec<usize>,
    /// The sum, from the first feature to the last, of `sign * score` at the instance (K3) or of the lowest robust
    /// score (K4).
    pub total: f64,
    /// The largest size of a value that the run computes.
    pub largest: f64,
}

/// Computes the value and the lowest bin of each of the first `feature_count` features.
///
/// Feature `i` has the bins `starts[i]` to `starts[i + 1] - 1`, and the instance is in its bin `instance_bins[i]`,
/// counted from `starts[i]`.
// A kernel reads plain slices and numbers, because Aeneas translates no struct of slices.
#[must_use]
pub fn feature_values(
    scores: &[f64],
    deviations: &[f64],
    allowed: &[bool],
    starts: &[usize],
    instance_bins: &[usize],
    feature_count: usize,
    sign: f64,
    deviation_weight: f64,
    towards_outcome: bool,
) -> FeatureValues {
    let mut values = Vec::new();
    let mut bins = Vec::new();
    let mut total = 0.0;
    let mut largest = 0.0;
    let mut feature = 0;
    while feature < feature_count {
        let lowest = lowest_bin(
            scores,
            deviations,
            allowed,
            starts[feature],
            starts[feature + 1],
            sign,
            deviation_weight,
            towards_outcome,
        );
        let instance_bin = starts[feature] + instance_bins[feature];
        let anchor = if towards_outcome {
            robust_score(sign, deviation_weight, true, scores[instance_bin], deviations[instance_bin])
        } else {
            sign * scores[instance_bin]
        };
        let value = anchor - lowest.score;
        let summand = if towards_outcome { lowest.score } else { anchor };
        total += summand;
        largest = widen(widen(widen(widen(largest, lowest.largest), anchor), value), total);
        values.push(value);
        bins.push(lowest.bin);
        feature += 1;
    }
    FeatureValues { values, bins, total, largest }
}

/// The sums of the values in an order, and the largest size of a sum.
pub struct PrefixSums {
    /// The sum of the first `j` values of the order, for `j` from `0` to the length of the order.
    pub sums: Vec<f64>,
    /// The largest size of a sum.
    pub largest: f64,
}

/// Adds the values in the order `order`, from the first to the last, and keeps each partial sum.
#[must_use]
pub fn prefix_sums(values: &[f64], order: &[usize]) -> PrefixSums {
    let mut sums = Vec::new();
    let mut sum = 0.0;
    let mut largest = 0.0;
    sums.push(sum);
    let mut position = 0;
    while position < order.len() {
        sum += values[order[position]];
        largest = widen(largest, sum);
        sums.push(sum);
        position += 1;
    }
    PrefixSums { sums, largest }
}

/// The first position `j`, from `first` on, whose sum is above the threshold.
pub struct Passing {
    /// Whether some sum from position `first` on is above the threshold.
    pub found: bool,
    /// The first such position, or `0` if none exists.
    pub count: usize,
}

/// Finds the first position `j` at least `first` with `sums[j] > threshold`.
#[must_use]
pub fn first_passing(sums: &[f64], threshold: f64, first: usize) -> Passing {
    let mut passing = Passing { found: false, count: 0 };
    let mut position = sums.len();
    while position > first {
        position -= 1;
        if !(sums[position] <= threshold) {
            passing = Passing { found: true, count: position };
        }
    }
    passing
}

/// Tests that each sum before the answer is more than `tolerance` below the threshold, and that the sum of the answer
/// is more than `tolerance` above it.
///
/// Without an answer, every sum must be more than `tolerance` below the threshold.
#[must_use]
pub fn clear_of_threshold(sums: &[f64], threshold: f64, passing: &Passing, tolerance: f64) -> bool {
    let mut clear = true;
    let mut position = 0;
    while position < sums.len() {
        if !passing.found || position < passing.count {
            clear = clear && !(threshold - sums[position] <= tolerance);
        } else if position == passing.count {
            clear = clear && !(sums[position] - threshold <= tolerance);
        }
        position += 1;
    }
    clear
}

/// The answer of kernel K3 or K4.
pub struct ThresholdSearch {
    /// The features from the largest value to the smallest. Features of equal value keep their order.
    pub order: Vec<usize>,
    /// The lowest bin of each feature, counted from its first bin.
    pub bins: Vec<usize>,
    /// Whether some prefix of the order passes the threshold.
    pub found: bool,
    /// The length of the shortest such prefix, or `0` if none exists.
    pub count: usize,
    /// The base plus the sum of the first `count` values: the guaranteed margin of the sufficient reason of K4.
    pub total: f64,
    /// Whether every tested sum is clear of the threshold by the tolerance, so that the answer is the answer of the
    /// exact arithmetic.
    pub certified: bool,
}

/// Kernels K3 and K4.
///
/// With `towards_outcome`, it is K4, the minimum sufficient reason: the values are the gains, the base is the worst
/// case `sign * offset + sum of the lowest guaranteed scores`, the threshold is `0 - base`, and the search starts at
/// `first = 0`. Without it, it is K3, the minimum change: the values are the drops, the base is the margin `sign *
/// offset + sum of sign * score`, the threshold is the margin, and the search starts at `first = 1`. The tolerance is
/// `slack * largest + floor`, where `largest` is the largest size of a value of the run.
// A kernel reads plain slices and numbers, because Aeneas translates no struct of slices.
#[must_use]
pub fn threshold_search(
    scores: &[f64],
    deviations: &[f64],
    allowed: &[bool],
    starts: &[usize],
    instance_bins: &[usize],
    feature_count: usize,
    sign: f64,
    deviation_weight: f64,
    offset: f64,
    towards_outcome: bool,
    first: usize,
    slack: f64,
    floor: f64,
) -> ThresholdSearch {
    let features = feature_values(
        scores,
        deviations,
        allowed,
        starts,
        instance_bins,
        feature_count,
        sign,
        deviation_weight,
        towards_outcome,
    );
    let signed_offset = sign * offset;
    let base = signed_offset + features.total;
    let threshold = if towards_outcome { 0.0 - base } else { base };
    let order = sort_descending(&features.values, feature_count);
    let prefix = prefix_sums(&features.values, &order);
    let largest = widen(widen(widen(features.largest, prefix.largest), signed_offset), base);
    let passing = first_passing(&prefix.sums, threshold, first);
    let tolerance = slack * largest + floor;
    let certified = clear_of_threshold(&prefix.sums, threshold, &passing, tolerance);
    let total = base + prefix.sums[passing.count];
    ThresholdSearch { order, bins: features.bins, found: passing.found, count: passing.count, total, certified }
}

/// The numbers of one margin of the covering problem of kernel K6.
pub struct GainTable {
    /// The worst case of the margin: `sign * offset` plus the sum of the lowest guaranteed scores.
    pub worst: f64,
    /// How much each feature raises the margin when it keeps its value.
    pub gains: Vec<f64>,
    /// The largest size of a value that the run computes.
    pub largest: f64,
}

/// Kernel K6: the worst case and the gains of one margin, from the first steps of K4.
///
/// The gain of a feature is its guaranteed score at the bin of the instance minus its lowest guaranteed score over the
/// allowed bins.
// A kernel reads plain slices and numbers, because Aeneas translates no struct of slices.
#[must_use]
pub fn gain_table(
    scores: &[f64],
    deviations: &[f64],
    allowed: &[bool],
    starts: &[usize],
    instance_bins: &[usize],
    feature_count: usize,
    sign: f64,
    deviation_weight: f64,
    offset: f64,
) -> GainTable {
    let features =
        feature_values(scores, deviations, allowed, starts, instance_bins, feature_count, sign, deviation_weight, true);
    let signed_offset = sign * offset;
    let worst = signed_offset + features.total;
    let largest = widen(widen(features.largest, signed_offset), worst);
    GainTable { worst, gains: features.values, largest }
}

/// The gains of the bins of one feature, appended to the gains so far, and the largest size of a value.
pub struct BinGains {
    /// The gains so far, then the gain of each allowed bin of the feature other than the bin of the instance.
    pub gains: Vec<f64>,
    /// The largest size of a value that the run computes.
    pub largest: f64,
}

/// Appends the gain of each allowed bin among the bins `start` to `end - 1`, other than `instance_bin`, in order.
///
/// The gain of a bin is its robust score minus `anchor` with `towards_outcome`, and `anchor` minus its robust score
/// without.
// A kernel reads plain slices and numbers, because Aeneas translates no struct of slices.
#[must_use]
pub fn bin_gains(
    scores: &[f64],
    deviations: &[f64],
    allowed: &[bool],
    start: usize,
    end: usize,
    instance_bin: usize,
    anchor: f64,
    sign: f64,
    deviation_weight: f64,
    towards_outcome: bool,
    gains: Vec<f64>,
    largest: f64,
) -> BinGains {
    let mut gains = gains;
    let mut largest = largest;
    let mut bin = start;
    while bin < end {
        if allowed[bin] && bin != instance_bin {
            let robust = robust_score(sign, deviation_weight, towards_outcome, scores[bin], deviations[bin]);
            let gain = if towards_outcome { robust - anchor } else { anchor - robust };
            largest = widen(widen(widen(largest, deviation_weight * deviations[bin]), robust), gain);
            gains.push(gain);
        }
        bin += 1;
    }
    BinGains { gains, largest }
}

/// The numbers of the alternatives of the covering problem of a counterfactual, from kernel K6.
pub struct AlternativeGains {
    /// The worst case of the margin: `sign * offset` plus the sum of `sign * score` at the instance with
    /// `towards_outcome`, and its negation without.
    pub worst: f64,
    /// The gain of each allowed bin other than the bin of the instance, feature by feature, in order.
    pub gains: Vec<f64>,
    /// The largest size of a value that the run computes.
    pub largest: f64,
}

/// Kernel K6: the worst case and the gain of each alternative bin of one margin.
///
/// With `towards_outcome`, a gain is the guaranteed score of the bin minus the signed score of the instance (a target
/// class). Without it, a gain is the signed score of the instance minus the pessimistic score of the bin (a flip).
// A kernel reads plain slices and numbers, because Aeneas translates no struct of slices.
#[must_use]
pub fn alternative_gains(
    scores: &[f64],
    deviations: &[f64],
    allowed: &[bool],
    starts: &[usize],
    instance_bins: &[usize],
    feature_count: usize,
    sign: f64,
    deviation_weight: f64,
    offset: f64,
    towards_outcome: bool,
) -> AlternativeGains {
    let features = feature_values(
        scores,
        deviations,
        allowed,
        starts,
        instance_bins,
        feature_count,
        sign,
        deviation_weight,
        false,
    );
    let signed_offset = sign * offset;
    let base = signed_offset + features.total;
    let worst = if towards_outcome { base } else { 0.0 - base };
    let mut gains = Vec::new();
    let mut largest = widen(widen(features.largest, signed_offset), base);
    let mut feature = 0;
    while feature < feature_count {
        let instance_bin = starts[feature] + instance_bins[feature];
        let anchor = sign * scores[instance_bin];
        let step = bin_gains(
            scores,
            deviations,
            allowed,
            starts[feature],
            starts[feature + 1],
            instance_bin,
            anchor,
            sign,
            deviation_weight,
            towards_outcome,
            gains,
            largest,
        );
        gains = step.gains;
        largest = step.largest;
        feature += 1;
    }
    AlternativeGains { worst, gains, largest }
}

/// The scores and the deviations of one margin of a model with several classes, as kernel K6 reads them.
pub struct MarginView {
    /// The score of the winner minus the score of the rival, for each bin.
    pub scores: Vec<f64>,
    /// The deviation of the winner plus the deviation of the rival, for each bin.
    pub deviations: Vec<f64>,
}

/// Kernel K6 of a margin of a model with several classes: for each of the first `bin_count` bins, the score of the
/// winner minus the score of the rival, and the sum of their two deviations.
///
/// An EBM stores no covariance between two classes, and the sum of the two deviations bounds the deviation of the
/// difference for every correlation.
#[must_use]
pub fn margin_view(
    winner_scores: &[f64],
    rival_scores: &[f64],
    winner_deviations: &[f64],
    rival_deviations: &[f64],
    bin_count: usize,
) -> MarginView {
    let mut scores = Vec::with_capacity(bin_count);
    let mut deviations = Vec::with_capacity(bin_count);
    let mut bin = 0;
    while bin < bin_count {
        scores.push(winner_scores[bin] - rival_scores[bin]);
        deviations.push(winner_deviations[bin] + rival_deviations[bin]);
        bin += 1;
    }
    MarginView { scores, deviations }
}

/// The answer of kernel K7 for a set of picks of a covering problem.
pub struct CoverCheck {
    /// The worst case of each margin plus the gains of the picks.
    pub margins: Vec<f64>,
    /// Whether every margin is above zero.
    pub sufficient: bool,
    /// Whether every margin is farther from zero than the tolerance `slack * largest + floor`.
    pub certified: bool,
    /// The largest size of a margin or a partial sum of the run.
    pub largest: f64,
}

/// The worst case of the margin `margin` plus the gains of the picks, added in the order of `choices`, and the largest
/// size so far.
///
/// The gain of the pick `choice` for the margin is `gains[choice * margin_count + margin]`.
#[must_use]
pub fn margin_total(
    worst: &[f64],
    gains: &[f64],
    margin_count: usize,
    choices: &[usize],
    margin: usize,
    largest: f64,
) -> (f64, f64) {
    let mut total = worst[margin];
    let mut size = widen(largest, total);
    let mut position = 0;
    while position < choices.len() {
        let start = choices[position] * margin_count;
        total += gains[start + margin];
        size = widen(size, total);
        position += 1;
    }
    (total, size)
}

/// Kernel K7: each margin of a covering problem when the alternatives `choices` are picked.
///
/// It also says whether every margin is above zero, and whether every margin is clear of zero by the tolerance
/// `slack * largest + floor`.
///
/// The tests use `<=` only, because the float bridge of the proofs decides `<=`: a margin is above zero when it is not
/// at most zero.
#[must_use]
pub fn cover_check(
    worst: &[f64],
    gains: &[f64],
    margin_count: usize,
    choices: &[usize],
    slack: f64,
    floor: f64,
) -> CoverCheck {
    let mut margins = Vec::with_capacity(margin_count);
    let mut largest = 0.0;
    let mut margin = 0;
    while margin < margin_count {
        let (total, size) = margin_total(worst, gains, margin_count, choices, margin, largest);
        margins.push(total);
        largest = size;
        margin += 1;
    }
    let tolerance = slack * largest + floor;
    let mut sufficient = true;
    let mut certified = true;
    let mut position = 0;
    while position < margin_count {
        let total = margins[position];
        sufficient = sufficient && !(total <= 0.0);
        certified = certified && !(magnitude(total) <= tolerance);
        position += 1;
    }
    CoverCheck { margins, sufficient, certified, largest }
}

/// Whether every margin is above zero when the alternatives `choices` are picked. This is the test `sufficient` of
/// kernel K7, with no vector of margins: the totals are those of `margin_total`.
#[must_use]
pub fn cover_sufficient(worst: &[f64], gains: &[f64], margin_count: usize, choices: &[usize]) -> bool {
    let mut sufficient = true;
    let mut margin = 0;
    while margin < margin_count {
        let (total, _) = margin_total(worst, gains, margin_count, choices, margin, 0.0);
        sufficient = sufficient && !(total <= 0.0);
        margin += 1;
    }
    sufficient
}

/// A copy of the picks of `choices`, in order.
#[must_use]
pub fn copy_picks(choices: &[usize]) -> Vec<usize> {
    let mut copy = Vec::with_capacity(choices.len());
    let mut position = 0;
    while position < choices.len() {
        copy.push(choices[position]);
        position += 1;
    }
    copy
}

/// The picks of `choices` other than `pick`, in order.
#[must_use]
pub fn without_pick(choices: &[usize], pick: usize) -> Vec<usize> {
    let mut kept = Vec::with_capacity(choices.len());
    let mut position = 0;
    while position < choices.len() {
        let choice = choices[position];
        if choice != pick {
            kept.push(choice);
        }
        position += 1;
    }
    kept
}

/// Kernel K8: the removal pass of the greedy of a covering problem.
///
/// From the last pick of `choices` to the first, it removes each pick whose removal keeps the set sufficient for the
/// test of `cover_sufficient`. The kept picks stay in the order of `choices`.
#[must_use]
pub fn prune_cover(worst: &[f64], gains: &[f64], margin_count: usize, choices: &[usize]) -> Vec<usize> {
    let mut kept = copy_picks(choices);
    let mut position = choices.len();
    while position > 0 {
        position -= 1;
        let without = without_pick(&kept, choices[position]);
        if cover_sufficient(worst, gains, margin_count, &without) {
            kept = without;
        }
    }
    kept
}

/// Whether the alternative of the row `row` has a gain above zero for some margin.
#[must_use]
pub fn row_useful(gains: &[f64], margin_count: usize, row: usize) -> bool {
    let mut useful = false;
    let mut margin = 0;
    while margin < margin_count {
        if !(gains[row * margin_count + margin] <= 0.0) {
            useful = true;
        }
        margin += 1;
    }
    useful
}

/// Whether the row `stronger` dominates the row `weaker`: a gain at least as large for every margin, and a larger gain
/// for some margin or a lower row.
#[must_use]
pub fn row_dominates(gains: &[f64], margin_count: usize, stronger: usize, weaker: usize) -> bool {
    let mut at_least = true;
    let mut larger = false;
    let mut margin = 0;
    while margin < margin_count {
        let strong = gains[stronger * margin_count + margin];
        let weak = gains[weaker * margin_count + margin];
        if !(weak <= strong) {
            at_least = false;
        }
        if !(strong <= weak) {
            larger = true;
        }
        margin += 1;
    }
    at_least && (stronger < weaker || larger)
}

/// Whether the reduction keeps the row `row` of the group of the rows from `start` to `stop`: the row is useful, and
/// no useful row of the group dominates it.
#[must_use]
pub fn row_kept(gains: &[f64], margin_count: usize, start: usize, stop: usize, row: usize) -> bool {
    let mut dominated = false;
    let mut other = start;
    while other < stop {
        if row_useful(gains, margin_count, other) && row_dominates(gains, margin_count, other, row) {
            dominated = true;
        }
        other += 1;
    }
    row_useful(gains, margin_count, row) && !dominated
}

/// The kept rows of the group of the rows from `start` to `stop`, appended to `kept`.
#[must_use]
pub fn kept_rows(gains: &[f64], margin_count: usize, start: usize, stop: usize, kept: Vec<usize>) -> Vec<usize> {
    let mut rows = kept;
    let mut row = start;
    while row < stop {
        if row_kept(gains, margin_count, start, stop, row) {
            rows.push(row);
        }
        row += 1;
    }
    rows
}

/// Kernel K9: the reduction of a covering problem.
///
/// The group `group` holds the rows from `bounds[group]` to `bounds[group + 1]`. The kernel returns the rows that are
/// useful and that no useful row of their group dominates, in order. The tests use `<=` only, because the float bridge
/// of the proofs decides `<=`.
#[must_use]
pub fn reduce_cover(gains: &[f64], margin_count: usize, bounds: &[usize]) -> Vec<usize> {
    let mut kept = Vec::new();
    let mut group = 0;
    while group + 1 < bounds.len() {
        kept = kept_rows(gains, margin_count, bounds[group], bounds[group + 1], kept);
        group += 1;
    }
    kept
}

/// Kernel K10: the status of a cover.
///
/// `0`: a search by size found a set at its lower bound. `1`: the solver proved the set. `2`: no proof. `3`: kernel K7
/// did not certify the check of the set, which overrides the other cases.
#[must_use]
pub const fn cover_status(size: usize, lower_bound: usize, by_size: bool, proved: bool, certified: bool) -> u8 {
    if !certified {
        3
    } else if by_size && size <= lower_bound {
        0
    } else if proved {
        1
    } else {
        2
    }
}

/// Kernel K10: the bound of the cost of every plan, a number of changes times the cheapest cost of a change.
#[must_use]
pub fn cost_bound(count: f64, cheapest: f64) -> f64 {
    count * cheapest
}

/// Kernel K11: the coefficient of a gain in a row of the linear model, the gain divided by the scale of its margin.
///
/// A coefficient whose size is below `noise` is rounding noise of a gain that is zero, so the kernel writes zero. The
/// test uses `<=` only, because the float bridge of the proofs decides `<=`.
#[must_use]
pub fn scaled_coefficient(gain: f64, scale: f64, noise: f64) -> f64 {
    let scaled = gain / scale;
    if noise <= magnitude(scaled) {
        scaled
    } else {
        0.0
    }
}

/// Kernel K11: the coefficients of the linear model. The gain of choice `choice` at margin `margin` is
/// `gains[choice * scales.len() + margin]`, and its coefficient has the same position in the result.
#[must_use]
pub fn scaled_rows(gains: &[f64], scales: &[f64], noise: f64) -> Vec<f64> {
    let margin_count = scales.len();
    let mut rows = Vec::new();
    let mut index = 0;
    while index < gains.len() {
        rows.push(scaled_coefficient(gains[index], scales[index % margin_count], noise));
        index += 1;
    }
    rows
}

/// Kernel K11: the least value of each scaled margin, `epsilon` minus the worst case divided by the scale.
#[must_use]
pub fn scaled_needs(worst: &[f64], scales: &[f64], epsilon: f64) -> Vec<f64> {
    let mut needs = Vec::new();
    let mut margin = 0;
    while margin < worst.len() {
        needs.push(epsilon - worst[margin] / scales[margin]);
        margin += 1;
    }
    needs
}

/// Kernel K11: the positions of the variables of a solution whose value is above `threshold`, in order.
#[must_use]
pub fn picked(values: &[f64], threshold: f64) -> Vec<usize> {
    let mut picks = Vec::new();
    let mut index = 0;
    while index < values.len() {
        if !(values[index] <= threshold) {
            picks.push(index);
        }
        index += 1;
    }
    picks
}

/// Whether the plan moves the feature to the bin `bin`: `used` holds the bins of the changes of the feature.
#[must_use]
pub fn uses_bin(used: &[usize], bin: usize) -> bool {
    let mut found = false;
    let mut index = 0;
    while index < used.len() {
        if used[index] == bin {
            found = true;
        }
        index += 1;
    }
    found
}

/// Kernel K12: the reachable bins of a feature after a plan of the diverse plans.
///
/// A bin stays reachable if it was reachable and the plan does not move the feature to it, so the next plan uses no
/// change of an earlier plan.
#[must_use]
pub fn exclude_bins(reachable: &[bool], used: &[usize]) -> Vec<bool> {
    let mut kept = Vec::new();
    let mut bin = 0;
    while bin < reachable.len() {
        kept.push(reachable[bin] && !uses_bin(used, bin));
        bin += 1;
    }
    kept
}

/// The sum of `scores[start]` to `scores[stop - 1]`, added from left to right, from `sum`.
#[must_use]
pub fn sum_scores(scores: &[f64], start: usize, stop: usize, sum: f64) -> f64 {
    let mut total = sum;
    let mut index = start;
    while index < stop {
        total += scores[index];
        index += 1;
    }
    total
}

/// Kernel K13: the mean of the scores of each bin over the classes.
///
/// The scores are `width` values for each bin, one for each class, and `count` is `width` as a number. Each sum goes
/// from left to right, and the mean is the sum divided by `count`.
#[must_use]
pub fn row_means(scores: &[f64], width: usize, count: f64) -> Vec<f64> {
    let mut means = Vec::new();
    let mut row = 0;
    while row < scores.len() / width {
        means.push(sum_scores(scores, row * width, row * width + width, 0.0) / count);
        row += 1;
    }
    means
}

/// Kernel K13: the centred scores of a multiclass graph.
///
/// Each score minus the mean of its bin, in the order of the scores. The difference of two scores of one bin changes by
/// the two roundings of the subtractions only, because the mean is the same for both.
#[must_use]
pub fn centre_rows(scores: &[f64], means: &[f64], width: usize) -> Vec<f64> {
    let mut centred = Vec::new();
    let mut index = 0;
    while index < scores.len() {
        centred.push(scores[index] - means[index / width]);
        index += 1;
    }
    centred
}

/// Kernel K13: the centred scores of a multiclass graph, each score minus the mean of its bin. `width` is the number of
/// classes and `count` is `width` as a number.
#[must_use]
pub fn centre_scores(scores: &[f64], width: usize, count: f64) -> Vec<f64> {
    let means = row_means(scores, width, count);
    centre_rows(scores, &means, width)
}

/// The choice of kernel K5 among the answers of K3 for the margins of a decision.
pub struct MarginChoice {
    /// Whether some margin has an answer.
    pub found: bool,
    /// The first margin with the fewest changes, or `0` if no margin has an answer.
    pub margin: usize,
    /// Whether the answer of every margin is certified.
    pub certified: bool,
}

/// Kernel K5: chooses the first margin whose answer has the fewest changes, among the `found` margins, and tests that
/// the answer of every margin is certified.
///
/// The loop runs from the last margin to the first, and a margin replaces the choice when its count is at most the
/// count of the choice, so the first margin wins on a tie.
#[must_use]
pub fn smallest_margin(found: &[bool], counts: &[usize], certified: &[bool], margin_count: usize) -> MarginChoice {
    let mut choice = MarginChoice { found: false, margin: 0, certified: true };
    let mut margin = margin_count;
    while margin > 0 {
        margin -= 1;
        if found[margin] && (!choice.found || counts[margin] <= counts[choice.margin]) {
            choice.found = true;
            choice.margin = margin;
        }
        choice.certified = choice.certified && certified[margin];
    }
    choice
}

#[cfg(test)]
#[expect(clippy::float_cmp, reason = "each expected value is a sum of binary fractions, which is exact")]
mod tests {
    use super::{
        alternative_gains, centre_rows, centre_scores, cost_bound, cover_check, cover_status, cover_sufficient,
        exclude_bins, gain_table, group_starts, margin_view, picked, prune_cover, reduce_cover, robust_scores,
        row_means, scaled_needs, scaled_rows, smallest_margin, sort_descending, sum_scores, threshold_search, uses_bin,
    };

    #[test]
    fn the_sort_puts_the_largest_key_first_and_keeps_the_order_of_ties() {
        assert_eq!(sort_descending(&[1.0, 3.0, 1.0, 2.0, 3.0], 5), vec![1, 4, 3, 0, 2]);
    }

    #[test]
    fn the_sort_reads_only_the_first_count_keys() {
        assert_eq!(sort_descending(&[1.0, 2.0, 9.0], 2), vec![1, 0]);
        assert_eq!(sort_descending(&[], 0), Vec::<usize>::new());
    }

    #[test]
    fn the_robust_scores_move_by_the_deviation_weight() {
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
    #[test]
    fn the_minimum_change_takes_the_largest_drops_until_the_margin_fails() {
        // two features of two bins each, no deviations: the drops are 3 and 1, the margin is 0.5 + 2 + 1 = 3.5
        let scores = [2.0, -1.0, 1.0, 0.0];
        let search =
            threshold_search(&scores, &[0.0; 4], &[true; 4], &[0, 2, 4], &[0, 0], 2, 1.0, 1.0, 0.5, false, 1, 0.0, 0.0);
        assert_eq!(search.order, vec![0, 1]);
        assert_eq!(search.bins, vec![1, 1]);
        assert!(search.found);
        assert_eq!(search.count, 2);
        assert!(search.certified);
    }

    #[test]
    fn the_sufficient_reason_fixes_the_largest_gains_until_the_worst_case_is_positive() {
        // the gains are 3 and 1, the worst case is 0.5 - 1 + 0 = -0.5, so the first feature is enough
        let scores = [2.0, -1.0, 1.0, 0.0];
        let search =
            threshold_search(&scores, &[0.0; 4], &[true; 4], &[0, 2, 4], &[0, 0], 2, 1.0, 1.0, 0.5, true, 0, 0.0, 0.0);
        assert!(search.found);
        assert_eq!(search.count, 1);
        assert_eq!(search.total, 2.5);
        assert!(search.certified);
    }

    #[test]
    fn a_sum_within_the_tolerance_of_the_threshold_is_not_certified() {
        let scores = [2.0, -1.0, 1.0, 0.0];
        let search =
            threshold_search(&scores, &[0.0; 4], &[true; 4], &[0, 2, 4], &[0, 0], 2, 1.0, 1.0, 0.5, true, 0, 0.0, 0.5);
        assert_eq!(search.count, 1);
        assert!(!search.certified);
    }

    #[test]
    fn the_lowest_bin_skips_the_bins_that_are_not_allowed() {
        let search = threshold_search(
            &[2.0, -1.0, -5.0],
            &[0.0; 3],
            &[true, true, false],
            &[0, 3],
            &[0],
            1,
            1.0,
            1.0,
            0.0,
            false,
            1,
            0.0,
            0.0,
        );
        assert_eq!(search.bins, vec![1]);
    }

    #[test]
    fn no_prefix_passes_a_threshold_above_every_sum() {
        let search =
            threshold_search(&[2.0, 1.0], &[0.0; 2], &[true; 2], &[0, 2], &[0], 1, 1.0, 1.0, 5.0, false, 1, 0.0, 0.0);
        assert!(!search.found);
        assert_eq!(search.count, 0);
        assert!(search.certified);
    }

    #[test]
    fn the_choice_of_the_margin_takes_the_fewest_changes_and_the_first_margin_on_a_tie() {
        let choice = smallest_margin(&[true, false, true, true], &[3, 1, 2, 2], &[true, true, true, true], 4);
        assert!(choice.found && choice.certified);
        assert_eq!(choice.margin, 2);
    }

    #[test]
    fn the_choice_of_the_margin_is_certified_only_if_every_margin_is_certified() {
        let choice = smallest_margin(&[true, false], &[1, 0], &[true, false], 2);
        assert!(choice.found && !choice.certified);
        let none = smallest_margin(&[false, false], &[0, 0], &[true, true], 2);
        assert!(!none.found && none.certified);
    }

    #[test]
    fn the_gain_table_has_the_worst_case_and_the_gain_of_each_feature() {
        // two features of two bins; deviation_weight = 0, so the guaranteed score is the signed score
        let table = gain_table(&[1.0, 3.0, -2.0, 0.5], &[0.0; 4], &[true; 4], &[0, 2, 4], &[1, 1], 2, 1.0, 0.0, 0.25);
        assert_eq!(table.worst, 0.25 + 1.0 - 2.0);
        assert_eq!(table.gains, vec![2.0, 2.5]);
        assert_eq!(table.largest, 3.0);
    }

    #[test]
    fn the_gain_table_skips_the_bins_that_are_not_allowed() {
        let table = gain_table(&[-5.0, 1.0, 3.0], &[0.0; 3], &[false, true, true], &[0, 3], &[2], 1, 1.0, 0.0, 0.0);
        assert_eq!(table.worst, 1.0);
        assert_eq!(table.gains, vec![2.0]);
    }

    #[test]
    fn the_alternatives_of_a_target_class_gain_the_guaranteed_score_minus_the_instance() {
        // two features of two bins, the instance in bin 1 of each; deviation_weight = 1 moves each score down by its
        // deviation
        let table = alternative_gains(
            &[1.0, 3.0, -2.0, 0.5],
            &[0.5, 0.0, 0.25, 0.0],
            &[true; 4],
            &[0, 2, 4],
            &[1, 1],
            2,
            1.0,
            1.0,
            0.25,
            true,
        );
        assert_eq!(table.worst, 0.25 + 3.0 + 0.5);
        assert_eq!(table.gains, vec![(1.0 - 0.5) - 3.0, (-2.0 - 0.25) - 0.5]);
        assert_eq!(table.largest, 3.75);
    }

    #[test]
    fn the_alternatives_of_a_flip_gain_the_instance_minus_the_pessimistic_score() {
        // the bin 0 is not reachable, so the one alternative is the bin 2
        let table = alternative_gains(
            &[-5.0, 1.0, 3.0],
            &[0.0, 0.0, 0.5],
            &[false, true, true],
            &[0, 3],
            &[1],
            1,
            -1.0,
            1.0,
            0.5,
            false,
        );
        assert_eq!(table.worst, 0.0 - (-0.5 + -1.0));
        assert_eq!(table.gains, vec![-1.0 - (-3.0 + 0.5)]);
    }

    #[test]
    fn the_margin_view_subtracts_the_scores_and_adds_the_deviations() {
        let view = margin_view(&[3.0, 1.0], &[1.0, 2.0], &[0.5, 0.25], &[0.25, 0.25], 2);
        assert_eq!(view.scores, vec![2.0, -1.0]);
        assert_eq!(view.deviations, vec![0.75, 0.5]);
    }

    #[test]
    fn no_bins_give_an_empty_margin_view() {
        let view = margin_view(&[], &[], &[], &[], 0);
        assert!(view.scores.is_empty() && view.deviations.is_empty());
    }

    #[test]
    fn the_test_of_a_set_agrees_with_the_check() {
        let worst = [-1.0, -1.0];
        let gains = [2.0, 0.0, 0.0, 2.0, 1.5, 1.5];
        assert!(cover_sufficient(&worst, &gains, 2, &[2]));
        assert!(!cover_sufficient(&worst, &gains, 2, &[0]));
        assert!(cover_sufficient(&worst, &gains, 2, &[0, 1]));
    }

    #[test]
    fn the_removal_pass_removes_the_picks_that_the_set_does_not_need_from_the_last() {
        let worst = [-1.0, -1.0];
        let gains = [2.0, 0.0, 0.0, 2.0, 1.5, 1.5];
        assert_eq!(prune_cover(&worst, &gains, 2, &[0, 1, 2]), vec![0, 1]);
        assert_eq!(prune_cover(&worst, &gains, 2, &[2, 0, 1]), vec![2]);
    }

    #[test]
    fn the_removal_pass_keeps_a_set_that_is_not_sufficient() {
        assert_eq!(prune_cover(&[-1.0], &[0.5, 0.25], 1, &[1, 0]), vec![1, 0]);
    }

    #[test]
    fn the_check_adds_the_gains_of_the_picks_to_each_margin() {
        // two margins, three alternatives: the gains of the alternative 2 are 1.5 and 1.5
        let gains = [2.0, 0.0, 0.0, 2.0, 1.5, 1.5];
        let check = cover_check(&[-1.0, -1.0], &gains, 2, &[2], 0.0, 0.0);
        assert_eq!(check.margins, vec![0.5, 0.5]);
        assert!(check.sufficient && check.certified);
        assert_eq!(check.largest, 1.0);
    }

    #[test]
    fn a_margin_of_zero_is_not_sufficient_and_not_certified() {
        let check = cover_check(&[-1.0, 1.0], &[1.0, 0.0], 2, &[0], 0.0, 0.0);
        assert_eq!(check.margins, vec![0.0, 1.0]);
        assert!(!check.sufficient && !check.certified);
    }

    #[test]
    fn a_margin_inside_the_tolerance_is_not_certified() {
        let check = cover_check(&[0.5], &[], 1, &[], 1.0, 0.0);
        assert!(check.sufficient && !check.certified);
    }

    #[test]
    fn the_reduction_removes_the_rows_with_no_positive_gain_and_the_dominated_rows() {
        // group 0: rows 0 to 2, one margin; group 1: row 3; group 2: row 4
        let gains = [2.0, 1.0, 2.0, 0.0, -1.0];
        assert_eq!(reduce_cover(&gains, 1, &[0, 3, 4, 5]), vec![0]);
    }

    #[test]
    fn the_reduction_keeps_rows_that_no_row_of_their_own_group_dominates() {
        // group 0: rows 0 and 1 trade off two margins; group 1: row 2 equals row 0
        let gains = [2.0, 0.0, 0.0, 2.0, 2.0, 0.0];
        assert_eq!(reduce_cover(&gains, 2, &[0, 2, 3]), vec![0, 1, 2]);
        assert_eq!(reduce_cover(&gains, 2, &[]), Vec::<usize>::new());
    }

    #[test]
    fn the_status_of_a_cover_puts_a_missing_certificate_first() {
        assert_eq!(cover_status(2, 2, true, true, false), 3);
        assert_eq!(cover_status(2, 2, true, true, true), 0);
        assert_eq!(cover_status(2, 2, false, true, true), 1);
        assert_eq!(cover_status(3, 2, true, false, true), 2);
    }

    #[test]
    fn the_bound_of_the_cost_multiplies_the_count_by_the_cheapest_cost() {
        assert_eq!(cost_bound(3.0, 0.5), 1.5);
    }

    #[test]
    fn the_rows_of_the_model_divide_by_the_scale_and_drop_the_noise() {
        assert_eq!(scaled_rows(&[1.0, -2.0, 1e-17, 4.0], &[2.0, 4.0], 1e-12), vec![0.5, -0.5, 0.0, 1.0]);
        assert_eq!(scaled_rows(&[], &[], 1e-12), Vec::<f64>::new());
    }

    #[test]
    fn the_needs_of_the_model_subtract_the_scaled_worst_case() {
        assert_eq!(scaled_needs(&[-2.0, 1.0], &[4.0, 2.0], 0.25), vec![0.75, -0.25]);
    }

    #[test]
    fn the_picks_of_a_solution_are_the_values_above_the_threshold() {
        assert_eq!(picked(&[1.0, 0.0, 0.5, 0.9999], 0.5), vec![0, 3]);
    }

    #[test]
    fn a_plan_uses_a_bin_when_one_of_its_changes_moves_to_it() {
        assert!(uses_bin(&[3, 1], 1));
        assert!(!uses_bin(&[3, 1], 2));
        assert!(!uses_bin(&[], 0));
    }

    #[test]
    fn the_bins_of_a_plan_leave_the_reachable_bins() {
        assert_eq!(exclude_bins(&[true, false, true, true], &[2]), vec![true, false, false, true]);
        assert_eq!(exclude_bins(&[true, true], &[]), vec![true, true]);
        assert_eq!(exclude_bins(&[], &[0]), Vec::<bool>::new());
    }

    #[test]
    fn the_means_of_the_bins_add_from_left_to_right_and_divide_by_the_count() {
        assert_eq!(row_means(&[1.0, 2.0, 6.0, 0.5, 0.5, 2.0], 3, 3.0), vec![3.0, 1.0]);
        assert_eq!(row_means(&[], 3, 3.0), Vec::<f64>::new());
        assert_eq!(sum_scores(&[1.0, 2.0, 4.0], 1, 3, 0.5), 6.5);
    }

    #[test]
    fn the_centred_scores_subtract_the_mean_of_their_bin() {
        assert_eq!(
            centre_rows(&[1.0, 2.0, 6.0, 0.5, 0.5, 2.0], &[3.0, 1.0], 3),
            vec![-2.0, -1.0, 3.0, -0.5, -0.5, 1.0]
        );
    }

    #[test]
    fn the_centred_scores_of_a_graph_have_the_mean_of_their_bin_removed() {
        assert_eq!(centre_scores(&[1.0, 2.0, 6.0, 0.5, 0.5, 2.0], 3, 3.0), vec![-2.0, -1.0, 3.0, -0.5, -0.5, 1.0]);
    }
}
