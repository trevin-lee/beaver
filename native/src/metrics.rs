//! Evaluation metrics matching numpy: ROC AUC (average ranks for ties) and linear-interpolated
//! quantiles (numpy's default method) used for background rejection and auto-standardization.

use rayon::prelude::*;

/// Binary ROC AUC via the rank-sum statistic; NaN if one class is empty.
pub fn roc_auc(labels: &[bool], scores: &[f64]) -> f64 {
    let n = scores.len();
    let n_pos = labels.iter().filter(|&&l| l).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return f64::NAN;
    }
    let mut idx: Vec<u32> = (0..n as u32).collect();
    idx.par_sort_unstable_by(|&a, &b| scores[a as usize].total_cmp(&scores[b as usize]));
    let mut rank_sum_pos = 0f64;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && scores[idx[j] as usize] == scores[idx[i] as usize] {
            j += 1;
        }
        let avg_rank = (i + j + 1) as f64 / 2.0; // ranks i+1..=j averaged
        let pos = idx[i..j].iter().filter(|&&k| labels[k as usize]).count();
        rank_sum_pos += avg_rank * pos as f64;
        i = j;
    }
    (rank_sum_pos - (n_pos as f64) * (n_pos as f64 + 1.0) / 2.0) / (n_pos as f64 * n_neg as f64)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    // numpy's _lerp: stable for t close to 1
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

/// numpy.quantile(values, qs) with the default "linear" method (values need not be sorted).
pub fn quantiles(values: &[f64], qs: &[f64]) -> Vec<f64> {
    if values.is_empty() {
        return vec![f64::NAN; qs.len()];
    }
    let mut v = values.to_vec();
    v.par_sort_unstable_by(|a, b| a.total_cmp(b));
    let n = v.len();
    qs.iter()
        .map(|&q| {
            let pos = q * (n - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(n - 1);
            lerp(v[lo], v[hi], pos - lo as f64)
        })
        .collect()
}

/// Background rejection 1/eps_B at signal efficiency `eff` (cut at the (1-eff) signal quantile).
pub fn rejection_at(sig: &[f64], bkg: &[f64], eff: f64) -> f64 {
    if sig.is_empty() || bkg.is_empty() {
        return f64::NAN;
    }
    let cut = quantiles(sig, &[1.0 - eff])[0];
    let pass = bkg.par_iter().filter(|&&b| b >= cut).count();
    // same operation order as numpy: eps_b = mean(bkg >= cut); 1 / eps_b
    let eps_b = pass as f64 / bkg.len() as f64;
    if pass == 0 {
        f64::INFINITY
    } else {
        1.0 / eps_b
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auc_with_ties() {
        let y = [true, false, true, false, true];
        let s = [0.9, 0.1, 0.5, 0.5, 0.2];
        // pairs (pos,neg): (0.9,.1)=1 (0.9,.5)=1 (.5,.1)=1 (.5,.5)=.5 (.2,.1)=1 (.2,.5)=0 -> 4.5/6
        assert!((roc_auc(&y, &s) - 0.75).abs() < 1e-12);
    }

    #[test]
    fn quantile_matches_numpy_linear() {
        let v = [3.0, 1.0, 2.0, 4.0];
        assert_eq!(
            quantiles(&v, &[0.0, 0.5, 1.0, 0.25]),
            vec![1.0, 2.5, 4.0, 1.75]
        );
    }
}
