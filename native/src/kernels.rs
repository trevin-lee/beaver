//! Fused standardize + clip + pad + nan_to_num + stack, parallel over rows.
//!
//! Semantics (shared with the Python reference in `beaver.data.kernels`):
//! - if `do_center`: v = clip((x - center) * scale, lo, hi), where NaN stays NaN
//! - NaN -> 0, +inf -> f32::MAX, -inf -> -f32::MAX (with `keep_inf`, only NaN -> 0, as in
//!   weaver's fused kernel)
//! - "constant": rows truncated/padded to `length` with `pad_value`
//! - "wrap": rows cycled to fill `length`; empty rows are all zeros
//! - output row r is input row `row_order[r]` (identity when absent)

use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct VarParams {
    pub center: f32,
    pub scale: f32,
    pub lo: f32,
    pub hi: f32,
    pub do_center: bool,
    pub pad_value: f32,
    /// leave +-inf untouched (weaver's fused path) instead of mapping it to +-f32::MAX
    pub keep_inf: bool,
}

#[inline(always)]
pub fn transform(x: f32, p: &VarParams) -> f32 {
    let mut v = x;
    if p.do_center {
        v = (v - p.center) * p.scale;
        if v < p.lo {
            v = p.lo;
        } else if v > p.hi {
            v = p.hi;
        }
    }
    if v.is_nan() {
        0.0
    } else if p.keep_inf {
        v
    } else if v == f32::INFINITY {
        f32::MAX
    } else if v == f32::NEG_INFINITY {
        -f32::MAX
    } else {
        v
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum KernelError {
    Offsets(String),
    Params(String),
    RowOrder(String),
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelError::Offsets(s) | KernelError::Params(s) | KernelError::RowOrder(s) => {
                f.write_str(s)
            }
        }
    }
}

/// Validate inputs; returns the number of output rows.
pub fn validate(
    contents: &[&[f32]],
    offsets: &[i64],
    params: &[VarParams],
    row_order: Option<&[i64]>,
) -> Result<usize, KernelError> {
    if offsets.is_empty() {
        return Err(KernelError::Offsets(
            "offsets must have at least one element".into(),
        ));
    }
    if contents.len() != params.len() {
        return Err(KernelError::Params(format!(
            "got {} content arrays but {} parameter sets",
            contents.len(),
            params.len()
        )));
    }
    if offsets[0] < 0 || offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err(KernelError::Offsets(
            "offsets must be non-negative and non-decreasing".into(),
        ));
    }
    let last = *offsets.last().unwrap() as usize;
    for (i, c) in contents.iter().enumerate() {
        if c.len() < last {
            return Err(KernelError::Offsets(format!(
                "content {i} has {} values but offsets end at {last}",
                c.len()
            )));
        }
    }
    let nrows = offsets.len() - 1;
    match row_order {
        None => Ok(nrows),
        Some(order) => {
            if order.iter().any(|&r| r < 0 || r as usize >= nrows) {
                return Err(KernelError::RowOrder(format!(
                    "row_order values must be in [0, {nrows})"
                )));
            }
            Ok(order.len())
        }
    }
}

#[inline]
fn fill_row(dst: &mut [f32], src: &[f32], p: &VarParams, wrap: bool) {
    let length = dst.len();
    let n = src.len();
    if wrap {
        if n == 0 {
            dst.fill(0.0);
            return;
        }
        let m = n.min(length);
        for j in 0..m {
            dst[j] = transform(src[j], p);
        }
        // cycle the transformed prefix (only reached when n < length, so j % n < m)
        for j in m..length {
            dst[j] = dst[j % n];
        }
    } else {
        let m = n.min(length);
        for j in 0..m {
            dst[j] = transform(src[j], p);
        }
        dst[m..].fill(p.pad_value);
    }
}

const PREFETCH_ROWS_AHEAD: usize = 8;

/// Hint the CPU to start loading `c[at..]` (a no-op off x86_64, or out of range).
#[inline(always)]
fn prefetch(c: &[f32], at: usize) {
    #[cfg(target_arch = "x86_64")]
    if at < c.len() {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        // SAFETY: prefetch never faults and reads nothing; the address is inside `c`
        unsafe {
            let p = c.as_ptr().add(at) as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(p);
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64));
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(128));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (c, at);
}

/// Run the kernel into `out` (len = nout * nvars * length), parallel over output rows.
pub fn pad_and_stack_into(
    out: &mut [f32],
    contents: &[&[f32]],
    offsets: &[i64],
    params: &[VarParams],
    length: usize,
    wrap: bool,
    row_order: Option<&[i64]>,
) {
    let nvars = contents.len();
    let row_size = nvars * length;
    if row_size == 0 {
        return;
    }
    out.par_chunks_mut(row_size)
        .with_min_len(64)
        .enumerate()
        .for_each(|(r, row)| {
            // rows taken in a shuffled order (a batch) sit far apart in every content buffer, so
            // each would wait on memory; start loading a later row's values now
            if let Some(o) = row_order {
                if let Some(&ahead) = o.get(r + PREFETCH_ROWS_AHEAD) {
                    let a = offsets[ahead as usize] as usize;
                    for c in contents {
                        prefetch(c, a);
                    }
                }
            }
            let i = row_order.map_or(r, |o| o[r] as usize);
            let (a, b) = (offsets[i] as usize, offsets[i + 1] as usize);
            for (v, dst) in row.chunks_exact_mut(length).enumerate() {
                fill_row(dst, &contents[v][a..b], &params[v], wrap);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(center: Option<f32>, scale: f32, pad: f32) -> VarParams {
        VarParams {
            center: center.unwrap_or(0.0),
            scale,
            lo: -5.0,
            hi: 5.0,
            do_center: center.is_some(),
            pad_value: pad,
            keep_inf: false,
        }
    }

    fn naive(
        contents: &[&[f32]],
        offsets: &[i64],
        params: &[VarParams],
        length: usize,
        wrap: bool,
    ) -> Vec<f32> {
        let nrows = offsets.len() - 1;
        let mut out = vec![0.0; nrows * contents.len() * length];
        for i in 0..nrows {
            let (a, b) = (offsets[i] as usize, offsets[i + 1] as usize);
            let n = b - a;
            for (v, c) in contents.iter().enumerate() {
                for j in 0..length {
                    let k = (i * contents.len() + v) * length + j;
                    out[k] = if wrap {
                        if n == 0 {
                            0.0
                        } else {
                            transform(c[a + j % n], &params[v])
                        }
                    } else if j < n {
                        transform(c[a + j], &params[v])
                    } else {
                        params[v].pad_value
                    };
                }
            }
        }
        out
    }

    #[test]
    fn matches_naive_for_many_shapes() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for &wrap in &[false, true] {
            for &length in &[1usize, 3, 16, 128] {
                let rows: Vec<usize> = (0..200)
                    .map(|_| (rnd() % 150) as usize)
                    .chain([0, 0, 1])
                    .collect();
                let mut offsets = vec![0i64];
                for r in &rows {
                    offsets.push(offsets.last().unwrap() + *r as i64);
                }
                let total = *offsets.last().unwrap() as usize;
                let c1: Vec<f32> = (0..total)
                    .map(|_| (rnd() % 2000) as f32 / 100.0 - 10.0)
                    .collect();
                let mut c2 = c1.clone();
                for k in (0..total).step_by(7) {
                    c2[k] = f32::NAN;
                }
                for k in (3..total).step_by(11) {
                    c2[k] = f32::INFINITY;
                }
                let contents: Vec<&[f32]> = vec![&c1, &c2, &c2];
                let params = vec![
                    p(Some(1.7), 0.7, 0.0),
                    p(None, 1.0, -1.0),
                    p(Some(0.0), 2.0, 3.0),
                ];
                let nout = validate(&contents, &offsets, &params, None).unwrap();
                let mut out = vec![0.0; nout * 3 * length];
                pad_and_stack_into(&mut out, &contents, &offsets, &params, length, wrap, None);
                let expect = naive(&contents, &offsets, &params, length, wrap);
                assert_eq!(out.len(), expect.len());
                for (x, y) in out.iter().zip(expect.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits(), "wrap={wrap} length={length}");
                }
            }
        }
    }

    #[test]
    fn row_order_permutes_rows() {
        let c: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let offsets = vec![0i64, 1, 3, 6];
        let params = vec![p(None, 1.0, 0.0)];
        let order = vec![2i64, 0, 1, 2];
        let n = validate(&[&c], &offsets, &params, Some(&order)).unwrap();
        let mut out = vec![0.0; n * 4];
        pad_and_stack_into(&mut out, &[&c], &offsets, &params, 4, false, Some(&order));
        assert_eq!(
            out,
            vec![4.0, 5.0, 6.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0]
        );
    }

    #[test]
    fn wrap_cycles_and_empty_rows_are_zero() {
        let c: Vec<f32> = vec![1.0, 2.0, 3.0];
        let offsets = vec![0i64, 3, 3];
        let params = vec![p(None, 1.0, 9.0)];
        let mut out = vec![-1.0; 2 * 7];
        pad_and_stack_into(&mut out, &[&c], &offsets, &params, 7, true, None);
        assert_eq!(
            out,
            vec![1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn nan_and_inf_handling() {
        let q = p(None, 1.0, 0.0);
        assert_eq!(transform(f32::NAN, &q), 0.0);
        assert_eq!(transform(f32::INFINITY, &q), f32::MAX);
        assert_eq!(transform(f32::NEG_INFINITY, &q), -f32::MAX);
        let k = VarParams {
            keep_inf: true,
            ..q
        };
        assert_eq!(transform(f32::NAN, &k), 0.0);
        assert_eq!(transform(f32::INFINITY, &k), f32::INFINITY);
        assert_eq!(transform(f32::NEG_INFINITY, &k), f32::NEG_INFINITY);
        let c = p(Some(0.0), 1.0, 0.0);
        assert_eq!(transform(f32::NAN, &c), 0.0);
        assert_eq!(transform(f32::INFINITY, &c), 5.0);
        assert_eq!(transform(-7.0, &c), -5.0);
    }

    #[test]
    fn validation_errors() {
        let c: Vec<f32> = vec![1.0];
        let params = vec![p(None, 1.0, 0.0)];
        assert!(matches!(
            validate(&[&c], &[0, 2], &params, None),
            Err(KernelError::Offsets(_))
        ));
        assert!(matches!(
            validate(&[&c], &[1, 0], &params, None),
            Err(KernelError::Offsets(_))
        ));
        assert!(matches!(
            validate(&[&c], &[0, 1], &params, Some(&[1])),
            Err(KernelError::RowOrder(_))
        ));
        assert!(matches!(
            validate(&[&c], &[0, 1], &[], None),
            Err(KernelError::Params(_))
        ));
    }
}
