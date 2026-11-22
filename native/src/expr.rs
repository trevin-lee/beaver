//! Vectorized evaluator for compiled `new_variables` / `selection` programs.
//!
//! A program is a list of SSA instructions over values that are a scalar, a per-row ("flat")
//! array, or a jagged array (per-element content + shared offsets). Broadcasting follows
//! numpy/awkward: scalar -> anything, flat -> jagged (one value per row), jagged x jagged requires
//! identical offsets. All arithmetic is float32; comparisons/logic yield 1.0 / 0.0.

use rayon::prelude::*;
use std::borrow::Cow;
use std::sync::Arc;

pub type Data<'a> = Arc<Cow<'a, [f32]>>;

fn owned<'a>(v: Vec<f32>) -> Data<'a> {
    Arc::new(Cow::Owned(v))
}

#[derive(Clone)]
pub enum Val<'a> {
    Scalar(f32),
    Flat(Data<'a>),
    Jag(Data<'a>, usize), // content, structure id
}

#[derive(Clone, Debug)]
pub struct Instr {
    pub op: String,
    pub args: Vec<usize>,
    pub value: f64,
    pub name: String,
}

pub struct Env {
    pub structures: Vec<Arc<Vec<i64>>>,
    pub nrows: usize,
}

const MIN_LEN: usize = 4096;

fn map1(x: &[f32], f: impl Fn(f32) -> f32 + Sync) -> Vec<f32> {
    x.par_iter().with_min_len(MIN_LEN).map(|&v| f(v)).collect()
}

fn map2(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) -> Vec<f32> {
    a.par_iter()
        .with_min_len(MIN_LEN)
        .zip(b.par_iter())
        .map(|(&x, &y)| f(x, y))
        .collect()
}

/// Repeat per-row values over each row's elements.
fn expand(flat: &[f32], offsets: &[i64]) -> Vec<f32> {
    let n = *offsets.last().unwrap() as usize;
    let mut out = vec![0f32; n];
    // split the output by row boundaries in parallel chunks of rows
    let chunk_rows = 2048usize;
    let nrows = offsets.len() - 1;
    let mut slices: Vec<(usize, &mut [f32])> = Vec::new();
    let mut rest: &mut [f32] = &mut out;
    let mut r = 0;
    while r < nrows {
        let r2 = (r + chunk_rows).min(nrows);
        let len = (offsets[r2] - offsets[r]) as usize;
        let (head, tail) = rest.split_at_mut(len);
        slices.push((r, head));
        rest = tail;
        r = r2;
    }
    slices.into_par_iter().for_each(|(r0, buf)| {
        let base = offsets[r0];
        let r1 = (r0 + chunk_rows).min(nrows);
        for row in r0..r1 {
            let (a, b) = (
                (offsets[row] - base) as usize,
                (offsets[row + 1] - base) as usize,
            );
            buf[a..b].fill(flat[row]);
        }
    });
    out
}

/// numpy.remainder for floats: result has the sign of the divisor.
#[inline]
pub fn np_mod(a: f32, b: f32) -> f32 {
    if b == 0.0 {
        return f32::NAN;
    }
    let mut r = a % b;
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
        r += b;
    }
    r
}

#[inline]
fn np_sign(x: f32) -> f32 {
    if x.is_nan() {
        f32::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn b2f(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}

fn unary_fn(op: &str) -> Option<fn(f32) -> f32> {
    Some(match op {
        "neg" => |x| -x,
        "log" => f32::ln,
        "log10" => f32::log10,
        "log1p" => f32::ln_1p,
        "exp" => f32::exp,
        "sqrt" => f32::sqrt,
        "abs" => f32::abs,
        "tanh" => f32::tanh,
        "sin" => f32::sin,
        "cos" => f32::cos,
        "tan" => f32::tan,
        "arcsinh" => f32::asinh,
        "arccosh" => f32::acosh,
        "arctanh" => f32::atanh,
        "arctan" => f32::atan,
        "arcsin" => f32::asin,
        "arccos" => f32::acos,
        "sinh" => f32::sinh,
        "cosh" => f32::cosh,
        "sign" => np_sign,
        "not" => |x| b2f(x == 0.0),
        "isnan" => |x| b2f(x.is_nan()),
        "isfinite" => |x| b2f(x.is_finite()),
        _ => return None,
    })
}

fn binary_fn(op: &str) -> Option<fn(f32, f32) -> f32> {
    Some(match op {
        "add" => |a, b| a + b,
        "sub" => |a, b| a - b,
        "mul" => |a, b| a * b,
        "div" => |a, b| a / b,
        "pow" => f32::powf,
        "mod" => np_mod,
        "hypot" => f32::hypot,
        "arctan2" => f32::atan2,
        "minimum" => |a, b| {
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.min(b)
            }
        },
        "maximum" => |a, b| {
            if a.is_nan() || b.is_nan() {
                f32::NAN
            } else {
                a.max(b)
            }
        },
        "lt" => |a, b| b2f(a < b),
        "le" => |a, b| b2f(a <= b),
        "gt" => |a, b| b2f(a > b),
        "ge" => |a, b| b2f(a >= b),
        "eq" => |a, b| b2f(a == b),
        "ne" => |a, b| b2f(a != b),
        "and" => |a, b| b2f(a != 0.0 && b != 0.0),
        "or" => |a, b| b2f(a != 0.0 || b != 0.0),
        _ => return None,
    })
}

impl Env {
    fn offsets(&self, s: usize) -> &[i64] {
        &self.structures[s]
    }

    /// Materialize `v` with the given target kind: None = flat, Some(s) = jagged with structure s.
    fn as_kind<'a>(&self, v: &Val<'a>, target: Option<usize>) -> Result<Data<'a>, String> {
        match (v, target) {
            (Val::Scalar(x), None) => Ok(owned(vec![*x; self.nrows])),
            (Val::Scalar(x), Some(s)) => {
                Ok(owned(vec![*x; *self.offsets(s).last().unwrap() as usize]))
            }
            (Val::Flat(f), None) => Ok(f.clone()),
            (Val::Flat(f), Some(s)) => Ok(owned(expand(f, self.offsets(s)))),
            (Val::Jag(c, s1), Some(s)) if *s1 == s => Ok(c.clone()),
            (Val::Jag(_, _), Some(_)) => Err("jagged operands have different structure".into()),
            (Val::Jag(_, _), None) => {
                Err("cannot use a jagged value where a per-row value is needed".into())
            }
        }
    }

    fn target(&self, vals: &[&Val<'_>]) -> Result<Option<Option<usize>>, String> {
        // Ok(None) = all scalar; Ok(Some(None)) = flat; Ok(Some(Some(s))) = jagged s
        let mut kind: Option<Option<usize>> = None;
        for v in vals {
            let k = match v {
                Val::Scalar(_) => continue,
                Val::Flat(_) => None,
                Val::Jag(_, s) => Some(*s),
            };
            kind = Some(match (kind, k) {
                (None, k) => k,
                (Some(None), k) => k,
                (Some(Some(s)), None) => Some(s),
                (Some(Some(s)), Some(t)) => {
                    if s != t {
                        return Err("jagged operands have different structure".into());
                    }
                    Some(s)
                }
            });
        }
        Ok(kind)
    }

    fn wrap<'a>(&self, data: Vec<f32>, kind: Option<usize>) -> Val<'a> {
        match kind {
            None => Val::Flat(owned(data)),
            Some(s) => Val::Jag(owned(data), s),
        }
    }

    pub fn eval<'a>(
        &self,
        prog: &[Instr],
        inputs: &[(String, Val<'a>)],
    ) -> Result<Vec<Val<'a>>, String> {
        let mut regs: Vec<Val<'a>> = Vec::with_capacity(prog.len());
        for ins in prog {
            let arg = |i: usize| -> Result<&Val, String> {
                regs.get(ins.args[i])
                    .ok_or_else(|| format!("bad register in {}", ins.op))
            };
            let v = match ins.op.as_str() {
                "col" => inputs
                    .iter()
                    .find(|(n, _)| n == &ins.name)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| format!("unknown column {}", ins.name))?,
                "const" => Val::Scalar(ins.value as f32),
                "sum" | "count" => match arg(0)? {
                    Val::Jag(c, s) => {
                        let offs = self.offsets(*s);
                        let out: Vec<f32> = (0..self.nrows)
                            .into_par_iter()
                            .with_min_len(1024)
                            .map(|r| {
                                let (a, b) = (offs[r] as usize, offs[r + 1] as usize);
                                if ins.op == "count" {
                                    (b - a) as f32
                                } else {
                                    let mut acc = 0f32;
                                    for &x in &c[a..b] {
                                        acc += x;
                                    }
                                    acc
                                }
                            })
                            .collect();
                        Val::Flat(owned(out))
                    }
                    _ => return Err(format!("{} expects a jagged array", ins.op)),
                },
                "ones_like" | "zeros_like" => {
                    let fill = if ins.op == "ones_like" { 1.0 } else { 0.0 };
                    match arg(0)? {
                        Val::Scalar(_) => Val::Scalar(fill),
                        Val::Flat(f) => Val::Flat(owned(vec![fill; f.len()])),
                        Val::Jag(c, s) => Val::Jag(owned(vec![fill; c.len()]), *s),
                    }
                }
                "where" => {
                    let (c, a, b) = (arg(0)?, arg(1)?, arg(2)?);
                    match self.target(&[c, a, b])? {
                        None => match (c, a, b) {
                            (Val::Scalar(c), Val::Scalar(a), Val::Scalar(b)) => {
                                Val::Scalar(if *c != 0.0 { *a } else { *b })
                            }
                            _ => unreachable!(),
                        },
                        Some(k) => {
                            let (c, a, b) = (
                                self.as_kind(c, k)?,
                                self.as_kind(a, k)?,
                                self.as_kind(b, k)?,
                            );
                            let out: Vec<f32> = (0..c.len())
                                .into_par_iter()
                                .with_min_len(MIN_LEN)
                                .map(|i| if c[i] != 0.0 { a[i] } else { b[i] })
                                .collect();
                            self.wrap(out, k)
                        }
                    }
                }
                op => {
                    if let Some(f) = unary_fn(op) {
                        match arg(0)? {
                            Val::Scalar(x) => Val::Scalar(f(*x)),
                            Val::Flat(x) => Val::Flat(owned(map1(x, f))),
                            Val::Jag(x, s) => Val::Jag(owned(map1(x, f)), *s),
                        }
                    } else if let Some(f) = binary_fn(op) {
                        let (a, b) = (arg(0)?, arg(1)?);
                        match self.target(&[a, b])? {
                            None => match (a, b) {
                                (Val::Scalar(a), Val::Scalar(b)) => Val::Scalar(f(*a, *b)),
                                _ => unreachable!(),
                            },
                            Some(k) => {
                                let out = match (a, b) {
                                    (Val::Scalar(x), _) => {
                                        let y = self.as_kind(b, k)?;
                                        let x = *x;
                                        map1(&y, move |v| f(x, v))
                                    }
                                    (_, Val::Scalar(y)) => {
                                        let x = self.as_kind(a, k)?;
                                        let y = *y;
                                        map1(&x, move |v| f(v, y))
                                    }
                                    _ => map2(&self.as_kind(a, k)?, &self.as_kind(b, k)?, f),
                                };
                                self.wrap(out, k)
                            }
                        }
                    } else {
                        return Err(format!("unknown op '{op}'"));
                    }
                }
            };
            regs.push(v);
        }
        Ok(regs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ins(op: &str, args: &[usize]) -> Instr {
        Instr {
            op: op.into(),
            args: args.to_vec(),
            value: 0.0,
            name: String::new(),
        }
    }
    fn col(name: &str) -> Instr {
        Instr {
            op: "col".into(),
            args: vec![],
            value: 0.0,
            name: name.into(),
        }
    }
    fn konst(v: f64) -> Instr {
        Instr {
            op: "const".into(),
            args: vec![],
            value: v,
            name: String::new(),
        }
    }

    #[test]
    fn broadcast_reduce_and_mod() {
        // rows: [1,2,3], [], [4]
        let env = Env {
            structures: vec![Arc::new(vec![0, 3, 3, 4])],
            nrows: 3,
        };
        let inputs = vec![
            (
                "pt".to_string(),
                Val::Jag(owned(vec![1.0, 2.0, 3.0, 4.0]), 0),
            ),
            ("jet".to_string(), Val::Flat(owned(vec![10.0, 20.0, 30.0]))),
        ];
        let prog = vec![
            col("pt"),                // 0
            col("jet"),               // 1
            ins("div", &[0, 1]),      // 2 pt/jet (broadcast)
            ins("sum", &[0]),         // 3
            ins("count", &[0]),       // 4
            konst(-7.5),              // 5
            konst(2.0),               // 6
            ins("mod", &[5, 6]),      // 7 numpy: 0.5
            ins("gt", &[0, 6]),       // 8
            ins("where", &[8, 0, 1]), // 9
        ];
        let r = env.eval(&prog, &inputs).unwrap();
        match &r[2] {
            Val::Jag(c, 0) => assert_eq!(c.to_vec(), vec![0.1, 0.2, 0.3, 4.0 / 30.0]),
            _ => panic!(),
        }
        match &r[3] {
            Val::Flat(c) => assert_eq!(c.to_vec(), vec![6.0, 0.0, 4.0]),
            _ => panic!(),
        }
        match &r[4] {
            Val::Flat(c) => assert_eq!(c.to_vec(), vec![3.0, 0.0, 1.0]),
            _ => panic!(),
        }
        match &r[7] {
            Val::Scalar(x) => assert_eq!(*x, 0.5),
            _ => panic!(),
        }
        match &r[9] {
            Val::Jag(c, 0) => assert_eq!(c.to_vec(), vec![10.0, 10.0, 3.0, 4.0]), // where(pt > 2, pt, jet)
            _ => panic!(),
        }
    }

    #[test]
    fn mismatched_structures_error() {
        let env = Env {
            structures: vec![Arc::new(vec![0, 1, 2]), Arc::new(vec![0, 2, 2])],
            nrows: 2,
        };
        let inputs = vec![
            ("a".to_string(), Val::Jag(owned(vec![1.0, 2.0]), 0)),
            ("b".to_string(), Val::Jag(owned(vec![1.0, 2.0]), 1)),
        ];
        assert!(env
            .eval(&[col("a"), col("b"), ins("add", &[0, 1])], &inputs)
            .is_err());
    }

    #[test]
    fn numpy_mod_semantics() {
        assert_eq!(np_mod(5.0, 3.0), 2.0);
        assert_eq!(np_mod(-5.0, 3.0), 1.0);
        assert_eq!(np_mod(5.0, -3.0), -1.0);
        assert!(np_mod(1.0, 0.0).is_nan());
    }
}
