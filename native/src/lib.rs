//! Python bindings for beaver's native kernels.

pub mod expr;
pub mod kernels;
pub mod metrics;
pub mod reader;

use std::sync::{Arc, Mutex};

static POOL: Mutex<Option<(u32, Arc<rayon::ThreadPool>)>> = Mutex::new(None);

/// Rayon pool owned by the current process.
///
/// rayon's global pool does not survive `fork()`: a forked child (e.g. a Linux
/// DataLoader worker) inherits the pool's bookkeeping but none of its threads, so
/// the first parallel call deadlocks. The pool is keyed by PID and rebuilt in
/// a child on first use. Thread count follows RAYON_NUM_THREADS, else all cores.
pub fn pool() -> Arc<rayon::ThreadPool> {
    let pid = std::process::id();
    let mut guard = POOL.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref() {
        Some((p, pool)) if *p == pid => pool.clone(),
        _ => {
            let pool = Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .thread_name(|i| format!("beaver-rayon-{i}"))
                    .build()
                    .expect("failed to build rayon thread pool"),
            );
            if let Some(old) = guard.take() {
                // the parent's pool has no threads here; dropping it would try to
                // signal them, so leak it instead
                std::mem::forget(old);
            }
            *guard = Some((pid, pool.clone()));
            pool
        }
    }
}

#[cfg(feature = "python")]
mod python {
    use crate::expr::{Env, Instr, Val};
    use crate::kernels::{pad_and_stack_into, validate, VarParams};
    use crate::pool;
    use crate::reader::{self, Column};
    use numpy::{IntoPyArray, PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use std::borrow::Cow;
    use std::sync::Arc;

    /// Fused standardize/clip/pad/nan_to_num/stack over variables sharing ``offsets``.
    ///
    /// Returns a C-contiguous float32 array of shape (nout, nvars, length), where
    /// nout = len(row_order) if given else len(offsets) - 1.
    #[pyfunction]
    #[pyo3(signature = (contents, offsets, centers, scales, mins, maxs, do_center, pad_values, length, wrap, row_order=None, keep_inf=false))]
    #[allow(clippy::too_many_arguments)]
    fn pad_and_stack<'py>(
        py: Python<'py>,
        contents: Vec<PyReadonlyArray1<'py, f32>>,
        offsets: PyReadonlyArray1<'py, i64>,
        centers: PyReadonlyArray1<'py, f32>,
        scales: PyReadonlyArray1<'py, f32>,
        mins: PyReadonlyArray1<'py, f32>,
        maxs: PyReadonlyArray1<'py, f32>,
        do_center: PyReadonlyArray1<'py, bool>,
        pad_values: PyReadonlyArray1<'py, f32>,
        length: usize,
        wrap: bool,
        row_order: Option<PyReadonlyArray1<'py, i64>>,
        keep_inf: bool,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let err = |e: numpy::AsSliceError| PyValueError::new_err(e.to_string());
        let slices: Vec<&[f32]> = contents
            .iter()
            .map(|c| c.as_slice())
            .collect::<Result<_, _>>()
            .map_err(err)?;
        let offsets = offsets.as_slice().map_err(err)?;
        let (c, s, lo, hi, dc, pv) = (
            centers.as_slice().map_err(err)?,
            scales.as_slice().map_err(err)?,
            mins.as_slice().map_err(err)?,
            maxs.as_slice().map_err(err)?,
            do_center.as_slice().map_err(err)?,
            pad_values.as_slice().map_err(err)?,
        );
        let nvars = slices.len();
        if [c.len(), s.len(), lo.len(), hi.len(), dc.len(), pv.len()]
            .iter()
            .any(|&n| n != nvars)
        {
            return Err(PyValueError::new_err(
                "parameter arrays must have one entry per content array",
            ));
        }
        let params: Vec<VarParams> = (0..nvars)
            .map(|v| VarParams {
                center: c[v],
                scale: s[v],
                lo: lo[v],
                hi: hi[v],
                do_center: dc[v],
                pad_value: pv[v],
                keep_inf,
            })
            .collect();
        let order = match &row_order {
            Some(o) => Some(o.as_slice().map_err(err)?),
            None => None,
        };
        let nout = validate(&slices, offsets, &params, order)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let mut out = vec![0f32; nout * nvars * length];
        py.detach(|| {
            pool().install(|| {
                pad_and_stack_into(&mut out, &slices, offsets, &params, length, wrap, order)
            })
        });
        out.into_pyarray(py).reshape([nout, nvars, length])
    }

    /// Number of rows in a parquet file (from the footer).
    #[pyfunction]
    fn parquet_num_rows(path: &str) -> PyResult<i64> {
        reader::num_rows(path).map_err(PyValueError::new_err)
    }

    type ColOut<'py> = (String, Bound<'py, PyAny>, Option<Bound<'py, PyArray1<i64>>>);

    /// Read columns for (path, start, stop) slices, decoding row groups in parallel.
    /// Returns [(kind, values, offsets_or_None)] per column; kind is jagged/f32/f64/i64/bool.
    #[pyfunction]
    fn read_parquet<'py>(
        py: Python<'py>,
        slices: Vec<(String, i64, i64)>,
        columns: Vec<String>,
    ) -> PyResult<Vec<ColOut<'py>>> {
        let cols = py
            .detach(|| pool().install(|| reader::read(&slices, &columns)))
            .map_err(PyValueError::new_err)?;
        Ok(cols
            .into_iter()
            .map(|c| match c {
                Column::Jagged { content, offsets } => (
                    "jagged".to_string(),
                    content.into_pyarray(py).into_any(),
                    Some(offsets.into_pyarray(py)),
                ),
                Column::F32(v) => ("f32".to_string(), v.into_pyarray(py).into_any(), None),
                Column::F64(v) => ("f64".to_string(), v.into_pyarray(py).into_any(), None),
                Column::I64(v) => ("i64".to_string(), v.into_pyarray(py).into_any(), None),
                Column::Bool(v) => ("bool".to_string(), v.into_pyarray(py).into_any(), None),
            })
            .collect())
    }

    type ExprIn<'py> = (
        String,
        PyReadonlyArray1<'py, f32>,
        Option<PyReadonlyArray1<'py, i64>>,
    );
    type ExprOut<'py> = (Bound<'py, PyArray1<f32>>, Option<Bound<'py, PyArray1<i64>>>);

    /// Evaluate a compiled expression program (see beaver.data.expr.compile_program).
    /// Inputs are (name, values, offsets_or_None); outputs are registers to return as
    /// (values, offsets_or_None) -- scalars are broadcast to per-row arrays.
    #[pyfunction]
    fn eval_program<'py>(
        py: Python<'py>,
        program: Vec<(String, Vec<usize>, f64, String)>,
        inputs: Vec<ExprIn<'py>>,
        outputs: Vec<usize>,
        nrows: usize,
    ) -> PyResult<Vec<ExprOut<'py>>> {
        let err = |e: numpy::AsSliceError| PyValueError::new_err(e.to_string());
        let prog: Vec<Instr> = program
            .into_iter()
            .map(|(op, args, value, name)| Instr {
                op,
                args,
                value,
                name,
            })
            .collect();
        let mut structures: Vec<Arc<Vec<i64>>> = Vec::new();
        let mut vals: Vec<(String, Val<'_>)> = Vec::with_capacity(inputs.len());
        for (name, values, offsets) in &inputs {
            let data = values.as_slice().map_err(err)?;
            match offsets {
                Some(o) => {
                    let o = o.as_slice().map_err(err)?;
                    if o.len() != nrows + 1
                        || (*o.last().unwrap() as usize) != data.len()
                        || o[0] != 0
                    {
                        return Err(PyValueError::new_err(format!("bad offsets for '{name}'")));
                    }
                    let sid = match structures.iter().position(|s| s.as_slice() == o) {
                        Some(i) => i,
                        None => {
                            structures.push(Arc::new(o.to_vec()));
                            structures.len() - 1
                        }
                    };
                    vals.push((name.clone(), Val::Jag(Arc::new(Cow::Borrowed(data)), sid)));
                }
                None => {
                    if data.len() != nrows {
                        return Err(PyValueError::new_err(format!(
                            "'{name}' has {} rows, expected {nrows}",
                            data.len()
                        )));
                    }
                    vals.push((name.clone(), Val::Flat(Arc::new(Cow::Borrowed(data)))));
                }
            }
        }
        let env = Env { structures, nrows };
        let regs = py
            .detach(|| pool().install(|| env.eval(&prog, &vals)))
            .map_err(PyValueError::new_err)?;
        let mut out = Vec::with_capacity(outputs.len());
        for r in outputs {
            let v = regs
                .get(r)
                .ok_or_else(|| PyValueError::new_err("bad output register"))?;
            out.push(match v {
                Val::Scalar(x) => (vec![*x; nrows].into_pyarray(py), None),
                Val::Flat(d) => (d.to_vec().into_pyarray(py), None),
                Val::Jag(d, s) => (
                    d.to_vec().into_pyarray(py),
                    Some(env.structures[*s].to_vec().into_pyarray(py)),
                ),
            });
        }
        Ok(out)
    }

    /// Binary ROC AUC (average ranks for ties).
    #[pyfunction]
    fn roc_auc(
        py: Python<'_>,
        labels: PyReadonlyArray1<'_, bool>,
        scores: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<f64> {
        let err = |e: numpy::AsSliceError| PyValueError::new_err(e.to_string());
        let (l, s) = (
            labels.as_slice().map_err(err)?,
            scores.as_slice().map_err(err)?,
        );
        if l.len() != s.len() {
            return Err(PyValueError::new_err("labels and scores differ in length"));
        }
        Ok(py.detach(|| pool().install(|| crate::metrics::roc_auc(l, s))))
    }

    /// numpy.quantile with the default linear method.
    #[pyfunction]
    fn quantiles(
        py: Python<'_>,
        values: PyReadonlyArray1<'_, f64>,
        qs: Vec<f64>,
    ) -> PyResult<Vec<f64>> {
        let v = values
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(py.detach(|| pool().install(|| crate::metrics::quantiles(v, &qs))))
    }

    /// Background rejection 1/eps_B at signal efficiency `eff`.
    #[pyfunction]
    fn rejection_at(
        py: Python<'_>,
        sig: PyReadonlyArray1<'_, f64>,
        bkg: PyReadonlyArray1<'_, f64>,
        eff: f64,
    ) -> PyResult<f64> {
        let err = |e: numpy::AsSliceError| PyValueError::new_err(e.to_string());
        let (s, b) = (sig.as_slice().map_err(err)?, bkg.as_slice().map_err(err)?);
        Ok(py.detach(|| pool().install(|| crate::metrics::rejection_at(s, b, eff))))
    }

    /// Number of threads in this process's pool (set RAYON_NUM_THREADS to change).
    #[pyfunction]
    fn num_threads() -> usize {
        pool().current_num_threads()
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(pad_and_stack, m)?)?;
        m.add_function(wrap_pyfunction!(num_threads, m)?)?;
        m.add_function(wrap_pyfunction!(parquet_num_rows, m)?)?;
        m.add_function(wrap_pyfunction!(read_parquet, m)?)?;
        m.add_function(wrap_pyfunction!(eval_program, m)?)?;
        m.add_function(wrap_pyfunction!(roc_auc, m)?)?;
        m.add_function(wrap_pyfunction!(quantiles, m)?)?;
        m.add_function(wrap_pyfunction!(rejection_at, m)?)?;
        Ok(())
    }
}
