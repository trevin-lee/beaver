//! Python bindings for beaver's native kernels.

pub mod expr;
pub mod kernels;
pub mod reader;
pub mod root;
pub mod rootmeta;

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

/// A zero-filled `Vec<f32>` from `calloc`, or None if it can't be allocated.
///
/// Large zeroed allocations come straight from the OS as untouched zero pages, so the kernel's
/// parallel fill is the first write to each page; `vec.resize(n, 0.0)` would instead zero (and
/// page-fault) the whole output on one thread first, which took most of the kernel's time.
pub fn zeroed_f32(n: usize) -> Option<Vec<f32>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let layout = std::alloc::Layout::array::<f32>(n).ok()?;
    // SAFETY: layout has non-zero size; a non-null result is n zeroed f32s (all-zero bits are
    // 0.0) allocated by the global allocator with exactly this layout, as from_raw_parts needs
    unsafe {
        let p = std::alloc::alloc_zeroed(layout) as *mut f32;
        (!p.is_null()).then(|| Vec::from_raw_parts(p, n, n))
    }
}

/// Recycled output buffers for the pad kernel, per process.
///
/// A fresh buffer costs the OS zeroing every page on first touch, about as long as the kernel's
/// own work on JetClass-sized fetches. When numpy frees a padded array its buffer comes back here
/// instead, and the next fetch of a similar size writes into it. Reused buffers hold stale values,
/// so the kernel then writes every value (`out_zeroed = false`).
static BUFFERS: Mutex<(u32, Vec<Vec<f32>>)> = Mutex::new((0, Vec::new()));
const POOL_MAX_BUFFERS: usize = 8;
const POOL_MAX_BYTES: usize = 1 << 30;

/// A buffer of `n` values: a recycled one (stale contents, `false`) or a fresh zeroed one
/// (`true`). None if it can't be allocated.
pub fn take_buffer(n: usize) -> Option<(Vec<f32>, bool)> {
    {
        let mut guard = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
        let pid = std::process::id();
        if guard.0 != pid {
            *guard = (pid, Vec::new()); // a forked child: its copies of the parent's buffers go
        }
        // the smallest buffer that fits, if it isn't much larger than needed
        let best = guard
            .1
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= n && b.capacity() <= n + n / 4 + (1 << 20))
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i);
        if let Some(i) = best {
            let mut b = guard.1.swap_remove(i);
            drop(guard);
            b.truncate(n);
            b.resize(n, 0.0);
            return Some((b, false));
        }
    }
    zeroed_f32(n).map(|b| (b, true))
}

/// Keep `buf` for a later `take_buffer`, if the pool has room; else free it.
pub fn give_back(buf: Vec<f32>) {
    let mut guard = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let pid = std::process::id();
    if guard.0 != pid {
        *guard = (pid, Vec::new());
    }
    let held: usize = guard.1.iter().map(|b| b.capacity() * 4).sum();
    if guard.1.len() < POOL_MAX_BUFFERS && held + buf.capacity() * 4 <= POOL_MAX_BYTES {
        guard.1.push(buf);
    }
}

#[cfg(feature = "python")]
mod python {
    use crate::expr::{Env, Instr, Val};
    use crate::kernels::{pad_and_stack_into, validate, VarParams};
    use crate::reader::{self, Column};
    use crate::root;
    use crate::rootmeta;
    use crate::{give_back, pool, take_buffer};
    use numpy::{IntoPyArray, PyArray1, PyArray3, PyReadonlyArray1};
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

        // An oversized request must raise, not wrap around or abort the process.
        let total = nout
            .checked_mul(nvars)
            .and_then(|n| n.checked_mul(length))
            .ok_or_else(|| PyValueError::new_err("padded output size overflows"))?;
        let (mut out, zeroed) = take_buffer(total).ok_or_else(|| {
            PyValueError::new_err(format!(
                "cannot allocate the padded output ({nout} x {nvars} x {length} float32)"
            ))
        })?;
        py.detach(|| {
            pool().install(|| {
                pad_and_stack_into(
                    &mut out, &slices, offsets, &params, length, wrap, order, zeroed,
                )
            })
        });
        let ptr = out.as_ptr();
        let owner = Bound::new(py, PooledBuffer { buf: Some(out) })?;
        // SAFETY: the view covers exactly the `total` values of `buf`, which `owner` keeps alive
        // and never reallocates until it is dropped; numpy holds `owner` as the array's base
        let view =
            unsafe { numpy::ndarray::ArrayView3::from_shape_ptr((nout, nvars, length), ptr) };
        Ok(unsafe { PyArray3::borrow_from_array(&view, owner.into_any()) })
    }

    /// Owns a padded output; numpy arrays borrow its memory, which goes back to the buffer pool
    /// when the last of them is freed.
    #[pyclass(frozen)]
    struct PooledBuffer {
        buf: Option<Vec<f32>>,
    }

    impl Drop for PooledBuffer {
        fn drop(&mut self) {
            if let Some(b) = self.buf.take() {
                give_back(b);
            }
        }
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

    type RootSpec<'py> = (
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        PyReadonlyArray1<'py, i64>,
        usize,
        bool,
        usize,
    );
    type RootOut<'py> = (Bound<'py, PyAny>, Option<Bound<'py, PyArray1<i64>>>);

    fn root_specs(specs: &[RootSpec<'_>]) -> PyResult<Vec<root::BranchSpec>> {
        let err = |e: numpy::AsSliceError| PyValueError::new_err(e.to_string());
        specs
            .iter()
            .map(|(seeks, nbytes, entries, itemsize, jagged, header_bytes)| {
                Ok(root::BranchSpec {
                    seeks: seeks.as_slice().map_err(err)?.to_vec(),
                    nbytes: nbytes.as_slice().map_err(err)?.to_vec(),
                    entries: entries.as_slice().map_err(err)?.to_vec(),
                    itemsize: *itemsize,
                    jagged: *jagged,
                    header_bytes: *header_bytes,
                })
            })
            .collect()
    }

    fn root_out<'py>(py: Python<'py>, cols: Vec<root::Column>) -> Vec<RootOut<'py>> {
        cols.into_iter()
            .map(|c| {
                let values = match c.values {
                    root::Values::U8(v) => v.into_pyarray(py).into_any(),
                    root::Values::U16(v) => v.into_pyarray(py).into_any(),
                    root::Values::U32(v) => v.into_pyarray(py).into_any(),
                    root::Values::U64(v) => v.into_pyarray(py).into_any(),
                };
                (values, c.offsets.map(|o| o.into_pyarray(py)))
            })
            .collect()
    }

    /// Decode entries ``start..stop`` of ROOT branches, baskets in parallel.
    ///
    /// Each spec is (basket seeks, basket sizes, basket first entries + total, itemsize, jagged,
    /// header_bytes). Returns (values, offsets_or_None) per branch; values are uint8/16/32/64 of
    /// the item's width in native byte order, for the caller to view as the branch's dtype.
    #[pyfunction]
    fn read_root<'py>(
        py: Python<'py>,
        path: String,
        specs: Vec<RootSpec<'py>>,
        start: i64,
        stop: i64,
    ) -> PyResult<Vec<RootOut<'py>>> {
        let specs = root_specs(&specs)?;
        let cols = py
            .detach(|| pool().install(|| root::read(&path, specs, start, stop)))
            .map_err(PyValueError::new_err)?;
        Ok(root_out(py, cols))
    }

    /// ``read_root`` over several files at once, concatenated per branch in file order.
    ///
    /// Each job is (path, specs, start, stop); every job lists the same branches with the same
    /// types. All files' baskets are decoded in parallel.
    #[pyfunction]
    fn read_root_many<'py>(
        py: Python<'py>,
        jobs: Vec<(String, Vec<RootSpec<'py>>, i64, i64)>,
    ) -> PyResult<Vec<RootOut<'py>>> {
        let jobs: Vec<root::Job> = jobs
            .iter()
            .map(|(path, specs, start, stop)| {
                Ok(root::Job {
                    path: path.clone(),
                    specs: root_specs(specs)?,
                    start: *start,
                    stop: *stop,
                })
            })
            .collect::<PyResult<_>>()?;
        let cols = py
            .detach(|| pool().install(|| root::read_many(&jobs)))
            .map_err(PyValueError::new_err)?;
        Ok(root_out(py, cols))
    }

    type MetaSpec<'py> = (
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        usize,
        bool,
        usize,
        &'static str,
    );
    type TreeOut<'py> = (String, i64, Vec<(String, Option<MetaSpec<'py>>)>);

    /// Branch metadata of a TTree in each of ``paths``, files parsed in parallel.
    ///
    /// Per file: ((tree name, entries, [(branch, spec or None)]), None), or (None, why the file
    /// should be opened with uproot instead). A spec is ``read_root``'s plus the numpy dtype name.
    #[pyfunction]
    #[pyo3(signature = (paths, treename=None))]
    fn root_tree_meta<'py>(
        py: Python<'py>,
        paths: Vec<String>,
        treename: Option<String>,
    ) -> Vec<(Option<TreeOut<'py>>, Option<String>)> {
        use rayon::prelude::*;
        let metas: Vec<_> = py.detach(|| {
            pool().install(|| {
                paths
                    .par_iter()
                    .map(|p| rootmeta::open_tree(p, treename.as_deref()))
                    .collect()
            })
        });
        metas
            .into_iter()
            .map(|m| {
                m.map(|t| {
                    let branches = t
                        .branches
                        .into_iter()
                        .map(|b| {
                            let spec = b.spec.map(|s| {
                                (
                                    s.seeks.into_pyarray(py),
                                    s.nbytes.into_pyarray(py),
                                    s.entries.into_pyarray(py),
                                    s.itemsize,
                                    s.jagged,
                                    s.header_bytes,
                                    s.dtype,
                                )
                            });
                            (b.name, spec)
                        })
                        .collect();
                    (t.name, t.entries, branches)
                })
            })
            .map(|r| match r {
                Ok(t) => (Some(t), None),
                Err(e) => (None, Some(e)),
            })
            .collect()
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
        m.add_function(wrap_pyfunction!(read_root, m)?)?;
        m.add_function(wrap_pyfunction!(read_root_many, m)?)?;
        m.add_function(wrap_pyfunction!(root_tree_meta, m)?)?;
        m.add_function(wrap_pyfunction!(eval_program, m)?)?;
        Ok(())
    }
}
