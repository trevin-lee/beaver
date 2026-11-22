//! Python bindings for beaver's native kernels.

pub mod kernels;

#[cfg(feature = "python")]
mod python {
    use crate::kernels::{pad_and_stack_into, validate, VarParams};
    use numpy::{IntoPyArray, PyArray3, PyArrayMethods, PyReadonlyArray1};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    /// Fused standardize/clip/pad/nan_to_num/stack over variables sharing ``offsets``.
    ///
    /// Returns a C-contiguous float32 array of shape (nout, nvars, length), where
    /// nout = len(row_order) if given else len(offsets) - 1.
    #[pyfunction]
    #[pyo3(signature = (contents, offsets, centers, scales, mins, maxs, do_center, pad_values, length, wrap, row_order=None))]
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
            })
            .collect();
        let order = match &row_order {
            Some(o) => Some(o.as_slice().map_err(err)?),
            None => None,
        };
        let nout = validate(&slices, offsets, &params, order)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let mut out = vec![0f32; nout * nvars * length];
        py.detach(|| pad_and_stack_into(&mut out, &slices, offsets, &params, length, wrap, order));
        out.into_pyarray(py).reshape([nout, nvars, length])
    }

    /// Number of threads in rayon's global pool (set RAYON_NUM_THREADS to change).
    #[pyfunction]
    fn num_threads() -> usize {
        rayon::current_num_threads()
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(pad_and_stack, m)?)?;
        m.add_function(wrap_pyfunction!(num_threads, m)?)?;
        Ok(())
    }
}
