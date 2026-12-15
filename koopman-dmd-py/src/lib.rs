use numpy::ndarray::{Array1, Array2};
use numpy::{Complex64, IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use ::koopman_dmd as kdmd;

// ============================================================================
// Helper conversions
// ============================================================================

fn mat_to_faer(arr: &Array2<f64>) -> faer::Mat<f64> {
    let (nrows, ncols) = arr.dim();
    let mut m = faer::Mat::<f64>::zeros(nrows, ncols);
    for i in 0..nrows {
        for j in 0..ncols {
            m[(i, j)] = arr[[i, j]];
        }
    }
    m
}

fn faer_to_array2(m: &faer::Mat<f64>) -> Array2<f64> {
    let nrows = m.nrows();
    let ncols = m.ncols();
    Array2::from_shape_fn((nrows, ncols), |(i, j)| m[(i, j)])
}

fn dmd_err_to_py(e: kdmd::DmdError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

// ============================================================================
// DMD class
// ============================================================================

/// Dynamic Mode Decomposition result.
///
/// Compute DMD by calling `DMD(X, ...)` where X is a 2D numpy array
/// with shape (n_variables, n_time_steps).
#[pyclass]
#[derive(Clone)]
struct DMD {
    result: kdmd::DmdResult,
    x_original: faer::Mat<f64>,
}

#[pymethods]
impl DMD {
    /// Create a DMD decomposition.
    ///
    /// Parameters
    /// ----------
    /// X : numpy.ndarray
    ///     Data matrix (n_vars x n_time).
    /// rank : int, optional
    ///     Truncation rank. None for automatic.
    /// center : bool
    ///     Center data by subtracting row means.
    /// dt : float
    ///     Time step between snapshots.
    /// lifting : str, optional
    ///     Lifting type: "polynomial", "trigonometric", "delay".
    /// lifting_param : int, optional
    ///     Lifting parameter (degree, harmonics, or delays).
    #[new]
    #[pyo3(signature = (x, rank=None, center=false, dt=1.0, lifting=None, lifting_param=None))]
    fn new(
        x: PyReadonlyArray2<f64>,
        rank: Option<usize>,
        center: bool,
        dt: f64,
        lifting: Option<&str>,
        lifting_param: Option<usize>,
    ) -> PyResult<Self> {
        let arr = x.as_array().to_owned();
        let mat = mat_to_faer(&arr);

        let lifting_config = match lifting {
            Some("polynomial") => Some(kdmd::LiftingConfig::Polynomial {
                degree: lifting_param.unwrap_or(2),
            }),
            Some("polynomial_cross") => Some(kdmd::LiftingConfig::PolynomialCross {
                degree: lifting_param.unwrap_or(2),
            }),
            Some("trigonometric") => Some(kdmd::LiftingConfig::Trigonometric {
                harmonics: lifting_param.unwrap_or(2),
            }),
            Some("delay") => Some(kdmd::LiftingConfig::Delay {
                delays: lifting_param.unwrap_or(5),
            }),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "unknown lifting type: '{other}'. Use 'polynomial', 'polynomial_cross', 'trigonometric', or 'delay'"
                )))
            }
            None => None,
        };

        let config = kdmd::DmdConfig {
            rank,
            center,
            dt,
            lifting: lifting_config,
        };

        let result = kdmd::dmd(&mat, &config).map_err(dmd_err_to_py)?;
        Ok(DMD {
            result,
            x_original: mat,
        })
    }

    /// Truncation rank used.
    #[getter]
    fn rank(&self) -> usize {
        self.result.rank
    }

    /// Data dimensions (n_vars, n_time).
    #[getter]
    fn data_dim(&self) -> (usize, usize) {
        self.result.data_dim
    }

    /// Whether centering was applied.
    #[getter]
    fn center(&self) -> bool {
        self.result.center
    }

    /// Time step.
    #[getter]
    fn dt(&self) -> f64 {
        self.result.dt
    }

    /// Eigenvalues as complex pairs (re, im).
    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.result.eigenvalues.len();
        let arr = Array2::from_shape_fn((n, 2), |(i, _j)| {
            if _j == 0 {
                self.result.eigenvalues[i].re
            } else {
                self.result.eigenvalues[i].im
            }
        });
        arr.into_pyarray(py)
    }

    /// DMD modes as complex array (n_vars x rank x 2) where last dim is [re, im].
    #[getter]
    fn modes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n_vars = self.result.modes.len();
        let rank = self.result.rank;
        // Return as (n_vars, rank*2) where columns alternate re, im
        let arr = Array2::from_shape_fn((n_vars, rank * 2), |(i, j)| {
            let mode_idx = j / 2;
            if j % 2 == 0 {
                self.result.modes[i][mode_idx].re
            } else {
                self.result.modes[i][mode_idx].im
            }
        });
        arr.into_pyarray(py)
    }

    /// Amplitudes as complex pairs (rank x 2) where columns are [re, im].
    #[getter]
    fn amplitudes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.result.amplitudes.len();
        let arr = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                self.result.amplitudes[i].re
            } else {
                self.result.amplitudes[i].im
            }
        });
        arr.into_pyarray(py)
    }

    /// Singular values from the truncated SVD.
    #[getter]
    fn singular_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.svd.s.clone()).into_pyarray(py)
    }

    /// Predict future states.
    ///
    /// Parameters
    /// ----------
    /// n_ahead : int
    ///     Number of time steps to predict.
    /// x0 : numpy.ndarray, optional
    ///     Initial condition. If None, uses stored first snapshot.
    /// method : str
    ///     "modes" (default) or "matrix".
    #[pyo3(signature = (n_ahead, x0=None, method="modes"))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        n_ahead: usize,
        x0: Option<PyReadonlyArray1<f64>>,
        method: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x0_slice: Option<Vec<f64>> = x0.map(|a| a.as_array().to_vec());
        let x0_ref = x0_slice.as_deref();

        let pred = match method {
            "modes" => kdmd::predict_modes(&self.result, n_ahead, x0_ref),
            "matrix" => kdmd::predict_matrix(&self.result, n_ahead, x0_ref),
            _ => return Err(PyValueError::new_err("method must be 'modes' or 'matrix'")),
        }
        .map_err(dmd_err_to_py)?;

        Ok(faer_to_array2(&pred).into_pyarray(py))
    }

    /// Reconstruct data from DMD modes.
    ///
    /// Parameters
    /// ----------
    /// n_steps : int
    ///     Number of time steps to reconstruct.
    /// modes_subset : list of int, optional
    ///     Indices of modes to use. None for all.
    #[pyo3(signature = (n_steps, modes_subset=None))]
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        n_steps: usize,
        modes_subset: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let subset = modes_subset.as_deref();
        let recon = kdmd::dmd_reconstruct(&self.result, n_steps, subset).map_err(dmd_err_to_py)?;
        Ok(faer_to_array2(&recon).into_pyarray(py))
    }

    /// Analyze the eigenvalue spectrum.
    ///
    /// Returns a list of dicts with mode information.
    fn spectrum(&self, py: Python<'_>) -> PyResult<PyObject> {
        let spec = kdmd::dmd_spectrum(&self.result, self.result.dt);
        let list = pyo3::types::PyList::empty(py);
        for m in &spec {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("index", m.index)?;
            dict.set_item("magnitude", m.magnitude)?;
            dict.set_item("phase", m.phase)?;
            dict.set_item("frequency", m.frequency)?;
            dict.set_item("period", m.period)?;
            dict.set_item("growth_rate", m.growth_rate)?;
            dict.set_item("amplitude", m.amplitude)?;
            dict.set_item("stability", m.stability.to_string())?;
            list.append(dict)?;
        }
        Ok(list.into_any().unbind())
    }

    /// Analyze system stability.
    fn stability(&self) -> PyResult<(bool, bool, bool, f64)> {
        let stab = kdmd::dmd_stability(&self.result, 1e-6);
        Ok((
            stab.is_stable,
            stab.is_unstable,
            stab.is_marginal,
            stab.spectral_radius,
        ))
    }

    /// Compute reconstruction error metrics.
    fn error(&self) -> PyResult<(f64, f64, f64, f64)> {
        let err = kdmd::dmd_error(&self.result, &self.x_original).map_err(dmd_err_to_py)?;
        Ok((err.rmse, err.mae, err.mape, err.relative_error))
    }

    /// Get indices of dominant modes.
    ///
    /// Parameters
    /// ----------
    /// n : int
    ///     Number of modes to return.
    /// criterion : str
    ///     "amplitude" (default), "energy", or "stability".
    #[pyo3(signature = (n, criterion="amplitude"))]
    fn dominant_modes(&self, n: usize, criterion: &str) -> PyResult<Vec<usize>> {
        let crit = match criterion {
            "amplitude" => kdmd::DominantCriterion::Amplitude,
            "energy" => kdmd::DominantCriterion::Energy,
            "stability" => kdmd::DominantCriterion::Stability,
            _ => {
                return Err(PyValueError::new_err(
                    "criterion must be 'amplitude', 'energy', or 'stability'",
                ))
            }
        };
        Ok(kdmd::dmd_dominant_modes(&self.result, n, crit))
    }

    /// Compute residual analysis.
    fn residual(&self) -> PyResult<(f64, f64)> {
        let res = kdmd::dmd_residual(&self.result, &self.x_original).map_err(dmd_err_to_py)?;
        Ok((res.residual_norm, res.residual_relative))
    }

    fn __repr__(&self) -> String {
        format!(
            "DMD(rank={}, data_dim=({}, {}), center={})",
            self.result.rank, self.result.data_dim.0, self.result.data_dim.1, self.result.center
        )
    }
}

// ============================================================================
// DMDc class
// ============================================================================

/// Dynamic Mode Decomposition with control (DMDc) result.
///
/// Identifies the forced linear system `x_{t+1} = A x_t + B u_t` from
/// snapshot pairs `(x1, x2)` and control inputs `u`.
#[pyclass]
#[derive(Clone)]
struct DMDc {
    result: kdmd::DmdcResult,
    x_first: Vec<f64>,
}

#[pymethods]
impl DMDc {
    /// Compute a DMDc decomposition.
    ///
    /// Parameters
    /// ----------
    /// x1 : numpy.ndarray
    ///     States at time t (n_states x n_pairs).
    /// x2 : numpy.ndarray
    ///     States at time t+1 (n_states x n_pairs).
    /// u : numpy.ndarray, optional
    ///     Control inputs during each transition (n_inputs x n_pairs).
    ///     None fits an autonomous multi-trajectory model from the pairs.
    /// rank_input : int, optional
    ///     Truncation rank for the regression-input SVD. None for automatic
    ///     (99% cumulative variance).
    /// rank_output : int, optional
    ///     Rank of the output basis (SVD of x2). None keeps everything
    ///     full-order.
    /// dt : float
    ///     Time step between snapshot pairs.
    /// known_b : numpy.ndarray, optional
    ///     Known input matrix B (n_states x n_inputs). When given, B is not
    ///     estimated and only A is solved for.
    #[new]
    #[pyo3(signature = (x1, x2, u=None, rank_input=None, rank_output=None, dt=1.0, known_b=None))]
    fn new(
        x1: PyReadonlyArray2<f64>,
        x2: PyReadonlyArray2<f64>,
        u: Option<PyReadonlyArray2<f64>>,
        rank_input: Option<usize>,
        rank_output: Option<usize>,
        dt: f64,
        known_b: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Self> {
        let x1_arr = x1.as_array().to_owned();
        let x1_mat = mat_to_faer(&x1_arr);
        let x2_mat = mat_to_faer(&x2.as_array().to_owned());
        let u_mat = match &u {
            Some(a) => mat_to_faer(&a.as_array().to_owned()),
            None => faer::Mat::<f64>::zeros(0, x1_mat.ncols()),
        };

        let config = kdmd::DmdcConfig {
            rank_input,
            rank_output,
            dt,
            known_b: known_b.map(|b| mat_to_faer(&b.as_array().to_owned())),
        };

        let result = kdmd::dmdc(&x1_mat, &x2_mat, &u_mat, &config).map_err(dmd_err_to_py)?;
        let x_first: Vec<f64> = (0..x1_mat.nrows()).map(|i| x1_mat[(i, 0)]).collect();
        Ok(DMDc { result, x_first })
    }

    /// State-transition matrix A (n_states x n_states).
    #[getter]
    fn a<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        faer_to_array2(&self.result.a).into_pyarray(py)
    }

    /// Input matrix B (n_states x n_inputs).
    #[getter]
    fn b<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        faer_to_array2(&self.result.b).into_pyarray(py)
    }

    /// Reduced operator A~ (rank_output x rank_output); equals A when no
    /// output projection was requested.
    #[getter]
    fn a_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        faer_to_array2(&self.result.a_tilde).into_pyarray(py)
    }

    /// Reduced input matrix B~ (rank_output x n_inputs).
    #[getter]
    fn b_tilde<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        faer_to_array2(&self.result.b_tilde).into_pyarray(py)
    }

    /// Orthonormal output basis (n_states x rank_output); identity when no
    /// output projection was requested.
    #[getter]
    fn basis<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        faer_to_array2(&self.result.basis).into_pyarray(py)
    }

    /// Eigenvalues of A~ as complex pairs (re, im).
    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.result.eigenvalues.len();
        let arr = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                self.result.eigenvalues[i].re
            } else {
                self.result.eigenvalues[i].im
            }
        });
        arr.into_pyarray(py)
    }

    /// Singular values of the regression-input SVD.
    #[getter]
    fn singular_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.svd_input.s.clone()).into_pyarray(py)
    }

    /// Rank used for the regression-input SVD.
    #[getter]
    fn rank_input(&self) -> usize {
        self.result.rank_input
    }

    /// Rank of the output basis (n_states when no projection was requested).
    #[getter]
    fn rank_output(&self) -> usize {
        self.result.rank_output
    }

    /// Time step.
    #[getter]
    fn dt(&self) -> f64 {
        self.result.dt
    }

    /// Number of state variables.
    #[getter]
    fn n_states(&self) -> usize {
        self.result.a.nrows()
    }

    /// Number of control inputs.
    #[getter]
    fn n_inputs(&self) -> usize {
        self.result.b.ncols()
    }

    /// Simulate the identified system x_{t+1} = A x_t + B u_t.
    ///
    /// Parameters
    /// ----------
    /// u : numpy.ndarray, optional
    ///     Control inputs (n_inputs x n_steps). The number of columns sets
    ///     the prediction horizon. None applies zero input for n_ahead steps.
    /// x0 : numpy.ndarray, optional
    ///     Initial state. If None, uses the first column of x1.
    /// n_ahead : int, optional
    ///     Number of steps when u is None. Ignored (must match) when u is
    ///     given.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Predicted states x_1..x_k (n_states x k).
    #[pyo3(signature = (u=None, x0=None, n_ahead=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        u: Option<PyReadonlyArray2<f64>>,
        x0: Option<PyReadonlyArray1<f64>>,
        n_ahead: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let n = self.result.a.nrows();
        let q = self.result.b.ncols();

        let u_mat = match &u {
            Some(a) => {
                let m = mat_to_faer(&a.as_array().to_owned());
                if m.nrows() != q {
                    return Err(PyValueError::new_err(format!(
                        "u has {} rows, expected {q} to match the fitted input matrix",
                        m.nrows()
                    )));
                }
                if let Some(k) = n_ahead {
                    if k != m.ncols() {
                        return Err(PyValueError::new_err(format!(
                            "n_ahead ({k}) does not match the {} columns of u",
                            m.ncols()
                        )));
                    }
                }
                m
            }
            None => {
                let k = n_ahead
                    .ok_or_else(|| PyValueError::new_err("either u or n_ahead must be given"))?;
                faer::Mat::<f64>::zeros(q, k)
            }
        };
        let k = u_mat.ncols();
        if k == 0 {
            return Err(PyValueError::new_err("prediction horizon must be positive"));
        }

        let x0_vec: Vec<f64> = match &x0 {
            Some(a) => a.as_array().to_vec(),
            None => self.x_first.clone(),
        };
        if x0_vec.len() != n {
            return Err(PyValueError::new_err(format!(
                "x0 has length {}, expected {n}",
                x0_vec.len()
            )));
        }

        let mut pred = faer::Mat::<f64>::zeros(n, k);
        let mut x = x0_vec;
        for t in 0..k {
            let mut next = vec![0.0; n];
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += self.result.a[(i, j)] * x[j];
                }
                for j in 0..q {
                    acc += self.result.b[(i, j)] * u_mat[(j, t)];
                }
                next[i] = acc;
            }
            for i in 0..n {
                pred[(i, t)] = next[i];
            }
            x = next;
        }

        Ok(faer_to_array2(&pred).into_pyarray(py))
    }

    /// Analyze the eigenvalue spectrum of the identified operator.
    ///
    /// Returns a list of dicts with mode information. DMDc has no mode
    /// amplitudes, so `amplitude` is reported as 0.
    fn spectrum(&self, py: Python<'_>) -> PyResult<PyObject> {
        let spec = kdmd::spectrum_from_eigenvalues(&self.result.eigenvalues, None, self.result.dt);
        let list = pyo3::types::PyList::empty(py);
        for m in &spec {
            let dict = pyo3::types::PyDict::new(py);
            dict.set_item("index", m.index)?;
            dict.set_item("magnitude", m.magnitude)?;
            dict.set_item("phase", m.phase)?;
            dict.set_item("frequency", m.frequency)?;
            dict.set_item("period", m.period)?;
            dict.set_item("growth_rate", m.growth_rate)?;
            dict.set_item("amplitude", m.amplitude)?;
            dict.set_item("stability", m.stability.to_string())?;
            list.append(dict)?;
        }
        Ok(list.into_any().unbind())
    }

    /// Analyze stability of the identified operator.
    fn stability(&self) -> PyResult<(bool, bool, bool, f64)> {
        let stab = kdmd::stability_from_eigenvalues(&self.result.eigenvalues, 1e-6);
        Ok((
            stab.is_stable,
            stab.is_unstable,
            stab.is_marginal,
            stab.spectral_radius,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "DMDc(n_states={}, n_inputs={}, rank_input={}, rank_output={})",
            self.result.a.nrows(),
            self.result.b.ncols(),
            self.result.rank_input,
            self.result.rank_output
        )
    }
}

// ============================================================================
// HankelDMD class
// ============================================================================

/// Hankel-DMD (time-delay embedding DMD) result.
#[pyclass]
#[derive(Clone)]
struct HankelDMD {
    result: kdmd::HankelDmdResult,
}

#[pymethods]
impl HankelDMD {
    /// Create a Hankel-DMD decomposition.
    ///
    /// Parameters
    /// ----------
    /// y : numpy.ndarray
    ///     Time series data (n_obs x n_time).
    /// delays : int, optional
    ///     Number of delays. None for automatic.
    /// rank : int, optional
    ///     Truncation rank. None for automatic.
    /// dt : float
    ///     Time step.
    #[new]
    #[pyo3(signature = (y, delays=None, rank=None, dt=1.0))]
    fn new(
        y: PyReadonlyArray2<f64>,
        delays: Option<usize>,
        rank: Option<usize>,
        dt: f64,
    ) -> PyResult<Self> {
        let arr = y.as_array().to_owned();
        let mat = mat_to_faer(&arr);
        let config = kdmd::HankelConfig { delays, rank, dt };
        let result = kdmd::hankel_dmd(&mat, &config).map_err(dmd_err_to_py)?;
        Ok(HankelDMD { result })
    }

    #[getter]
    fn rank(&self) -> usize {
        self.result.rank
    }

    #[getter]
    fn delays(&self) -> usize {
        self.result.delays
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.result.n_obs
    }

    #[getter]
    fn residual(&self) -> f64 {
        self.result.residual
    }

    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.result.eigenvalues.len();
        let arr = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                self.result.eigenvalues[i].re
            } else {
                self.result.eigenvalues[i].im
            }
        });
        arr.into_pyarray(py)
    }

    /// Reconstruct the time series.
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        n_steps: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let recon = kdmd::hankel_reconstruct(&self.result, n_steps).map_err(dmd_err_to_py)?;
        Ok(faer_to_array2(&recon).into_pyarray(py))
    }

    /// Predict future values.
    fn predict<'py>(&self, py: Python<'py>, n_ahead: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let pred = kdmd::hankel_predict(&self.result, n_ahead).map_err(dmd_err_to_py)?;
        Ok(faer_to_array2(&pred).into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "HankelDMD(rank={}, delays={}, n_obs={})",
            self.result.rank, self.result.delays, self.result.n_obs
        )
    }
}

// ============================================================================
// GLA class
// ============================================================================

/// Generalized Laplace Analysis result.
#[pyclass]
#[derive(Clone)]
struct GLA {
    result: kdmd::GlaResult,
}

#[pymethods]
impl GLA {
    /// Create a GLA decomposition.
    ///
    /// Parameters
    /// ----------
    /// y : numpy.ndarray
    ///     Trajectory data (n_obs x n_time).
    /// eigenvalues : list of (float, float), optional
    ///     Known eigenvalues as (re, im) pairs. None for auto.
    /// n_eigenvalues : int
    ///     Number of eigenvalues to estimate if not provided.
    /// tol : float
    ///     Convergence tolerance.
    /// max_iter : int, optional
    ///     Maximum iterations.
    #[new]
    #[pyo3(signature = (y, eigenvalues=None, n_eigenvalues=5, tol=1e-6, max_iter=None))]
    fn new(
        y: PyReadonlyArray2<f64>,
        eigenvalues: Option<Vec<(f64, f64)>>,
        n_eigenvalues: usize,
        tol: f64,
        max_iter: Option<usize>,
    ) -> PyResult<Self> {
        let arr = y.as_array().to_owned();
        let mat = mat_to_faer(&arr);

        let evs = eigenvalues.map(|pairs| {
            pairs
                .into_iter()
                .map(|(re, im)| kdmd::C64::new(re, im))
                .collect()
        });

        let config = kdmd::GlaConfig {
            eigenvalues: evs,
            n_eigenvalues,
            tol,
            max_iter,
        };

        let result = kdmd::gla(&mat, &config).map_err(dmd_err_to_py)?;
        Ok(GLA { result })
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.result.n_obs
    }

    #[getter]
    fn n_time(&self) -> usize {
        self.result.n_time
    }

    #[getter]
    fn eigenvalues<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let n = self.result.eigenvalues.len();
        let arr = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 {
                self.result.eigenvalues[i].re
            } else {
                self.result.eigenvalues[i].im
            }
        });
        arr.into_pyarray(py)
    }

    #[getter]
    fn convergence(&self) -> Vec<bool> {
        self.result.convergence.clone()
    }

    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.residuals.clone()).into_pyarray(py)
    }

    /// Predict future values.
    fn predict<'py>(&self, py: Python<'py>, n_ahead: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let pred = kdmd::gla_predict(&self.result, n_ahead).map_err(dmd_err_to_py)?;
        Ok(faer_to_array2(&pred).into_pyarray(py))
    }

    /// Reconstruct the signal.
    #[pyo3(signature = (modes_to_use=None))]
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        modes_to_use: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let subset = modes_to_use.as_deref();
        let recon = kdmd::gla_reconstruct(&self.result, subset).map_err(dmd_err_to_py)?;
        Ok(faer_to_array2(&recon).into_pyarray(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "GLA(n_eigenvalues={}, n_obs={}, n_time={})",
            self.result.eigenvalues.len(),
            self.result.n_obs,
            self.result.n_time
        )
    }
}

// ============================================================================
// Maps
// ============================================================================

/// Iterate a built-in map and return the trajectory.
///
/// Parameters
/// ----------
/// map_name : str
///     One of: "standard", "froeschle", "extended_standard", "henon",
///     "logistic", "lorenz".
/// initial_condition : numpy.ndarray
///     Starting state vector.
/// n_iter : int
///     Number of iterations. For "lorenz", the number of samples after the
///     first, each `dt` apart.
/// params : dict, optional
///     Map parameters (e.g., {"epsilon": 0.12}). For "lorenz": "sigma" (10),
///     "rho" (28), "beta" (8/3), "dt" (0.01, the time between samples) and
///     "substeps" (10, Runge-Kutta steps per sample).
///
/// Returns
/// -------
/// numpy.ndarray
///     Trajectory matrix (n_dim x n_iter+1).
#[pyfunction]
#[pyo3(signature = (map_name, initial_condition, n_iter, params=None))]
fn generate_trajectory<'py>(
    py: Python<'py>,
    map_name: &str,
    initial_condition: PyReadonlyArray1<f64>,
    n_iter: usize,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let ic = initial_condition.as_array().to_vec();
    let map = make_map(py, map_name, params)?;
    if ic.len() != map.dim() {
        return Err(PyValueError::new_err(format!(
            "initial_condition has {} values but the '{map_name}' map has dimension {}",
            ic.len(),
            map.dim()
        )));
    }
    let traj = py.allow_threads(|| kdmd::generate_trajectory(&ic, map.as_ref(), n_iter));
    Ok(faer_to_array2(&traj).into_pyarray(py))
}

// ============================================================================
// Harmonic Time Average
// ============================================================================

/// Compute the Harmonic Time Average for a trajectory.
///
/// Parameters
/// ----------
/// map_name : str
///     Map name (see generate_trajectory).
/// initial_condition : numpy.ndarray
///     Starting state.
/// observable : str
///     Observable name: "identity", "sin_pi", "cos_pi", "sin_pi_xy",
///     "cos_pi_xy", "sin_2pi", "cos_2pi", "trig_product".
/// omega : float
///     Frequency parameter (use 1/period).
/// n_iter : int
///     Number of iterations.
/// params : dict, optional
///     Map parameters.
///
/// Returns
/// -------
/// tuple
///     (magnitude, phase, hta_re, hta_im)
#[pyfunction]
#[pyo3(signature = (map_name, initial_condition, observable, omega, n_iter, params=None))]
fn harmonic_time_average<'py>(
    py: Python<'py>,
    map_name: &str,
    initial_condition: PyReadonlyArray1<f64>,
    observable: &str,
    omega: f64,
    n_iter: usize,
    params: Option<&Bound<'py, pyo3::types::PyDict>>,
) -> PyResult<(f64, f64, f64, f64)> {
    let ic = initial_condition.as_array().to_vec();
    let obs = parse_observable(observable)?;
    let map = make_map(py, map_name, params)?;

    let result = kdmd::harmonic_time_average(&ic, map.as_ref(), &obs, omega, n_iter)
        .map_err(dmd_err_to_py)?;

    Ok((result.magnitude, result.phase, result.hta.re, result.hta.im))
}

/// Compute a Mesochronic Harmonic Plot over a 2D grid.
///
/// Parameters
/// ----------
/// map_name : str
///     Map name.
/// x_range : tuple
///     (x_min, x_max).
/// y_range : tuple
///     (y_min, y_max).
/// resolution : int
///     Grid points per dimension.
/// observable : str
///     Observable name.
/// omega : float
///     Frequency parameter.
/// n_iter : int
///     Iterations per grid point.
/// params : dict, optional
///     Map parameters.
///
/// Returns
/// -------
/// tuple
///     (hta_matrix, phase_matrix, x_coords, y_coords)
#[pyfunction]
#[pyo3(signature = (map_name, x_range, y_range, resolution, observable, omega, n_iter, params=None))]
fn mesochronic_compute<'py>(
    py: Python<'py>,
    map_name: &str,
    x_range: (f64, f64),
    y_range: (f64, f64),
    resolution: usize,
    observable: &str,
    omega: f64,
    n_iter: usize,
    params: Option<&Bound<'py, pyo3::types::PyDict>>,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let obs = parse_observable(observable)?;
    let map = make_map(py, map_name, params)?;

    let result = kdmd::mesochronic_compute(
        map.as_ref(),
        x_range,
        y_range,
        resolution,
        &obs,
        omega,
        n_iter,
    )
    .map_err(dmd_err_to_py)?;

    let hta_arr = Array2::from_shape_fn((resolution, resolution), |(i, j)| result.hta_matrix[i][j]);
    let phase_arr =
        Array2::from_shape_fn((resolution, resolution), |(i, j)| result.phase_matrix[i][j]);
    let x_arr = Array1::from(result.x_coords);
    let y_arr = Array1::from(result.y_coords);

    Ok((
        hta_arr.into_pyarray(py),
        phase_arr.into_pyarray(py),
        x_arr.into_pyarray(py),
        y_arr.into_pyarray(py),
    ))
}

/// Classify phase space points by HTA magnitude.
///
/// Parameters
/// ----------
/// hta_magnitudes : numpy.ndarray
///     1D array of |HTA| values.
/// resonating_threshold : float
///     Threshold for resonating classification. Default 0.01.
/// chaotic_threshold : float
///     Threshold for chaotic classification. Default 0.0001.
///
/// Returns
/// -------
/// numpy.ndarray
///     1D int array: 1=resonating, 2=chaotic, 3=non-resonating.
#[pyfunction]
#[pyo3(signature = (hta_magnitudes, resonating_threshold=0.01, chaotic_threshold=0.0001))]
fn classify_phase_space<'py>(
    py: Python<'py>,
    hta_magnitudes: PyReadonlyArray1<f64>,
    resonating_threshold: f64,
    chaotic_threshold: f64,
) -> Bound<'py, PyArray1<i32>> {
    let mags = hta_magnitudes.as_array().to_vec();
    let classes = kdmd::classify_phase_space(&mags, resonating_threshold, chaotic_threshold);
    let labels: Vec<i32> = classes.iter().map(|c| *c as i32).collect();
    Array1::from(labels).into_pyarray(py)
}

/// Analyze HTA convergence for a trajectory.
///
/// Returns
/// -------
/// dict
///     {"times": [...], "hta_magnitudes": [...], "convergence_rate": float|None, "dynamics_type": str}
#[pyfunction]
#[pyo3(signature = (map_name, initial_condition, observable, omega, n_iter, params=None))]
fn hta_convergence<'py>(
    py: Python<'py>,
    map_name: &str,
    initial_condition: PyReadonlyArray1<f64>,
    observable: &str,
    omega: f64,
    n_iter: usize,
    params: Option<&Bound<'py, pyo3::types::PyDict>>,
) -> PyResult<PyObject> {
    let ic = initial_condition.as_array().to_vec();
    let obs = parse_observable(observable)?;
    let map = make_map(py, map_name, params)?;

    let result = kdmd::hta_convergence(&ic, map.as_ref(), &obs, omega, n_iter, None)
        .map_err(dmd_err_to_py)?;

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("times", result.times)?;
    dict.set_item("hta_magnitudes", result.hta_magnitudes)?;
    dict.set_item("convergence_rate", result.convergence_rate)?;
    dict.set_item("dynamics_type", result.dynamics_type.to_string())?;
    Ok(dict.into_any().unbind())
}

// ============================================================================
// Wavelet filtering
// ============================================================================

fn parse_kernel(name: &str) -> PyResult<kdmd::WaveletKernel> {
    match name {
        "gabor" => Ok(kdmd::WaveletKernel::Gabor),
        "laplace" => Ok(kdmd::WaveletKernel::Laplace),
        "shannon" => Ok(kdmd::WaveletKernel::Shannon),
        "bspline" => Ok(kdmd::WaveletKernel::BSpline),
        _ => Err(PyValueError::new_err(format!(
            "unknown kernel: '{name}'. Use 'gabor', 'laplace', 'shannon', or 'bspline'"
        ))),
    }
}

fn parse_boundary(name: &str) -> PyResult<kdmd::Boundary> {
    match name {
        "valid" => Ok(kdmd::Boundary::Valid),
        "zero_pad" => Ok(kdmd::Boundary::ZeroPad),
        _ => Err(PyValueError::new_err(format!(
            "unknown boundary: '{name}'. Use 'valid' or 'zero_pad'"
        ))),
    }
}

fn parse_method(name: &str) -> PyResult<kdmd::ConvMethod> {
    match name {
        "auto" => Ok(kdmd::ConvMethod::Auto),
        "direct" => Ok(kdmd::ConvMethod::Direct),
        "fft" => Ok(kdmd::ConvMethod::Fft),
        _ => Err(PyValueError::new_err(format!(
            "unknown method: '{name}'. Use 'auto', 'direct', or 'fft'"
        ))),
    }
}

fn method_name(method: kdmd::ConvMethod) -> &'static str {
    match method {
        kdmd::ConvMethod::Auto => "auto",
        kdmd::ConvMethod::Direct => "direct",
        kdmd::ConvMethod::Fft => "fft",
    }
}

#[allow(clippy::too_many_arguments)]
fn wavelet_config(
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Option<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: usize,
    unit_gain: bool,
) -> PyResult<kdmd::WaveletConfig> {
    Ok(kdmd::WaveletConfig {
        kernel: parse_kernel(kernel)?,
        bandwidth,
        dt,
        half_window,
        center,
        boundary: parse_boundary(boundary)?,
        method: parse_method(method)?,
        stride,
        unit_discrete_gain: unit_gain,
    })
}

/// A 2D float array, or a 1D one taken as a single row.
fn rows_from_any(y: &Bound<'_, PyAny>, name: &str) -> PyResult<faer::Mat<f64>> {
    if let Ok(arr) = y.extract::<PyReadonlyArray2<f64>>() {
        return Ok(mat_to_faer(&arr.as_array().to_owned()));
    }
    if let Ok(arr) = y.extract::<PyReadonlyArray1<f64>>() {
        let values = arr.as_array();
        let mut m = faer::Mat::<f64>::zeros(1, values.len());
        for (j, &v) in values.iter().enumerate() {
            m[(0, j)] = v;
        }
        return Ok(m);
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be a 1D or 2D numpy array of float64"
    )))
}

/// Rows of complex values as a complex128 array (n_rows x n_cols).
fn complex_array2(rows: &[Vec<kdmd::C64>], n_cols: usize) -> Array2<Complex64> {
    Array2::from_shape_fn((rows.len(), n_cols), |(i, j)| {
        Complex64::new(rows[i][j].re, rows[i][j].im)
    })
}

/// Input sample index and time of each output column.
fn time_axis(
    n_out: usize,
    first_index: usize,
    stride: usize,
    dt: f64,
) -> (Array1<i64>, Array1<f64>) {
    let index: Vec<i64> = (0..n_out)
        .map(|c| (first_index + c * stride) as i64)
        .collect();
    let times: Vec<f64> = index.iter().map(|&k| k as f64 * dt).collect();
    (Array1::from(index), Array1::from(times))
}

/// Sampled wavelet kernel for one centre frequency.
///
/// Parameters
/// ----------
/// freq : float
///     Centre frequency in cycles per time unit.
/// bandwidth : float
///     Filter width in cycles per time unit.
/// kernel : str
///     "gabor" (default), "laplace", "shannon" or "bspline".
/// dt : float
///     Time between samples.
/// half_window : float, optional
///     Kernel half-window in time units. Default: chosen from the kernel.
/// unit_gain : bool
///     Rescale the sampled kernel to exactly unit gain at its centre.
///
/// Returns
/// -------
/// numpy.ndarray
///     complex128 array of the 2M+1 taps `dt * psi(l * dt)`, l = -M..M, so
///     that the coefficient at sample n is `sum(taps * y[n-M : n+M+1])`.
#[pyfunction]
#[pyo3(signature = (freq, bandwidth, *, kernel="gabor", dt=1.0, half_window=None, unit_gain=false))]
fn wavelet_kernel<'py>(
    py: Python<'py>,
    freq: f64,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Option<f64>,
    unit_gain: bool,
) -> PyResult<Bound<'py, PyArray1<Complex64>>> {
    let config = wavelet_config(
        bandwidth,
        kernel,
        dt,
        half_window,
        true,
        "valid",
        "auto",
        1,
        unit_gain,
    )?;
    let taps = kdmd::wavelet_kernel(freq, &config).map_err(dmd_err_to_py)?;
    let taps: Vec<Complex64> = taps.iter().map(|c| Complex64::new(c.re, c.im)).collect();
    Ok(Array1::from(taps).into_pyarray(py))
}

/// Filter every row of `y` onto a band around one frequency.
///
/// Each output row is a Koopman pseudo-eigenfunction evaluated along the
/// trajectory: it rotates approximately as exp(2j*pi*freq*t), and its
/// magnitude rises and falls as the selected oscillation appears and fades.
/// A row `A*cos(2*pi*freq*t + p)` gives `(A/2)*exp(1j*(2*pi*freq*t + p))`.
///
/// Parameters
/// ----------
/// y : numpy.ndarray
///     Data (n_obs x n_time), uniformly sampled; a 1D array is one row.
/// freq : float
///     Centre frequency in cycles per time unit.
/// bandwidth : float
///     Filter width in cycles per time unit: the standard deviation of the
///     Gaussian for "gabor", the half-width at half-maximum for "laplace" and
///     "bspline", the half-width for "shannon".
/// kernel : str
///     "gabor" (default), "laplace", "shannon" or "bspline".
/// dt : float
///     Time between samples.
/// half_window : float, optional
///     Kernel half-window in time units. Default: chosen from the kernel.
/// center : bool
///     Subtract each row's mean before filtering.
/// boundary : str
///     "valid" (default): output only where the whole kernel window lies
///     inside the record. "zero_pad": output for every sample, treating
///     missing samples as zero.
/// method : str
///     "auto" (default), "direct" or "fft". Both give the same values.
/// stride : int
///     Keep every `stride`-th output sample.
/// unit_gain : bool
///     Rescale the sampled kernel to exactly unit gain at its centre.
///
/// Returns
/// -------
/// dict
///     "coefficients" (complex128, n_obs x n_out), "sample_index" and "times"
///     (the input sample and time of each output column), "freq",
///     "bandwidth", "kernel", "dt", "half_window_samples", "valid_columns"
///     (half-open range of columns with a complete window),
///     "effective_width", "means", "method".
#[pyfunction]
#[pyo3(signature = (y, freq, bandwidth, *, kernel="gabor", dt=1.0, half_window=None, center=true, boundary="valid", method="auto", stride=1, unit_gain=false))]
#[allow(clippy::too_many_arguments)]
fn wavelet_filter<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    freq: f64,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Option<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: usize,
    unit_gain: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mat = rows_from_any(y, "y")?;
    let config = wavelet_config(
        bandwidth,
        kernel,
        dt,
        half_window,
        center,
        boundary,
        method,
        stride,
        unit_gain,
    )?;
    let result = py
        .allow_threads(|| kdmd::wavelet_filter(&mat, freq, &config))
        .map_err(dmd_err_to_py)?;

    let (index, times) = time_axis(result.n_out, result.first_index, result.stride, result.dt);
    let dict = PyDict::new(py);
    dict.set_item(
        "coefficients",
        complex_array2(&result.coefficients, result.n_out).into_pyarray(py),
    )?;
    dict.set_item("sample_index", index.into_pyarray(py))?;
    dict.set_item("times", times.into_pyarray(py))?;
    dict.set_item("freq", result.freq)?;
    dict.set_item("bandwidth", result.bandwidth)?;
    dict.set_item("kernel", result.kernel.name())?;
    dict.set_item("dt", result.dt)?;
    dict.set_item("half_window_samples", result.half_window_samples)?;
    dict.set_item("valid_columns", result.valid_columns)?;
    dict.set_item("effective_width", result.effective_width)?;
    dict.set_item("means", Array1::from(result.means).into_pyarray(py))?;
    dict.set_item("method", method_name(result.method))?;
    Ok(dict)
}

/// Filter one signal onto bands around each of several frequencies.
///
/// A time-frequency picture of where each frequency is expressed. All bands
/// share one bandwidth.
///
/// Parameters
/// ----------
/// signal : numpy.ndarray
///     1D array, uniformly sampled.
/// freqs : array-like
///     Centre frequencies in cycles per time unit.
/// bandwidth : float
///     Filter width in cycles per time unit (see `wavelet_filter`).
/// kernel, dt, half_window, center, boundary, method, stride, unit_gain
///     As for `wavelet_filter`.
///
/// Returns
/// -------
/// dict
///     "coefficients" (complex128, n_freq x n_out), "freqs", "sample_index",
///     "times", "bandwidth", "kernel", "dt", "half_window_samples",
///     "valid_columns", "effective_width", "mean", "method".
#[pyfunction]
#[pyo3(signature = (signal, freqs, bandwidth, *, kernel="gabor", dt=1.0, half_window=None, center=true, boundary="valid", method="auto", stride=1, unit_gain=false))]
#[allow(clippy::too_many_arguments)]
fn wavelet_scalogram<'py>(
    py: Python<'py>,
    signal: PyReadonlyArray1<f64>,
    freqs: Vec<f64>,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Option<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: usize,
    unit_gain: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let x = signal.as_array().to_vec();
    let config = wavelet_config(
        bandwidth,
        kernel,
        dt,
        half_window,
        center,
        boundary,
        method,
        stride,
        unit_gain,
    )?;
    let result = py
        .allow_threads(|| kdmd::wavelet_scalogram(&x, &freqs, &config))
        .map_err(dmd_err_to_py)?;

    let (index, times) = time_axis(result.n_out, result.first_index, result.stride, result.dt);
    let dict = PyDict::new(py);
    dict.set_item(
        "coefficients",
        complex_array2(&result.coefficients, result.n_out).into_pyarray(py),
    )?;
    dict.set_item("freqs", Array1::from(result.freqs).into_pyarray(py))?;
    dict.set_item("sample_index", index.into_pyarray(py))?;
    dict.set_item("times", times.into_pyarray(py))?;
    dict.set_item("bandwidth", result.bandwidth)?;
    dict.set_item("kernel", result.kernel.name())?;
    dict.set_item("dt", result.dt)?;
    dict.set_item("half_window_samples", result.half_window_samples)?;
    dict.set_item("valid_columns", result.valid_columns)?;
    dict.set_item("effective_width", result.effective_width)?;
    dict.set_item("mean", result.mean)?;
    dict.set_item("method", method_name(result.method))?;
    Ok(dict)
}

/// Split data into frequency bands that sum back to it, and sum some of them.
///
/// The bands are `n_bands` filters with centres evenly spaced from zero to
/// the Nyquist frequency, both included. Together they return the data
/// exactly, at any kernel length; a subset returns the part of the data in
/// those bands. Band 0 is centred at zero frequency and carries the mean.
///
/// Parameters
/// ----------
/// y : numpy.ndarray
///     Data (n_obs x n_time), uniformly sampled; a 1D array is one row.
/// n_bands : int
///     Number of bands, at least 2.
/// bands : list of int, optional
///     Indices (from 0) of the bands to sum. Default: all.
/// kernel : str
///     "bspline" (default) or "shannon"; other kernels do not sum to one.
/// dt : float
///     Time between samples.
/// half_window : float, optional
///     Kernel half-window in time units. Default: chosen from the kernel.
/// center : bool
///     Remove each row's mean before filtering; it is added back when band 0
///     is among those chosen.
/// boundary, method, stride
///     As for `wavelet_filter`.
///
/// Returns
/// -------
/// dict
///     "data" (n_obs x n_out), "bands" (those summed), "freqs" (centre of
///     every band), "bandwidth", "sample_index", "times", "kernel", "dt",
///     "half_window_samples", "valid_columns".
#[pyfunction]
#[pyo3(signature = (y, n_bands, *, bands=None, kernel="bspline", dt=1.0, half_window=None, center=true, boundary="valid", method="auto", stride=1))]
#[allow(clippy::too_many_arguments)]
fn wavelet_reconstruct<'py>(
    py: Python<'py>,
    y: &Bound<'py, PyAny>,
    n_bands: usize,
    bands: Option<Vec<usize>>,
    kernel: &str,
    dt: f64,
    half_window: Option<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mat = rows_from_any(y, "y")?;
    let mut bank =
        kdmd::wavelet_filter_bank(n_bands, parse_kernel(kernel)?, dt).map_err(dmd_err_to_py)?;
    bank.config.half_window = half_window;
    bank.config.center = center;
    bank.config.boundary = parse_boundary(boundary)?;
    bank.config.method = parse_method(method)?;
    bank.config.stride = stride;
    let result = py
        .allow_threads(|| kdmd::wavelet_reconstruct(&mat, &bank, bands.as_deref()))
        .map_err(dmd_err_to_py)?;

    let n_out = result.data.ncols();
    let (index, times) = time_axis(n_out, result.first_index, result.stride, dt);
    let dict = PyDict::new(py);
    dict.set_item("data", faer_to_array2(&result.data).into_pyarray(py))?;
    dict.set_item("bands", result.bands)?;
    dict.set_item("freqs", Array1::from(bank.freqs).into_pyarray(py))?;
    dict.set_item("bandwidth", bank.config.bandwidth)?;
    dict.set_item("sample_index", index.into_pyarray(py))?;
    dict.set_item("times", times.into_pyarray(py))?;
    dict.set_item("kernel", bank.config.kernel.name())?;
    dict.set_item("dt", dt)?;
    dict.set_item("half_window_samples", result.half_window_samples)?;
    dict.set_item("valid_columns", result.valid_columns)?;
    Ok(dict)
}

// ============================================================================
// Koopman Wavelet Modes
// ============================================================================

/// Koopman Wavelet Modes: the spatial pattern of each frequency band.
///
/// For each band, a scalar pseudo-eigenfunction carries the band's amplitude
/// and phase in time, and a mode holds one complex coefficient per
/// observable: its amplitude and phase relative to the others. The
/// counterpart, for chaotic and broadband data, of a Koopman mode.
///
/// Compute by calling `KWM(y, freqs, bandwidth, ...)` where y is a 2D numpy
/// array with shape (n_obs, n_time).
#[pyclass]
#[derive(Clone)]
struct KWM {
    result: kdmd::KwmResult,
}

#[pymethods]
impl KWM {
    /// Compute Koopman Wavelet Modes.
    ///
    /// Parameters
    /// ----------
    /// y : numpy.ndarray
    ///     Data (n_obs x n_time), uniformly sampled.
    /// freqs : array-like
    ///     Centre frequency of each band in cycles per time unit, zero or
    ///     positive.
    /// bandwidth : float
    ///     Filter width in cycles per time unit (see `wavelet_filter`).
    /// kernel : str
    ///     "gabor" (default), "laplace", "shannon" or "bspline".
    /// dt : float
    ///     Time between samples.
    /// half_window : float, optional
    ///     Kernel half-window in time units. Default: chosen from the kernel.
    /// center : bool
    ///     Subtract each row's mean first.
    /// method : str
    ///     "auto" (default), "direct" or "fft".
    /// stride : int
    ///     Keep every `stride`-th sample of the pseudo-eigenfunctions and of
    ///     reconstructions. Time averages always use every sample.
    /// unit_gain : bool
    ///     Rescale the sampled kernel to exactly unit gain at its centre.
    /// reference : None, "dominant", int, or array-like of float
    ///     The scalar observable whose filtered version is each band's
    ///     pseudo-eigenfunction. Default ("dominant"): the combination of
    ///     rows that carries most of the band's energy. An int: that row. An
    ///     array of n_obs weights: that weighted sum of rows.
    /// dual : bool
    ///     Also compute dual coefficients, whose sum over all bands is the
    ///     least-squares fit of the data. Use when bands overlap.
    #[new]
    #[pyo3(signature = (y, freqs, bandwidth, *, kernel="gabor", dt=1.0, half_window=None, center=true, method="auto", stride=1, unit_gain=false, reference=None, dual=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        y: PyReadonlyArray2<f64>,
        freqs: Vec<f64>,
        bandwidth: f64,
        kernel: &str,
        dt: f64,
        half_window: Option<f64>,
        center: bool,
        method: &str,
        stride: usize,
        unit_gain: bool,
        reference: Option<&Bound<'_, PyAny>>,
        dual: bool,
    ) -> PyResult<Self> {
        let mat = mat_to_faer(&y.as_array().to_owned());
        let wavelet = wavelet_config(
            bandwidth,
            kernel,
            dt,
            half_window,
            center,
            "valid",
            method,
            stride,
            unit_gain,
        )?;
        let reference = match reference {
            None => kdmd::KwmReference::Dominant,
            Some(value) => {
                if let Ok(name) = value.extract::<String>() {
                    if name != "dominant" {
                        return Err(PyValueError::new_err(format!(
                            "unknown reference: '{name}'. Use 'dominant', a row index, or an array of weights"
                        )));
                    }
                    kdmd::KwmReference::Dominant
                } else if let Ok(row) = value.extract::<usize>() {
                    kdmd::KwmReference::Row(row)
                } else if let Ok(weights) = value.extract::<Vec<f64>>() {
                    kdmd::KwmReference::Weights(weights)
                } else {
                    return Err(PyTypeError::new_err(
                        "reference must be 'dominant', a row index, or an array of weights",
                    ));
                }
            }
        };
        let config = kdmd::KwmConfig {
            wavelet,
            reference,
            dual,
        };
        let result = py
            .allow_threads(|| kdmd::kwm(&mat, &freqs, &config))
            .map_err(dmd_err_to_py)?;
        Ok(KWM { result })
    }

    /// Modes (complex128, n_obs x n_bands): column k is the pattern of band k.
    #[getter]
    fn modes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<Complex64>> {
        complex_array2(&self.result.modes, self.result.n_bands()).into_pyarray(py)
    }

    /// Dual coefficients (complex128, n_obs x n_bands), or None without
    /// `dual=True`.
    #[getter]
    fn dual_modes<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<Complex64>>> {
        self.result
            .dual_modes
            .as_ref()
            .map(|modes| complex_array2(modes, self.result.n_bands()).into_pyarray(py))
    }

    /// Pseudo-eigenfunctions (complex128, n_bands x n_out), each with unit
    /// mean square; zero for an empty band.
    #[getter]
    fn pseudo_eigenfunctions<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<Complex64>> {
        complex_array2(&self.result.pseudo_eigenfunctions, self.result.n_out).into_pyarray(py)
    }

    /// Root-mean-square size of each pseudo-eigenfunction before it was
    /// normalized.
    #[getter]
    fn amplitudes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.amplitudes.clone()).into_pyarray(py)
    }

    /// Share of the data's variance in each band.
    #[getter]
    fn band_energy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.band_energy.clone()).into_pyarray(py)
    }

    /// Share of each band's filtered energy that its one pattern captures.
    #[getter]
    fn rank_one_fraction<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.rank_one_fraction.clone()).into_pyarray(py)
    }

    /// Centre frequency of each band (cycles per time unit).
    #[getter]
    fn freqs<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.freqs.clone()).into_pyarray(py)
    }

    #[getter]
    fn bandwidth(&self) -> f64 {
        self.result.bandwidth
    }

    #[getter]
    fn kernel(&self) -> &'static str {
        self.result.kernel.name()
    }

    #[getter]
    fn dt(&self) -> f64 {
        self.result.dt
    }

    /// Input sample index of each output column.
    #[getter]
    fn sample_index<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let r = &self.result;
        time_axis(r.n_out, r.first_index, r.stride, r.dt)
            .0
            .into_pyarray(py)
    }

    /// Time of each output column, from the first input sample.
    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let r = &self.result;
        time_axis(r.n_out, r.first_index, r.stride, r.dt)
            .1
            .into_pyarray(py)
    }

    /// Row means removed before filtering.
    #[getter]
    fn means<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.result.means.clone()).into_pyarray(py)
    }

    #[getter]
    fn half_window_samples(&self) -> usize {
        self.result.half_window_samples
    }

    /// Nominal effective spectral width (cycles per time unit).
    #[getter]
    fn effective_width(&self) -> f64 {
        self.result.effective_width
    }

    #[getter]
    fn n_obs(&self) -> usize {
        self.result.n_obs
    }

    #[getter]
    fn n_out(&self) -> usize {
        self.result.n_out
    }

    #[getter]
    fn n_bands(&self) -> usize {
        self.result.n_bands()
    }

    /// Rebuild the centred data from the modes.
    ///
    /// Parameters
    /// ----------
    /// bands : list of int, optional
    ///     Indices (from 0) of the bands to include. Default: all.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     (n_obs x n_out), on the columns given by `sample_index`. Add
    ///     `means[:, None]` to compare with the data as given.
    #[pyo3(signature = (bands=None))]
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        bands: Option<Vec<usize>>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let recon = kdmd::kwm_reconstruct(&self.result, bands.as_deref()).map_err(dmd_err_to_py)?;
        Ok(faer_to_array2(&recon).into_pyarray(py))
    }

    /// Measured relative error of the eigenfunction relation for one band
    /// after `lag` output columns: zero for an exact eigenfunction, of order
    /// one once coherence is lost. None if it cannot be measured.
    #[pyo3(signature = (band, lag=1))]
    fn evolution_error(&self, band: usize, lag: usize) -> Option<f64> {
        self.result.evolution_error(band, lag)
    }

    /// Nominal time over which a pseudo-eigenfunction evolves as a pure
    /// oscillation to within relative error `delta`.
    fn coherence_time(&self, delta: f64) -> f64 {
        self.result.coherence_time(delta)
    }

    fn __repr__(&self) -> String {
        format!(
            "KWM(n_bands={}, n_obs={}, n_out={}, kernel='{}', bandwidth={})",
            self.result.n_bands(),
            self.result.n_obs,
            self.result.n_out,
            self.result.kernel.name(),
            self.result.bandwidth
        )
    }
}

// ============================================================================
// Initial condition-frequency analysis
// ============================================================================

fn parse_direction(name: &str) -> PyResult<kdmd::CrossingDirection> {
    match name {
        "increasing" => Ok(kdmd::CrossingDirection::Increasing),
        "decreasing" => Ok(kdmd::CrossingDirection::Decreasing),
        "either" => Ok(kdmd::CrossingDirection::Either),
        _ => Err(PyValueError::new_err(format!(
            "unknown direction: '{name}'. Use 'increasing', 'decreasing', or 'either'"
        ))),
    }
}

/// Wavelet coefficients where a trajectory crosses a section.
///
/// The observable `signal` is filtered along the trajectory at each of
/// `freqs`, and the coefficients are interpolated to the instants at which
/// the trajectory passes through the plane `states[coordinate] == level`. The
/// result says, for each initial condition on the section, how strongly each
/// frequency is expressed there.
///
/// Parameters
/// ----------
/// states : numpy.ndarray
///     Trajectory (n_dim x n_time), uniformly sampled.
/// signal : numpy.ndarray
///     Observable along the same trajectory (1D, length n_time).
/// coordinate : int
///     Row of `states` (from 0) that defines the plane.
/// level : float
///     Value of that coordinate on the plane.
/// freqs : array-like
///     Centre frequencies in cycles per time unit.
/// bandwidth : float
///     Filter width in cycles per time unit (see `wavelet_filter`).
/// direction : str
///     Which crossings to keep: "either" (default), or only those at which
///     the coordinate is "increasing" or "decreasing". A Poincare section
///     takes one direction.
/// kernel, dt, half_window, center, method, unit_gain
///     As for `wavelet_filter`.
///
/// Returns
/// -------
/// dict
///     "coefficients" (complex128, n_freq x n_points), "states" (n_dim x
///     n_points, the crossing states in order of time), "times" (of each
///     crossing), "freqs", "bandwidth", "kernel", "dt",
///     "half_window_samples", "effective_width", "mean".
#[pyfunction]
#[pyo3(signature = (states, signal, coordinate, level, freqs, bandwidth, *, direction="either", kernel="gabor", dt=1.0, half_window=None, center=true, method="auto", unit_gain=false))]
#[allow(clippy::too_many_arguments)]
fn iconfa_section<'py>(
    py: Python<'py>,
    states: PyReadonlyArray2<f64>,
    signal: PyReadonlyArray1<f64>,
    coordinate: usize,
    level: f64,
    freqs: Vec<f64>,
    bandwidth: f64,
    direction: &str,
    kernel: &str,
    dt: f64,
    half_window: Option<f64>,
    center: bool,
    method: &str,
    unit_gain: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mat = mat_to_faer(&states.as_array().to_owned());
    let x = signal.as_array().to_vec();
    let section = kdmd::Section {
        coordinate,
        level,
        direction: parse_direction(direction)?,
    };
    let config = wavelet_config(
        bandwidth,
        kernel,
        dt,
        half_window,
        center,
        "valid",
        method,
        1,
        unit_gain,
    )?;
    let result = py
        .allow_threads(|| kdmd::iconfa_section(&mat, &x, &section, &freqs, &config))
        .map_err(dmd_err_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item(
        "coefficients",
        complex_array2(&result.coefficients, result.n_points).into_pyarray(py),
    )?;
    dict.set_item("states", faer_to_array2(&result.states).into_pyarray(py))?;
    dict.set_item(
        "times",
        Array1::from(result.times.unwrap_or_default()).into_pyarray(py),
    )?;
    dict.set_item("freqs", Array1::from(result.freqs).into_pyarray(py))?;
    dict.set_item("bandwidth", result.bandwidth)?;
    dict.set_item("kernel", result.kernel.name())?;
    dict.set_item("dt", result.dt)?;
    dict.set_item("half_window_samples", result.half_window_samples)?;
    dict.set_item("effective_width", result.effective_width)?;
    dict.set_item("mean", result.means.first().copied().unwrap_or(0.0))?;
    Ok(dict)
}

/// Wavelet coefficients at chosen initial conditions of a built-in map.
///
/// From each initial condition the map is iterated forward and backward by
/// the kernel half-window, and the kernel is applied to the observable along
/// that orbit with the initial condition at its centre.
///
/// The map must have an inverse that can be followed stably: the
/// area-preserving maps ("standard", "froeschle", "extended_standard"). A
/// dissipative system ("henon", "lorenz") expands backward in time and leaves
/// its attractor after a short backward orbit; for those filter a forward
/// trajectory with `wavelet_scalogram` or `iconfa_section`. "logistic" has no
/// inverse.
///
/// Parameters
/// ----------
/// map_name : str
///     Map name (see `generate_trajectory`).
/// initial_conditions : numpy.ndarray
///     One state per column (n_dim x n_points); a 1D array is one state.
/// observable : str
///     Observable name (see `harmonic_time_average`).
/// freqs : array-like
///     Centre frequencies in cycles per time unit.
/// bandwidth : float
///     Filter width in cycles per time unit (see `wavelet_filter`).
/// params : dict, optional
///     Map parameters.
/// kernel, half_window, unit_gain
///     As for `wavelet_filter`.
/// dt : float, optional
///     Time one step of the map advances. Default: 1 for a discrete map
///     (frequencies in cycles per iteration), the sampling interval for
///     "lorenz".
/// center : bool
///     Remove the mean of the observable over each orbit window.
///
/// Returns
/// -------
/// dict
///     "coefficients" (complex128, n_freq x n_points), "states" (the initial
///     conditions), "freqs", "bandwidth", "kernel", "dt",
///     "half_window_samples", "effective_width", "means".
#[pyfunction]
#[pyo3(signature = (map_name, initial_conditions, observable, freqs, bandwidth, *, params=None, kernel="gabor", dt=None, half_window=None, center=true, unit_gain=false))]
#[allow(clippy::too_many_arguments)]
fn iconfa_map<'py>(
    py: Python<'py>,
    map_name: &str,
    initial_conditions: &Bound<'py, PyAny>,
    observable: &str,
    freqs: Vec<f64>,
    bandwidth: f64,
    params: Option<&Bound<'py, PyDict>>,
    kernel: &str,
    dt: Option<f64>,
    half_window: Option<f64>,
    center: bool,
    unit_gain: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let obs = parse_observable(observable)?;
    let map = make_map(py, map_name, params)?;
    // A 1D array is one state: a column, where `rows_from_any` gives a row.
    let initial = if let Ok(arr) = initial_conditions.extract::<PyReadonlyArray1<f64>>() {
        let values = arr.as_array();
        let mut m = faer::Mat::<f64>::zeros(values.len(), 1);
        for (i, &v) in values.iter().enumerate() {
            m[(i, 0)] = v;
        }
        m
    } else {
        rows_from_any(initial_conditions, "initial_conditions")?
    };
    let dt = match dt {
        Some(dt) => dt,
        None => map_time_step(map_name, params)?,
    };
    let config = wavelet_config(
        bandwidth,
        kernel,
        dt,
        half_window,
        center,
        "valid",
        "auto",
        1,
        unit_gain,
    )?;
    let result = py
        .allow_threads(|| kdmd::iconfa_map(map.as_ref(), &initial, &obs, &freqs, &config))
        .map_err(dmd_err_to_py)?;

    let dict = PyDict::new(py);
    dict.set_item(
        "coefficients",
        complex_array2(&result.coefficients, result.n_points).into_pyarray(py),
    )?;
    dict.set_item("states", faer_to_array2(&result.states).into_pyarray(py))?;
    dict.set_item("freqs", Array1::from(result.freqs).into_pyarray(py))?;
    dict.set_item("bandwidth", result.bandwidth)?;
    dict.set_item("kernel", result.kernel.name())?;
    dict.set_item("dt", result.dt)?;
    dict.set_item("half_window_samples", result.half_window_samples)?;
    dict.set_item("effective_width", result.effective_width)?;
    dict.set_item("means", Array1::from(result.means).into_pyarray(py))?;
    Ok(dict)
}

/// Wavelet coefficients of one frequency over a 2D grid of initial conditions.
///
/// The finite-bandwidth counterpart of `mesochronic_compute`: it responds to
/// a band around `freq`, from an orbit only as long as the kernel, and so
/// also picks up orbits whose frequency is near `freq` without matching it.
/// See `iconfa_map` for which maps it suits.
///
/// For an orbit on which the observable is `A*cos(2*pi*freq*k + p)` the
/// coefficient is `(A/2)*exp(1j*p)`; a harmonic time average gives the
/// complex conjugate.
///
/// Parameters
/// ----------
/// map_name : str
///     Map name, of a map with two or more coordinates.
/// x_range, y_range : tuple
///     (min, max) of the grid, end points included.
/// resolution : int
///     Grid points per dimension.
/// observable : str
///     Observable name.
/// freq : float
///     Centre frequency in cycles per time unit.
/// bandwidth : float
///     Filter width in cycles per time unit (see `wavelet_filter`).
/// params, kernel, dt, half_window, center, unit_gain
///     As for `iconfa_map`.
///
/// Returns
/// -------
/// tuple
///     (magnitude, phase, x_coords, y_coords); `magnitude[i, j]` belongs to
///     the initial condition `(x_coords[i], y_coords[j])`.
#[pyfunction]
#[pyo3(signature = (map_name, x_range, y_range, resolution, observable, freq, bandwidth, *, params=None, kernel="gabor", dt=None, half_window=None, center=true, unit_gain=false))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn iconfa_grid<'py>(
    py: Python<'py>,
    map_name: &str,
    x_range: (f64, f64),
    y_range: (f64, f64),
    resolution: usize,
    observable: &str,
    freq: f64,
    bandwidth: f64,
    params: Option<&Bound<'py, PyDict>>,
    kernel: &str,
    dt: Option<f64>,
    half_window: Option<f64>,
    center: bool,
    unit_gain: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
)> {
    let obs = parse_observable(observable)?;
    let map = make_map(py, map_name, params)?;
    let dt = match dt {
        Some(dt) => dt,
        None => map_time_step(map_name, params)?,
    };
    let config = wavelet_config(
        bandwidth,
        kernel,
        dt,
        half_window,
        center,
        "valid",
        "auto",
        1,
        unit_gain,
    )?;
    let result = py
        .allow_threads(|| {
            kdmd::iconfa_grid(
                map.as_ref(),
                x_range,
                y_range,
                resolution,
                &obs,
                freq,
                &config,
            )
        })
        .map_err(dmd_err_to_py)?;

    let magnitude =
        Array2::from_shape_fn((resolution, resolution), |(i, j)| result.magnitude[i][j]);
    let phase = Array2::from_shape_fn((resolution, resolution), |(i, j)| result.phase[i][j]);
    Ok((
        magnitude.into_pyarray(py),
        phase.into_pyarray(py),
        Array1::from(result.x_coords).into_pyarray(py),
        Array1::from(result.y_coords).into_pyarray(py),
    ))
}

// ============================================================================
// Helper functions
// ============================================================================

fn parse_observable(name: &str) -> PyResult<kdmd::Observable> {
    match name {
        "identity" => Ok(kdmd::Observable::Identity),
        "sin_pi" => Ok(kdmd::Observable::SinPi),
        "cos_pi" => Ok(kdmd::Observable::CosPi),
        "sin_pi_xy" => Ok(kdmd::Observable::SinPiXY),
        "cos_pi_xy" => Ok(kdmd::Observable::CosPiXY),
        "sin_2pi" => Ok(kdmd::Observable::Sin2Pi),
        "cos_2pi" => Ok(kdmd::Observable::Cos2Pi),
        "trig_product" => Ok(kdmd::Observable::TrigProduct),
        _ => Err(PyValueError::new_err(format!(
            "unknown observable: '{name}'. Use 'identity', 'sin_pi', 'cos_pi', 'sin_pi_xy', 'cos_pi_xy', 'sin_2pi', 'cos_2pi', 'trig_product'"
        ))),
    }
}

fn make_map<'py>(
    _py: Python<'py>,
    map_name: &str,
    params: Option<&Bound<'py, pyo3::types::PyDict>>,
) -> PyResult<Box<dyn kdmd::MapFn>> {
    let get_f64 = |key: &str, default: f64| -> PyResult<f64> {
        match params {
            Some(d) => match d.get_item(key)? {
                Some(v) => v.extract::<f64>(),
                None => Ok(default),
            },
            None => Ok(default),
        }
    };

    match map_name {
        "standard" => {
            let eps = get_f64("epsilon", 0.12)?;
            Ok(Box::new(kdmd::StandardMap { epsilon: eps }))
        }
        "froeschle" => {
            let e1 = get_f64("epsilon1", 0.02)?;
            let e2 = get_f64("epsilon2", 0.02)?;
            let eta = get_f64("eta", 0.01)?;
            Ok(Box::new(kdmd::FroeschleMap {
                epsilon1: e1,
                epsilon2: e2,
                eta,
            }))
        }
        "extended_standard" => {
            let eps = get_f64("epsilon", 0.01)?;
            let delta = get_f64("delta", 0.001)?;
            Ok(Box::new(kdmd::ExtendedStandardMap {
                epsilon: eps,
                delta,
            }))
        }
        "henon" => {
            let a = get_f64("a", 1.4)?;
            let b = get_f64("b", 0.3)?;
            Ok(Box::new(kdmd::HenonMap { a, b }))
        }
        "logistic" => {
            let r = get_f64("r", 3.9)?;
            Ok(Box::new(kdmd::LogisticMap { r }))
        }
        "lorenz" => {
            let substeps = get_f64("substeps", 10.0)?;
            if !(substeps.is_finite() && substeps >= 1.0) {
                return Err(PyValueError::new_err(format!(
                    "substeps must be at least 1, got {substeps}"
                )));
            }
            Ok(Box::new(kdmd::LorenzFlow {
                sigma: get_f64("sigma", 10.0)?,
                rho: get_f64("rho", 28.0)?,
                beta: get_f64("beta", 8.0 / 3.0)?,
                dt: get_f64("dt", 0.01)?,
                substeps: substeps as usize,
            }))
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown map: '{map_name}'. Use 'standard', 'froeschle', 'extended_standard', 'henon', 'logistic', or 'lorenz'"
        ))),
    }
}

/// Time advanced by one step of a built-in map: the sampling interval for a
/// flow, one for a discrete map.
fn map_time_step(map_name: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<f64> {
    if map_name != "lorenz" {
        return Ok(1.0);
    }
    match params {
        Some(d) => match d.get_item("dt")? {
            Some(v) => v.extract::<f64>(),
            None => Ok(0.01),
        },
        None => Ok(0.01),
    }
}

// ============================================================================
// Module definition
// ============================================================================

/// Koopman DMD - Dynamic Mode Decomposition with Koopman operator theory.
///
/// Classes
/// -------
/// DMD : Standard DMD decomposition
/// DMDc : DMD with control (forced linear systems)
/// HankelDMD : Hankel (time-delay embedding) DMD
/// GLA : Generalized Laplace Analysis
/// KWM : Koopman Wavelet Modes
///
/// Functions
/// ---------
/// generate_trajectory : Generate map and flow trajectories
/// harmonic_time_average : Compute HTA
/// mesochronic_compute : Mesochronic Harmonic Plot grid computation
/// classify_phase_space : Classify by HTA magnitude
/// hta_convergence : HTA convergence analysis
/// wavelet_filter : Filter data onto a band around one frequency
/// wavelet_scalogram : Filter one signal at many frequencies
/// wavelet_kernel : Sampled wavelet kernel
/// wavelet_reconstruct : Split data into bands and sum some of them
/// iconfa_section : Wavelet coefficients on a section of a trajectory
/// iconfa_map : Wavelet coefficients at chosen initial conditions
/// iconfa_grid : Wavelet coefficients over a grid of initial conditions
#[pymodule]
fn koopman_dmd(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DMD>()?;
    m.add_class::<DMDc>()?;
    m.add_class::<HankelDMD>()?;
    m.add_class::<GLA>()?;
    m.add_function(wrap_pyfunction!(generate_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(harmonic_time_average, m)?)?;
    m.add_function(wrap_pyfunction!(mesochronic_compute, m)?)?;
    m.add_function(wrap_pyfunction!(classify_phase_space, m)?)?;
    m.add_function(wrap_pyfunction!(hta_convergence, m)?)?;
    m.add_class::<KWM>()?;
    m.add_function(wrap_pyfunction!(wavelet_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(wavelet_filter, m)?)?;
    m.add_function(wrap_pyfunction!(wavelet_scalogram, m)?)?;
    m.add_function(wrap_pyfunction!(wavelet_reconstruct, m)?)?;
    m.add_function(wrap_pyfunction!(iconfa_section, m)?)?;
    m.add_function(wrap_pyfunction!(iconfa_map, m)?)?;
    m.add_function(wrap_pyfunction!(iconfa_grid, m)?)?;
    Ok(())
}
