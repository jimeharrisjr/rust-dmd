use extendr_api::prelude::*;
// extendr 0.9 dropped `Result` from its prelude, so `Result<T>` would otherwise
// resolve to std's two-parameter version. Import the alias explicitly.
use extendr_api::Result;
use koopman_dmd as kdmd;

// ============================================================================
// Helper conversions
// ============================================================================

fn rmatrix_to_faer(x: RMatrix<f64>) -> faer::Mat<f64> {
    let nrows = x.nrows();
    let ncols = x.ncols();
    let data = x.as_real_slice().unwrap();
    let mut m = faer::Mat::<f64>::zeros(nrows, ncols);
    // R matrices are column-major
    for j in 0..ncols {
        for i in 0..nrows {
            m[(i, j)] = data[j * nrows + i];
        }
    }
    m
}

fn faer_to_rmatrix(m: &faer::Mat<f64>) -> RMatrix<f64> {
    let nrows = m.nrows();
    let ncols = m.ncols();
    // R matrices are column-major
    let mut data = vec![0.0; nrows * ncols];
    for j in 0..ncols {
        for i in 0..nrows {
            data[j * nrows + i] = m[(i, j)];
        }
    }
    RMatrix::new_matrix(nrows, ncols, |r, c| data[c * nrows + r])
}

// ============================================================================
// Core DMD
// ============================================================================

/// Perform Dynamic Mode Decomposition.
///
/// @param x Numeric matrix (n_vars x n_time).
/// @param rank Integer truncation rank, or NULL for automatic.
/// @param center Logical, center data by subtracting row means.
/// @param dt Numeric time step.
/// @param lifting Character lifting type or NULL.
/// @param lifting_param Integer lifting parameter or NULL.
/// @return A list containing the DMD decomposition.
/// @export
#[extendr]
fn rust_dmd(
    x: RMatrix<f64>,
    rank: Nullable<i32>,
    center: bool,
    dt: f64,
    lifting: Nullable<String>,
    lifting_param: Nullable<i32>,
) -> Result<List> {
    let mat = rmatrix_to_faer(x);

    let lifting_config = match lifting {
        Nullable::NotNull(ref s) => match s.as_str() {
            "polynomial" | "poly2" | "poly3" | "poly4" => {
                let degree = match &lifting_param {
                    Nullable::NotNull(p) => *p as usize,
                    Nullable::Null => match s.as_str() {
                        "poly3" => 3,
                        "poly4" => 4,
                        _ => 2,
                    },
                };
                Some(kdmd::LiftingConfig::Polynomial { degree })
            }
            "polynomial_cross" | "poly_cross2" | "poly_cross3" => {
                let degree = match &lifting_param {
                    Nullable::NotNull(p) => *p as usize,
                    Nullable::Null => {
                        if s.contains('3') {
                            3
                        } else {
                            2
                        }
                    }
                };
                Some(kdmd::LiftingConfig::PolynomialCross { degree })
            }
            "trigonometric" | "trig" | "trig2" => {
                let harmonics = match &lifting_param {
                    Nullable::NotNull(p) => *p as usize,
                    Nullable::Null => {
                        if s.contains('2') {
                            2
                        } else {
                            1
                        }
                    }
                };
                Some(kdmd::LiftingConfig::Trigonometric { harmonics })
            }
            "delay" | "delay2" | "delay3" | "delay5" => {
                let delays = match &lifting_param {
                    Nullable::NotNull(p) => *p as usize,
                    Nullable::Null => match s.as_str() {
                        "delay2" => 2,
                        "delay3" => 3,
                        "delay5" => 5,
                        _ => 5,
                    },
                };
                Some(kdmd::LiftingConfig::Delay { delays })
            }
            _ => {
                return Err(Error::Other(format!(
                    "Unknown lifting type: '{}'. Use 'polynomial', 'polynomial_cross', 'trigonometric', or 'delay'.",
                    s
                )));
            }
        },
        Nullable::Null => None,
    };

    let config = kdmd::DmdConfig {
        rank: match rank {
            Nullable::NotNull(r) => Some(r as usize),
            Nullable::Null => None,
        },
        center,
        dt,
        lifting: lifting_config,
    };

    let result = kdmd::dmd(&mat, &config).map_err(|e| Error::Other(e.to_string()))?;

    // Convert eigenvalues to R complex: two vectors (re, im)
    let eig_re: Vec<f64> = result.eigenvalues.iter().map(|e| e.re).collect();
    let eig_im: Vec<f64> = result.eigenvalues.iter().map(|e| e.im).collect();

    // Modes: (n_vars, rank) with separate re/im matrices
    let n_vars = result.modes.len();
    let r = result.rank;
    let mut modes_re = vec![0.0; n_vars * r];
    let mut modes_im = vec![0.0; n_vars * r];
    for j in 0..r {
        for i in 0..n_vars {
            modes_re[j * n_vars + i] = result.modes[i][j].re;
            modes_im[j * n_vars + i] = result.modes[i][j].im;
        }
    }

    let amp_re: Vec<f64> = result.amplitudes.iter().map(|a| a.re).collect();
    let amp_im: Vec<f64> = result.amplitudes.iter().map(|a| a.im).collect();

    let sv: Vec<f64> = result.svd.s.clone();

    // Store the original matrix for later error/residual computations
    let x_first: Vec<f64> = (0..mat.nrows()).map(|i| mat[(i, 0)]).collect();

    Ok(list!(
        rank = result.rank as i32,
        data_dim = vec![result.data_dim.0 as i32, result.data_dim.1 as i32],
        center = result.center,
        dt = result.dt,
        eigenvalues_re = eig_re,
        eigenvalues_im = eig_im,
        modes_re = RMatrix::new_matrix(n_vars, r, |i, j| modes_re[j * n_vars + i]),
        modes_im = RMatrix::new_matrix(n_vars, r, |i, j| modes_im[j * n_vars + i]),
        amplitudes_re = amp_re,
        amplitudes_im = amp_im,
        singular_values = sv,
        x_first = x_first,
        n_vars = n_vars as i32,
        // Serialize the DmdResult as opaque bytes for later use
        _result_ptr = result_to_raw(&result),
        _x_ptr = mat_to_raw(&mat)
    ))
}

// Store DmdResult as serialized bytes in an R raw vector.
// We use a simple approach: Box::into_raw + pointer as i64.
// This is safe because the R side will never modify the raw bytes.
fn result_to_raw(result: &kdmd::DmdResult) -> Robj {
    let boxed = Box::new(result.clone());
    let ptr = Box::into_raw(boxed) as usize as f64;
    r!(ptr)
}

fn mat_to_raw(mat: &faer::Mat<f64>) -> Robj {
    let boxed = Box::new(mat.clone());
    let ptr = Box::into_raw(boxed) as usize as f64;
    r!(ptr)
}

fn raw_to_result(ptr_val: f64) -> &'static kdmd::DmdResult {
    let ptr = ptr_val as usize as *const kdmd::DmdResult;
    unsafe { &*ptr }
}

fn raw_to_mat(ptr_val: f64) -> &'static faer::Mat<f64> {
    let ptr = ptr_val as usize as *const faer::Mat<f64>;
    unsafe { &*ptr }
}

/// Predict future states from DMD result.
/// @param result_ptr Opaque pointer to DmdResult.
/// @param n_ahead Number of steps to predict.
/// @param x0 Optional initial condition vector.
/// @param method "modes" or "matrix".
/// @return Numeric matrix of predictions.
#[extendr]
fn rust_dmd_predict(
    result_ptr: f64,
    n_ahead: i32,
    x0: Nullable<Vec<f64>>,
    method: &str,
) -> Result<RMatrix<f64>> {
    let result = raw_to_result(result_ptr);
    let x0_ref = match &x0 {
        Nullable::NotNull(v) => Some(v.as_slice()),
        Nullable::Null => None,
    };
    let pred = match method {
        "modes" => kdmd::predict_modes(result, n_ahead as usize, x0_ref),
        "matrix" => kdmd::predict_matrix(result, n_ahead as usize, x0_ref),
        _ => return Err(Error::Other("method must be 'modes' or 'matrix'".into())),
    }
    .map_err(|e| Error::Other(e.to_string()))?;
    Ok(faer_to_rmatrix(&pred))
}

/// Reconstruct data from DMD modes.
/// @param result_ptr Opaque pointer to DmdResult.
/// @param n_steps Number of time steps.
/// @param modes_subset Optional integer vector of mode indices (1-based).
/// @return Numeric matrix.
#[extendr]
fn rust_dmd_reconstruct(
    result_ptr: f64,
    n_steps: i32,
    modes_subset: Nullable<Vec<i32>>,
) -> Result<RMatrix<f64>> {
    let result = raw_to_result(result_ptr);
    let subset: Option<Vec<usize>> = match modes_subset {
        Nullable::NotNull(v) => Some(v.iter().map(|&i| (i - 1) as usize).collect()),
        Nullable::Null => None,
    };
    let recon = kdmd::dmd_reconstruct(result, n_steps as usize, subset.as_deref())
        .map_err(|e| Error::Other(e.to_string()))?;
    Ok(faer_to_rmatrix(&recon))
}

/// Analyze eigenvalue spectrum.
/// @param result_ptr Opaque pointer.
/// @param dt Time step.
/// @return List of mode information.
#[extendr]
fn rust_dmd_spectrum(result_ptr: f64, dt: f64) -> List {
    let result = raw_to_result(result_ptr);
    let spec = kdmd::dmd_spectrum(result, dt);

    let indices: Vec<i32> = spec.iter().map(|m| m.index as i32).collect();
    let magnitudes: Vec<f64> = spec.iter().map(|m| m.magnitude).collect();
    let phases: Vec<f64> = spec.iter().map(|m| m.phase).collect();
    let frequencies: Vec<f64> = spec.iter().map(|m| m.frequency).collect();
    let periods: Vec<f64> = spec.iter().map(|m| m.period).collect();
    let growth_rates: Vec<f64> = spec.iter().map(|m| m.growth_rate).collect();
    let amplitudes: Vec<f64> = spec.iter().map(|m| m.amplitude).collect();
    let stabilities: Vec<String> = spec.iter().map(|m| m.stability.to_string()).collect();

    list!(
        index = indices,
        magnitude = magnitudes,
        phase = phases,
        frequency = frequencies,
        period = periods,
        growth_rate = growth_rates,
        amplitude = amplitudes,
        stability = stabilities
    )
}

/// Analyze system stability.
/// @param result_ptr Opaque pointer.
/// @param tol Tolerance for marginal classification.
/// @return List with stability info.
#[extendr]
fn rust_dmd_stability(result_ptr: f64, tol: f64) -> List {
    let result = raw_to_result(result_ptr);
    let stab = kdmd::dmd_stability(result, tol);
    list!(
        is_stable = stab.is_stable,
        is_unstable = stab.is_unstable,
        is_marginal = stab.is_marginal,
        spectral_radius = stab.spectral_radius
    )
}

/// Compute reconstruction error.
/// @param result_ptr Opaque pointer to DmdResult.
/// @param x_ptr Opaque pointer to original data.
/// @return List with error metrics.
#[extendr]
fn rust_dmd_error(result_ptr: f64, x_ptr: f64) -> Result<List> {
    let result = raw_to_result(result_ptr);
    let x = raw_to_mat(x_ptr);
    let err = kdmd::dmd_error(result, x).map_err(|e| Error::Other(e.to_string()))?;
    Ok(list!(
        rmse = err.rmse,
        mae = err.mae,
        mape = err.mape,
        relative_error = err.relative_error
    ))
}

/// Get dominant mode indices.
/// @param result_ptr Opaque pointer.
/// @param n Number of modes.
/// @param criterion "amplitude", "energy", or "stability".
/// @return Integer vector of 1-based indices.
#[extendr]
fn rust_dmd_dominant_modes(result_ptr: f64, n: i32, criterion: &str) -> Result<Vec<i32>> {
    let result = raw_to_result(result_ptr);
    let crit = match criterion {
        "amplitude" => kdmd::DominantCriterion::Amplitude,
        "energy" => kdmd::DominantCriterion::Energy,
        "stability" => kdmd::DominantCriterion::Stability,
        _ => {
            return Err(Error::Other(
                "criterion must be 'amplitude', 'energy', or 'stability'".into(),
            ))
        }
    };
    let indices = kdmd::dmd_dominant_modes(result, n as usize, crit);
    Ok(indices.iter().map(|&i| (i + 1) as i32).collect()) // 1-based
}

/// Compute residual analysis.
/// @param result_ptr Opaque pointer.
/// @param x_ptr Opaque pointer to original data.
/// @return List with residual metrics.
#[extendr]
fn rust_dmd_residual(result_ptr: f64, x_ptr: f64) -> Result<List> {
    let result = raw_to_result(result_ptr);
    let x = raw_to_mat(x_ptr);
    let res = kdmd::dmd_residual(result, x).map_err(|e| Error::Other(e.to_string()))?;
    Ok(list!(
        residual_norm = res.residual_norm,
        residual_relative = res.residual_relative
    ))
}

// ============================================================================
// DMDc
// ============================================================================

/// Perform Dynamic Mode Decomposition with control.
/// @param x1 Numeric matrix of states at time t (n_states x n_pairs).
/// @param x2 Numeric matrix of states at time t+1 (n_states x n_pairs).
/// @param u Numeric matrix of control inputs (n_inputs x n_pairs), or NULL.
/// @param rank_input Integer truncation rank for the regression-input SVD, or NULL.
/// @param rank_output Integer rank of the output basis, or NULL.
/// @param dt Numeric time step.
/// @param known_b Known input matrix B (n_states x n_inputs), or NULL.
/// @return A list containing the DMDc decomposition.
#[extendr]
fn rust_dmdc(
    x1: RMatrix<f64>,
    x2: RMatrix<f64>,
    u: Nullable<RMatrix<f64>>,
    rank_input: Nullable<i32>,
    rank_output: Nullable<i32>,
    dt: f64,
    known_b: Nullable<RMatrix<f64>>,
) -> Result<List> {
    let x1_mat = rmatrix_to_faer(x1);
    let x2_mat = rmatrix_to_faer(x2);
    let u_mat = match u {
        Nullable::NotNull(m) => rmatrix_to_faer(m),
        Nullable::Null => faer::Mat::<f64>::zeros(0, x1_mat.ncols()),
    };

    let config = kdmd::DmdcConfig {
        rank_input: match rank_input {
            Nullable::NotNull(r) => Some(r as usize),
            Nullable::Null => None,
        },
        rank_output: match rank_output {
            Nullable::NotNull(r) => Some(r as usize),
            Nullable::Null => None,
        },
        dt,
        known_b: match known_b {
            Nullable::NotNull(b) => Some(rmatrix_to_faer(b)),
            Nullable::Null => None,
        },
    };

    let result =
        kdmd::dmdc(&x1_mat, &x2_mat, &u_mat, &config).map_err(|e| Error::Other(e.to_string()))?;

    let eig_re: Vec<f64> = result.eigenvalues.iter().map(|e| e.re).collect();
    let eig_im: Vec<f64> = result.eigenvalues.iter().map(|e| e.im).collect();
    let x_first: Vec<f64> = (0..x1_mat.nrows()).map(|i| x1_mat[(i, 0)]).collect();

    Ok(list!(
        a = faer_to_rmatrix(&result.a),
        b = faer_to_rmatrix(&result.b),
        a_tilde = faer_to_rmatrix(&result.a_tilde),
        b_tilde = faer_to_rmatrix(&result.b_tilde),
        basis = faer_to_rmatrix(&result.basis),
        eigenvalues_re = eig_re,
        eigenvalues_im = eig_im,
        singular_values = result.svd_input.s.clone(),
        rank_input = result.rank_input as i32,
        rank_output = result.rank_output as i32,
        dt = result.dt,
        n_states = result.a.nrows() as i32,
        n_inputs = result.b.ncols() as i32,
        x_first = x_first
    ))
}

/// Stability analysis over a raw eigenvalue set.
/// @param eigenvalues_re Real parts of the eigenvalues.
/// @param eigenvalues_im Imaginary parts of the eigenvalues.
/// @param tol Tolerance for marginal classification.
/// @return List with stability info.
#[extendr]
fn rust_stability_from_eigenvalues(
    eigenvalues_re: Vec<f64>,
    eigenvalues_im: Vec<f64>,
    tol: f64,
) -> List {
    let eigs: Vec<kdmd::C64> = eigenvalues_re
        .iter()
        .zip(eigenvalues_im.iter())
        .map(|(&re, &im)| kdmd::C64::new(re, im))
        .collect();
    let stab = kdmd::stability_from_eigenvalues(&eigs, tol);
    list!(
        is_stable = stab.is_stable,
        is_unstable = stab.is_unstable,
        is_marginal = stab.is_marginal,
        spectral_radius = stab.spectral_radius
    )
}

/// Spectrum analysis over a raw eigenvalue set.
/// @param eigenvalues_re Real parts of the eigenvalues.
/// @param eigenvalues_im Imaginary parts of the eigenvalues.
/// @param dt Time step.
/// @return List of mode information (amplitudes are reported as 0).
#[extendr]
fn rust_spectrum_from_eigenvalues(
    eigenvalues_re: Vec<f64>,
    eigenvalues_im: Vec<f64>,
    dt: f64,
) -> List {
    let eigs: Vec<kdmd::C64> = eigenvalues_re
        .iter()
        .zip(eigenvalues_im.iter())
        .map(|(&re, &im)| kdmd::C64::new(re, im))
        .collect();
    let spec = kdmd::spectrum_from_eigenvalues(&eigs, None, dt);

    let indices: Vec<i32> = spec.iter().map(|m| m.index as i32).collect();
    let magnitudes: Vec<f64> = spec.iter().map(|m| m.magnitude).collect();
    let phases: Vec<f64> = spec.iter().map(|m| m.phase).collect();
    let frequencies: Vec<f64> = spec.iter().map(|m| m.frequency).collect();
    let periods: Vec<f64> = spec.iter().map(|m| m.period).collect();
    let growth_rates: Vec<f64> = spec.iter().map(|m| m.growth_rate).collect();
    let amplitudes: Vec<f64> = spec.iter().map(|m| m.amplitude).collect();
    let stabilities: Vec<String> = spec.iter().map(|m| m.stability.to_string()).collect();

    list!(
        index = indices,
        magnitude = magnitudes,
        phase = phases,
        frequency = frequencies,
        period = periods,
        growth_rate = growth_rates,
        amplitude = amplitudes,
        stability = stabilities
    )
}

// ============================================================================
// Hankel-DMD
// ============================================================================

/// Perform Hankel-DMD.
/// @param y Numeric matrix (n_obs x n_time).
/// @param delays Integer or NULL.
/// @param rank Integer or NULL.
/// @param dt Numeric time step.
/// @return List containing Hankel-DMD result.
#[extendr]
fn rust_hankel_dmd(
    y: RMatrix<f64>,
    delays: Nullable<i32>,
    rank: Nullable<i32>,
    dt: f64,
) -> Result<List> {
    let mat = rmatrix_to_faer(y);
    let config = kdmd::HankelConfig {
        delays: match delays {
            Nullable::NotNull(d) => Some(d as usize),
            Nullable::Null => None,
        },
        rank: match rank {
            Nullable::NotNull(r) => Some(r as usize),
            Nullable::Null => None,
        },
        dt,
    };
    let result = kdmd::hankel_dmd(&mat, &config).map_err(|e| Error::Other(e.to_string()))?;

    let eig_re: Vec<f64> = result.eigenvalues.iter().map(|e| e.re).collect();
    let eig_im: Vec<f64> = result.eigenvalues.iter().map(|e| e.im).collect();

    let boxed = Box::new(result.clone());
    let ptr = Box::into_raw(boxed) as usize as f64;

    Ok(list!(
        rank = result.rank as i32,
        delays = result.delays as i32,
        n_obs = result.n_obs as i32,
        residual = result.residual,
        eigenvalues_re = eig_re,
        eigenvalues_im = eig_im,
        _result_ptr = ptr
    ))
}

/// Reconstruct from Hankel-DMD.
#[extendr]
fn rust_hankel_reconstruct(result_ptr: f64, n_steps: i32) -> Result<RMatrix<f64>> {
    let ptr = result_ptr as usize as *const kdmd::HankelDmdResult;
    let result = unsafe { &*ptr };
    let recon = kdmd::hankel_reconstruct(result, n_steps as usize)
        .map_err(|e| Error::Other(e.to_string()))?;
    Ok(faer_to_rmatrix(&recon))
}

/// Predict from Hankel-DMD.
#[extendr]
fn rust_hankel_predict(result_ptr: f64, n_ahead: i32) -> Result<RMatrix<f64>> {
    let ptr = result_ptr as usize as *const kdmd::HankelDmdResult;
    let result = unsafe { &*ptr };
    let pred =
        kdmd::hankel_predict(result, n_ahead as usize).map_err(|e| Error::Other(e.to_string()))?;
    Ok(faer_to_rmatrix(&pred))
}

// ============================================================================
// GLA
// ============================================================================

/// Perform Generalized Laplace Analysis.
/// @param y Numeric matrix (n_obs x n_time).
/// @param eigenvalues_re Optional real parts of known eigenvalues.
/// @param eigenvalues_im Optional imaginary parts of known eigenvalues.
/// @param n_eigenvalues Number of eigenvalues to estimate.
/// @param tol Convergence tolerance.
/// @param max_iter Maximum iterations or NULL.
/// @return List containing GLA result.
#[extendr]
fn rust_gla(
    y: RMatrix<f64>,
    eigenvalues_re: Nullable<Vec<f64>>,
    eigenvalues_im: Nullable<Vec<f64>>,
    n_eigenvalues: i32,
    tol: f64,
    max_iter: Nullable<i32>,
) -> Result<List> {
    let mat = rmatrix_to_faer(y);

    let evs = match (&eigenvalues_re, &eigenvalues_im) {
        (Nullable::NotNull(re), Nullable::NotNull(im)) => Some(
            re.iter()
                .zip(im.iter())
                .map(|(&r, &i)| kdmd::C64::new(r, i))
                .collect(),
        ),
        _ => None,
    };

    let config = kdmd::GlaConfig {
        eigenvalues: evs,
        n_eigenvalues: n_eigenvalues as usize,
        tol,
        max_iter: match max_iter {
            Nullable::NotNull(m) => Some(m as usize),
            Nullable::Null => None,
        },
    };

    let result = kdmd::gla(&mat, &config).map_err(|e| Error::Other(e.to_string()))?;

    let eig_re: Vec<f64> = result.eigenvalues.iter().map(|e| e.re).collect();
    let eig_im: Vec<f64> = result.eigenvalues.iter().map(|e| e.im).collect();
    let convergence: Vec<bool> = result.convergence.clone();
    let residuals: Vec<f64> = result.residuals.clone();

    let boxed = Box::new(result.clone());
    let ptr = Box::into_raw(boxed) as usize as f64;

    Ok(list!(
        n_obs = result.n_obs as i32,
        n_time = result.n_time as i32,
        eigenvalues_re = eig_re,
        eigenvalues_im = eig_im,
        convergence = convergence,
        residuals = residuals,
        _result_ptr = ptr
    ))
}

/// Predict from GLA.
#[extendr]
fn rust_gla_predict(result_ptr: f64, n_ahead: i32) -> Result<RMatrix<f64>> {
    let ptr = result_ptr as usize as *const kdmd::GlaResult;
    let result = unsafe { &*ptr };
    let pred =
        kdmd::gla_predict(result, n_ahead as usize).map_err(|e| Error::Other(e.to_string()))?;
    Ok(faer_to_rmatrix(&pred))
}

/// Reconstruct from GLA.
#[extendr]
fn rust_gla_reconstruct(result_ptr: f64, modes_to_use: Nullable<Vec<i32>>) -> Result<RMatrix<f64>> {
    let ptr = result_ptr as usize as *const kdmd::GlaResult;
    let result = unsafe { &*ptr };
    let subset: Option<Vec<usize>> = match modes_to_use {
        Nullable::NotNull(v) => Some(v.iter().map(|&i| (i - 1) as usize).collect()),
        Nullable::Null => None,
    };
    let recon = kdmd::gla_reconstruct(result, subset.as_deref())
        .map_err(|e| Error::Other(e.to_string()))?;
    Ok(faer_to_rmatrix(&recon))
}

// ============================================================================
// Maps
// ============================================================================

fn make_map(map_name: &str, params: &List) -> std::result::Result<Box<dyn kdmd::MapFn>, Error> {
    // A parameter may arrive as a double or as an integer (`substeps = 5L`).
    let get_f64 = |key: &str, default: f64| -> f64 {
        params
            .dollar(key)
            .ok()
            .and_then(|v: Robj| v.as_real().or_else(|| v.as_integer().map(f64::from)))
            .unwrap_or(default)
    };

    match map_name {
        "standard" => Ok(Box::new(kdmd::StandardMap {
            epsilon: get_f64("epsilon", 0.12),
        })),
        "froeschle" => Ok(Box::new(kdmd::FroeschleMap {
            epsilon1: get_f64("epsilon1", 0.02),
            epsilon2: get_f64("epsilon2", 0.02),
            eta: get_f64("eta", 0.01),
        })),
        "extended_standard" => Ok(Box::new(kdmd::ExtendedStandardMap {
            epsilon: get_f64("epsilon", 0.01),
            delta: get_f64("delta", 0.001),
        })),
        "henon" => Ok(Box::new(kdmd::HenonMap {
            a: get_f64("a", 1.4),
            b: get_f64("b", 0.3),
        })),
        "logistic" => Ok(Box::new(kdmd::LogisticMap {
            r: get_f64("r", 3.9),
        })),
        "lorenz" => {
            let substeps = get_f64("substeps", 10.0);
            if !(substeps.is_finite() && substeps >= 1.0) {
                return Err(Error::Other(format!(
                    "substeps must be at least 1, got {substeps}"
                )));
            }
            Ok(Box::new(kdmd::LorenzFlow {
                sigma: get_f64("sigma", 10.0),
                rho: get_f64("rho", 28.0),
                beta: get_f64("beta", 8.0 / 3.0),
                dt: get_f64("dt", LORENZ_DEFAULT_DT),
                substeps: substeps as usize,
            }))
        }
        _ => Err(Error::Other(format!(
            "Unknown map: '{}'. Use 'standard', 'froeschle', 'extended_standard', 'henon', 'logistic', or 'lorenz'.",
            map_name
        ))),
    }
}

/// Sampling interval of the Lorenz flow when `dt` is not given.
const LORENZ_DEFAULT_DT: f64 = 0.01;

/// Time advanced by one step of a built-in map: the sampling interval for a
/// flow, one for a discrete map.
fn map_time_step(map_name: &str, params: &List) -> f64 {
    if map_name != "lorenz" {
        return 1.0;
    }
    params
        .dollar("dt")
        .ok()
        .and_then(|v: Robj| v.as_real().or_else(|| v.as_integer().map(f64::from)))
        .unwrap_or(LORENZ_DEFAULT_DT)
}

fn parse_observable(name: &str) -> std::result::Result<kdmd::Observable, Error> {
    match name {
        "identity" => Ok(kdmd::Observable::Identity),
        "sin_pi" => Ok(kdmd::Observable::SinPi),
        "cos_pi" => Ok(kdmd::Observable::CosPi),
        "sin_pi_xy" => Ok(kdmd::Observable::SinPiXY),
        "cos_pi_xy" => Ok(kdmd::Observable::CosPiXY),
        "sin_2pi" => Ok(kdmd::Observable::Sin2Pi),
        "cos_2pi" => Ok(kdmd::Observable::Cos2Pi),
        "trig_product" => Ok(kdmd::Observable::TrigProduct),
        _ => Err(Error::Other(format!(
            "Unknown observable: '{}'. Use 'identity', 'sin_pi', 'cos_pi', etc.",
            name
        ))),
    }
}

/// Generate a trajectory from a built-in map.
/// @param map_name Character map name.
/// @param initial_condition Numeric vector.
/// @param n_iter Number of iterations.
/// @param params Named list of map parameters.
/// @return Numeric matrix (n_dim x n_iter+1).
#[extendr]
fn rust_generate_trajectory(
    map_name: &str,
    initial_condition: Vec<f64>,
    n_iter: i32,
    params: List,
) -> Result<RMatrix<f64>> {
    let map = make_map(map_name, &params)?;
    if initial_condition.len() != map.dim() {
        return Err(Error::Other(format!(
            "initial_condition has {} values but the '{}' map has dimension {}",
            initial_condition.len(),
            map_name,
            map.dim()
        )));
    }
    let traj = kdmd::generate_trajectory(
        &initial_condition,
        map.as_ref(),
        count(n_iter, "n_iter")?,
    );
    Ok(faer_to_rmatrix(&traj))
}

// ============================================================================
// Harmonic Time Average
// ============================================================================

/// Compute harmonic time average.
/// @param map_name Character map name.
/// @param initial_condition Numeric vector.
/// @param observable Character observable name.
/// @param omega Numeric frequency.
/// @param n_iter Integer iterations.
/// @param params Named list of map parameters.
/// @return List with magnitude, phase, hta_re, hta_im.
#[extendr]
fn rust_harmonic_time_average(
    map_name: &str,
    initial_condition: Vec<f64>,
    observable: &str,
    omega: f64,
    n_iter: i32,
    params: List,
) -> Result<List> {
    let obs = parse_observable(observable)?;
    let map = make_map(map_name, &params)?;
    let result = kdmd::harmonic_time_average(
        &initial_condition,
        map.as_ref(),
        &obs,
        omega,
        n_iter as usize,
    )
    .map_err(|e| Error::Other(e.to_string()))?;

    Ok(list!(
        magnitude = result.magnitude,
        phase = result.phase,
        hta_re = result.hta.re,
        hta_im = result.hta.im
    ))
}

/// Compute mesochronic harmonic plot.
/// @param map_name Character map name.
/// @param x_range Numeric vector c(min, max).
/// @param y_range Numeric vector c(min, max).
/// @param resolution Integer grid resolution.
/// @param observable Character observable name.
/// @param omega Numeric frequency.
/// @param n_iter Integer iterations.
/// @param params Named list of map parameters.
/// @return List with hta_matrix, phase_matrix, x_coords, y_coords.
#[extendr]
fn rust_mesochronic_compute(
    map_name: &str,
    x_range: Vec<f64>,
    y_range: Vec<f64>,
    resolution: i32,
    observable: &str,
    omega: f64,
    n_iter: i32,
    params: List,
) -> Result<List> {
    let obs = parse_observable(observable)?;
    let map = make_map(map_name, &params)?;
    let result = kdmd::mesochronic_compute(
        map.as_ref(),
        (x_range[0], x_range[1]),
        (y_range[0], y_range[1]),
        resolution as usize,
        &obs,
        omega,
        n_iter as usize,
    )
    .map_err(|e| Error::Other(e.to_string()))?;

    let res = resolution as usize;
    // Flatten 2D vectors to column-major matrices
    let mut hta_data = vec![0.0; res * res];
    let mut phase_data = vec![0.0; res * res];
    for j in 0..res {
        for i in 0..res {
            hta_data[j * res + i] = result.hta_matrix[i][j];
            phase_data[j * res + i] = result.phase_matrix[i][j];
        }
    }

    Ok(list!(
        hta_matrix = RMatrix::new_matrix(res, res, |i, j| hta_data[j * res + i]),
        phase_matrix = RMatrix::new_matrix(res, res, |i, j| phase_data[j * res + i]),
        x_coords = result.x_coords,
        y_coords = result.y_coords
    ))
}

/// Classify phase space points.
/// @param hta_magnitudes Numeric vector of |HTA| values.
/// @param resonating_threshold Numeric threshold.
/// @param chaotic_threshold Numeric threshold.
/// @return Integer vector (1=resonating, 2=chaotic, 3=non-resonating).
#[extendr]
fn rust_classify_phase_space(
    hta_magnitudes: Vec<f64>,
    resonating_threshold: f64,
    chaotic_threshold: f64,
) -> Vec<i32> {
    let classes =
        kdmd::classify_phase_space(&hta_magnitudes, resonating_threshold, chaotic_threshold);
    classes.iter().map(|c| *c as i32).collect()
}

/// Analyze HTA convergence.
/// @param map_name Character map name.
/// @param initial_condition Numeric vector.
/// @param observable Character observable name.
/// @param omega Numeric frequency.
/// @param n_iter Integer iterations.
/// @param params Named list of map parameters.
/// @return List with times, hta_magnitudes, convergence_rate, dynamics_type.
#[extendr]
fn rust_hta_convergence(
    map_name: &str,
    initial_condition: Vec<f64>,
    observable: &str,
    omega: f64,
    n_iter: i32,
    params: List,
) -> Result<List> {
    let obs = parse_observable(observable)?;
    let map = make_map(map_name, &params)?;
    let result = kdmd::hta_convergence(
        &initial_condition,
        map.as_ref(),
        &obs,
        omega,
        n_iter as usize,
        None,
    )
    .map_err(|e| Error::Other(e.to_string()))?;

    // Convert usize times to f64 for R
    let times: Vec<f64> = result.times.iter().map(|&t| t as f64).collect();

    Ok(list!(
        times = times,
        hta_magnitudes = result.hta_magnitudes,
        convergence_rate = match result.convergence_rate {
            Some(r) => Nullable::NotNull(r),
            None => Nullable::Null,
        },
        dynamics_type = result.dynamics_type.to_string()
    ))
}

// ============================================================================
// Wavelet filtering
// ============================================================================

fn to_r_error(e: kdmd::DmdError) -> Error {
    Error::Other(e.to_string())
}

fn option<T>(value: Nullable<T>) -> Option<T> {
    match value {
        Nullable::NotNull(v) => Some(v),
        Nullable::Null => None,
    }
}

/// A count passed from R as an integer.
fn count(value: i32, name: &str) -> Result<usize> {
    usize::try_from(value)
        .map_err(|_| Error::Other(format!("{name} must not be negative, got {value}")))
}

/// An index passed from R, where indices start at one.
fn index_from_r(value: i32, name: &str) -> Result<usize> {
    if value < 1 {
        return Err(Error::Other(format!(
            "{name} must be at least 1, got {value}"
        )));
    }
    Ok((value - 1) as usize)
}

fn indices_from_r(values: Nullable<Vec<i32>>, name: &str) -> Result<Option<Vec<usize>>> {
    match values {
        Nullable::NotNull(v) => v
            .iter()
            .map(|&i| index_from_r(i, name))
            .collect::<Result<Vec<usize>>>()
            .map(Some),
        Nullable::Null => Ok(None),
    }
}

fn parse_kernel(name: &str) -> Result<kdmd::WaveletKernel> {
    match name {
        "gabor" => Ok(kdmd::WaveletKernel::Gabor),
        "laplace" => Ok(kdmd::WaveletKernel::Laplace),
        "shannon" => Ok(kdmd::WaveletKernel::Shannon),
        "bspline" => Ok(kdmd::WaveletKernel::BSpline),
        _ => Err(Error::Other(format!(
            "Unknown kernel: '{name}'. Use 'gabor', 'laplace', 'shannon', or 'bspline'."
        ))),
    }
}

fn parse_boundary(name: &str) -> Result<kdmd::Boundary> {
    match name {
        "valid" => Ok(kdmd::Boundary::Valid),
        "zero_pad" => Ok(kdmd::Boundary::ZeroPad),
        _ => Err(Error::Other(format!(
            "Unknown boundary: '{name}'. Use 'valid' or 'zero_pad'."
        ))),
    }
}

fn parse_method(name: &str) -> Result<kdmd::ConvMethod> {
    match name {
        "auto" => Ok(kdmd::ConvMethod::Auto),
        "direct" => Ok(kdmd::ConvMethod::Direct),
        "fft" => Ok(kdmd::ConvMethod::Fft),
        _ => Err(Error::Other(format!(
            "Unknown method: '{name}'. Use 'auto', 'direct', or 'fft'."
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

fn parse_direction(name: &str) -> Result<kdmd::CrossingDirection> {
    match name {
        "increasing" => Ok(kdmd::CrossingDirection::Increasing),
        "decreasing" => Ok(kdmd::CrossingDirection::Decreasing),
        "either" => Ok(kdmd::CrossingDirection::Either),
        _ => Err(Error::Other(format!(
            "Unknown direction: '{name}'. Use 'increasing', 'decreasing', or 'either'."
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn wavelet_config(
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Nullable<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: i32,
    unit_gain: bool,
) -> Result<kdmd::WaveletConfig> {
    Ok(kdmd::WaveletConfig {
        kernel: parse_kernel(kernel)?,
        bandwidth,
        dt,
        half_window: option(half_window),
        center,
        boundary: parse_boundary(boundary)?,
        method: parse_method(method)?,
        stride: count(stride, "stride")?,
        unit_discrete_gain: unit_gain,
    })
}

/// Real and imaginary parts of rows of complex values, as two numeric
/// matrices (n_rows x n_cols). The R wrappers join them into one complex
/// matrix.
fn complex_parts(rows: &[Vec<kdmd::C64>], n_cols: usize) -> (RMatrix<f64>, RMatrix<f64>) {
    let re = RMatrix::new_matrix(rows.len(), n_cols, |r, c| rows[r][c].re);
    let im = RMatrix::new_matrix(rows.len(), n_cols, |r, c| rows[r][c].im);
    (re, im)
}

/// Columns with a complete kernel window, as the first and last column
/// counted from one.
fn valid_range(valid_columns: (usize, usize)) -> Vec<i32> {
    vec![valid_columns.0 as i32 + 1, valid_columns.1 as i32]
}

/// Sampled wavelet kernel.
/// @param freq Centre frequency.
/// @param bandwidth Filter width.
/// @param kernel Character kernel name.
/// @param dt Time between samples.
/// @param half_window Half-window in time units, or NULL.
/// @param unit_gain Logical, rescale to unit gain at the centre.
/// @return List with re, im.
#[extendr]
fn rust_wavelet_kernel(
    freq: f64,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Nullable<f64>,
    unit_gain: bool,
) -> Result<List> {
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
    let taps = kdmd::wavelet_kernel(freq, &config).map_err(to_r_error)?;
    let re: Vec<f64> = taps.iter().map(|c| c.re).collect();
    let im: Vec<f64> = taps.iter().map(|c| c.im).collect();
    Ok(list!(re = re, im = im))
}

/// Filter every row of a matrix onto a band around one frequency.
/// @param y Numeric matrix (n_obs x n_time).
/// @param freq Centre frequency.
/// @param bandwidth Filter width.
/// @param kernel Character kernel name.
/// @param dt Time between samples.
/// @param half_window Half-window in time units, or NULL.
/// @param center Logical, subtract row means.
/// @param boundary Character, "valid" or "zero_pad".
/// @param method Character, "auto", "direct" or "fft".
/// @param stride Integer output stride.
/// @param unit_gain Logical, rescale to unit gain at the centre.
/// @return List with the real and imaginary parts and metadata.
#[extendr]
fn rust_wavelet_filter(
    y: RMatrix<f64>,
    freq: f64,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Nullable<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: i32,
    unit_gain: bool,
) -> Result<List> {
    let mat = rmatrix_to_faer(y);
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
    let result = kdmd::wavelet_filter(&mat, freq, &config).map_err(to_r_error)?;
    let (re, im) = complex_parts(&result.coefficients, result.n_out);

    Ok(list!(
        re = re,
        im = im,
        first_index = result.first_index as i32 + 1,
        stride = result.stride as i32,
        n_out = result.n_out as i32,
        freq = result.freq,
        bandwidth = result.bandwidth,
        kernel = result.kernel.name(),
        dt = result.dt,
        half_window_samples = result.half_window_samples as i32,
        valid_columns = valid_range(result.valid_columns),
        effective_width = result.effective_width,
        means = result.means,
        method = method_name(result.method)
    ))
}

/// Filter one signal at several frequencies.
/// @param signal Numeric vector.
/// @param freqs Numeric vector of centre frequencies.
/// @param bandwidth Filter width.
/// @param kernel Character kernel name.
/// @param dt Time between samples.
/// @param half_window Half-window in time units, or NULL.
/// @param center Logical, subtract the mean.
/// @param boundary Character, "valid" or "zero_pad".
/// @param method Character, "auto", "direct" or "fft".
/// @param stride Integer output stride.
/// @param unit_gain Logical, rescale to unit gain at the centre.
/// @return List with the real and imaginary parts and metadata.
#[extendr]
fn rust_wavelet_scalogram(
    signal: Vec<f64>,
    freqs: Vec<f64>,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Nullable<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: i32,
    unit_gain: bool,
) -> Result<List> {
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
    let result = kdmd::wavelet_scalogram(&signal, &freqs, &config).map_err(to_r_error)?;
    let (re, im) = complex_parts(&result.coefficients, result.n_out);

    Ok(list!(
        re = re,
        im = im,
        freqs = result.freqs,
        first_index = result.first_index as i32 + 1,
        stride = result.stride as i32,
        n_out = result.n_out as i32,
        bandwidth = result.bandwidth,
        kernel = result.kernel.name(),
        dt = result.dt,
        half_window_samples = result.half_window_samples as i32,
        valid_columns = valid_range(result.valid_columns),
        effective_width = result.effective_width,
        mean = result.mean,
        method = method_name(result.method)
    ))
}

/// Sum some of the bands of a filter bank that tiles the frequency axis.
/// @param y Numeric matrix (n_obs x n_time).
/// @param n_bands Integer number of bands.
/// @param bands Integer vector of band indices (1-based), or NULL for all.
/// @param kernel Character, "bspline" or "shannon".
/// @param dt Time between samples.
/// @param half_window Half-window in time units, or NULL.
/// @param center Logical, remove row means before filtering.
/// @param boundary Character, "valid" or "zero_pad".
/// @param method Character, "auto", "direct" or "fft".
/// @param stride Integer output stride.
/// @return List with data and metadata.
#[extendr]
fn rust_wavelet_reconstruct(
    y: RMatrix<f64>,
    n_bands: i32,
    bands: Nullable<Vec<i32>>,
    kernel: &str,
    dt: f64,
    half_window: Nullable<f64>,
    center: bool,
    boundary: &str,
    method: &str,
    stride: i32,
) -> Result<List> {
    let mat = rmatrix_to_faer(y);
    let mut bank =
        kdmd::wavelet_filter_bank(count(n_bands, "n_bands")?, parse_kernel(kernel)?, dt)
            .map_err(to_r_error)?;
    bank.config.half_window = option(half_window);
    bank.config.center = center;
    bank.config.boundary = parse_boundary(boundary)?;
    bank.config.method = parse_method(method)?;
    bank.config.stride = count(stride, "stride")?;
    let subset = indices_from_r(bands, "bands")?;
    let result =
        kdmd::wavelet_reconstruct(&mat, &bank, subset.as_deref()).map_err(to_r_error)?;

    let chosen: Vec<i32> = result.bands.iter().map(|&b| b as i32 + 1).collect();
    Ok(list!(
        data = faer_to_rmatrix(&result.data),
        bands = chosen,
        freqs = bank.freqs.clone(),
        bandwidth = bank.config.bandwidth,
        first_index = result.first_index as i32 + 1,
        stride = result.stride as i32,
        n_out = result.data.ncols() as i32,
        kernel = bank.config.kernel.name(),
        dt = dt,
        half_window_samples = result.half_window_samples as i32,
        valid_columns = valid_range(result.valid_columns)
    ))
}

// ============================================================================
// Koopman Wavelet Modes
// ============================================================================

/// Compute Koopman Wavelet Modes.
/// @param y Numeric matrix (n_obs x n_time).
/// @param freqs Numeric vector of band centre frequencies.
/// @param bandwidth Filter width.
/// @param kernel Character kernel name.
/// @param dt Time between samples.
/// @param half_window Half-window in time units, or NULL.
/// @param center Logical, subtract row means.
/// @param method Character, "auto", "direct" or "fft".
/// @param stride Integer output stride.
/// @param unit_gain Logical, rescale to unit gain at the centre.
/// @param reference_row Integer row (1-based) used as reference, or NULL.
/// @param reference_weights Numeric weights of the reference, or NULL.
/// @param dual Logical, also compute dual coefficients.
/// @return List with the real and imaginary parts of the modes and
///   pseudo-eigenfunctions, and metadata.
#[extendr]
fn rust_kwm(
    y: RMatrix<f64>,
    freqs: Vec<f64>,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Nullable<f64>,
    center: bool,
    method: &str,
    stride: i32,
    unit_gain: bool,
    reference_row: Nullable<i32>,
    reference_weights: Nullable<Vec<f64>>,
    dual: bool,
) -> Result<List> {
    let mat = rmatrix_to_faer(y);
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
    let reference = match (option(reference_row), option(reference_weights)) {
        (Some(row), _) => kdmd::KwmReference::Row(index_from_r(row, "reference")?),
        (None, Some(weights)) => kdmd::KwmReference::Weights(weights),
        (None, None) => kdmd::KwmReference::Dominant,
    };
    let config = kdmd::KwmConfig {
        wavelet,
        reference,
        dual,
    };
    let result = kdmd::kwm(&mat, &freqs, &config).map_err(to_r_error)?;

    let n_bands = result.n_bands();
    let (modes_re, modes_im) = complex_parts(&result.modes, n_bands);
    let (dual_re, dual_im): (Robj, Robj) = match &result.dual_modes {
        Some(modes) => {
            let (re, im) = complex_parts(modes, n_bands);
            (re.into(), im.into())
        }
        None => (().into(), ().into()),
    };
    let (pe_re, pe_im) = complex_parts(&result.pseudo_eigenfunctions, result.n_out);
    // NaN where the error cannot be measured; the R wrapper makes it NA.
    let evolution_error: Vec<f64> = (0..n_bands)
        .map(|band| result.evolution_error(band, 1).unwrap_or(f64::NAN))
        .collect();

    Ok(list!(
        modes_re = modes_re,
        modes_im = modes_im,
        dual_re = dual_re,
        dual_im = dual_im,
        pe_re = pe_re,
        pe_im = pe_im,
        amplitudes = result.amplitudes.clone(),
        band_energy = result.band_energy.clone(),
        rank_one_fraction = result.rank_one_fraction.clone(),
        evolution_error = evolution_error,
        freqs = result.freqs.clone(),
        bandwidth = result.bandwidth,
        kernel = result.kernel.name(),
        dt = result.dt,
        first_index = result.first_index as i32 + 1,
        stride = result.stride as i32,
        half_window_samples = result.half_window_samples as i32,
        effective_width = result.effective_width,
        means = result.means.clone(),
        n_obs = result.n_obs as i32,
        n_out = result.n_out as i32
    ))
}

// ============================================================================
// Initial condition-frequency analysis
// ============================================================================

/// Wavelet coefficients where a trajectory crosses a plane.
/// @param states Numeric matrix (n_dim x n_time).
/// @param signal Numeric vector of length n_time.
/// @param coordinate Integer row of `states` (1-based) that defines the plane.
/// @param level Value of that coordinate on the plane.
/// @param direction Character, "increasing", "decreasing" or "either".
/// @param freqs Numeric vector of centre frequencies.
/// @param bandwidth Filter width.
/// @param kernel Character kernel name.
/// @param dt Time between samples.
/// @param half_window Half-window in time units, or NULL.
/// @param center Logical, subtract the mean of the signal.
/// @param method Character, "auto", "direct" or "fft".
/// @param unit_gain Logical, rescale to unit gain at the centre.
/// @return List with the real and imaginary parts, crossing states and times.
#[extendr]
fn rust_iconfa_section(
    states: RMatrix<f64>,
    signal: Vec<f64>,
    coordinate: i32,
    level: f64,
    direction: &str,
    freqs: Vec<f64>,
    bandwidth: f64,
    kernel: &str,
    dt: f64,
    half_window: Nullable<f64>,
    center: bool,
    method: &str,
    unit_gain: bool,
) -> Result<List> {
    let mat = rmatrix_to_faer(states);
    let section = kdmd::Section {
        coordinate: index_from_r(coordinate, "coordinate")?,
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
    let result =
        kdmd::iconfa_section(&mat, &signal, &section, &freqs, &config).map_err(to_r_error)?;
    let (re, im) = complex_parts(&result.coefficients, result.n_points);

    Ok(list!(
        re = re,
        im = im,
        states = faer_to_rmatrix(&result.states),
        times = result.times.clone().unwrap_or_default(),
        freqs = result.freqs.clone(),
        bandwidth = result.bandwidth,
        kernel = result.kernel.name(),
        dt = result.dt,
        half_window_samples = result.half_window_samples as i32,
        effective_width = result.effective_width,
        mean = result.means.first().copied().unwrap_or(0.0)
    ))
}

/// Wavelet coefficients at chosen initial conditions of a built-in map.
/// @param map_name Character map name.
/// @param initial_conditions Numeric matrix (n_dim x n_points).
/// @param observable Character observable name.
/// @param freqs Numeric vector of centre frequencies.
/// @param bandwidth Filter width.
/// @param kernel Character kernel name.
/// @param dt Time advanced by one step of the map, or NULL.
/// @param half_window Half-window in time units, or NULL.
/// @param center Logical, remove the mean over each orbit window.
/// @param unit_gain Logical, rescale to unit gain at the centre.
/// @param params Named list of map parameters.
/// @return List with the real and imaginary parts and metadata.
#[extendr]
fn rust_iconfa_map(
    map_name: &str,
    initial_conditions: RMatrix<f64>,
    observable: &str,
    freqs: Vec<f64>,
    bandwidth: f64,
    kernel: &str,
    dt: Nullable<f64>,
    half_window: Nullable<f64>,
    center: bool,
    unit_gain: bool,
    params: List,
) -> Result<List> {
    let obs = parse_observable(observable)?;
    let map = make_map(map_name, &params)?;
    let initial = rmatrix_to_faer(initial_conditions);
    let dt = option(dt).unwrap_or_else(|| map_time_step(map_name, &params));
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
    let result = kdmd::iconfa_map(map.as_ref(), &initial, &obs, &freqs, &config)
        .map_err(to_r_error)?;
    let (re, im) = complex_parts(&result.coefficients, result.n_points);

    Ok(list!(
        re = re,
        im = im,
        states = faer_to_rmatrix(&result.states),
        freqs = result.freqs.clone(),
        bandwidth = result.bandwidth,
        kernel = result.kernel.name(),
        dt = result.dt,
        half_window_samples = result.half_window_samples as i32,
        effective_width = result.effective_width,
        means = result.means.clone()
    ))
}

/// Wavelet coefficients of one frequency over a grid of initial conditions.
/// @param map_name Character map name.
/// @param x_range Numeric vector c(min, max).
/// @param y_range Numeric vector c(min, max).
/// @param resolution Integer grid resolution.
/// @param observable Character observable name.
/// @param freq Centre frequency.
/// @param bandwidth Filter width.
/// @param kernel Character kernel name.
/// @param dt Time advanced by one step of the map, or NULL.
/// @param half_window Half-window in time units, or NULL.
/// @param center Logical, remove the mean over each orbit window.
/// @param unit_gain Logical, rescale to unit gain at the centre.
/// @param params Named list of map parameters.
/// @return List with magnitude, phase, x_coords, y_coords and metadata.
#[extendr]
fn rust_iconfa_grid(
    map_name: &str,
    x_range: Vec<f64>,
    y_range: Vec<f64>,
    resolution: i32,
    observable: &str,
    freq: f64,
    bandwidth: f64,
    kernel: &str,
    dt: Nullable<f64>,
    half_window: Nullable<f64>,
    center: bool,
    unit_gain: bool,
    params: List,
) -> Result<List> {
    if x_range.len() != 2 || y_range.len() != 2 {
        return Err(Error::Other(
            "x_range and y_range must each be c(min, max)".into(),
        ));
    }
    let obs = parse_observable(observable)?;
    let map = make_map(map_name, &params)?;
    let dt = option(dt).unwrap_or_else(|| map_time_step(map_name, &params));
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
    let result = kdmd::iconfa_grid(
        map.as_ref(),
        (x_range[0], x_range[1]),
        (y_range[0], y_range[1]),
        count(resolution, "resolution")?,
        &obs,
        freq,
        &config,
    )
    .map_err(to_r_error)?;

    // Entry [i, j] belongs to (x_coords[i], y_coords[j]), as `image()` expects.
    let res = result.x_coords.len();
    Ok(list!(
        magnitude = RMatrix::new_matrix(res, res, |i, j| result.magnitude[i][j]),
        phase = RMatrix::new_matrix(res, res, |i, j| result.phase[i][j]),
        x_coords = result.x_coords.clone(),
        y_coords = result.y_coords.clone(),
        freq = result.freq,
        bandwidth = result.bandwidth,
        kernel = result.kernel.name(),
        dt = result.dt,
        half_window_samples = result.half_window_samples as i32,
        effective_width = result.effective_width
    ))
}

// ============================================================================
// Module registration
// ============================================================================

extendr_module! {
    mod koopman_dmd_r;
    fn rust_dmd;
    fn rust_dmd_predict;
    fn rust_dmd_reconstruct;
    fn rust_dmd_spectrum;
    fn rust_dmd_stability;
    fn rust_dmd_error;
    fn rust_dmd_dominant_modes;
    fn rust_dmd_residual;
    fn rust_dmdc;
    fn rust_stability_from_eigenvalues;
    fn rust_spectrum_from_eigenvalues;
    fn rust_hankel_dmd;
    fn rust_hankel_reconstruct;
    fn rust_hankel_predict;
    fn rust_gla;
    fn rust_gla_predict;
    fn rust_gla_reconstruct;
    fn rust_generate_trajectory;
    fn rust_harmonic_time_average;
    fn rust_mesochronic_compute;
    fn rust_classify_phase_space;
    fn rust_hta_convergence;
    fn rust_wavelet_kernel;
    fn rust_wavelet_filter;
    fn rust_wavelet_scalogram;
    fn rust_wavelet_reconstruct;
    fn rust_kwm;
    fn rust_iconfa_section;
    fn rust_iconfa_map;
    fn rust_iconfa_grid;
}
