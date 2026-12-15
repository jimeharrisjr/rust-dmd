//! Initial condition–frequency analysis (ICON-FA).
//!
//! A wavelet-filtered observable is a function on state space: its value at a
//! state `x` is the filter applied to the observable along the trajectory
//! through `x`, with `x` at the centre of the kernel. Its magnitude says how
//! strongly the chosen frequency is expressed *at that state*. Scanning over
//! states and frequencies gives the state-space counterpart of a
//! time–frequency picture: which initial conditions resonate with which
//! frequencies. On a chaotic attractor the strong responses trace the
//! neighbourhoods of unstable periodic orbits whose frequencies match the
//! filter, without the orbits having to be known beforehand.
//!
//! There are three ways to choose the states.
//!
//! * **Every state of a trajectory.** This needs no function of its own:
//!   [`wavelet_scalogram`](crate::wavelet_scalogram) filters the observable
//!   along the trajectory, and output column `c` belongs to the state at
//!   sample [`sample_index(c)`](crate::ScalogramResult::sample_index).
//! * **Crossings of a section.** [`iconfa_section`] finds where a trajectory
//!   crosses a coordinate plane, and returns the coefficients interpolated to
//!   the crossings. The initial conditions then lie on a surface of one
//!   dimension less, which is easier to order and to plot.
//! * **States you choose.** [`iconfa_map`] takes any set of initial
//!   conditions and iterates a map both ways from each; [`iconfa_grid`] does
//!   so on a 2D grid. This needs an inverse map
//!   ([`MapFn::step_back`]) that can be followed stably, so it suits
//!   area-preserving maps and conservative flows. For a dissipative system
//!   use one of the trajectory forms: its past is in the trajectory.
//!
//! # Conventions
//!
//! As in [`crate::wavelet`]: frequencies and bandwidth are in cycles per time
//! unit, and an observable `A·cos(2π·f·t + p)` gives the coefficient
//! `(A/2)·exp(i·p)` at the state where `t = 0`. For a map, set
//! [`WaveletConfig::dt`] to the time one step advances: 1 for a discrete map
//! (frequencies in cycles per iteration), the sampling interval for an
//! [`Rk4Flow`](crate::Rk4Flow) or [`LorenzFlow`](crate::LorenzFlow).
//!
//! # Reference
//!
//! Mezić (2026), *Fleeting Coherence in Chaotic Dynamics*, arXiv:2612.16325,
//! sections 3.4–3.5 and Appendix E.1.

use std::f64::consts::PI;

use faer::Mat;
use rayon::prelude::*;

use crate::harmonic::Observable;
use crate::maps::MapFn;
use crate::types::{DmdError, C64};
use crate::utils::validate_matrix;
use crate::wavelet::{
    check_config, check_frequency, half_window_samples, modulate, remove_mean, sample_envelope,
    Boundary, FilterPlan, WaveletConfig, WaveletKernel,
};

/// Kernels for this many bytes of frequencies are held at once by
/// [`iconfa_map`]; beyond it the frequencies are processed in groups.
const KERNEL_BUDGET_BYTES: usize = 1 << 28;

/// Bisection steps when locating a crossing: enough to resolve its position
/// between two samples to the last bit.
const CROSSING_BISECTIONS: usize = 60;

/// Which way a trajectory must pass through a [`Section`] to be counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossingDirection {
    /// The coordinate is rising through the level.
    Increasing,
    /// The coordinate is falling through the level.
    Decreasing,
    /// Both.
    Either,
}

/// A section of state space: the plane where one coordinate takes a given
/// value, crossed in a given direction.
///
/// For the Lorenz system, `Section { coordinate: 2, level: 27.0, direction:
/// CrossingDirection::Decreasing }` is the plane `z = 27` crossed downward.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Section {
    /// Row of the state matrix that defines the plane.
    pub coordinate: usize,
    /// Value of that coordinate on the plane.
    pub level: f64,
    /// Direction of crossing to keep.
    pub direction: CrossingDirection,
}

/// Result of [`iconfa_section`] or [`iconfa_map`]: a complex coefficient for
/// each frequency at each initial condition.
#[derive(Debug, Clone)]
pub struct IconfaResult {
    /// Complex coefficients (n_freq × n_points): `coefficients[j][i]` is
    /// frequency `freqs[j]` at initial condition `i`.
    pub coefficients: Vec<Vec<C64>>,
    /// Initial conditions, one per column (n_dim × n_points). For a section
    /// these are the interpolated crossing states, in order of time.
    pub states: Mat<f64>,
    /// Time of each crossing, measured from the first sample of the
    /// trajectory. `None` for [`iconfa_map`], whose initial conditions are
    /// not on a common time axis.
    pub times: Option<Vec<f64>>,
    /// Centre frequencies (cycles per time unit).
    pub freqs: Vec<f64>,
    /// Filter bandwidth, the same at every frequency (cycles per time unit).
    pub bandwidth: f64,
    /// Filter shape.
    pub kernel: WaveletKernel,
    /// Time between samples, or advanced by one step of the map.
    pub dt: f64,
    /// Kernel half-window `M` in samples; the kernel has `2M + 1` taps.
    pub half_window_samples: usize,
    /// Nominal (narrow-band) effective spectral width in cycles per time
    /// unit; see [`WaveletKernel::effective_width`].
    pub effective_width: f64,
    /// Mean removed from the observable at each initial condition: the mean
    /// of the record for a section (the same for every point), the mean over
    /// the kernel window for [`iconfa_map`]. Zeros when `center` is off.
    pub means: Vec<f64>,
    /// Number of initial conditions.
    pub n_points: usize,
}

impl IconfaResult {
    /// Number of frequencies.
    pub fn n_freqs(&self) -> usize {
        self.freqs.len()
    }

    /// Magnitudes `|φ|` (n_freq × n_points), the quantity usually plotted.
    pub fn magnitudes(&self) -> Vec<Vec<f64>> {
        self.coefficients
            .iter()
            .map(|row| row.iter().map(|c| c.norm()).collect())
            .collect()
    }
}

/// Result of [`iconfa_grid`]: one frequency over a 2D grid of initial
/// conditions.
#[derive(Debug, Clone)]
pub struct IconfaGridResult {
    /// `|φ|` over the grid (resolution × resolution): `magnitude[i][j]` is the
    /// initial condition `(x_coords[i], y_coords[j])`.
    pub magnitude: Vec<Vec<f64>>,
    /// `arg(φ)` over the grid, laid out the same way.
    pub phase: Vec<Vec<f64>>,
    /// X-axis grid coordinates.
    pub x_coords: Vec<f64>,
    /// Y-axis grid coordinates.
    pub y_coords: Vec<f64>,
    /// Centre frequency (cycles per time unit).
    pub freq: f64,
    /// Filter bandwidth (cycles per time unit).
    pub bandwidth: f64,
    /// Filter shape.
    pub kernel: WaveletKernel,
    /// Time advanced by one step of the map.
    pub dt: f64,
    /// Kernel half-window `M` in steps: each grid point uses `M` steps forward
    /// and `M` back.
    pub half_window_samples: usize,
    /// Nominal (narrow-band) effective spectral width in cycles per time unit.
    pub effective_width: f64,
    /// Observable used.
    pub observable: String,
}

/// Wavelet coefficients at the points where a trajectory crosses a section.
///
/// The observable `signal` is filtered along the trajectory at each of
/// `freqs`, and the coefficients are interpolated to the instants at which
/// the trajectory `states` passes through `section`. The result holds the
/// crossing states and a frequency × crossing array of coefficients: for each
/// initial condition on the section, how strongly each frequency is
/// expressed there.
///
/// Crossings are located by cubic interpolation through the four samples
/// around them, which also gives the crossing states. The coefficients are
/// interpolated the same way after their carrier `exp(i·2π·freq·t)` is
/// divided out, so the interpolation error depends on the bandwidth and not
/// on the centre frequency. Both need the trajectory to be sampled finely
/// enough to look smooth between samples; for the Lorenz system a sampling
/// interval of 0.02 time units places crossings to better than `1e-3`.
///
/// Only crossings with a complete kernel window are kept, so none come from
/// the first or last half-window of the record.
///
/// # Arguments
/// * `states` - Trajectory (n_dim × n_time), uniformly sampled.
/// * `signal` - Observable along the same trajectory (length n_time). It need
///   not be one of the state coordinates.
/// * `section` - The plane to cross and the direction of crossing.
/// * `freqs` - Centre frequencies in cycles per time unit.
/// * `config` - Kernel, bandwidth, sampling interval and window. `boundary`
///   must be [`Boundary::Valid`]; `stride` is not used.
///
/// # Errors
/// [`DmdError::InvalidInput`] if the inputs are inconsistent, a band does not
/// fit below the Nyquist frequency, the record is shorter than the kernel, or
/// the trajectory never crosses the section where the window is complete.
///
/// # Example
/// ```
/// use koopman_dmd::{
///     generate_trajectory, iconfa_section, CrossingDirection, LorenzFlow, Section,
///     WaveletConfig,
/// };
///
/// // A Lorenz trajectory sampled every 0.02 time units, and its x coordinate.
/// let flow = LorenzFlow { dt: 0.02, ..LorenzFlow::default() };
/// let states = generate_trajectory(&[1.0, 1.0, 1.0], &flow, 10_000);
/// let x: Vec<f64> = (0..states.ncols()).map(|k| states[(0, k)]).collect();
///
/// // Where the trajectory passes down through the plane z = 27, how strongly
/// // is each of three frequencies expressed?
/// let section = Section {
///     coordinate: 2,
///     level: 27.0,
///     direction: CrossingDirection::Decreasing,
/// };
/// let config = WaveletConfig { dt: 0.02, ..WaveletConfig::new(0.05) };
/// let result = iconfa_section(&states, &x, &section, &[0.4, 0.6, 0.8], &config).unwrap();
///
/// assert!(result.n_points > 100);
/// assert_eq!(result.coefficients.len(), 3);
/// assert_eq!(result.coefficients[0].len(), result.n_points);
/// // Every initial condition lies on the plane.
/// assert!((0..result.n_points).all(|i| result.states[(2, i)] == 27.0));
/// ```
pub fn iconfa_section(
    states: &Mat<f64>,
    signal: &[f64],
    section: &Section,
    freqs: &[f64],
    config: &WaveletConfig,
) -> Result<IconfaResult, DmdError> {
    validate_matrix(states, 1, 1)?;
    let n = states.ncols();
    let n_dim = states.nrows();
    if signal.len() != n {
        return Err(DmdError::InvalidInput(format!(
            "signal has {} samples but the trajectory has {n} states",
            signal.len()
        )));
    }
    if signal.iter().any(|v| !v.is_finite()) {
        return Err(DmdError::InvalidInput(
            "signal contains NaN or Inf values".into(),
        ));
    }
    if section.coordinate >= n_dim {
        return Err(DmdError::InvalidInput(format!(
            "section coordinate {} is out of range for states with {n_dim} rows",
            section.coordinate
        )));
    }
    if !section.level.is_finite() {
        return Err(DmdError::InvalidInput(format!(
            "section level must be finite, got {}",
            section.level
        )));
    }
    check_frequencies(freqs, config)?;
    if config.boundary != Boundary::Valid {
        return Err(DmdError::InvalidInput(
            "iconfa_section needs Boundary::Valid: a crossing is kept only if its whole kernel \
             window lies inside the record"
                .into(),
        ));
    }

    let m = half_window_samples(config)?;
    // A crossing between samples k and k + 1 is interpolated from samples
    // k - 1 ..= k + 2, each of which needs a complete window.
    if n < 2 * m + 4 {
        return Err(DmdError::InvalidInput(format!(
            "record has {n} samples but the {} kernel at bandwidth {} needs a half-window of {m} \
             samples ({} time units) on each side of a crossing, so at least {} samples; pass a \
             shorter `half_window` or a larger `bandwidth`",
            config.kernel.name(),
            config.bandwidth,
            m as f64 * config.dt,
            2 * m + 4
        )));
    }

    let level = section.level;
    let offset = |k: usize| states[(section.coordinate, k)] - level;
    let mut crossings: Vec<Crossing> = Vec::new();
    for k in m + 1..=n - m - 3 {
        let (before, after) = (offset(k), offset(k + 1));
        let rising = before < 0.0 && after >= 0.0;
        let falling = before > 0.0 && after <= 0.0;
        let wanted = match section.direction {
            CrossingDirection::Increasing => rising,
            CrossingDirection::Decreasing => falling,
            CrossingDirection::Either => rising || falling,
        };
        if wanted {
            let theta = cubic_root([offset(k - 1), before, after, offset(k + 2)]);
            crossings.push(Crossing {
                k,
                theta,
                weights: cubic_weights(theta),
            });
        }
    }
    if crossings.is_empty() {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in m + 1..=n - m - 2 {
            let v = states[(section.coordinate, k)];
            lo = lo.min(v);
            hi = hi.max(v);
        }
        // Worded without the coordinate's index, which the R binding counts
        // from one.
        return Err(DmdError::InvalidInput(format!(
            "the trajectory does not cross the section level {level} in the requested direction \
             where the kernel window is complete; there the section coordinate ranges over \
             [{lo}, {hi}]"
        )));
    }
    let n_points = crossings.len();

    // Crossing states and times, from the same cubic.
    let mut crossing_states = Mat::<f64>::zeros(n_dim, n_points);
    let mut times = Vec::with_capacity(n_points);
    for (i, crossing) in crossings.iter().enumerate() {
        for row in 0..n_dim {
            crossing_states[(row, i)] = (0..4)
                .map(|q| crossing.weights[q] * states[(row, crossing.k + q - 1)])
                .sum();
        }
        crossing_states[(section.coordinate, i)] = level;
        times.push((crossing.k as f64 + crossing.theta) * config.dt);
    }

    // The coefficients are needed at four samples per crossing and nowhere
    // else, which decides between direct summation and the FFT.
    let samples: Vec<usize> = crossings
        .iter()
        .flat_map(|c| [c.k - 1, c.k, c.k + 1, c.k + 2])
        .collect();
    let every_sample = WaveletConfig {
        stride: 1,
        ..config.clone()
    };
    let plan = FilterPlan::for_samples(n, &every_sample, samples.len())?;
    let mut x = signal.to_vec();
    let mean = remove_mean(&mut x, config.center);
    let x_hat = plan.spectrum(&x);

    let coefficients: Vec<Vec<C64>> = freqs
        .par_iter()
        .map(|&freq| {
            let values = plan.filter_at(&x, x_hat.as_deref(), plan.kernel(freq), &samples);
            // Divide the carrier out of the four samples, interpolate the slow
            // envelope, and put the carrier back at the crossing time.
            let step = 2.0 * PI * freq * config.dt;
            crossings
                .iter()
                .zip(values.chunks_exact(4))
                .map(|(crossing, stencil)| {
                    let mut envelope = C64::zero();
                    for q in 0..4 {
                        envelope +=
                            stencil[q] * unit(-step * (q as f64 - 1.0)) * crossing.weights[q];
                    }
                    envelope * unit(step * crossing.theta)
                })
                .collect()
        })
        .collect();

    Ok(IconfaResult {
        coefficients,
        states: crossing_states,
        times: Some(times),
        freqs: freqs.to_vec(),
        bandwidth: config.bandwidth,
        kernel: config.kernel,
        dt: config.dt,
        half_window_samples: m,
        effective_width: config.kernel.effective_width(config.bandwidth),
        means: vec![mean; n_points],
        n_points,
    })
}

/// Wavelet coefficients at chosen initial conditions of a map.
///
/// From each initial condition the map is iterated `M` steps forward and `M`
/// steps backward, `M` being the kernel half-window, the observable is
/// evaluated along that orbit, and the kernel is applied with the initial
/// condition at its centre. The result is the filtered observable as a
/// function on state space, sampled at the states you chose.
///
/// With `center` on, the mean of the observable over each window is removed
/// before filtering, as the record mean is in
/// [`wavelet_filter`](crate::wavelet_filter). With it off, the coefficient
/// equals what [`wavelet_scalogram`](crate::wavelet_scalogram) (also
/// uncentred) gives at that state on any trajectory passing through it.
///
/// # When backward iteration can be trusted
///
/// The map must have an inverse ([`MapFn::step_back`]). For an
/// area-preserving map or a conservative flow the backward orbit is as well
/// behaved as the forward one. A dissipative system expands backward in time:
/// rounding errors grow until the backward orbit leaves the attractor, after
/// a few dozen iterations of the Hénon map or a few time units of the Lorenz
/// flow. An orbit that overflows is reported as an error, but one that has
/// merely strayed is not detected. For such systems filter a forward
/// trajectory with [`wavelet_scalogram`](crate::wavelet_scalogram) or
/// [`iconfa_section`], where the past of each state is known.
///
/// # Arguments
/// * `map` - The map. Set `config.dt` to the time one step advances.
/// * `initial_conditions` - One state per column (n_dim × n_points), with
///   `n_dim` equal to the dimension of the map.
/// * `observable` - Observable to filter.
/// * `freqs` - Centre frequencies in cycles per time unit.
/// * `config` - Kernel, bandwidth, time step and window. `boundary`, `stride`
///   and `method` are not used: every window is complete, and each is summed
///   directly.
///
/// # Errors
/// [`DmdError::InvalidInput`] if the inputs are inconsistent or the map has
/// no inverse; [`DmdError::NumericalError`] if an orbit leaves the finite
/// range.
///
/// # Example
/// ```
/// use koopman_dmd::{iconfa_map, Observable, StandardMap, WaveletConfig};
///
/// let map = StandardMap { epsilon: 0.12 };
/// // Two initial conditions, one per column: the first inside the chain of
/// // three islands around rotation number 1/3, the second well away from it.
/// let mut initial = faer::Mat::<f64>::zeros(2, 2);
/// (initial[(0, 0)], initial[(1, 0)]) = (0.5, 0.36);
/// (initial[(0, 1)], initial[(1, 1)]) = (0.5, 0.15);
///
/// // Frequency 1/3 cycle per iteration, band 0.01 wide.
/// let config = WaveletConfig::new(0.01);
/// let result = iconfa_map(&map, &initial, &Observable::Sin2Pi, &[1.0 / 3.0], &config).unwrap();
///
/// let magnitude = &result.magnitudes()[0];
/// assert!(magnitude[0] > 0.4 && magnitude[1] < 0.001);
/// ```
pub fn iconfa_map(
    map: &(dyn MapFn + Sync),
    initial_conditions: &Mat<f64>,
    observable: &Observable,
    freqs: &[f64],
    config: &WaveletConfig,
) -> Result<IconfaResult, DmdError> {
    iconfa_map_with_budget(
        map,
        initial_conditions,
        observable,
        freqs,
        config,
        KERNEL_BUDGET_BYTES,
    )
}

/// [`iconfa_map`] with an explicit bound on the memory held in kernels.
fn iconfa_map_with_budget(
    map: &(dyn MapFn + Sync),
    initial_conditions: &Mat<f64>,
    observable: &Observable,
    freqs: &[f64],
    config: &WaveletConfig,
    budget: usize,
) -> Result<IconfaResult, DmdError> {
    validate_matrix(initial_conditions, 1, 1)?;
    if initial_conditions.nrows() != map.dim() {
        return Err(DmdError::InvalidInput(format!(
            "initial conditions have {} rows but {} has dimension {}; pass one state per column",
            initial_conditions.nrows(),
            map.name(),
            map.dim()
        )));
    }
    let orbits = orbit_coefficients(map, initial_conditions, observable, freqs, config, budget)?;
    Ok(IconfaResult {
        coefficients: orbits.coefficients,
        states: initial_conditions.clone(),
        times: None,
        freqs: freqs.to_vec(),
        bandwidth: config.bandwidth,
        kernel: config.kernel,
        dt: config.dt,
        half_window_samples: orbits.half_window,
        effective_width: config.kernel.effective_width(config.bandwidth),
        means: orbits.means,
        n_points: initial_conditions.ncols(),
    })
}

/// Wavelet coefficients of one frequency over a 2D grid of initial
/// conditions.
///
/// The finite-bandwidth counterpart of
/// [`mesochronic_compute`](crate::mesochronic_compute). A harmonic time
/// average responds to one frequency exactly and takes a long orbit to
/// converge; this responds to a band around `freq`, from an orbit only as
/// long as the kernel, and so also picks up orbits whose frequency is near
/// `freq` without matching it.
///
/// Each grid point `(x, y)` is used as the first two coordinates of an
/// initial condition, any further coordinates being zero, and is treated as
/// in [`iconfa_map`], whose remarks on backward iteration apply here too.
///
/// The phase follows the convention of [`crate::wavelet`]: for an orbit on
/// which the observable is `A·cos(2π·freq·k + p)`, the coefficient is
/// `(A/2)·exp(i·p)`. A harmonic time average gives the complex conjugate.
///
/// # Arguments
/// * `map` - Map of dimension two or more. Set `config.dt` to the time one
///   step advances (1 for a discrete map).
/// * `x_range`, `y_range` - Grid ranges, end points included.
/// * `resolution` - Grid points per dimension.
/// * `observable` - Observable to filter.
/// * `freq` - Centre frequency in cycles per time unit.
/// * `config` - Kernel, bandwidth, time step and window; see [`iconfa_map`].
///
/// # Example
/// ```
/// use koopman_dmd::{iconfa_grid, Observable, StandardMap, WaveletConfig};
///
/// // Where in the phase space of the standard map is there motion close to
/// // one turn every three iterations?
/// let map = StandardMap { epsilon: 0.12 };
/// let grid = iconfa_grid(
///     &map,
///     (0.0, 1.0),
///     (0.2, 0.45),
///     16,
///     &Observable::Sin2Pi,
///     1.0 / 3.0,
///     &WaveletConfig::new(0.01),
/// )
/// .unwrap();
/// assert_eq!(grid.magnitude.len(), 16);
/// assert_eq!(grid.magnitude[0].len(), 16);
/// ```
pub fn iconfa_grid(
    map: &(dyn MapFn + Sync),
    x_range: (f64, f64),
    y_range: (f64, f64),
    resolution: usize,
    observable: &Observable,
    freq: f64,
    config: &WaveletConfig,
) -> Result<IconfaGridResult, DmdError> {
    if resolution < 2 {
        return Err(DmdError::InvalidInput(
            "resolution must be at least 2".into(),
        ));
    }
    if ![x_range.0, x_range.1, y_range.0, y_range.1]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(DmdError::InvalidInput("grid ranges must be finite".into()));
    }
    if map.dim() < 2 {
        return Err(DmdError::InvalidInput(format!(
            "{} has dimension {}; a grid of initial conditions needs at least two coordinates",
            map.name(),
            map.dim()
        )));
    }

    let axis = |range: (f64, f64)| -> Vec<f64> {
        (0..resolution)
            .map(|i| range.0 + (range.1 - range.0) * i as f64 / (resolution - 1) as f64)
            .collect()
    };
    let (x_coords, y_coords) = (axis(x_range), axis(y_range));
    let mut initial = Mat::<f64>::zeros(map.dim(), resolution * resolution);
    for (i, &x) in x_coords.iter().enumerate() {
        for (j, &y) in y_coords.iter().enumerate() {
            initial[(0, i * resolution + j)] = x;
            initial[(1, i * resolution + j)] = y;
        }
    }

    let orbits = orbit_coefficients(
        map,
        &initial,
        observable,
        &[freq],
        config,
        KERNEL_BUDGET_BYTES,
    )?;
    let row = &orbits.coefficients[0];
    let layout = |value: fn(&C64) -> f64| -> Vec<Vec<f64>> {
        row.chunks_exact(resolution)
            .map(|line| line.iter().map(value).collect())
            .collect()
    };

    Ok(IconfaGridResult {
        magnitude: layout(|c| c.norm()),
        phase: layout(|c| c.arg()),
        x_coords,
        y_coords,
        freq,
        bandwidth: config.bandwidth,
        kernel: config.kernel,
        dt: config.dt,
        half_window_samples: orbits.half_window,
        effective_width: config.kernel.effective_width(config.bandwidth),
        observable: observable.name().to_string(),
    })
}

// ----------------------------------------------------------------------------
// Internals
// ----------------------------------------------------------------------------

fn check_frequencies(freqs: &[f64], config: &WaveletConfig) -> Result<(), DmdError> {
    if freqs.is_empty() {
        return Err(DmdError::InvalidInput("need at least one frequency".into()));
    }
    check_config(config)?;
    for &freq in freqs {
        check_frequency(freq, config)?;
    }
    Ok(())
}

/// A crossing between samples `k` and `k + 1`, at `k + theta`, with the
/// weights that interpolate samples `k - 1 ..= k + 2` to it.
struct Crossing {
    k: usize,
    theta: f64,
    weights: [f64; 4],
}

/// `exp(i·angle)`.
fn unit(angle: f64) -> C64 {
    C64::new(angle.cos(), angle.sin())
}

/// Weights of the cubic through values at positions -1, 0, 1, 2, evaluated at
/// position `theta`.
fn cubic_weights(theta: f64) -> [f64; 4] {
    let t = theta;
    [
        -t * (t - 1.0) * (t - 2.0) / 6.0,
        (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0,
        -(t + 1.0) * t * (t - 2.0) / 2.0,
        (t + 1.0) * t * (t - 1.0) / 6.0,
    ]
}

/// Where the cubic through `values` (at positions -1, 0, 1, 2) vanishes
/// between positions 0 and 1, given that it changes sign there.
fn cubic_root(values: [f64; 4]) -> f64 {
    if values[2] == 0.0 {
        return 1.0;
    }
    let at = |theta: f64| -> f64 {
        let w = cubic_weights(theta);
        (0..4).map(|q| w[q] * values[q]).sum()
    };
    let negative_at_zero = values[1] < 0.0;
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..CROSSING_BISECTIONS {
        let mid = 0.5 * (lo + hi);
        let value = at(mid);
        if value == 0.0 {
            return mid;
        }
        if (value < 0.0) == negative_at_zero {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// What [`orbit_coefficients`] returns.
struct OrbitCoefficients {
    /// Coefficients (n_freq × n_points).
    coefficients: Vec<Vec<C64>>,
    /// Mean removed from each orbit window.
    means: Vec<f64>,
    /// Kernel half-window in steps.
    half_window: usize,
}

/// Coefficients for orbits iterated both ways from the columns of
/// `initial_conditions`.
fn orbit_coefficients(
    map: &(dyn MapFn + Sync),
    initial_conditions: &Mat<f64>,
    observable: &Observable,
    freqs: &[f64],
    config: &WaveletConfig,
    budget: usize,
) -> Result<OrbitCoefficients, DmdError> {
    check_frequencies(freqs, config)?;
    let n_dim = initial_conditions.nrows();
    let n_points = initial_conditions.ncols();
    if n_dim < 2 && matches!(observable, Observable::SinPiXY | Observable::CosPiXY) {
        return Err(DmdError::InvalidInput(format!(
            "observable {} reads two coordinates but the state has {n_dim}",
            observable.name()
        )));
    }
    let m = half_window_samples(config)?;
    let envelope = sample_envelope(config, m)?;
    let taps = 2 * m + 1;

    let point = |i: usize| -> Vec<f64> { (0..n_dim).map(|r| initial_conditions[(r, i)]).collect() };
    if map.step_back(&point(0)).is_none() {
        return Err(DmdError::InvalidInput(format!(
            "{} provides no inverse map, and the kernel needs the states before an initial \
             condition as well as those after it; filter a forward trajectory with \
             `wavelet_scalogram` or `iconfa_section` instead",
            map.name()
        )));
    }

    // The observable along the orbit through initial condition `i`, the
    // initial condition in the middle, with its mean removed.
    let window = |i: usize| -> Result<(Vec<f64>, f64), DmdError> {
        let start = point(i);
        let mut values = vec![0.0; taps];
        values[m] = observable.eval(&start);
        let mut state = start.clone();
        for l in 1..=m {
            state = map.step(&state);
            values[m + l] = observable.eval(&state);
        }
        let mut state = start.clone();
        for l in 1..=m {
            state = map.step_back(&state).ok_or_else(|| {
                DmdError::InvalidInput(format!(
                    "{} has no inverse at the state reached {l} steps before the initial \
                     condition {start:?}",
                    map.name()
                ))
            })?;
            values[m - l] = observable.eval(&state);
        }
        if let Some(j) = values.iter().position(|v| !v.is_finite()) {
            let (steps, direction) = if j < m {
                (m - j, "backward")
            } else {
                (j - m, "forward")
            };
            return Err(DmdError::NumericalError(format!(
                "the orbit of the initial condition {start:?} under {} left the finite range \
                 {steps} steps {direction}. Backward iteration of a dissipative system is unstable: use a \
                 shorter `half_window` (now {m} steps), or filter a forward trajectory with \
                 `wavelet_scalogram` or `iconfa_section`",
                map.name()
            )));
        }
        let mean = remove_mean(&mut values, config.center);
        Ok((values, mean))
    };

    // Kernels for as many frequencies as the budget allows are held at once;
    // orbits are regenerated for each group, which costs time but not memory.
    let group = (budget / (taps * std::mem::size_of::<C64>())).clamp(1, freqs.len());
    let mut coefficients: Vec<Vec<C64>> = Vec::with_capacity(freqs.len());
    let mut means = vec![0.0; n_points];
    for group_freqs in freqs.chunks(group) {
        let kernels: Vec<Vec<C64>> = group_freqs
            .iter()
            .map(|&freq| modulate(&envelope, freq, config.dt))
            .collect();
        let per_point: Vec<(Vec<C64>, f64)> = (0..n_points)
            .into_par_iter()
            .map(|i| {
                let (values, mean) = window(i)?;
                let row = kernels
                    .iter()
                    .map(|kernel| {
                        let (mut re, mut im) = (0.0, 0.0);
                        for (tap, &v) in kernel.iter().zip(&values) {
                            re += tap.re * v;
                            im += tap.im * v;
                        }
                        C64::new(re, im)
                    })
                    .collect();
                Ok((row, mean))
            })
            .collect::<Result<_, DmdError>>()?;
        for j in 0..group_freqs.len() {
            coefficients.push(per_point.iter().map(|(row, _)| row[j]).collect());
        }
        for (mean, (_, value)) in means.iter_mut().zip(&per_point) {
            *mean = *value;
        }
    }
    Ok(OrbitCoefficients {
        coefficients,
        means,
        half_window: m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::maps::{
        generate_trajectory, ClosureMap, ExtendedStandardMap, HenonMap, LogisticMap, LorenzFlow,
        Rk4Flow, StandardMap,
    };
    use crate::mesochronic::mesochronic_compute;
    use crate::wavelet::{wavelet_kernel, wavelet_scalogram, ConvMethod};

    /// Deterministic pseudo-random values in [-0.5, 0.5).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    fn noise(n: usize, mut seed: u64) -> Vec<f64> {
        (0..n).map(|_| lcg(&mut seed)).collect()
    }

    fn row(m: &Mat<f64>, r: usize) -> Vec<f64> {
        (0..m.ncols()).map(|k| m[(r, k)]).collect()
    }

    fn column(m: &Mat<f64>, c: usize) -> Vec<f64> {
        (0..m.nrows()).map(|r| m[(r, c)]).collect()
    }

    fn columns(points: &[Vec<f64>]) -> Mat<f64> {
        let mut m = Mat::<f64>::zeros(points[0].len(), points.len());
        for (c, point) in points.iter().enumerate() {
            for (r, &v) in point.iter().enumerate() {
                m[(r, c)] = v;
            }
        }
        m
    }

    fn median(values: &[f64]) -> f64 {
        let mut v = values.to_vec();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    }

    fn correlation(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
        for (&u, &v) in a.iter().zip(b) {
            sab += (u - ma) * (v - mb);
            saa += (u - ma).powi(2);
            sbb += (v - mb).powi(2);
        }
        sab / (saa * sbb).sqrt()
    }

    /// Response of sampled kernel taps to a unit complex tone at `freq`.
    fn kernel_response(taps: &[C64], freq: f64, dt: f64) -> C64 {
        let m = (taps.len() - 1) / 2;
        let mut sum = C64::zero();
        for (j, &tap) in taps.iter().enumerate() {
            sum += tap * unit(2.0 * PI * freq * (j as f64 - m as f64) * dt);
        }
        sum
    }

    /// A Lorenz trajectory (3 × n) sampled every `dt`, transient discarded.
    fn lorenz(n: usize, dt: f64, substeps: usize) -> Mat<f64> {
        let flow = LorenzFlow {
            dt,
            substeps,
            ..LorenzFlow::default()
        };
        let mut state = vec![1.0, 1.0, 1.0];
        for _ in 0..(100.0 / dt).round() as usize {
            state = flow.step(&state);
        }
        generate_trajectory(&state, &flow, n - 1)
    }

    const Z_DOWN: Section = Section {
        coordinate: 2,
        level: 27.0,
        direction: CrossingDirection::Decreasing,
    };

    // ------------------------------------------------------------------
    // Sections
    // ------------------------------------------------------------------

    #[test]
    fn test_cubic_interpolation_is_exact_for_cubics() {
        let cubic = |t: f64| 0.3 - 1.1 * t + 0.7 * t * t - 0.2 * t * t * t;
        let values = [cubic(-1.0), cubic(0.0), cubic(1.0), cubic(2.0)];
        for theta in [0.0, 0.25, 0.5, 0.9, 1.0] {
            let w = cubic_weights(theta);
            let value: f64 = (0..4).map(|q| w[q] * values[q]).sum();
            assert!((value - cubic(theta)).abs() < 1e-14);
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        }
        // This cubic is positive at 0 and negative at 1.
        let theta = cubic_root(values);
        assert!(theta > 0.0 && theta < 1.0);
        assert!(cubic(theta).abs() < 1e-14);
        // A crossing exactly on the later sample.
        assert_eq!(cubic_root([-2.0, -1.0, 0.0, 1.0]), 1.0);
    }

    #[test]
    fn test_section_matches_exact_values_on_analytic_trajectory() {
        // A trajectory and an observable given by formulas, so that crossing
        // times and the coefficients there are known without interpolation.
        let dt = 0.05;
        let n = 4001;
        let big_omega = 0.9;
        let a = |t: f64| (big_omega * t + 0.3).cos();
        let b = |t: f64| (1.37 * t).sin() + 0.5 * (big_omega * t + 0.3).cos();
        // Two tones share the first band, so its envelope beats.
        let tones = [(1.0, 0.31, 0.4), (0.6, 0.35, -1.1), (0.3, 0.9, 0.0)];
        let signal_at = |t: f64| -> f64 {
            tones
                .iter()
                .map(|&(amp, f, p)| amp * (2.0 * PI * f * t + p).cos())
                .sum()
        };
        let mut states = Mat::<f64>::zeros(2, n);
        let mut signal = vec![0.0; n];
        for k in 0..n {
            let t = k as f64 * dt;
            states[(0, k)] = a(t);
            states[(1, k)] = b(t);
            signal[k] = signal_at(t);
        }
        let section = Section {
            coordinate: 0,
            level: 0.25,
            direction: CrossingDirection::Increasing,
        };
        let freqs = [0.33, 0.9];
        let config = WaveletConfig {
            dt,
            center: false,
            ..WaveletConfig::new(0.05)
        };
        let result = iconfa_section(&states, &signal, &section, &freqs, &config).unwrap();
        let m = result.half_window_samples;
        assert_eq!(m, 386);

        // cos(Ωt + 0.3) rises through 0.25 where Ωt + 0.3 = 2πj − acos(0.25).
        let (first, last) = ((m + 1) as f64 * dt, (n - m - 2) as f64 * dt);
        let expected: Vec<f64> = (0..40)
            .map(|j| (2.0 * PI * j as f64 - 0.25f64.acos() - 0.3) / big_omega)
            .filter(|&t| t > first && t < last)
            .collect();
        assert_eq!(result.n_points, expected.len());
        assert!(expected.len() > 20);
        assert_eq!(result.n_freqs(), 2);
        assert_eq!(result.means, vec![0.0; result.n_points]);

        let times = result.times.as_ref().unwrap();
        let (mut worst_time, mut worst_state, mut worst_coefficient): (f64, f64, f64) =
            (0.0, 0.0, 0.0);
        for (i, &t) in expected.iter().enumerate() {
            worst_time = worst_time.max((times[i] - t).abs());
            assert_eq!(result.states[(0, i)], 0.25);
            worst_state = worst_state.max((result.states[(1, i)] - b(t)).abs());
        }
        for (j, &freq) in freqs.iter().enumerate() {
            let taps = wavelet_kernel(freq, &config).unwrap();
            for (i, &t) in expected.iter().enumerate() {
                // What the kernel gives on samples of the tones centred at t.
                let mut exact = C64::zero();
                for &(amp, f, p) in &tones {
                    let angle = 2.0 * PI * f * t + p;
                    exact += kernel_response(&taps, f, dt) * unit(angle) * (0.5 * amp);
                    exact += kernel_response(&taps, -f, dt) * unit(-angle) * (0.5 * amp);
                }
                worst_coefficient =
                    worst_coefficient.max((result.coefficients[j][i] - exact).norm());
            }
        }
        // Measured: 2.7e-8, 5.0e-7 and 4.0e-8. The state error is that of a
        // cubic through samples of sin(1.37t) at this spacing.
        assert!(worst_time < 1e-6, "time {worst_time}");
        assert!(worst_state < 2e-6, "state {worst_state}");
        assert!(worst_coefficient < 1e-6, "coefficient {worst_coefficient}");
        // The magnitudes are of order the tone amplitudes, not zero.
        assert!(result.magnitudes()[0].iter().all(|&v| v > 0.1 && v < 0.9));
    }

    #[test]
    fn test_crossing_on_a_sample_returns_that_sample() {
        // A sawtooth that passes through zero exactly on a sample.
        let n = 1200;
        let mut states = Mat::<f64>::zeros(2, n);
        let other = noise(n, 3);
        for k in 0..n {
            states[(0, k)] = (k % 40) as f64 - 20.0;
            states[(1, k)] = other[k];
        }
        let signal = noise(n, 11);
        let section = Section {
            coordinate: 0,
            level: 0.0,
            direction: CrossingDirection::Increasing,
        };
        let freqs = [0.1, 0.23];
        let config = WaveletConfig::new(0.02);
        let result = iconfa_section(&states, &signal, &section, &freqs, &config).unwrap();
        let direct = wavelet_scalogram(&signal, &freqs, &config).unwrap();
        assert_eq!(result.half_window_samples, direct.half_window_samples);
        assert!(result.n_points > 20);
        let times = result.times.as_ref().unwrap();
        for i in 0..result.n_points {
            let k = times[i].round() as usize;
            assert_eq!(times[i], k as f64);
            assert_eq!(k % 40, 20);
            assert_eq!(result.states[(1, i)], other[k]);
            assert_eq!(result.means[i], direct.mean);
            for j in 0..2 {
                let expected = direct.coefficients[j][k - direct.first_index];
                assert!((result.coefficients[j][i] - expected).norm() < 1e-14);
            }
        }
    }

    #[test]
    fn test_section_directions_and_complete_windows() {
        let n = 3000;
        let period = 37.3;
        let mut states = Mat::<f64>::zeros(1, n);
        for k in 0..n {
            states[(0, k)] = (2.0 * PI * k as f64 / period).sin();
        }
        let signal = noise(n, 5);
        let config = WaveletConfig {
            half_window: Some(200.0),
            ..WaveletConfig::new(0.02)
        };
        let run = |direction| {
            let section = Section {
                coordinate: 0,
                level: 0.3,
                direction,
            };
            iconfa_section(&states, &signal, &section, &[0.1], &config).unwrap()
        };
        let up = run(CrossingDirection::Increasing);
        let down = run(CrossingDirection::Decreasing);
        let both = run(CrossingDirection::Either);
        assert_eq!(both.n_points, up.n_points + down.n_points);
        // One crossing each way per period, over the part with full windows.
        let periods = (n - 2 * 200) as f64 / period;
        for result in [&up, &down] {
            assert!((result.n_points as f64 - periods).abs() <= 1.0);
        }

        // sin rises through 0.3 at phase asin(0.3) and falls at π − asin(0.3).
        let phase = |t: f64| (2.0 * PI * t / period).rem_euclid(2.0 * PI);
        for &t in up.times.as_ref().unwrap() {
            assert!((phase(t) - 0.3f64.asin()).abs() < 1e-4);
        }
        for &t in down.times.as_ref().unwrap() {
            assert!((phase(t) - (PI - 0.3f64.asin())).abs() < 1e-4);
        }
        // In order of time, each with its whole window inside the record.
        let times = both.times.as_ref().unwrap();
        assert!(times.windows(2).all(|w| w[0] < w[1]));
        assert!(times[0] >= 201.0 && *times.last().unwrap() <= (n - 202) as f64);

        // A level the trajectory never reaches.
        let section = Section {
            coordinate: 0,
            level: 1.5,
            direction: CrossingDirection::Either,
        };
        let err = iconfa_section(&states, &signal, &section, &[0.1], &config).unwrap_err();
        assert!(err.to_string().contains("does not cross"), "{err}");
    }

    #[test]
    fn test_section_methods_agree_and_stride_is_not_used() {
        let states = lorenz(6001, 0.02, 4);
        let signal = row(&states, 0);
        let freqs = [0.3, 0.64, 0.9];
        let base = WaveletConfig {
            dt: 0.02,
            ..WaveletConfig::new(0.08)
        };
        let run = |method, stride| {
            let config = WaveletConfig {
                method,
                stride,
                ..base.clone()
            };
            iconfa_section(&states, &signal, &Z_DOWN, &freqs, &config).unwrap()
        };
        let direct = run(ConvMethod::Direct, 1);
        assert!(direct.n_points > 50);
        for other in [
            run(ConvMethod::Fft, 1),
            run(ConvMethod::Auto, 1),
            run(ConvMethod::Auto, 7),
        ] {
            assert_eq!(other.n_points, direct.n_points);
            assert_eq!(other.times, direct.times);
            let mut worst: f64 = 0.0;
            for j in 0..freqs.len() {
                for i in 0..direct.n_points {
                    worst =
                        worst.max((other.coefficients[j][i] - direct.coefficients[j][i]).norm());
                }
            }
            assert!(worst < 1e-11, "methods differ by {worst}");
        }
    }

    #[test]
    fn test_lorenz_section_crossings_are_accurate() {
        let dt = 0.02;
        let states = lorenz(20_001, dt, 20);
        let signal = row(&states, 0);
        let config = WaveletConfig {
            dt,
            ..WaveletConfig::new(0.05)
        };
        let result = iconfa_section(&states, &signal, &Z_DOWN, &[0.64158], &config).unwrap();
        let flow = LorenzFlow::default();
        let times = result.times.as_ref().unwrap();
        // About one downward crossing per turn around a lobe.
        assert!(result.n_points > 300 && result.n_points < 700);

        let (mut worst, mut worst_linear): (f64, f64) = (0.0, 0.0);
        for i in 0..result.n_points {
            let point = [
                result.states[(0, i)],
                result.states[(1, i)],
                result.states[(2, i)],
            ];
            assert_eq!(point[2], 27.0);
            // Going down.
            assert!(flow.field(point)[2] < 0.0);

            // The true crossing: integrate from the sample before it with a
            // fine step, and bisect on the time at which z reaches 27.
            let k = (times[i] / dt).floor() as usize;
            let from = column(&states, k);
            let advance = |span: f64| -> Vec<f64> {
                LorenzFlow {
                    dt: span,
                    substeps: 40,
                    ..LorenzFlow::default()
                }
                .step(&from)
            };
            let (mut lo, mut hi) = (0.0, dt);
            for _ in 0..50 {
                let mid = 0.5 * (lo + hi);
                if advance(mid)[2] > 27.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let exact = advance(0.5 * (lo + hi));
            for r in 0..2 {
                worst = worst.max((point[r] - exact[r]).abs());
            }
            // What a straight line between the two samples would have given.
            let (z0, z1) = (states[(2, k)], states[(2, k + 1)]);
            let theta = (z0 - 27.0) / (z0 - z1);
            for r in 0..2 {
                let linear = (1.0 - theta) * states[(r, k)] + theta * states[(r, k + 1)];
                worst_linear = worst_linear.max((linear - exact[r]).abs());
            }
        }
        // Measured: 6.5e-4 with the cubic, 1.5e-2 with a straight line.
        assert!(worst < 2e-3, "crossing state error {worst}");
        assert!(worst_linear > 10.0 * worst);
    }

    #[test]
    fn test_section_validation() {
        let n = 400;
        let mut states = Mat::<f64>::zeros(2, n);
        for k in 0..n {
            states[(0, k)] = (0.2 * k as f64).sin();
            states[(1, k)] = (0.2 * k as f64).cos();
        }
        let signal = row(&states, 1);
        let section = Section {
            coordinate: 0,
            level: 0.0,
            direction: CrossingDirection::Either,
        };
        let config = WaveletConfig {
            half_window: Some(50.0),
            ..WaveletConfig::new(0.05)
        };
        assert!(iconfa_section(&states, &signal, &section, &[0.1], &config).is_ok());

        let invalid = |result: Result<IconfaResult, DmdError>, needle: &str| {
            let err = result.unwrap_err();
            assert!(matches!(err, DmdError::InvalidInput(_)), "{err}");
            assert!(err.to_string().contains(needle), "{err}");
        };
        invalid(
            iconfa_section(&states, &signal[..n - 1], &section, &[0.1], &config),
            "samples",
        );
        let mut bad = signal.clone();
        bad[7] = f64::NAN;
        invalid(
            iconfa_section(&states, &bad, &section, &[0.1], &config),
            "NaN",
        );
        invalid(
            iconfa_section(
                &states,
                &signal,
                &Section {
                    coordinate: 2,
                    ..section
                },
                &[0.1],
                &config,
            ),
            "out of range",
        );
        invalid(
            iconfa_section(
                &states,
                &signal,
                &Section {
                    level: f64::NAN,
                    ..section
                },
                &[0.1],
                &config,
            ),
            "level",
        );
        invalid(
            iconfa_section(&states, &signal, &section, &[], &config),
            "frequency",
        );
        invalid(
            iconfa_section(&states, &signal, &section, &[0.49], &config),
            "Nyquist",
        );
        invalid(
            iconfa_section(
                &states,
                &signal,
                &section,
                &[0.1],
                &WaveletConfig {
                    boundary: Boundary::ZeroPad,
                    ..config.clone()
                },
            ),
            "Boundary::Valid",
        );
        // Long enough for the kernel alone (2M + 1) but not for a crossing.
        let short = WaveletConfig {
            half_window: Some(199.0),
            ..config.clone()
        };
        invalid(
            iconfa_section(&states, &signal, &section, &[0.1], &short),
            "at least 402 samples",
        );
    }

    // ------------------------------------------------------------------
    // Chosen initial conditions
    // ------------------------------------------------------------------

    #[test]
    fn test_map_matches_scalogram_along_a_trajectory() {
        // A regular orbit of the standard map; the coefficient at a state must
        // not depend on whether its past was recorded or recomputed.
        let map = StandardMap { epsilon: 0.12 };
        let observable = Observable::Sin2Pi;
        let trajectory = generate_trajectory(&[0.3, 0.35], &map, 400);
        let signal: Vec<f64> = (0..trajectory.ncols())
            .map(|k| observable.eval(&column(&trajectory, k)))
            .collect();
        let freqs = [0.2, 1.0 / 3.0];
        let config = WaveletConfig {
            center: false,
            ..WaveletConfig::new(0.02)
        };
        let along = wavelet_scalogram(&signal, &freqs, &config).unwrap();
        let m = along.half_window_samples;
        assert_eq!(m, 48);

        let picks = [m, 97, 200, 311, 400 - m];
        let initial = columns(&picks.map(|k| column(&trajectory, k)));
        let result = iconfa_map(&map, &initial, &observable, &freqs, &config).unwrap();
        assert_eq!(result.half_window_samples, m);
        assert_eq!(result.n_points, picks.len());
        assert!(result.times.is_none());
        assert_eq!(result.means, vec![0.0; picks.len()]);
        let mut worst: f64 = 0.0;
        for j in 0..freqs.len() {
            for (i, &k) in picks.iter().enumerate() {
                let expected = along.coefficients[j][k - along.first_index];
                worst = worst.max((result.coefficients[j][i] - expected).norm());
            }
        }
        assert!(worst < 1e-10, "differs by {worst}");

        // Centring removes the mean of each window.
        let centred = iconfa_map(
            &map,
            &initial,
            &observable,
            &freqs,
            &WaveletConfig {
                center: true,
                ..config.clone()
            },
        )
        .unwrap();
        for (i, &k) in picks.iter().enumerate() {
            let window = &signal[k - m..=k + m];
            let mean = window.iter().sum::<f64>() / window.len() as f64;
            assert!((centred.means[i] - mean).abs() < 1e-12);
            for (j, &freq) in freqs.iter().enumerate() {
                let taps = wavelet_kernel(freq, &config).unwrap();
                let gain_at_zero = kernel_response(&taps, 0.0, 1.0);
                let expected = result.coefficients[j][i] - gain_at_zero * mean;
                assert!((centred.coefficients[j][i] - expected).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn test_map_gives_the_eigenfunction_of_a_linear_oscillator() {
        // x'' = −ω₀²x: x(t) = Re[(x₀ − i·v₀/ω₀)·exp(iω₀t)], so the coefficient at
        // the oscillator's frequency is (x₀ − i·v₀/ω₀)/2, a Koopman
        // eigenfunction, linear in the state.
        let f0 = 0.25;
        let omega0 = 2.0 * PI * f0;
        let dt = 0.1;
        let flow = Rk4Flow::new(
            move |s: &[f64], ds: &mut [f64]| {
                ds[0] = s[1];
                ds[1] = -omega0 * omega0 * s[0];
            },
            2,
            dt,
            10,
            "oscillator",
        );
        let mut seed = 21;
        let points: Vec<Vec<f64>> = (0..12)
            .map(|_| vec![4.0 * lcg(&mut seed), 4.0 * lcg(&mut seed)])
            .collect();
        let initial = columns(&points);
        let config = WaveletConfig {
            dt,
            unit_discrete_gain: true,
            ..WaveletConfig::new(0.02)
        };
        let result = iconfa_map(&flow, &initial, &Observable::Identity, &[f0], &config).unwrap();
        let mut worst: f64 = 0.0;
        for (i, point) in points.iter().enumerate() {
            let expected = C64::new(0.5 * point[0], -0.5 * point[1] / omega0);
            worst = worst.max((result.coefficients[0][i] - expected).norm());
        }
        // Measured 2.3e-10: the integration error over the half-window.
        assert!(worst < 1e-8, "differs by {worst}");
    }

    #[test]
    fn test_map_needs_an_inverse_that_can_be_followed() {
        let config = WaveletConfig::new(0.01);
        let one = columns(&[vec![0.3]]);
        let err = iconfa_map(
            &LogisticMap::default(),
            &one,
            &Observable::Identity,
            &[0.2],
            &config,
        )
        .unwrap_err();
        assert!(matches!(err, DmdError::InvalidInput(_)));
        assert!(err.to_string().contains("no inverse"), "{err}");
        assert!(err.to_string().contains("wavelet_scalogram"), "{err}");

        // The Hénon map has an inverse, but backward orbits blow up.
        let henon = HenonMap::default();
        let mut state = vec![0.1, 0.1];
        for _ in 0..1000 {
            state = henon.step(&state);
        }
        let on_attractor = columns(&[state]);
        let err = iconfa_map(
            &henon,
            &on_attractor,
            &Observable::Identity,
            &[0.2],
            &config,
        )
        .unwrap_err();
        assert!(matches!(err, DmdError::NumericalError(_)), "{err}");
        assert!(err.to_string().contains("backward"), "{err}");
        // A window short enough to stay on the attractor works.
        let short = WaveletConfig {
            half_window: Some(8.0),
            ..WaveletConfig::new(0.05)
        };
        let result =
            iconfa_map(&henon, &on_attractor, &Observable::Identity, &[0.2], &short).unwrap();
        assert!(result.coefficients[0][0].norm().is_finite());

        // An inverse supplied for a closure is used.
        let rotation = ClosureMap::new(|s: &[f64]| vec![(s[0] + 0.2).rem_euclid(1.0)], 1, "turn")
            .with_inverse(|s: &[f64]| vec![(s[0] - 0.2).rem_euclid(1.0)]);
        let unit_gain = WaveletConfig {
            unit_discrete_gain: true,
            ..WaveletConfig::new(0.01)
        };
        let result = iconfa_map(&rotation, &one, &Observable::Cos2Pi, &[0.2], &unit_gain).unwrap();
        // cos(2π(0.3 + 0.2k)) at frequency 0.2: amplitude 1, phase 2π·0.3.
        let expected = unit(2.0 * PI * 0.3) * 0.5;
        assert!((result.coefficients[0][0] - expected).norm() < 1e-9);
        // An observable of two coordinates on a one-coordinate state.
        let err =
            iconfa_map(&rotation, &one, &Observable::SinPiXY, &[0.2], &unit_gain).unwrap_err();
        assert!(err.to_string().contains("two coordinates"), "{err}");
    }

    #[test]
    fn test_map_frequency_groups_agree() {
        let map = StandardMap { epsilon: 0.12 };
        let mut seed = 9;
        let points: Vec<Vec<f64>> = (0..20)
            .map(|_| vec![lcg(&mut seed) + 0.5, lcg(&mut seed) + 0.5])
            .collect();
        let initial = columns(&points);
        let freqs = [0.1, 0.2, 0.25, 1.0 / 3.0, 0.4];
        let config = WaveletConfig::new(0.02);
        let run = |budget: usize| {
            iconfa_map_with_budget(&map, &initial, &Observable::Sin2Pi, &freqs, &config, budget)
                .unwrap()
        };
        let together = run(KERNEL_BUDGET_BYTES);
        let taps = 2 * together.half_window_samples + 1;
        // One frequency at a time, then two.
        for budget in [1, 2 * taps * 16] {
            let grouped = run(budget);
            for (a, b) in grouped.coefficients.iter().zip(&together.coefficients) {
                assert_eq!(a.len(), b.len());
                assert!(a.iter().zip(b).all(|(u, v)| u.re == v.re && u.im == v.im));
            }
            assert_eq!(grouped.means, together.means);
        }
        assert_eq!(together.coefficients.len(), freqs.len());
        assert_eq!(together.coefficients[0].len(), 20);
    }

    #[test]
    fn test_grid_is_the_map_form_on_a_grid() {
        let map = StandardMap { epsilon: 0.12 };
        let config = WaveletConfig::new(0.02);
        let freq = 1.0 / 3.0;
        let grid = iconfa_grid(
            &map,
            (0.1, 0.9),
            (0.25, 0.4),
            5,
            &Observable::Sin2Pi,
            freq,
            &config,
        )
        .unwrap();
        assert_eq!(grid.x_coords.len(), 5);
        assert_eq!((grid.x_coords[0], grid.x_coords[4]), (0.1, 0.9));
        assert_eq!((grid.y_coords[0], grid.y_coords[4]), (0.25, 0.4));
        assert_eq!(grid.observable, "sin_2pi");
        assert_eq!(grid.half_window_samples, 48);
        for (i, j) in [(0, 0), (1, 3), (4, 2), (4, 4)] {
            let initial = columns(&[vec![grid.x_coords[i], grid.y_coords[j]]]);
            let point = iconfa_map(&map, &initial, &Observable::Sin2Pi, &[freq], &config).unwrap();
            let c = point.coefficients[0][0];
            assert_eq!(grid.magnitude[i][j], c.norm());
            assert_eq!(grid.phase[i][j], c.arg());
        }

        // A map of higher dimension starts from zero in the other coordinates.
        let extended = ExtendedStandardMap::default();
        let grid = iconfa_grid(
            &extended,
            (0.1, 0.9),
            (0.1, 0.9),
            3,
            &Observable::Sin2Pi,
            0.2,
            &config,
        )
        .unwrap();
        let initial = columns(&[vec![0.5, 0.9, 0.0]]);
        let point = iconfa_map(&extended, &initial, &Observable::Sin2Pi, &[0.2], &config).unwrap();
        assert_eq!(grid.magnitude[1][2], point.coefficients[0][0].norm());

        let invalid = |result: Result<IconfaGridResult, DmdError>, needle: &str| {
            let err = result.unwrap_err();
            assert!(matches!(err, DmdError::InvalidInput(_)), "{err}");
            assert!(err.to_string().contains(needle), "{err}");
        };
        let obs = Observable::Sin2Pi;
        invalid(
            iconfa_grid(&map, (0.0, 1.0), (0.0, 1.0), 1, &obs, freq, &config),
            "resolution",
        );
        invalid(
            iconfa_grid(&map, (0.0, f64::NAN), (0.0, 1.0), 4, &obs, freq, &config),
            "finite",
        );
        invalid(
            iconfa_grid(&map, (0.0, 1.0), (0.0, 1.0), 4, &obs, 0.6, &config),
            "Nyquist",
        );
        invalid(
            iconfa_grid(
                &LogisticMap::default(),
                (0.0, 1.0),
                (0.0, 1.0),
                4,
                &obs,
                freq,
                &config,
            ),
            "two coordinates",
        );
        // Initial conditions of the wrong dimension, in the map form.
        let err = iconfa_map(
            &map,
            &columns(&[vec![0.1, 0.2, 0.3]]),
            &obs,
            &[freq],
            &config,
        )
        .unwrap_err();
        assert!(err.to_string().contains("dimension 2"), "{err}");
    }

    #[test]
    fn test_grid_agrees_with_harmonic_time_average() {
        // The chain of three islands of the standard map, at one turn every
        // three iterations. A harmonic time average singles out the islands;
        // the wavelet coefficient, from an orbit a fifteenth as long, shows
        // the same islands and their near-resonant surroundings.
        let map = StandardMap { epsilon: 0.12 };
        let observable = Observable::Sin2Pi;
        let freq = 1.0 / 3.0;
        let (x_range, y_range, resolution) = ((0.0, 1.0), (0.2, 0.45), 25);
        let config = WaveletConfig::new(0.01);
        let grid = iconfa_grid(
            &map,
            x_range,
            y_range,
            resolution,
            &observable,
            freq,
            &config,
        )
        .unwrap();
        assert_eq!(grid.half_window_samples, 97);
        let hta = mesochronic_compute(&map, x_range, y_range, resolution, &observable, freq, 3000)
            .unwrap();

        let wavelet: Vec<f64> = grid.magnitude.iter().flatten().copied().collect();
        let average: Vec<f64> = hta.hta_matrix.iter().flatten().copied().collect();
        let c = correlation(&wavelet, &average);
        // Inside the islands the two agree; the wavelet value is never much
        // smaller, because averaging over the slow libration inside an island
        // can only reduce the harmonic average.
        let inside: Vec<usize> = (0..wavelet.len()).filter(|&k| average[k] > 0.1).collect();
        let outside: Vec<f64> = (0..wavelet.len())
            .filter(|&k| average[k] < 0.01)
            .map(|k| wavelet[k])
            .collect();
        let least = inside
            .iter()
            .map(|&k| wavelet[k] / average[k])
            .fold(f64::INFINITY, f64::min);
        let close = inside
            .iter()
            .filter(|&&k| (wavelet[k] / average[k] - 1.0).abs() < 0.05)
            .count();
        // Measured: correlation 0.957; 72 points inside, where the ratio is at
        // least 0.990 and within 5% of one at 71; 538 outside, median 0.0023.
        assert!(c > 0.9, "correlation {c}");
        assert!(inside.len() > 50 && outside.len() > 400);
        assert!(least > 0.95, "least ratio {least}");
        assert!(close * 10 > inside.len() * 8);
        assert!(median(&outside) < 0.01);

        // On the symmetry line x = 1/2 the island's orbit is symmetric in
        // time, and the two are complex conjugates.
        let initial = columns(&[vec![0.5, 0.36]]);
        let point = iconfa_map(&map, &initial, &observable, &[freq], &config).unwrap();
        let phi = point.coefficients[0][0];
        let average =
            crate::harmonic::harmonic_time_average(&[0.5, 0.36], &map, &observable, freq, 3000)
                .unwrap();
        assert!((phi - average.hta.conj()).norm() < 1e-4 * phi.norm());
        assert!(phi.norm() > 0.4);
    }

    // ------------------------------------------------------------------
    // States of a trajectory
    // ------------------------------------------------------------------

    #[test]
    fn test_lorenz_response_follows_the_shortest_periodic_orbit() {
        // The setup of the paper's Figure 3 on a tenth of its record: where
        // the response at the frequency of the shortest unstable periodic
        // orbit is strongest, the trajectory is close to that orbit.
        let dt = 0.2;
        let n = 24_001;
        let states = lorenz(n, dt, 20);
        let x = row(&states, 0);
        let (period_lr, period_llr) = (1.558652210716, 2.30590726394);
        let freqs = [1.0 / period_lr, 1.0 / period_llr];
        // Half-width at half-maximum of 0.025 cycles per sample.
        let hwhm = 0.025 / dt;
        let scalogram = |kernel: WaveletKernel| {
            let config = WaveletConfig {
                kernel,
                dt,
                half_window: Some(120.0),
                ..WaveletConfig::new(kernel.bandwidth_from_hwhm(hwhm))
            };
            wavelet_scalogram(&x, &freqs, &config).unwrap()
        };
        let gabor = scalogram(WaveletKernel::Gabor);
        assert_eq!(gabor.half_window_samples, 600);

        // The orbit, from the initial condition printed in the paper.
        let around = LorenzFlow {
            dt: period_lr / 2000.0,
            substeps: 2,
            ..LorenzFlow::default()
        };
        let orbit = generate_trajectory(&[9.56454905, 16.19193825, 17.00656638], &around, 1999);
        let distance: Vec<f64> = (0..gabor.n_out)
            .into_par_iter()
            .map(|c| {
                let k = gabor.sample_index(c);
                (0..orbit.ncols())
                    .map(|p| {
                        (0..3)
                            .map(|r| (states[(r, k)] - orbit[(r, p)]).powi(2))
                            .sum::<f64>()
                    })
                    .fold(f64::INFINITY, f64::min)
                    .sqrt()
            })
            .collect();

        // Median distance to the orbit over the top 1% of responses.
        let top = |magnitude: &[f64]| -> f64 {
            let mut order: Vec<usize> = (0..magnitude.len()).collect();
            order.sort_by(|&a, &b| magnitude[b].partial_cmp(&magnitude[a]).unwrap());
            let chosen: Vec<f64> = order[..magnitude.len() / 100]
                .iter()
                .map(|&c| distance[c])
                .collect();
            median(&chosen)
        };
        let magnitude = |result: &crate::wavelet::ScalogramResult, j: usize| -> Vec<f64> {
            result.coefficients[j].iter().map(|c| c.norm()).collect()
        };
        let at_orbit = magnitude(&gabor, 0);
        let at_control = magnitude(&gabor, 1);
        let (near, everywhere, control) = (top(&at_orbit), median(&distance), top(&at_control));
        let laplace = magnitude(&scalogram(WaveletKernel::Laplace), 0);
        let shannon = magnitude(&scalogram(WaveletKernel::Shannon), 0);
        let (c_laplace, c_shannon) = (
            correlation(&at_orbit, &laplace),
            correlation(&at_orbit, &shannon),
        );
        // Measured: 0.265 against 2.554 for all states.
        assert!(near < 0.5, "top responses are {near} from the orbit");
        assert!(everywhere > 2.0);
        // At the frequency of a different orbit there is no such preference
        // (measured 1.55).
        assert!(control > 1.0, "control {control}");
        // Kernels of the same half-width agree on where the response is
        // (measured correlations 0.938 and 0.871).
        assert!(c_laplace > 0.9, "Gabor–Laplace correlation {c_laplace}");
        assert!(c_shannon > 0.8, "Gabor–Shannon correlation {c_shannon}");
        assert!(top(&laplace) < 0.5 && top(&shannon) < 0.5);
    }
}
