//! Wavelet filtering of trajectory data: frequency-localized Koopman
//! pseudo-eigenfunctions.
//!
//! Chaotic and broadband systems have no Koopman eigenfunctions at nonzero
//! frequency, so a harmonic average at a single frequency
//! ([`hta_from_values`](crate::hta_from_values)) tends to zero. Filtering onto
//! a narrow *band* of frequencies instead gives an observable that behaves like
//! an eigenfunction for a finite time. By the functional calculus that filter
//! is a weighted time average along the trajectory, with a complex wavelet as
//! the weight, so it is computed by correlating the data with a kernel. No
//! operator matrix is built.
//!
//! # The computation
//!
//! For data `y` (rows are observables) sampled every `dt`, the filtered
//! observable at sample `n` is
//!
//! ```text
//! φ[i, n] = dt · Σ_{ℓ=-M..M} ψ(ℓ·dt) · y[i, n+ℓ]      ψ(τ) = env(τ) · exp(-i·ω·τ)
//! ```
//!
//! with `ω = 2π·freq` and `η = 2π·bandwidth`.
//!
//! | Kernel | Spectral filter | `env(τ)` | Effective width |
//! |---|---|---|---|
//! | [`Gabor`](WaveletKernel::Gabor) | `exp(-(θ-ω)²/2η²)` | `η/√(2π) · exp(-η²τ²/2)` | `η/√2` |
//! | [`Laplace`](WaveletKernel::Laplace) | `η²/((θ-ω)²+η²)` | `(η/2) · exp(-η·abs(τ))` | `η` |
//! | [`Shannon`](WaveletKernel::Shannon) | `1` on `[ω-η, ω+η]` | `sin(ητ)/(πτ)` | `η/√3` |
//! | [`BSpline`](WaveletKernel::BSpline) | `max(0, 1 - abs(θ-ω)/2η)` | `(η/π) · (sin(ητ)/(ητ))²` | `η·√(2/5)` |
//!
//! # Conventions
//!
//! - **Units.** `freq` and `bandwidth` are in cycles per time unit (Hz when
//!   `dt` is in seconds), like [`ModeInfo::frequency`](crate::ModeInfo). The
//!   angular quantities of the reference are `ω = 2π·freq`, `η = 2π·bandwidth`.
//! - **Sign.** The carrier is `exp(-iωτ)`, so `φ` rotates as `exp(+iωt)`, the
//!   direction in which a Koopman eigenfunction evolves. A real component
//!   `A·cos(ωt + p)` gives `φ = (A/2)·exp(i(ωt + p))`, and `2·Re φ` is that
//!   component. [`hta_from_values`](crate::hta_from_values) uses the opposite
//!   sign, so for real input the two agree in magnitude and are conjugate in
//!   phase.
//! - **Normalization.** Filters have unit peak in the frequency domain and the
//!   sum above is plain quadrature. Set
//!   [`unit_discrete_gain`](WaveletConfig::unit_discrete_gain) to rescale the
//!   sampled, truncated kernel to a gain of exactly one at its centre.
//! - **Edges.** With [`Boundary::Valid`] (the default) output exists only where
//!   the whole window fits inside the record; `first_index` says which input
//!   sample the first output column belongs to.
//! - **Coherence.** `K^t φ ≈ exp(iωt)·φ` with relative error at most `t·Δ`,
//!   where `Δ` is the effective spectral width of the filtered data. For a
//!   narrow band over a smooth spectrum `Δ` tends to the kernel constant in the
//!   table above, so coherence lasts for a time proportional to `1/bandwidth`.
//!   Results report that limiting value as `effective_width`, in cycles per
//!   time unit (`Δ = 2π·effective_width`); `evolution_error` measures the error
//!   on the data itself.
//!
//! Spatial patterns for several observables at once, and banks of filters
//! that reconstruct the data, are in [`mod@crate::kwm`]. Coefficients as a
//! function of state rather than time are in [`crate::iconfa`].
//!
//! # Reference
//!
//! Mezić (2026), *Fleeting Coherence in Chaotic Dynamics*, arXiv:2612.16325
//! (equation A259 for the sampled filter, Proposition 6 for the coherence
//! bound, Corollary 9 for the effective widths).

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

use faer::Mat;
use rayon::prelude::*;

use crate::fft::Fft;
use crate::types::{DmdError, C64};
use crate::utils::validate_matrix;

/// Relative kernel tail at which the Gabor and Laplace default windows end.
const TAIL_TOLERANCE: f64 = 1e-8;

/// Upper limit on the half-window, in samples, to reject runaway allocations.
const MAX_HALF_WINDOW_SAMPLES: usize = 1 << 27;

/// `Auto` picks the FFT when `outputs × taps` exceeds this many times
/// `N·log2(N)` for transform length `N`.
///
/// Calibrated with `RAYON_NUM_THREADS=1 cargo bench -- wavelet` (240,001
/// samples, Apple M5 Max): direct summation costs about 0.5 ns per output per
/// tap and the FFT path about 0.7 ns per `N·log2(N)` per transform, with three
/// transforms for the first row and two for each further row or frequency. The
/// two break even at a ratio between about 3 and 4.4.
///
/// The rule compares total work, not wall time, and ignores the thread count,
/// so the choice is the same on every machine. Direct summation of a single
/// row spreads over all cores while its FFT does not, so on a many-core
/// machine `Direct` can finish sooner just above the threshold; the difference
/// is bounded by the FFT time itself (about 10 ms at this record length).
const FFT_COST_RATIO: f64 = 4.0;

/// Minimum number of output samples handed to one rayon task.
const MIN_PARALLEL_OUTPUTS: usize = 512;

/// Shape of the spectral filter, which fixes the time-domain wavelet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveletKernel {
    /// Gaussian filter, Gabor wavelet. Best joint localization; the default.
    /// `bandwidth` is the Gaussian standard deviation.
    Gabor,
    /// Lorentzian filter, two-sided exponential (Laplace) wavelet.
    /// `bandwidth` is the half-width at half-maximum.
    Laplace,
    /// Ideal band-pass filter, Shannon wavelet. An exact spectral projection in
    /// the limit of an infinite window, but the kernel decays only as `1/τ`, so
    /// results depend on the window length. `bandwidth` is the half-width.
    Shannon,
    /// Triangular (linear B-spline) filter, squared-sinc wavelet. Translates
    /// spaced `2·bandwidth` apart sum to one, which gives exact reconstruction.
    /// `bandwidth` is the half-width at half-maximum; the support is twice that.
    BSpline,
}

impl WaveletKernel {
    /// Lower-case name of the kernel.
    pub fn name(&self) -> &'static str {
        match self {
            WaveletKernel::Gabor => "gabor",
            WaveletKernel::Laplace => "laplace",
            WaveletKernel::Shannon => "shannon",
            WaveletKernel::BSpline => "bspline",
        }
    }

    /// Value of the continuous, unit-peak spectral filter at `offset` cycles
    /// per time unit away from its centre frequency.
    pub fn gain(&self, offset: f64, bandwidth: f64) -> f64 {
        let u = offset / bandwidth;
        match self {
            WaveletKernel::Gabor => (-0.5 * u * u).exp(),
            WaveletKernel::Laplace => 1.0 / (1.0 + u * u),
            WaveletKernel::Shannon => {
                if u.abs() <= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            WaveletKernel::BSpline => (1.0 - 0.5 * u.abs()).max(0.0),
        }
    }

    /// The `bandwidth` parameter that gives this kernel's filter the stated
    /// half-width at half-maximum, so different kernels can be compared at
    /// equal resolution.
    pub fn bandwidth_from_hwhm(&self, hwhm: f64) -> f64 {
        match self {
            WaveletKernel::Gabor => hwhm / (2.0 * LN_2).sqrt(),
            WaveletKernel::Laplace | WaveletKernel::Shannon | WaveletKernel::BSpline => hwhm,
        }
    }

    /// Nominal effective spectral width, in cycles per time unit.
    ///
    /// The effective width `Δ` of a filtered observable bounds how fast it
    /// departs from eigenfunction behaviour: it evolves as `exp(iωt)` with
    /// relative error at most `t · 2π · Δ`. `Δ` depends on the data. This
    /// function returns its narrow-band limit, reached when the spectral
    /// density of the observable is close to constant across the band. A
    /// spectrum that varies strongly within the band gives a larger or smaller
    /// width; [`WaveletFilterResult::evolution_error`] measures the error
    /// directly.
    pub fn effective_width(&self, bandwidth: f64) -> f64 {
        let factor = match self {
            WaveletKernel::Gabor => FRAC_1_SQRT_2,
            WaveletKernel::Laplace => 1.0,
            WaveletKernel::Shannon => 1.0 / 3.0_f64.sqrt(),
            WaveletKernel::BSpline => 0.4_f64.sqrt(),
        };
        bandwidth * factor
    }

    /// Half-window, in time units, used when
    /// [`WaveletConfig::half_window`] is `None`.
    ///
    /// Gabor and Laplace windows end where the kernel has decayed to `1e-8` of
    /// its peak. Shannon (`15/bandwidth`) and B-spline (`≈15.9/bandwidth`)
    /// kernels decay algebraically and have no natural cut-off; pass an
    /// explicit window if the default is too long for the record.
    pub fn default_half_window(&self, bandwidth: f64) -> f64 {
        let eta = 2.0 * PI * bandwidth;
        match self {
            WaveletKernel::Gabor => (2.0 * (1.0 / TAIL_TOLERANCE).ln()).sqrt() / eta,
            WaveletKernel::Laplace => (1.0 / TAIL_TOLERANCE).ln() / eta,
            WaveletKernel::Shannon => 30.0 * PI / eta,
            WaveletKernel::BSpline => 100.0 / eta,
        }
    }

    /// How many bandwidths above the centre the filter must stay clear of the
    /// Nyquist frequency.
    fn nyquist_margin(&self) -> f64 {
        match self {
            WaveletKernel::Shannon => 1.0,
            WaveletKernel::BSpline => 2.0,
            WaveletKernel::Gabor | WaveletKernel::Laplace => 3.0,
        }
    }

    /// Time-domain envelope `env(τ)` for angular scale `eta`.
    fn envelope(&self, eta: f64, tau: f64) -> f64 {
        let x = eta * tau;
        match self {
            WaveletKernel::Gabor => eta / (2.0 * PI).sqrt() * (-0.5 * x * x).exp(),
            WaveletKernel::Laplace => 0.5 * eta * (-x.abs()).exp(),
            WaveletKernel::Shannon => eta / PI * sinc(x),
            WaveletKernel::BSpline => {
                let s = sinc(x);
                eta / PI * s * s
            }
        }
    }
}

/// `sin(x)/x`, continuous at zero.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-4 {
        1.0 - x * x / 6.0
    } else {
        x.sin() / x
    }
}

/// What to do where the kernel window runs past the ends of the record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Output only where the whole window lies inside the record.
    Valid,
    /// Output for every (strided) input sample, treating missing samples as
    /// zero. The result's `valid_columns` marks the unaffected columns.
    ZeroPad,
}

/// How the correlation is evaluated. Both give the same values to rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvMethod {
    /// Choose whichever is estimated to need less total work. The estimate
    /// ignores the thread count, so the choice is the same on every machine.
    Auto,
    /// Direct summation: cost `outputs × taps`. Best for short kernels or a
    /// large `stride`.
    Direct,
    /// Fast Fourier transform: cost independent of the kernel length.
    Fft,
}

/// Configuration for wavelet filtering.
///
/// There is no default bandwidth: it is the one choice the data cannot make
/// for you. Narrow bands give longer coherence and sharper frequency
/// resolution but need longer records.
///
/// ```
/// use koopman_dmd::{WaveletConfig, WaveletKernel};
///
/// let config = WaveletConfig {
///     kernel: WaveletKernel::Laplace,
///     dt: 0.01,
///     ..WaveletConfig::new(1.0) // 1 Hz bandwidth
/// };
/// assert_eq!(config.stride, 1);
/// ```
#[derive(Debug, Clone)]
pub struct WaveletConfig {
    /// Filter shape.
    pub kernel: WaveletKernel,
    /// Filter width in cycles per time unit; see [`WaveletKernel`] for what it
    /// measures for each kernel.
    pub bandwidth: f64,
    /// Time between samples.
    pub dt: f64,
    /// Kernel half-window in time units. `None` uses
    /// [`WaveletKernel::default_half_window`].
    pub half_window: Option<f64>,
    /// Subtract each row's mean before filtering. On by default: the mean is
    /// the zero-frequency eigenfunction and would otherwise leak into
    /// low-frequency bands.
    pub center: bool,
    /// Treatment of the record ends.
    pub boundary: Boundary,
    /// Evaluation method.
    pub method: ConvMethod,
    /// Keep every `stride`-th output sample.
    pub stride: usize,
    /// Rescale the sampled kernel to exactly unit gain at its centre frequency.
    pub unit_discrete_gain: bool,
}

impl WaveletConfig {
    /// Gabor kernel at the given `bandwidth`, unit time step, default window,
    /// centred data, valid-only output, automatic method, every sample.
    pub fn new(bandwidth: f64) -> Self {
        Self {
            kernel: WaveletKernel::Gabor,
            bandwidth,
            dt: 1.0,
            half_window: None,
            center: true,
            boundary: Boundary::Valid,
            method: ConvMethod::Auto,
            stride: 1,
            unit_discrete_gain: false,
        }
    }
}

/// Result of [`wavelet_filter`]: one filtered series per observable.
#[derive(Debug, Clone)]
pub struct WaveletFilterResult {
    /// Complex coefficients `φ` (n_obs × n_out); row `i` is observable `i`.
    pub coefficients: Vec<Vec<C64>>,
    /// Centre frequency (cycles per time unit).
    pub freq: f64,
    /// Filter bandwidth (cycles per time unit).
    pub bandwidth: f64,
    /// Filter shape.
    pub kernel: WaveletKernel,
    /// Time between input samples.
    pub dt: f64,
    /// Input sample index that output column 0 belongs to.
    pub first_index: usize,
    /// Input samples between consecutive output columns.
    pub stride: usize,
    /// Kernel half-window `M` in samples; the kernel has `2M + 1` taps.
    pub half_window_samples: usize,
    /// Half-open range of output columns whose whole window lies inside the
    /// record. Everything, for [`Boundary::Valid`].
    pub valid_columns: (usize, usize),
    /// Nominal (narrow-band) effective spectral width in cycles per time
    /// unit; see [`WaveletKernel::effective_width`].
    pub effective_width: f64,
    /// Row means removed before filtering (zeros when `center` is off).
    pub means: Vec<f64>,
    /// Number of observables.
    pub n_obs: usize,
    /// Number of output columns.
    pub n_out: usize,
    /// Method actually used ([`ConvMethod::Direct`] or [`ConvMethod::Fft`]).
    pub method: ConvMethod,
}

impl WaveletFilterResult {
    /// Input sample index of an output column.
    pub fn sample_index(&self, column: usize) -> usize {
        self.first_index + column * self.stride
    }

    /// Time of an output column, measured from the first input sample.
    pub fn time(&self, column: usize) -> f64 {
        self.sample_index(column) as f64 * self.dt
    }

    /// Nominal time span over which the filtered observable evolves as
    /// `exp(iωt)` to within relative error `delta`:
    /// `delta / (2π · effective_width)`.
    ///
    /// It inherits the narrow-band assumption of `effective_width`;
    /// [`evolution_error`](Self::evolution_error) checks it against the data.
    pub fn coherence_time(&self, delta: f64) -> f64 {
        coherence_time(delta, self.effective_width)
    }

    /// Measured relative error of the eigenfunction relation for observable
    /// `row` after `lag` output columns:
    /// `‖φ(t + τ) − exp(i·2π·freq·τ)·φ(t)‖ / ‖φ(t)‖` with `τ = lag·stride·dt`,
    /// the norms taken along the valid part of the series.
    ///
    /// Zero for an exact eigenfunction; of order one once coherence is lost.
    /// For `τ` well inside the coherence time, the error divided by `2π·τ`
    /// estimates the effective spectral width of this observable in cycles per
    /// time unit, to compare with the nominal `effective_width`.
    ///
    /// Returns `None` if `row` is out of range, if there are not more than
    /// `lag` valid columns, or if the filtered series is identically zero.
    pub fn evolution_error(&self, row: usize, lag: usize) -> Option<f64> {
        let tau = (lag * self.stride) as f64 * self.dt;
        evolution_error(
            self.coefficients.get(row)?,
            self.valid_columns,
            self.freq,
            tau,
            lag,
        )
    }
}

/// Result of [`wavelet_scalogram`]: one filtered series per frequency.
#[derive(Debug, Clone)]
pub struct ScalogramResult {
    /// Complex coefficients `φ` (n_freq × n_out); row `j` is `freqs[j]`.
    pub coefficients: Vec<Vec<C64>>,
    /// Centre frequencies (cycles per time unit).
    pub freqs: Vec<f64>,
    /// Filter bandwidth, the same at every frequency (cycles per time unit).
    pub bandwidth: f64,
    /// Filter shape.
    pub kernel: WaveletKernel,
    /// Time between input samples.
    pub dt: f64,
    /// Input sample index that output column 0 belongs to.
    pub first_index: usize,
    /// Input samples between consecutive output columns.
    pub stride: usize,
    /// Kernel half-window `M` in samples; the kernel has `2M + 1` taps.
    pub half_window_samples: usize,
    /// Half-open range of output columns whose whole window lies inside the
    /// record. Everything, for [`Boundary::Valid`].
    pub valid_columns: (usize, usize),
    /// Nominal (narrow-band) effective spectral width in cycles per time
    /// unit; see [`WaveletKernel::effective_width`].
    pub effective_width: f64,
    /// Signal mean removed before filtering (zero when `center` is off).
    pub mean: f64,
    /// Number of output columns.
    pub n_out: usize,
    /// Method actually used ([`ConvMethod::Direct`] or [`ConvMethod::Fft`]).
    pub method: ConvMethod,
}

impl ScalogramResult {
    /// Input sample index of an output column.
    pub fn sample_index(&self, column: usize) -> usize {
        self.first_index + column * self.stride
    }

    /// Time of an output column, measured from the first input sample.
    pub fn time(&self, column: usize) -> f64 {
        self.sample_index(column) as f64 * self.dt
    }

    /// Nominal time span over which each filtered series evolves as
    /// `exp(iωt)` to within relative error `delta`:
    /// `delta / (2π · effective_width)`.
    ///
    /// It inherits the narrow-band assumption of `effective_width`;
    /// [`evolution_error`](Self::evolution_error) checks it against the data.
    pub fn coherence_time(&self, delta: f64) -> f64 {
        coherence_time(delta, self.effective_width)
    }

    /// Measured relative error of the eigenfunction relation for frequency
    /// `freqs[freq_index]` after `lag` output columns; see
    /// [`WaveletFilterResult::evolution_error`].
    ///
    /// Returns `None` if `freq_index` is out of range, if there are not more
    /// than `lag` valid columns, or if the filtered series is identically zero.
    pub fn evolution_error(&self, freq_index: usize, lag: usize) -> Option<f64> {
        let tau = (lag * self.stride) as f64 * self.dt;
        evolution_error(
            self.coefficients.get(freq_index)?,
            self.valid_columns,
            *self.freqs.get(freq_index)?,
            tau,
            lag,
        )
    }
}

pub(crate) fn coherence_time(delta: f64, effective_width: f64) -> f64 {
    delta / (2.0 * PI * effective_width)
}

/// `‖φ[k + lag] − exp(i·2π·freq·tau)·φ[k]‖ / ‖φ[k]‖` over the valid columns.
pub(crate) fn evolution_error(
    phi: &[C64],
    valid_columns: (usize, usize),
    freq: f64,
    tau: f64,
    lag: usize,
) -> Option<f64> {
    let (lo, hi) = valid_columns;
    if lag >= hi.saturating_sub(lo) {
        return None;
    }
    let angle = 2.0 * PI * freq * tau;
    let rotation = C64::new(angle.cos(), angle.sin());
    let (mut err, mut norm) = (0.0, 0.0);
    for k in lo..hi - lag {
        err += (phi[k + lag] - rotation * phi[k]).norm_sqr();
        norm += phi[k].norm_sqr();
    }
    if norm > 0.0 {
        Some((err / norm).sqrt())
    } else {
        None
    }
}

/// Sampled kernel for one centre frequency.
///
/// Returns the `2M + 1` taps `dt · ψ(ℓ·dt)` for `ℓ = -M..=M`, quadrature weight
/// included, so that the coefficient at sample `n` is `Σ_j taps[j] · y[n + j - M]`.
pub fn wavelet_kernel(freq: f64, config: &WaveletConfig) -> Result<Vec<C64>, DmdError> {
    check_config(config)?;
    check_frequency(freq, config)?;
    let m = half_window_samples(config)?;
    let envelope = sample_envelope(config, m)?;
    Ok(modulate(&envelope, freq, config.dt))
}

/// Filter every row of `y` onto a band around `freq`.
///
/// Each output row is a Koopman pseudo-eigenfunction evaluated along the
/// trajectory: it rotates approximately as `exp(i·2π·freq·t)`, and its
/// magnitude rises and falls as the selected oscillation appears and fades.
///
/// # Arguments
/// * `y` - Trajectory data (n_obs × n_time), uniformly sampled.
/// * `freq` - Centre frequency in cycles per time unit. Zero selects slowly
///   varying, nearly invariant content.
/// * `config` - Kernel, bandwidth, sampling and edge settings.
///
/// # Errors
/// [`DmdError::InvalidInput`] if the configuration is invalid, the band does
/// not fit below the Nyquist frequency, or (with [`Boundary::Valid`]) the
/// record is shorter than the kernel.
///
/// # Example
/// ```
/// use koopman_dmd::{wavelet_filter, WaveletConfig};
///
/// // A 0.05-cycles-per-sample oscillation that switches on halfway through.
/// let n = 2000;
/// let mut y = faer::Mat::<f64>::zeros(1, n);
/// for k in n / 2..n {
///     y[(0, k)] = (2.0 * std::f64::consts::PI * 0.05 * k as f64).cos();
/// }
///
/// let result = wavelet_filter(&y, 0.05, &WaveletConfig::new(0.005)).unwrap();
/// let early = result.coefficients[0][100].norm();
/// let late = result.coefficients[0][result.n_out - 100].norm();
/// assert!(early < 0.01 && (late - 0.5).abs() < 0.01);
/// ```
pub fn wavelet_filter(
    y: &Mat<f64>,
    freq: f64,
    config: &WaveletConfig,
) -> Result<WaveletFilterResult, DmdError> {
    validate_matrix(y, 1, 1)?;
    check_config(config)?;
    check_frequency(freq, config)?;
    let n = y.ncols();
    let n_obs = y.nrows();
    let plan = FilterPlan::new(n, config)?;
    let kernel = plan.kernel(freq);

    // Each worker copies out the one row it is filtering, so the record is
    // never duplicated as a whole.
    let per_row: Vec<(Vec<C64>, f64)> = (0..n_obs)
        .into_par_iter()
        .map(|i| {
            let mut x: Vec<f64> = (0..n).map(|t| y[(i, t)]).collect();
            let mean = remove_mean(&mut x, config.center);
            (plan.filter(&x, None, &kernel), mean)
        })
        .collect();

    let (coefficients, means): (Vec<Vec<C64>>, Vec<f64>) = per_row.into_iter().unzip();

    Ok(WaveletFilterResult {
        coefficients,
        freq,
        bandwidth: config.bandwidth,
        kernel: config.kernel,
        dt: config.dt,
        first_index: plan.grid.first_index,
        stride: plan.grid.stride,
        half_window_samples: plan.m,
        valid_columns: plan.grid.valid_columns,
        effective_width: config.kernel.effective_width(config.bandwidth),
        means,
        n_obs,
        n_out: plan.grid.n_out,
        method: plan.method,
    })
}

/// Filter one signal onto bands around each of `freqs`, all with the same
/// bandwidth: a time–frequency picture of where each frequency is expressed.
///
/// The signal is transformed once and reused for every frequency;
/// frequencies are processed in parallel.
///
/// # Arguments
/// * `signal` - Uniformly sampled scalar observable.
/// * `freqs` - Centre frequencies in cycles per time unit.
/// * `config` - Kernel, bandwidth, sampling and edge settings.
///
/// # Errors
/// As for [`wavelet_filter`]; also if `signal` or `freqs` is empty or the
/// signal contains NaN or infinite values.
pub fn wavelet_scalogram(
    signal: &[f64],
    freqs: &[f64],
    config: &WaveletConfig,
) -> Result<ScalogramResult, DmdError> {
    if signal.is_empty() {
        return Err(DmdError::InvalidInput("signal is empty".into()));
    }
    if signal.iter().any(|v| !v.is_finite()) {
        return Err(DmdError::InvalidInput(
            "signal contains NaN or Inf values".into(),
        ));
    }
    if freqs.is_empty() {
        return Err(DmdError::InvalidInput("need at least one frequency".into()));
    }
    check_config(config)?;
    for &freq in freqs {
        check_frequency(freq, config)?;
    }

    let plan = FilterPlan::new(signal.len(), config)?;
    let mut x = signal.to_vec();
    let mean = remove_mean(&mut x, config.center);
    let x_hat = plan.spectrum(&x);

    let coefficients: Vec<Vec<C64>> = freqs
        .par_iter()
        .map(|&freq| plan.filter_once(&x, x_hat.as_deref(), plan.kernel(freq)))
        .collect();

    Ok(ScalogramResult {
        coefficients,
        freqs: freqs.to_vec(),
        bandwidth: config.bandwidth,
        kernel: config.kernel,
        dt: config.dt,
        first_index: plan.grid.first_index,
        stride: plan.grid.stride,
        half_window_samples: plan.m,
        valid_columns: plan.grid.valid_columns,
        effective_width: config.kernel.effective_width(config.bandwidth),
        mean,
        n_out: plan.grid.n_out,
        method: plan.method,
    })
}

// ----------------------------------------------------------------------------
// Internals
// ----------------------------------------------------------------------------

/// Placement of output columns on the input time axis.
pub(crate) struct Grid {
    pub(crate) first_index: usize,
    pub(crate) stride: usize,
    pub(crate) n_out: usize,
    pub(crate) valid_columns: (usize, usize),
}

impl Grid {
    fn new(n: usize, m: usize, config: &WaveletConfig) -> Result<Self, DmdError> {
        let stride = config.stride;
        match config.boundary {
            Boundary::Valid => {
                if n < 2 * m + 1 {
                    return Err(DmdError::InvalidInput(format!(
                        "record has {n} samples but the {} kernel at bandwidth {} needs a \
                         half-window of {m} samples ({} time units), so at least {} samples; \
                         pass a shorter `half_window`, a larger `bandwidth`, or use the \
                         zero-pad boundary",
                        config.kernel.name(),
                        config.bandwidth,
                        m as f64 * config.dt,
                        2 * m + 1
                    )));
                }
                let n_out = (n - 2 * m).div_ceil(stride);
                Ok(Self {
                    first_index: m,
                    stride,
                    n_out,
                    valid_columns: (0, n_out),
                })
            }
            Boundary::ZeroPad => {
                let n_out = n.div_ceil(stride);
                // Columns whose sample index k satisfies m <= k < n - m.
                let lo = m.div_ceil(stride).min(n_out);
                let hi = n.saturating_sub(m).div_ceil(stride).clamp(lo, n_out);
                Ok(Self {
                    first_index: 0,
                    stride,
                    n_out,
                    valid_columns: (lo, hi),
                })
            }
        }
    }

    /// Read the output columns out of a convolution in which the coefficient
    /// for input sample `k` sits at index `k + m`.
    fn pick(&self, conv: &[C64], m: usize) -> Vec<C64> {
        (0..self.n_out)
            .map(|c| conv[self.first_index + c * self.stride + m])
            .collect()
    }
}

pub(crate) fn check_config(config: &WaveletConfig) -> Result<(), DmdError> {
    if !(config.bandwidth.is_finite() && config.bandwidth > 0.0) {
        return Err(DmdError::InvalidInput(format!(
            "bandwidth must be positive and finite, got {}",
            config.bandwidth
        )));
    }
    if !(config.dt.is_finite() && config.dt > 0.0) {
        return Err(DmdError::InvalidInput(format!(
            "dt must be positive and finite, got {}",
            config.dt
        )));
    }
    if config.stride == 0 {
        return Err(DmdError::InvalidInput("stride must be at least 1".into()));
    }
    if let Some(hw) = config.half_window {
        if !(hw.is_finite() && hw > 0.0) {
            return Err(DmdError::InvalidInput(format!(
                "half_window must be positive and finite, got {hw}"
            )));
        }
    }
    Ok(())
}

/// The band must sit inside the Nyquist interval, or sampling aliases it.
pub(crate) fn check_frequency(freq: f64, config: &WaveletConfig) -> Result<(), DmdError> {
    if !freq.is_finite() {
        return Err(DmdError::InvalidInput(format!(
            "frequency must be finite, got {freq}"
        )));
    }
    let nyquist = 0.5 / config.dt;
    let margin = config.kernel.nyquist_margin();
    let top = freq.abs() + margin * config.bandwidth;
    if top >= nyquist {
        return Err(DmdError::InvalidInput(format!(
            "band does not fit below the Nyquist frequency {nyquist}: |freq| + {margin}·bandwidth \
             = {top} for the {} kernel; lower `freq` or `bandwidth`, or sample faster",
            config.kernel.name()
        )));
    }
    Ok(())
}

pub(crate) fn half_window_samples(config: &WaveletConfig) -> Result<usize, DmdError> {
    let half_window = config
        .half_window
        .unwrap_or_else(|| config.kernel.default_half_window(config.bandwidth));
    let samples = (half_window / config.dt).round();
    if samples > MAX_HALF_WINDOW_SAMPLES as f64 {
        return Err(DmdError::InvalidInput(format!(
            "half-window of {half_window} time units is {samples} samples, more than the \
             supported {MAX_HALF_WINDOW_SAMPLES}; pass a shorter `half_window`"
        )));
    }
    Ok((samples as usize).max(1))
}

/// Envelope taps `dt · env(ℓ·dt)` for `ℓ = -m..=m`, shared by all frequencies.
pub(crate) fn sample_envelope(config: &WaveletConfig, m: usize) -> Result<Vec<f64>, DmdError> {
    let eta = 2.0 * PI * config.bandwidth;
    let mut envelope: Vec<f64> = (0..=2 * m)
        .map(|j| {
            let tau = (j as f64 - m as f64) * config.dt;
            config.dt * config.kernel.envelope(eta, tau)
        })
        .collect();

    if config.unit_discrete_gain {
        // The gain at the centre frequency is the plain sum of the envelope.
        let gain: f64 = envelope.iter().sum();
        if !(gain.is_finite() && gain.abs() > 1e-12) {
            return Err(DmdError::NumericalError(format!(
                "sampled kernel has gain {gain} at its centre and cannot be normalized; \
                 use a longer `half_window`"
            )));
        }
        for v in envelope.iter_mut() {
            *v /= gain;
        }
    }
    Ok(envelope)
}

/// Put the envelope on its carrier: tap `j` is `envelope[j] · exp(-i·ω·τ_j)`.
pub(crate) fn modulate(envelope: &[f64], freq: f64, dt: f64) -> Vec<C64> {
    let m = (envelope.len() - 1) / 2;
    let omega = 2.0 * PI * freq;
    envelope
        .iter()
        .enumerate()
        .map(|(j, &e)| {
            let angle = -omega * (j as f64 - m as f64) * dt;
            C64::new(e * angle.cos(), e * angle.sin())
        })
        .collect()
}

pub(crate) fn remove_mean(x: &mut [f64], center: bool) -> f64 {
    if !center {
        return 0.0;
    }
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    for v in x.iter_mut() {
        *v -= mean;
    }
    mean
}

/// Transform length that keeps every requested output free of wrap-around.
///
/// With `Valid` output only convolution indices `2m..n` are read, and those
/// are clean in a circular convolution of any length `>= n`. `ZeroPad` reads
/// indices `m..n+m`, which needs length `>= n + m`.
fn fft_len(n: usize, m: usize, boundary: Boundary) -> usize {
    let taps = 2 * m + 1;
    let needed = match boundary {
        Boundary::Valid => n,
        Boundary::ZeroPad => n + m,
    };
    needed.max(taps).next_power_of_two()
}

/// `n_out` is the number of coefficients the job reads.
fn resolve_method(
    requested: ConvMethod,
    n: usize,
    m: usize,
    n_out: usize,
    boundary: Boundary,
) -> ConvMethod {
    match requested {
        ConvMethod::Auto => {
            let taps = (2 * m + 1) as f64;
            let len = fft_len(n, m, boundary) as f64;
            let direct_cost = n_out as f64 * taps;
            let fft_cost = FFT_COST_RATIO * len * len.log2().max(1.0);
            if direct_cost > fft_cost {
                ConvMethod::Fft
            } else {
                ConvMethod::Direct
            }
        }
        other => other,
    }
}

/// Reference evaluation: `out[c] = Σ_j kernel[j] · x[k + j - m]` at
/// `k = first_index + c·stride`, with samples outside the record taken as zero.
fn correlate_direct(x: &[f64], kernel: &[C64], m: usize, grid: &Grid) -> Vec<C64> {
    (0..grid.n_out)
        .into_par_iter()
        .with_min_len(MIN_PARALLEL_OUTPUTS)
        .map(|c| correlate_one(x, kernel, m, grid.first_index + c * grid.stride))
        .collect()
}

/// The coefficient at input sample `k`: `Σ_j kernel[j] · x[k + j - m]`, with
/// samples outside the record taken as zero.
fn correlate_one(x: &[f64], kernel: &[C64], m: usize, k: usize) -> C64 {
    let n = x.len();
    // Tap j touches sample k + j - m; keep those inside 0..n.
    let j_lo = m.saturating_sub(k);
    let j_hi = (n + m - k).min(kernel.len());
    let base = k + j_lo - m;
    let (mut re, mut im) = (0.0, 0.0);
    for (tap, &v) in kernel[j_lo..j_hi].iter().zip(&x[base..]) {
        re += tap.re * v;
        im += tap.im * v;
    }
    C64::new(re, im)
}

/// Everything about a filtering job that is fixed by the record length and the
/// configuration, and so shared by every row and every centre frequency: the
/// window, the output grid, the envelope, the evaluation method and its FFT.
pub(crate) struct FilterPlan {
    /// Kernel half-window in samples.
    pub(crate) m: usize,
    /// Placement of the output columns.
    pub(crate) grid: Grid,
    /// Method in use: [`ConvMethod::Direct`] or [`ConvMethod::Fft`].
    pub(crate) method: ConvMethod,
    envelope: Vec<f64>,
    dt: f64,
    fft: Option<Fft>,
}

/// A kernel in the form the plan's method consumes.
pub(crate) enum PlannedKernel {
    /// Time-domain taps, for direct summation.
    Taps(Vec<C64>),
    /// Spectrum of the reversed taps, for the FFT.
    Spectrum(Vec<C64>),
}

impl FilterPlan {
    /// Validate `config` against a record of `n` samples and set the job up.
    ///
    /// Centre frequencies are not checked here. Callers that take them from
    /// users check each with [`check_frequency`]; a tiling filter bank, whose
    /// top band is centred on the Nyquist frequency by design, does not.
    pub(crate) fn new(n: usize, config: &WaveletConfig) -> Result<Self, DmdError> {
        Self::build(n, config, None)
    }

    /// As [`new`](Self::new), for a job that reads only `n_samples`
    /// coefficients per kernel through [`filter_at`](Self::filter_at). The
    /// count decides between direct summation and the FFT.
    pub(crate) fn for_samples(
        n: usize,
        config: &WaveletConfig,
        n_samples: usize,
    ) -> Result<Self, DmdError> {
        Self::build(n, config, Some(n_samples))
    }

    fn build(n: usize, config: &WaveletConfig, n_samples: Option<usize>) -> Result<Self, DmdError> {
        check_config(config)?;
        let m = half_window_samples(config)?;
        // Before the envelope is sampled, so that a record too short for the
        // window is reported without first allocating a long kernel.
        let grid = Grid::new(n, m, config)?;
        let envelope = sample_envelope(config, m)?;
        let n_read = n_samples.unwrap_or(grid.n_out);
        let method = resolve_method(config.method, n, m, n_read, config.boundary);
        let fft = match method {
            ConvMethod::Fft => Some(Fft::new(fft_len(n, m, config.boundary))),
            _ => None,
        };
        Ok(Self {
            m,
            grid,
            method,
            envelope,
            dt: config.dt,
            fft,
        })
    }

    /// Envelope taps `dt · env(ℓ·dt)` for `ℓ = -m..=m`.
    pub(crate) fn envelope(&self) -> &[f64] {
        &self.envelope
    }

    /// Kernel for one centre frequency.
    pub(crate) fn kernel(&self, freq: f64) -> PlannedKernel {
        self.prepare(modulate(&self.envelope, freq, self.dt))
    }

    /// Any kernel of `2m + 1` taps, such as a sum of band kernels.
    pub(crate) fn prepare(&self, taps: Vec<C64>) -> PlannedKernel {
        match &self.fft {
            Some(fft) => PlannedKernel::Spectrum(fft.spectrum_of_reversed(&taps)),
            None => PlannedKernel::Taps(taps),
        }
    }

    /// Transform of one row, to reuse across kernels. `None` when the plan
    /// sums directly and has no use for it.
    pub(crate) fn spectrum(&self, x: &[f64]) -> Option<Vec<C64>> {
        self.fft.as_ref().map(|fft| fft.spectrum_of_real(x))
    }

    /// Memory one row spectrum occupies; zero with direct summation.
    pub(crate) fn spectrum_bytes(&self) -> usize {
        self.fft
            .as_ref()
            .map_or(0, |fft| fft.len() * std::mem::size_of::<C64>())
    }

    /// Filter one row. `x_hat` is the row's spectrum if the caller kept it.
    pub(crate) fn filter(
        &self,
        x: &[f64],
        x_hat: Option<&[C64]>,
        kernel: &PlannedKernel,
    ) -> Vec<C64> {
        match (kernel, &self.fft) {
            (PlannedKernel::Spectrum(kernel_hat), Some(fft)) => {
                let row_hat = match x_hat {
                    Some(x_hat) => x_hat.to_vec(),
                    None => fft.spectrum_of_real(x),
                };
                self.grid.pick(&fft.convolve(kernel_hat, row_hat), self.m)
            }
            (PlannedKernel::Taps(taps), _) => correlate_direct(x, taps, self.m, &self.grid),
            (PlannedKernel::Spectrum(_), None) => {
                unreachable!("a spectrum kernel is only prepared by a plan that has an FFT")
            }
        }
    }

    /// As [`filter`](Self::filter), for a kernel that is not needed again:
    /// its buffer is reused, which saves a copy when `x_hat` is supplied.
    pub(crate) fn filter_once(
        &self,
        x: &[f64],
        x_hat: Option<&[C64]>,
        kernel: PlannedKernel,
    ) -> Vec<C64> {
        match (kernel, &self.fft, x_hat) {
            (PlannedKernel::Spectrum(kernel_hat), Some(fft), Some(x_hat)) => {
                self.grid.pick(&fft.convolve(x_hat, kernel_hat), self.m)
            }
            (kernel, _, _) => self.filter(x, x_hat, &kernel),
        }
    }

    /// Coefficients at chosen input samples only, in the order given. The
    /// plan's stride plays no part: `samples` are indices into the record.
    /// With [`Boundary::Valid`] each must have its whole window inside the
    /// record, as the plan's own outputs do.
    pub(crate) fn filter_at(
        &self,
        x: &[f64],
        x_hat: Option<&[C64]>,
        kernel: PlannedKernel,
        samples: &[usize],
    ) -> Vec<C64> {
        match (kernel, &self.fft) {
            (PlannedKernel::Spectrum(kernel_hat), Some(fft)) => {
                let conv = match x_hat {
                    Some(x_hat) => fft.convolve(x_hat, kernel_hat),
                    None => fft.convolve(&kernel_hat, fft.spectrum_of_real(x)),
                };
                samples.iter().map(|&k| conv[k + self.m]).collect()
            }
            (PlannedKernel::Taps(taps), _) => samples
                .par_iter()
                .with_min_len(MIN_PARALLEL_OUTPUTS)
                .map(|&k| correlate_one(x, &taps, self.m, k))
                .collect(),
            (PlannedKernel::Spectrum(_), None) => {
                unreachable!("a spectrum kernel is only prepared by a plan that has an FFT")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harmonic::hta_from_values;

    const KERNELS: [WaveletKernel; 4] = [
        WaveletKernel::Gabor,
        WaveletKernel::Laplace,
        WaveletKernel::Shannon,
        WaveletKernel::BSpline,
    ];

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

    fn row_matrix(x: &[f64]) -> Mat<f64> {
        let mut y = Mat::<f64>::zeros(1, x.len());
        for (t, &v) in x.iter().enumerate() {
            y[(0, t)] = v;
        }
        y
    }

    /// x-coordinate of the Lorenz system (σ=10, ρ=28, β=8/3), sampled every
    /// `dt` with classical RK4 after discarding a transient.
    fn lorenz_x(n: usize, dt: f64) -> Vec<f64> {
        fn field(s: [f64; 3]) -> [f64; 3] {
            [
                10.0 * (s[1] - s[0]),
                s[0] * (28.0 - s[2]) - s[1],
                s[0] * s[1] - 8.0 / 3.0 * s[2],
            ]
        }
        fn shifted(s: [f64; 3], h: f64, k: [f64; 3]) -> [f64; 3] {
            [s[0] + h * k[0], s[1] + h * k[1], s[2] + h * k[2]]
        }
        fn rk4(s: [f64; 3], h: f64) -> [f64; 3] {
            let k1 = field(s);
            let k2 = field(shifted(s, h / 2.0, k1));
            let k3 = field(shifted(s, h / 2.0, k2));
            let k4 = field(shifted(s, h, k3));
            let mut out = s;
            for i in 0..3 {
                out[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            out
        }
        let substeps = 20;
        let h = dt / substeps as f64;
        let mut s = [1.0, 1.0, 1.0];
        for _ in 0..(100.0 / h) as usize {
            s = rk4(s, h);
        }
        let mut xs = Vec::with_capacity(n);
        for _ in 0..n {
            xs.push(s[0]);
            for _ in 0..substeps {
                s = rk4(s, h);
            }
        }
        xs
    }

    /// Response of sampled kernel taps to a unit complex tone at `freq`.
    fn kernel_response(taps: &[C64], freq: f64, dt: f64) -> C64 {
        let m = (taps.len() - 1) / 2;
        let mut sum = C64::zero();
        for (j, &tap) in taps.iter().enumerate() {
            let angle = 2.0 * PI * freq * (j as f64 - m as f64) * dt;
            sum += tap * C64::new(angle.cos(), angle.sin());
        }
        sum
    }

    fn max_relative_diff(a: &[Vec<C64>], b: &[Vec<C64>]) -> f64 {
        let scale = a
            .iter()
            .flatten()
            .map(|c| c.norm())
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE);
        let diff = a
            .iter()
            .flatten()
            .zip(b.iter().flatten())
            .map(|(&p, &q)| (p - q).norm())
            .fold(0.0, f64::max);
        diff / scale
    }

    // ---- Kernels --------------------------------------------------------

    #[test]
    fn test_kernel_gains_match_reference() {
        // The reference reports these centre gains for its Lorenz filters:
        // dt = 0.2, half-width at half-maximum 0.025 cycles per sample,
        // half-window 120 time units (1,201 taps), centred on the shortest
        // periodic orbit's frequency.
        let dt = 0.2;
        let hwhm = 0.025 / dt;
        let freq = 1.0 / 1.558652210716;
        let cases = [
            (WaveletKernel::Shannon, 0.9933),
            (WaveletKernel::Gabor, 1.0000),
            (WaveletKernel::Laplace, 1.0021),
        ];
        for (kernel, want) in cases {
            let config = WaveletConfig {
                kernel,
                dt,
                half_window: Some(120.0),
                ..WaveletConfig::new(kernel.bandwidth_from_hwhm(hwhm))
            };
            let taps = wavelet_kernel(freq, &config).unwrap();
            assert_eq!(taps.len(), 1201);
            let gain = kernel_response(&taps, freq, dt);
            assert!(
                (gain.re - want).abs() < 5e-5,
                "{}: gain {} vs {want}",
                kernel.name(),
                gain.re
            );
            assert!(gain.im.abs() < 1e-12);
        }
    }

    #[test]
    fn test_unit_discrete_gain() {
        for kernel in KERNELS {
            let config = WaveletConfig {
                kernel,
                dt: 0.2,
                half_window: Some(40.0),
                unit_discrete_gain: true,
                ..WaveletConfig::new(0.125)
            };
            let taps = wavelet_kernel(0.6, &config).unwrap();
            let gain = kernel_response(&taps, 0.6, 0.2);
            assert!((gain.re - 1.0).abs() < 1e-12, "{}", kernel.name());
            assert!(gain.im.abs() < 1e-12);
        }
    }

    #[test]
    fn test_sampled_kernel_follows_filter_shape() {
        // The response of the sampled kernel to a tone `offset` away from the
        // centre is the continuous filter, up to truncation and aliasing.
        let cases = [
            (WaveletKernel::Gabor, 1e-6),
            (WaveletKernel::Laplace, 1e-2),
            (WaveletKernel::BSpline, 1e-2),
        ];
        let (freq, bandwidth) = (0.1, 0.02);
        for (kernel, tol) in cases {
            let config = WaveletConfig {
                kernel,
                ..WaveletConfig::new(bandwidth)
            };
            let taps = wavelet_kernel(freq, &config).unwrap();
            for step in -6..=6 {
                let offset = step as f64 * 0.5 * bandwidth;
                let got = kernel_response(&taps, freq + offset, 1.0);
                let want = kernel.gain(offset, bandwidth);
                assert!(
                    (got.re - want).abs() < tol && got.im.abs() < tol,
                    "{} at offset {offset}: {} vs {want}",
                    kernel.name(),
                    got.re
                );
            }
        }
    }

    #[test]
    fn test_bandwidth_from_hwhm() {
        let hwhm = 0.3;
        for kernel in [
            WaveletKernel::Gabor,
            WaveletKernel::Laplace,
            WaveletKernel::BSpline,
        ] {
            let bandwidth = kernel.bandwidth_from_hwhm(hwhm);
            assert!(
                (kernel.gain(hwhm, bandwidth) - 0.5).abs() < 1e-12,
                "{}",
                kernel.name()
            );
        }
        // The ideal band-pass filter drops from one to zero at its half-width.
        let bandwidth = WaveletKernel::Shannon.bandwidth_from_hwhm(hwhm);
        assert_eq!(WaveletKernel::Shannon.gain(0.999 * hwhm, bandwidth), 1.0);
        assert_eq!(WaveletKernel::Shannon.gain(1.001 * hwhm, bandwidth), 0.0);
    }

    #[test]
    fn test_effective_width_constants() {
        // Effective width is sqrt(∫u²G² / ∫G²) for the filter shape G. Integrate
        // with u = tan(θ), which handles the Lorentzian's slow tails; the cell
        // count is a multiple of four so the band edge of the ideal filter
        // (u = 1, θ = π/4) falls on a cell boundary.
        let cells = 400_000;
        let h = PI / cells as f64;
        for kernel in KERNELS {
            let (mut m0, mut m2) = (0.0, 0.0);
            for i in 0..cells {
                let theta = -PI / 2.0 + (i as f64 + 0.5) * h;
                let u = theta.tan();
                let g = kernel.gain(u, 1.0);
                let weight = g * g / (theta.cos() * theta.cos());
                m0 += weight;
                m2 += u * u * weight;
            }
            let width = (m2 / m0).sqrt();
            assert!(
                (width - kernel.effective_width(1.0)).abs() < 1e-6,
                "{}: integrated {width} vs {}",
                kernel.name(),
                kernel.effective_width(1.0)
            );
        }
    }

    #[test]
    fn test_default_half_windows() {
        // Gabor and Laplace windows end where the envelope is 1e-8 of its peak.
        for kernel in [WaveletKernel::Gabor, WaveletKernel::Laplace] {
            let bandwidth = 0.05;
            let eta = 2.0 * PI * bandwidth;
            let hw = kernel.default_half_window(bandwidth);
            let ratio = kernel.envelope(eta, hw) / kernel.envelope(eta, 0.0);
            assert!((ratio / 1e-8 - 1.0).abs() < 1e-6, "{}", kernel.name());
        }
        // Shannon: 30π/η = 15/bandwidth.
        assert!((WaveletKernel::Shannon.default_half_window(0.125) - 120.0).abs() < 1e-9);
    }

    // ---- Evaluation methods ---------------------------------------------

    #[test]
    fn test_direct_matches_fft() {
        let y = row_matrix(&noise(3000, 5));
        for kernel in KERNELS {
            for boundary in [Boundary::Valid, Boundary::ZeroPad] {
                for stride in [1, 7] {
                    let base = WaveletConfig {
                        kernel,
                        half_window: Some(200.0),
                        boundary,
                        stride,
                        ..WaveletConfig::new(0.01)
                    };
                    let direct = wavelet_filter(
                        &y,
                        0.07,
                        &WaveletConfig {
                            method: ConvMethod::Direct,
                            ..base.clone()
                        },
                    )
                    .unwrap();
                    let fft = wavelet_filter(
                        &y,
                        0.07,
                        &WaveletConfig {
                            method: ConvMethod::Fft,
                            ..base
                        },
                    )
                    .unwrap();
                    assert_eq!(direct.method, ConvMethod::Direct);
                    assert_eq!(fft.method, ConvMethod::Fft);
                    assert_eq!(direct.n_out, fft.n_out);
                    let diff = max_relative_diff(&direct.coefficients, &fft.coefficients);
                    assert!(
                        diff < 1e-12,
                        "{} {boundary:?} stride {stride}: {diff}",
                        kernel.name()
                    );
                }
            }
        }
    }

    #[test]
    fn test_direct_matches_fft_when_kernel_exceeds_record() {
        // Zero padding with a kernel longer than the record itself.
        let y = row_matrix(&noise(50, 9));
        let base = WaveletConfig {
            half_window: Some(120.0),
            boundary: Boundary::ZeroPad,
            ..WaveletConfig::new(0.01)
        };
        let direct = wavelet_filter(
            &y,
            0.1,
            &WaveletConfig {
                method: ConvMethod::Direct,
                ..base.clone()
            },
        )
        .unwrap();
        let fft = wavelet_filter(
            &y,
            0.1,
            &WaveletConfig {
                method: ConvMethod::Fft,
                ..base
            },
        )
        .unwrap();
        assert_eq!(direct.n_out, 50);
        assert_eq!(direct.valid_columns.0, direct.valid_columns.1);
        assert!(max_relative_diff(&direct.coefficients, &fft.coefficients) < 1e-12);
    }

    #[test]
    fn test_auto_method_follows_cost() {
        let y = row_matrix(&noise(20_000, 2));
        // 2,001 taps against 18,000 outputs: far past break-even.
        let long = WaveletConfig {
            half_window: Some(1000.0),
            ..WaveletConfig::new(0.001)
        };
        assert_eq!(
            wavelet_filter(&y, 0.05, &long).unwrap().method,
            ConvMethod::Fft
        );
        // 21 taps: direct summation is cheaper.
        let short = WaveletConfig {
            half_window: Some(10.0),
            ..WaveletConfig::new(0.05)
        };
        assert_eq!(
            wavelet_filter(&y, 0.2, &short).unwrap().method,
            ConvMethod::Direct
        );
        // Long kernel but only a handful of outputs: direct again.
        let sparse = WaveletConfig {
            stride: 4000,
            ..long
        };
        assert_eq!(
            wavelet_filter(&y, 0.05, &sparse).unwrap().method,
            ConvMethod::Direct
        );
    }

    // ---- What the filter computes ---------------------------------------

    #[test]
    fn test_pure_tone_gives_half_amplitude_and_phase() {
        let (dt, amplitude, freq, phase) = (0.2, 3.0, 0.6416, 0.7);
        let n = 4000;
        let x: Vec<f64> = (0..n)
            .map(|k| amplitude * (2.0 * PI * freq * k as f64 * dt + phase).cos())
            .collect();
        let config = WaveletConfig {
            dt,
            ..WaveletConfig::new(0.1)
        };
        let result = wavelet_filter(&row_matrix(&x), freq, &config).unwrap();
        assert_eq!(result.n_obs, 1);
        for column in [0, result.n_out / 2, result.n_out - 1] {
            let c = result.coefficients[0][column];
            assert!((c.norm() - amplitude / 2.0).abs() < 1e-6);
            let expected = 2.0 * PI * freq * result.time(column) + phase;
            assert!((c.arg() - expected).sin().abs() < 1e-6);
            assert!((c.arg() - expected).cos() > 0.0);
        }
    }

    #[test]
    fn test_rejects_out_of_band_tone() {
        // A tone ten bandwidths from the centre is suppressed.
        let n = 4000;
        let x: Vec<f64> = (0..n).map(|k| (2.0 * PI * 0.15 * k as f64).cos()).collect();
        let result = wavelet_filter(&row_matrix(&x), 0.1, &WaveletConfig::new(0.005)).unwrap();
        let peak = result.coefficients[0]
            .iter()
            .map(|c| c.norm())
            .fold(0.0, f64::max);
        assert!(peak < 1e-8, "leak {peak}");
    }

    #[test]
    fn test_narrow_band_agrees_with_harmonic_average() {
        // A persistent tone is point spectrum: the single-frequency harmonic
        // average and a narrow wavelet band must report the same amplitude.
        let (n, freq, amplitude) = (20_000, 0.1, 2.0);
        let mut seed = 21;
        let x: Vec<f64> = (0..n)
            .map(|k| amplitude * (2.0 * PI * freq * k as f64).cos() + 0.4 * lcg(&mut seed))
            .collect();
        let hta = hta_from_values(&x, freq).norm();
        let result = wavelet_filter(&row_matrix(&x), freq, &WaveletConfig::new(0.002)).unwrap();
        let mean_magnitude =
            result.coefficients[0].iter().map(|c| c.norm()).sum::<f64>() / result.n_out as f64;
        assert!((hta - amplitude / 2.0).abs() < 0.01);
        assert!(
            (mean_magnitude - hta).abs() / hta < 0.01,
            "wavelet {mean_magnitude} vs harmonic average {hta}"
        );
    }

    #[test]
    fn test_lorenz_evolution_error_respects_coherence_bound() {
        // The filtered observable evolves as exp(iωτ) with relative error at
        // most τ·Δ_eff (Proposition 6 of the reference), although the Lorenz
        // flow is mixing and has no eigenfunction at this frequency. Δ_eff here
        // is the nominal narrow-band width, which the measured width of this
        // record sits just below. The record has 240k samples because the
        // measured width is a sample estimate: on the first 60k samples it
        // came out 1.5% below nominal.
        let dt = 0.2;
        let x = lorenz_x(240_001, dt);
        let freq = 1.0 / 1.558652210716;
        let bandwidth = WaveletKernel::Gabor.bandwidth_from_hwhm(0.025 / dt);
        let config = WaveletConfig {
            dt,
            ..WaveletConfig::new(bandwidth)
        };
        let result = wavelet_filter(&row_matrix(&x), freq, &config).unwrap();
        let width = 2.0 * PI * result.effective_width; // angular Δ_eff

        for lag in [1, 2, 3, 5, 8] {
            let tau = lag as f64 * dt;
            let error = result.evolution_error(0, lag).unwrap();
            assert!(
                error <= tau * width,
                "tau={tau}: error {error} exceeds bound {}",
                tau * width
            );
        }

        // At the shortest lag the bound is nearly tight, which measures Δ_eff.
        let measured = result.evolution_error(0, 1).unwrap() / dt;
        assert!(
            (measured - width).abs() / width < 0.01,
            "measured width {measured} vs nominal {width}"
        );
        assert!((result.coherence_time(0.1) - 0.1 / width).abs() < 1e-12);
    }

    #[test]
    fn test_evolution_error() {
        // A persistent tone is an exact eigenfunction: no error at any lag.
        let (dt, freq) = (0.2, 0.6416);
        let x: Vec<f64> = (0..4000)
            .map(|k| 3.0 * (2.0 * PI * freq * k as f64 * dt + 0.7).cos())
            .collect();
        let config = WaveletConfig {
            dt,
            ..WaveletConfig::new(0.1)
        };
        let tone = wavelet_filter(&row_matrix(&x), freq, &config).unwrap();
        for lag in [1, 10, 1000] {
            assert!(tone.evolution_error(0, lag).unwrap() < 1e-9);
        }

        // Filtering the same tone slightly off-centre leaves it rotating at its
        // own frequency, so the error is that of the frequency mismatch.
        let offset = 0.02;
        let detuned = wavelet_filter(&row_matrix(&x), freq + offset, &config).unwrap();
        for lag in [1, 3] {
            let tau = lag as f64 * dt;
            let want = 2.0 * (PI * offset * tau).sin().abs();
            assert!((detuned.evolution_error(0, lag).unwrap() - want).abs() < 1e-9);
        }

        // With a stride, the lag counts output columns.
        let strided_config = WaveletConfig {
            stride: 3,
            ..config.clone()
        };
        let strided = wavelet_filter(&row_matrix(&x), freq + offset, &strided_config).unwrap();
        let want = 2.0 * (PI * offset * 3.0 * dt).sin().abs();
        assert!((strided.evolution_error(0, 1).unwrap() - want).abs() < 1e-9);

        // Zero-padded edges are left out of the estimate.
        let padded_config = WaveletConfig {
            boundary: Boundary::ZeroPad,
            ..config.clone()
        };
        let padded = wavelet_filter(&row_matrix(&x), freq, &padded_config).unwrap();
        assert!(padded.evolution_error(0, 10).unwrap() < 1e-9);

        // Nothing to measure: bad row, lag past the record, or a zero series.
        assert!(tone.evolution_error(1, 1).is_none());
        assert!(tone.evolution_error(0, tone.n_out).is_none());
        assert!(tone.evolution_error(0, tone.n_out - 1).is_some());
        let silent = wavelet_filter(&row_matrix(&vec![0.0; 4000]), freq, &config).unwrap();
        assert!(silent.evolution_error(0, 1).is_none());
    }

    // ---- Edges, sampling, bookkeeping -----------------------------------

    #[test]
    fn test_valid_boundary_bookkeeping() {
        let y = row_matrix(&noise(1000, 1));
        let config = WaveletConfig {
            half_window: Some(50.0),
            ..WaveletConfig::new(0.02)
        };
        let result = wavelet_filter(&y, 0.1, &config).unwrap();
        assert_eq!(result.half_window_samples, 50);
        assert_eq!(result.first_index, 50);
        assert_eq!(result.n_out, 900);
        assert_eq!(result.valid_columns, (0, 900));
        assert_eq!(result.coefficients[0].len(), 900);
        assert_eq!(result.sample_index(899), 949);
    }

    #[test]
    fn test_zero_pad_matches_valid_in_the_interior() {
        let y = row_matrix(&noise(1000, 1));
        let valid_config = WaveletConfig {
            half_window: Some(50.0),
            ..WaveletConfig::new(0.02)
        };
        let padded_config = WaveletConfig {
            boundary: Boundary::ZeroPad,
            ..valid_config.clone()
        };
        let valid = wavelet_filter(&y, 0.1, &valid_config).unwrap();
        let padded = wavelet_filter(&y, 0.1, &padded_config).unwrap();
        assert_eq!(padded.first_index, 0);
        assert_eq!(padded.n_out, 1000);
        assert_eq!(padded.valid_columns, (50, 950));
        let (lo, hi) = padded.valid_columns;
        let interior = vec![padded.coefficients[0][lo..hi].to_vec()];
        assert!(max_relative_diff(&valid.coefficients, &interior) < 1e-13);
    }

    #[test]
    fn test_stride_subsamples_the_output() {
        let y = row_matrix(&noise(1003, 4));
        for boundary in [Boundary::Valid, Boundary::ZeroPad] {
            let dense_config = WaveletConfig {
                half_window: Some(40.0),
                boundary,
                ..WaveletConfig::new(0.02)
            };
            let strided_config = WaveletConfig {
                stride: 5,
                ..dense_config.clone()
            };
            let dense = wavelet_filter(&y, 0.1, &dense_config).unwrap();
            let strided = wavelet_filter(&y, 0.1, &strided_config).unwrap();
            assert_eq!(strided.n_out, dense.n_out.div_ceil(5));
            for c in 0..strided.n_out {
                let diff = (strided.coefficients[0][c] - dense.coefficients[0][5 * c]).norm();
                assert!(diff < 1e-13);
                assert_eq!(strided.sample_index(c), dense.sample_index(5 * c));
            }
            // Every column flagged valid has its whole window inside the record.
            let (lo, hi) = strided.valid_columns;
            for c in 0..strided.n_out {
                let k = strided.sample_index(c);
                let inside = k >= 40 && k + 40 < 1003;
                assert_eq!(inside, c >= lo && c < hi, "{boundary:?} column {c}");
            }
        }
    }

    #[test]
    fn test_centering() {
        let x = noise(800, 6);
        let shifted: Vec<f64> = x.iter().map(|v| v + 25.0).collect();
        let config = WaveletConfig {
            half_window: Some(60.0),
            ..WaveletConfig::new(0.02)
        };
        // A constant offset is removed with the mean and reported back.
        let a = wavelet_filter(&row_matrix(&x), 0.02, &config).unwrap();
        let b = wavelet_filter(&row_matrix(&shifted), 0.02, &config).unwrap();
        assert!(max_relative_diff(&a.coefficients, &b.coefficients) < 1e-10);
        assert!((b.means[0] - a.means[0] - 25.0).abs() < 1e-10);

        // Without centering, a zero-frequency band passes the constant.
        let raw = WaveletConfig {
            center: false,
            ..WaveletConfig::new(0.02)
        };
        let constant = row_matrix(&vec![4.0; 800]);
        let passed = wavelet_filter(&constant, 0.0, &raw).unwrap();
        assert_eq!(passed.means[0], 0.0);
        assert!((passed.coefficients[0][10].re - 4.0).abs() < 1e-6);
        assert!(passed.coefficients[0][10].im.abs() < 1e-12);
    }

    #[test]
    fn test_multiple_rows_are_filtered_independently() {
        let (a, b) = (noise(600, 1), noise(600, 2));
        let mut y = Mat::<f64>::zeros(2, 600);
        for t in 0..600 {
            y[(0, t)] = a[t];
            y[(1, t)] = b[t];
        }
        let config = WaveletConfig::new(0.03);
        let both = wavelet_filter(&y, 0.1, &config).unwrap();
        let only_b = wavelet_filter(&row_matrix(&b), 0.1, &config).unwrap();
        assert_eq!(both.n_obs, 2);
        assert_eq!(both.means.len(), 2);
        assert!(max_relative_diff(&[both.coefficients[1].clone()], &only_b.coefficients) < 1e-13);
    }

    #[test]
    fn test_scalogram_matches_filter() {
        let x = noise(2500, 8);
        let freqs = [0.0, 0.05, 0.11, 0.3];
        for method in [ConvMethod::Direct, ConvMethod::Fft] {
            let config = WaveletConfig {
                method,
                ..WaveletConfig::new(0.01)
            };
            let scalogram = wavelet_scalogram(&x, &freqs, &config).unwrap();
            assert_eq!(scalogram.coefficients.len(), freqs.len());
            assert_eq!(scalogram.freqs, freqs);
            for (j, &freq) in freqs.iter().enumerate() {
                let single = wavelet_filter(&row_matrix(&x), freq, &config).unwrap();
                assert_eq!(single.n_out, scalogram.n_out);
                assert_eq!(single.first_index, scalogram.first_index);
                assert!((single.means[0] - scalogram.mean).abs() < 1e-15);
                let diff =
                    max_relative_diff(&single.coefficients, &[scalogram.coefficients[j].clone()]);
                assert!(diff < 1e-12, "{method:?} freq {freq}: {diff}");
                let (a, b) = (
                    single.evolution_error(0, 3),
                    scalogram.evolution_error(j, 3),
                );
                assert!((a.unwrap() - b.unwrap()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_scalogram_localizes_a_burst_in_time_and_frequency() {
        // A Gaussian-windowed burst at 0.12 cycles per sample, centred on
        // sample 3000, in an otherwise silent record.
        let n = 6000;
        let x: Vec<f64> = (0..n)
            .map(|k| {
                let t = k as f64 - 3000.0;
                (-t * t / (2.0 * 150.0 * 150.0)).exp() * (2.0 * PI * 0.12 * k as f64).cos()
            })
            .collect();
        let freqs: Vec<f64> = (1..=40).map(|j| j as f64 * 0.005).collect();
        let result = wavelet_scalogram(&x, &freqs, &WaveletConfig::new(0.004)).unwrap();

        let (mut best, mut best_freq, mut best_column) = (0.0, 0, 0);
        for (j, row) in result.coefficients.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                if value.norm() > best {
                    (best, best_freq, best_column) = (value.norm(), j, c);
                }
            }
        }
        assert!((result.freqs[best_freq] - 0.12).abs() < 1e-12);
        assert!((result.sample_index(best_column) as i64 - 3000).abs() <= 2);
    }

    #[test]
    fn test_short_record_is_an_error_that_states_the_need() {
        let y = row_matrix(&noise(100, 1));
        let config = WaveletConfig {
            half_window: Some(60.0),
            ..WaveletConfig::new(0.02)
        };
        let err = wavelet_filter(&y, 0.1, &config).unwrap_err().to_string();
        assert!(err.contains("100 samples"), "{err}");
        assert!(err.contains("at least 121 samples"), "{err}");

        // A band far too narrow for the record: the default window alone is
        // millions of samples.
        let err = wavelet_filter(&y, 0.1, &WaveletConfig::new(1e-7))
            .unwrap_err()
            .to_string();
        assert!(err.contains("larger `bandwidth`"), "{err}");

        // Exactly long enough gives a single output.
        let y = row_matrix(&noise(121, 1));
        assert_eq!(wavelet_filter(&y, 0.1, &config).unwrap().n_out, 1);
    }

    #[test]
    fn test_band_must_fit_below_nyquist() {
        let y = row_matrix(&noise(2000, 1));
        // Nyquist is 0.5 cycles per sample; Gabor needs three bandwidths clear.
        assert!(wavelet_filter(&y, 0.45, &WaveletConfig::new(0.02)).is_err());
        assert!(wavelet_filter(&y, 0.43, &WaveletConfig::new(0.02)).is_ok());
        assert!(wavelet_filter(&y, -0.45, &WaveletConfig::new(0.02)).is_err());
        // The limit scales with the sampling rate.
        let fast = WaveletConfig {
            dt: 0.1,
            ..WaveletConfig::new(0.02)
        };
        assert!(wavelet_filter(&y, 0.45, &fast).is_ok());
        assert!(
            wavelet_scalogram(&noise(2000, 1), &[0.1, 0.49], &WaveletConfig::new(0.02)).is_err()
        );
    }

    #[test]
    fn test_invalid_configuration_is_rejected() {
        let y = row_matrix(&noise(500, 1));
        let good = WaveletConfig::new(0.02);
        let bad = [
            WaveletConfig {
                bandwidth: 0.0,
                ..good.clone()
            },
            WaveletConfig {
                bandwidth: -0.1,
                ..good.clone()
            },
            WaveletConfig {
                bandwidth: f64::NAN,
                ..good.clone()
            },
            WaveletConfig {
                dt: 0.0,
                ..good.clone()
            },
            WaveletConfig {
                stride: 0,
                ..good.clone()
            },
            WaveletConfig {
                half_window: Some(-1.0),
                ..good.clone()
            },
            WaveletConfig {
                half_window: Some(1e30),
                ..good.clone()
            },
        ];
        for config in &bad {
            assert!(wavelet_filter(&y, 0.1, config).is_err(), "{config:?}");
            assert!(wavelet_kernel(0.1, config).is_err(), "{config:?}");
        }
        assert!(wavelet_filter(&y, f64::INFINITY, &good).is_err());

        let mut with_nan = y.clone();
        with_nan[(0, 3)] = f64::NAN;
        assert!(wavelet_filter(&with_nan, 0.1, &good).is_err());

        assert!(wavelet_scalogram(&[], &[0.1], &good).is_err());
        assert!(wavelet_scalogram(&[1.0, f64::NAN], &[0.1], &good).is_err());
        assert!(wavelet_scalogram(&noise(500, 1), &[], &good).is_err());
    }
}
