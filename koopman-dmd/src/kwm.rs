//! Koopman Wavelet Modes and reconstruction from wavelet filter banks.
//!
//! A Koopman mode is the spatial pattern that goes with one oscillation of a
//! vector of observables: a velocity field, a set of sensor readings. For
//! chaotic and broadband data no single frequency carries finite weight, so
//! the oscillation is replaced by a *band* of frequencies, selected by a
//! wavelet filter ([`crate::wavelet`]), and the mode becomes a Koopman Wavelet
//! Mode: a fixed spatial pattern whose amplitude and phase are carried by one
//! scalar pseudo-eigenfunction that can emerge, oscillate coherently, and fade.
//!
//! # Koopman Wavelet Modes
//!
//! For each band, [`kwm()`] computes
//!
//! - a scalar pseudo-eigenfunction `φ`: the wavelet filter applied to one
//!   scalar observable (a chosen row, a weighted sum of rows, or the
//!   combination of rows that carries most of the band's energy), then scaled
//!   to unit mean square along the trajectory, `φ̂ = φ / ‖φ‖`;
//! - the mode `σ = ⟨y, φ̂⟩`, one complex number per observable: the time
//!   average of `y · conj(φ̂)`.
//!
//! `σ[a]·φ̂(t)` is the projection of observable `a` onto the pseudo-eigenfunction.
//! The data are real, so every band at a positive frequency has a mirror image
//! at the negative one, and the band's contribution to observable `a` is
//! `2·Re(σ[a]·φ̂(t))`. A band centred at zero frequency is its own mirror image
//! and contributes `Re(σ[a]·φ̂(t))`. [`kwm_reconstruct`] sums these.
//!
//! For a persistent oscillation `A·cos(ωt + p)` the mode is `(A/2)·exp(ip)` up
//! to a phase common to all observables, which is the classical Koopman mode.
//!
//! # Overlapping bands
//!
//! Projections onto pseudo-eigenfunctions that are not orthogonal count shared
//! content more than once. With [`KwmConfig::dual`] the coefficients are
//! instead taken against the biorthogonal dual family, which makes the sum over
//! all bands the least-squares fit of the data by the pseudo-eigenfunctions.
//!
//! # Filter banks
//!
//! A [`FilterBank`] is a set of bands that share one kernel and bandwidth, and
//! [`wavelet_reconstruct`] sums the band-filtered data over any subset of them.
//! [`wavelet_filter_bank`] builds a bank whose bands tile the frequency axis
//! from zero to the Nyquist frequency. With the B-spline or Shannon kernel
//! those bands sum to the identity, so the sum of all of them returns the data
//! exactly, whatever the kernel length.
//!
//! # Reference
//!
//! Mezić (2026), *Fleeting Coherence in Chaotic Dynamics*, arXiv:2612.16325:
//! equation 16 and Appendix D.2 for the mode, D.3 for filters that sum to one,
//! D.4 (A236–A238) for the dual family.

use std::f64::consts::PI;

use faer::Mat;
use rayon::prelude::*;

use crate::types::{DmdError, C64};
use crate::utils::{pinv, validate_matrix};
use crate::wavelet::{self, Boundary, FilterPlan, WaveletConfig, WaveletKernel};

/// Working memory `kwm` allows itself for caches and for holding filtered data
/// of bands processed at the same time. Past it, row spectra are recomputed
/// instead of kept and bands are processed one at a time.
const MEMORY_BUDGET_BYTES: usize = 1 << 30;

/// Relative change of the captured energy at which power iteration stops.
const POWER_TOLERANCE: f64 = 1e-13;

/// Upper limit on power iterations per band.
const MAX_POWER_ITERATIONS: usize = 1000;

/// A filtered reference smaller than this fraction of the reference itself is
/// treated as zero, and the band as empty.
const EMPTY_BAND_RATIO: f64 = 1e-12;

/// Directions of the dual system weaker than this fraction of its trace are
/// left out of the solve.
const DUAL_RCOND: f64 = 1e-10;

/// Output samples per rayon task when combining filtered rows.
const COMBINE_CHUNK: usize = 4096;

/// The scalar observable whose filtered version is the pseudo-eigenfunction.
#[derive(Debug, Clone, PartialEq)]
pub enum KwmReference {
    /// One row of the data.
    Row(usize),
    /// A weighted sum of the rows, one real weight per row.
    Weights(Vec<f64>),
    /// For each band, the combination of rows whose filtered version carries
    /// the largest share of the band's energy. Found by power iteration, which
    /// holds the filtered data of the band in memory (`n_obs × n_out` complex
    /// values).
    Dominant,
}

/// Configuration for [`kwm`].
///
/// ```
/// use koopman_dmd::{KwmConfig, KwmReference, WaveletConfig};
///
/// let wavelet = WaveletConfig { dt: 0.01, ..WaveletConfig::new(0.5) };
/// let config = KwmConfig {
///     reference: KwmReference::Row(0),
///     ..KwmConfig::new(wavelet)
/// };
/// assert!(!config.dual);
/// ```
#[derive(Debug, Clone)]
pub struct KwmConfig {
    /// Kernel, bandwidth and sampling, shared by all bands. The boundary must
    /// be [`Boundary::Valid`]: time averages are taken only where the whole
    /// window lies inside the record. A `stride` above one thins the stored
    /// pseudo-eigenfunctions and the reconstruction, not the time averages,
    /// which always use every sample.
    pub wavelet: WaveletConfig,
    /// Scalar observable that defines each pseudo-eigenfunction.
    pub reference: KwmReference,
    /// Also compute dual coefficients, for bands that overlap.
    pub dual: bool,
}

impl KwmConfig {
    /// Dominant reference, no dual coefficients.
    pub fn new(wavelet: WaveletConfig) -> Self {
        Self {
            wavelet,
            reference: KwmReference::Dominant,
            dual: false,
        }
    }
}

/// Result of [`kwm`].
#[derive(Debug, Clone)]
pub struct KwmResult {
    /// Koopman Wavelet Modes (n_obs × n_band): `modes[a][k]` is the projection
    /// of observable `a` onto the pseudo-eigenfunction of band `k`.
    pub modes: Vec<Vec<C64>>,
    /// Dual coefficients (n_obs × n_band), when [`KwmConfig::dual`] is set.
    pub dual_modes: Option<Vec<Vec<C64>>>,
    /// Pseudo-eigenfunctions (n_band × n_out), each scaled to unit mean square
    /// over every sample of the valid range.
    pub pseudo_eigenfunctions: Vec<Vec<C64>>,
    /// Root-mean-square size of each pseudo-eigenfunction before it was
    /// normalized. Zero marks an empty band, whose pseudo-eigenfunction and
    /// modes are zero.
    pub amplitudes: Vec<f64>,
    /// Share of the data's variance that passes each band's filter, summed
    /// over observables.
    pub band_energy: Vec<f64>,
    /// Share of each band's filtered energy that lies along its
    /// pseudo-eigenfunction: one when every filtered observable is a multiple
    /// of it, so that the band is a single spatial pattern.
    pub rank_one_fraction: Vec<f64>,
    /// Centre frequencies (cycles per time unit).
    pub freqs: Vec<f64>,
    /// Filter bandwidth, the same for every band (cycles per time unit).
    pub bandwidth: f64,
    /// Filter shape.
    pub kernel: WaveletKernel,
    /// Time between input samples.
    pub dt: f64,
    /// Input sample index that output column 0 belongs to.
    pub first_index: usize,
    /// Input samples between consecutive output columns.
    pub stride: usize,
    /// Kernel half-window in samples.
    pub half_window_samples: usize,
    /// Nominal (narrow-band) effective spectral width in cycles per time
    /// unit; see [`WaveletKernel::effective_width`].
    pub effective_width: f64,
    /// Row means removed before filtering (zeros when centering is off).
    pub means: Vec<f64>,
    /// Number of observables.
    pub n_obs: usize,
    /// Number of output columns.
    pub n_out: usize,
}

impl KwmResult {
    /// Number of bands.
    pub fn n_bands(&self) -> usize {
        self.freqs.len()
    }

    /// Mode of one band: its coefficient for every observable.
    ///
    /// # Panics
    /// If `band` is out of range.
    pub fn mode(&self, band: usize) -> Vec<C64> {
        self.modes.iter().map(|row| row[band]).collect()
    }

    /// Input sample index of an output column.
    pub fn sample_index(&self, column: usize) -> usize {
        self.first_index + column * self.stride
    }

    /// Time of an output column, measured from the first input sample.
    pub fn time(&self, column: usize) -> f64 {
        self.sample_index(column) as f64 * self.dt
    }

    /// Nominal time span over which each pseudo-eigenfunction evolves as
    /// `exp(iωt)` to within relative error `delta`; see
    /// [`WaveletFilterResult::coherence_time`](crate::WaveletFilterResult::coherence_time).
    pub fn coherence_time(&self, delta: f64) -> f64 {
        wavelet::coherence_time(delta, self.effective_width)
    }

    /// Measured relative error of the eigenfunction relation for one band's
    /// pseudo-eigenfunction after `lag` output columns; see
    /// [`WaveletFilterResult::evolution_error`](crate::WaveletFilterResult::evolution_error).
    ///
    /// A band that holds only leakage from other frequencies shows up here: its
    /// pseudo-eigenfunction does not rotate at the band's own frequency, so the
    /// error is large from the first lag.
    ///
    /// Returns `None` if `band` is out of range, if there are not more than
    /// `lag` columns, or if the band is empty.
    pub fn evolution_error(&self, band: usize, lag: usize) -> Option<f64> {
        let tau = (lag * self.stride) as f64 * self.dt;
        wavelet::evolution_error(
            self.pseudo_eigenfunctions.get(band)?,
            (0, self.n_out),
            *self.freqs.get(band)?,
            tau,
            lag,
        )
    }
}

/// Compute Koopman Wavelet Modes of trajectory data for a set of bands.
///
/// # Arguments
/// * `y` - Trajectory data (n_obs × n_time), uniformly sampled.
/// * `freqs` - Centre frequency of each band, in cycles per time unit, zero or
///   positive. The negative-frequency mirror of each band is implied.
/// * `config` - Wavelet settings, reference observable, dual coefficients.
///
/// # What to check in the result
/// A mode is meaningful only if its band holds something. `band_energy` near
/// zero, or an [`evolution_error`](KwmResult::evolution_error) of order one at
/// a short lag, marks a band whose pseudo-eigenfunction is leakage from other
/// frequencies. `rank_one_fraction` well below one means the band holds more
/// than one spatial pattern, and the mode is only the largest part of it.
///
/// Time averages over a finite record are not exactly orthogonal between
/// bands, or between a band and its mirror image: expect cross-talk of order
/// `1 / (record length × frequency separation)` in `modes`. Dual coefficients
/// remove it. A band whose centre is closer to zero than about
/// one bandwidth, but not at zero, overlaps its own mirror image and needs
/// dual coefficients for the same reason.
///
/// # Cost
/// One filtering of every row per band. With [`KwmReference::Dominant`] the
/// filtered data of a band are held in memory while it is processed
/// (`n_obs × n_time` complex values), and as many bands are processed at once
/// as fit in about 1 GiB. Dual coefficients add `n_band² · n_time` operations
/// and hold every pseudo-eigenfunction at full length until they are solved.
///
/// # Errors
/// [`DmdError::InvalidInput`] if the wavelet configuration is invalid or asks
/// for zero padding, a frequency is negative or its band does not fit below
/// the Nyquist frequency, the reference is out of range or all zero, or the
/// record is shorter than the kernel.
///
/// # Example
/// ```
/// use koopman_dmd::{kwm, kwm_reconstruct, KwmConfig, WaveletConfig};
/// use std::f64::consts::{FRAC_PI_2, PI};
///
/// // Two sensors see the same oscillation at 0.05 cycles per sample, with
/// // different amplitudes and a quarter-cycle lag.
/// let n = 4000;
/// let mut y = faer::Mat::<f64>::zeros(2, n);
/// for k in 0..n {
///     let phase = 2.0 * PI * 0.05 * k as f64;
///     y[(0, k)] = 2.0 * phase.cos();
///     y[(1, k)] = 0.5 * (phase - FRAC_PI_2).cos();
/// }
///
/// let config = KwmConfig::new(WaveletConfig::new(0.005));
/// let result = kwm(&y, &[0.05], &config).unwrap();
///
/// // The band is a single spatial pattern,
/// assert!(result.rank_one_fraction[0] > 0.999);
/// // and the mode holds each sensor's amplitude and relative phase, to within
/// // the cross-talk a finite record leaves (see above).
/// let ratio = result.modes[1][0] / result.modes[0][0];
/// assert!((ratio.norm() - 0.25).abs() < 1e-3);
/// assert!((ratio.arg() + FRAC_PI_2).abs() < 1e-3);
///
/// // Mode times pseudo-eigenfunction rebuilds the data.
/// let rebuilt = kwm_reconstruct(&result, None).unwrap();
/// let column = 100;
/// let sample = result.sample_index(column);
/// assert!((rebuilt[(0, column)] + result.means[0] - y[(0, sample)]).abs() < 1e-2);
/// ```
pub fn kwm(y: &Mat<f64>, freqs: &[f64], config: &KwmConfig) -> Result<KwmResult, DmdError> {
    kwm_with_budget(y, freqs, config, MEMORY_BUDGET_BYTES)
}

/// One band's share of the result.
struct BandOutcome {
    pseudo_eigenfunction: Vec<C64>,
    amplitude: f64,
    modes: Vec<C64>,
    band_energy: f64,
    rank_one_fraction: f64,
}

/// What one observable contributes to a band's statistics.
struct RowStats {
    /// `⟨y, φ̂⟩`: projection of the data.
    mode: C64,
    /// `⟨F, φ̂⟩`: projection of the filtered data.
    along: C64,
    /// Mean of `|F|²`.
    energy: f64,
    /// Mean square of the real band component.
    real_energy: f64,
}

fn kwm_with_budget(
    y: &Mat<f64>,
    freqs: &[f64],
    config: &KwmConfig,
    budget: usize,
) -> Result<KwmResult, DmdError> {
    validate_matrix(y, 1, 1)?;
    let wavelet_config = &config.wavelet;
    wavelet::check_config(wavelet_config)?;
    if wavelet_config.boundary != Boundary::Valid {
        return Err(DmdError::InvalidInput(
            "kwm takes time averages only where the whole window lies inside the record; \
             use `Boundary::Valid`"
                .into(),
        ));
    }
    if freqs.is_empty() {
        return Err(DmdError::InvalidInput("need at least one frequency".into()));
    }
    for &freq in freqs {
        check_band_frequency(freq, wavelet_config)?;
    }

    let n_obs = y.nrows();
    let n = y.ncols();
    let reference_weights = match &config.reference {
        KwmReference::Row(row) => {
            if *row >= n_obs {
                return Err(DmdError::InvalidInput(format!(
                    "reference row {row} out of range (n_obs={n_obs})"
                )));
            }
            let mut weights = vec![0.0; n_obs];
            weights[*row] = 1.0;
            Some(weights)
        }
        KwmReference::Weights(weights) => {
            if weights.len() != n_obs {
                return Err(DmdError::InvalidInput(format!(
                    "reference has {} weights but the data have {n_obs} rows",
                    weights.len()
                )));
            }
            if weights.iter().any(|w| !w.is_finite()) {
                return Err(DmdError::InvalidInput(
                    "reference weights contain NaN or Inf values".into(),
                ));
            }
            if weights.iter().all(|&w| w == 0.0) {
                return Err(DmdError::InvalidInput(
                    "reference weights are all zero".into(),
                ));
            }
            Some(weights.clone())
        }
        KwmReference::Dominant => None,
    };

    // Time averages use every sample of the valid range, whatever the stride.
    // The data are not band-limited, so averaging them against a
    // pseudo-eigenfunction on a thinned grid would alias other frequencies
    // into the modes. The stride only thins what is stored at the end.
    let stride = wavelet_config.stride;
    let every_sample = WaveletConfig {
        stride: 1,
        ..wavelet_config.clone()
    };
    let plan = FilterPlan::new(n, &every_sample)?;
    let (first, n_valid) = (plan.grid.first_index, plan.grid.n_out);
    let columns = n_valid as f64;
    let thin = |series: Vec<C64>| -> Vec<C64> {
        if stride == 1 {
            series
        } else {
            series.into_iter().step_by(stride).collect()
        }
    };

    // Centred rows; every band filters all of them.
    let (rows, means): (Vec<Vec<f64>>, Vec<f64>) = (0..n_obs)
        .map(|a| {
            let mut x: Vec<f64> = (0..n).map(|t| y[(a, t)]).collect();
            let mean = wavelet::remove_mean(&mut x, wavelet_config.center);
            (x, mean)
        })
        .unzip();

    // Variance of the data over the valid range, summed over observables.
    let valid = first..first + n_valid;
    let total_variance: f64 = rows
        .iter()
        .map(|x| x[valid.clone()].iter().map(|v| v * v).sum::<f64>() / columns)
        .sum();

    // Row spectra are reused by every band when they fit in the budget. With
    // direct summation there is none to keep and this collects to `None`.
    let spectra: Option<Vec<Vec<C64>>> = if plan.spectrum_bytes().saturating_mul(n_obs) <= budget {
        rows.par_iter().map(|x| plan.spectrum(x)).collect()
    } else {
        None
    };

    // The reference observable, its spectrum, and its size over the valid
    // range, against which an empty band is judged.
    let reference = reference_weights.map(|weights| {
        let mut series = vec![0.0; n];
        for (x, &w) in rows.iter().zip(&weights) {
            if w != 0.0 {
                for (s, &v) in series.iter_mut().zip(x) {
                    *s += w * v;
                }
            }
        }
        let spectrum = plan.spectrum(&series);
        (series, spectrum)
    });
    let reference_scale = match &reference {
        Some((series, _)) => {
            (series[valid.clone()].iter().map(|v| v * v).sum::<f64>() / columns).sqrt()
        }
        None => total_variance.sqrt(),
    };

    let process = |freq: f64| -> BandOutcome {
        let kernel = plan.kernel(freq);
        let weight = band_weight(freq);
        let filter_row = |a: usize| {
            let row_hat = spectra.as_ref().map(|s| s[a].as_slice());
            plan.filter(&rows[a], row_hat, &kernel)
        };

        // The scalar pseudo-eigenfunction. For the dominant reference the
        // filtered rows are kept, since the statistics below need them again.
        let (phi, held) = match &reference {
            Some((series, spectrum)) => (plan.filter(series, spectrum.as_deref(), &kernel), None),
            None => {
                let filtered: Vec<Vec<C64>> = (0..n_obs).into_par_iter().map(filter_row).collect();
                let weights = dominant_weights(&filtered);
                let conjugated: Vec<C64> = weights.iter().map(|w| w.conj()).collect();
                (combine(&filtered, &conjugated), Some(filtered))
            }
        };

        let amplitude = mean_square(&phi).sqrt();
        let empty = !amplitude.is_finite() || amplitude <= EMPTY_BAND_RATIO * reference_scale;
        let phi_hat: Vec<C64> = if empty {
            vec![C64::zero(); n_valid]
        } else {
            phi.iter().map(|&v| v / amplitude).collect()
        };

        let stats: Vec<RowStats> = (0..n_obs)
            .into_par_iter()
            .map(|a| {
                let computed;
                let filtered: &[C64] = match &held {
                    Some(filtered) => &filtered[a],
                    None => {
                        computed = filter_row(a);
                        &computed
                    }
                };
                let (mut mode, mut along) = (C64::zero(), C64::zero());
                let (mut energy, mut real_energy) = (0.0, 0.0);
                for (c, (&f, &p)) in filtered.iter().zip(&phi_hat).enumerate() {
                    let conjugate = p.conj();
                    mode += conjugate * rows[a][first + c];
                    along += f * conjugate;
                    energy += f.norm_sqr();
                    real_energy += f.re * f.re;
                }
                RowStats {
                    mode: mode / columns,
                    along: along / columns,
                    energy: energy / columns,
                    real_energy: weight * weight * real_energy / columns,
                }
            })
            .collect();

        let band_power: f64 = stats.iter().map(|s| s.energy).sum();
        let along_power: f64 = stats.iter().map(|s| s.along.norm_sqr()).sum();
        let real_power: f64 = stats.iter().map(|s| s.real_energy).sum();
        BandOutcome {
            // The dual solve below needs every sample; without it the
            // pseudo-eigenfunction can be thinned straight away.
            pseudo_eigenfunction: if config.dual { phi_hat } else { thin(phi_hat) },
            amplitude: if empty { 0.0 } else { amplitude },
            modes: stats.iter().map(|s| s.mode).collect(),
            band_energy: if total_variance > 0.0 {
                real_power / total_variance
            } else {
                0.0
            },
            rank_one_fraction: if band_power > 0.0 {
                along_power / band_power
            } else {
                0.0
            },
        }
    };

    // Only the dominant reference holds a band's filtered data, so only it
    // limits how many bands are in progress at once.
    let held_bytes = match config.reference {
        KwmReference::Dominant => n_obs
            .saturating_mul(n_valid)
            .saturating_mul(std::mem::size_of::<C64>()),
        _ => 0,
    };
    let in_flight = budget
        .checked_div(held_bytes)
        .map_or(freqs.len(), |bands| bands.clamp(1, freqs.len()));
    let mut outcomes: Vec<BandOutcome> = Vec::with_capacity(freqs.len());
    for chunk in freqs.chunks(in_flight) {
        let part: Vec<BandOutcome> = chunk.par_iter().map(|&freq| process(freq)).collect();
        outcomes.extend(part);
    }

    let modes: Vec<Vec<C64>> = (0..n_obs)
        .map(|a| outcomes.iter().map(|band| band.modes[a]).collect())
        .collect();
    let amplitudes = outcomes.iter().map(|band| band.amplitude).collect();
    let band_energy = outcomes.iter().map(|band| band.band_energy).collect();
    let rank_one_fraction = outcomes.iter().map(|band| band.rank_one_fraction).collect();
    let pseudo_eigenfunctions: Vec<Vec<C64>> = outcomes
        .into_iter()
        .map(|band| band.pseudo_eigenfunction)
        .collect();

    let (dual_modes, pseudo_eigenfunctions) = if config.dual {
        let dual = dual_coefficients(&pseudo_eigenfunctions, freqs, &modes)?;
        let thinned = pseudo_eigenfunctions.into_iter().map(thin).collect();
        (Some(dual), thinned)
    } else {
        (None, pseudo_eigenfunctions)
    };
    let n_out = n_valid.div_ceil(stride);

    Ok(KwmResult {
        modes,
        dual_modes,
        pseudo_eigenfunctions,
        amplitudes,
        band_energy,
        rank_one_fraction,
        freqs: freqs.to_vec(),
        bandwidth: wavelet_config.bandwidth,
        kernel: wavelet_config.kernel,
        dt: wavelet_config.dt,
        first_index: first,
        stride,
        half_window_samples: plan.m,
        effective_width: wavelet_config
            .kernel
            .effective_width(wavelet_config.bandwidth),
        means,
        n_obs,
        n_out,
    })
}

/// Rebuild the centred data from Koopman Wavelet Modes.
///
/// Returns the sum over the chosen bands of `2·Re(σ·φ̂)` (without the factor 2
/// for a band at zero frequency), as an n_obs × n_out matrix on the output
/// columns of `result`. Add `result.means[a]` to row `a` to compare with the
/// data as given.
///
/// Dual coefficients are used when the result has them. They make the sum
/// over *all* bands the least-squares fit of the data; a subset of bands then
/// gives part of that fit, not the best fit by the subset.
///
/// # Arguments
/// * `result` - Output of [`kwm`].
/// * `bands` - Indices of the bands to include; `None` for all.
///
/// # Errors
/// [`DmdError::InvalidInput`] if `bands` is empty, repeats an index, or holds
/// one that is out of range.
pub fn kwm_reconstruct(result: &KwmResult, bands: Option<&[usize]>) -> Result<Mat<f64>, DmdError> {
    let indices = select_bands(bands, result.n_bands())?;
    let coefficients = result.dual_modes.as_ref().unwrap_or(&result.modes);

    let rows: Vec<Vec<f64>> = coefficients
        .par_iter()
        .map(|sigma| {
            let mut row = vec![0.0; result.n_out];
            for &k in &indices {
                let weight = band_weight(result.freqs[k]);
                let s = sigma[k];
                for (value, phi) in row.iter_mut().zip(&result.pseudo_eigenfunctions[k]) {
                    *value += weight * (s.re * phi.re - s.im * phi.im);
                }
            }
            row
        })
        .collect();
    Ok(matrix_from_rows(&rows, result.n_out))
}

/// A set of wavelet bands that share one kernel, bandwidth and sampling.
///
/// Build one that tiles the frequency axis with [`wavelet_filter_bank`], or
/// one from chosen centre frequencies with [`FilterBank::new`].
#[derive(Debug, Clone)]
pub struct FilterBank {
    /// Centre frequency of each band (cycles per time unit), zero or positive.
    pub freqs: Vec<f64>,
    /// Weight of each band's real part when a real signal is rebuilt: 1 for a
    /// band that is its own mirror image (centred at zero or at the Nyquist
    /// frequency), 2 for every other band, which stands for itself and its
    /// negative-frequency mirror.
    pub weights: Vec<f64>,
    /// Kernel, bandwidth, sampling and edge settings shared by all bands.
    pub config: WaveletConfig,
}

impl FilterBank {
    /// A bank with the given centre frequencies.
    ///
    /// Such a bank reconstructs the data only as far as its bands cover the
    /// spectrum; [`response`](Self::response) shows how far that is.
    ///
    /// # Errors
    /// [`DmdError::InvalidInput`] if `config` is invalid, `freqs` is empty, or
    /// a frequency is negative or its band does not fit below the Nyquist
    /// frequency.
    pub fn new(freqs: &[f64], config: WaveletConfig) -> Result<Self, DmdError> {
        wavelet::check_config(&config)?;
        if freqs.is_empty() {
            return Err(DmdError::InvalidInput("need at least one frequency".into()));
        }
        for &freq in freqs {
            check_band_frequency(freq, &config)?;
        }
        Ok(Self {
            freqs: freqs.to_vec(),
            weights: freqs.iter().map(|&freq| band_weight(freq)).collect(),
            config,
        })
    }

    /// Number of bands.
    pub fn n_bands(&self) -> usize {
        self.freqs.len()
    }

    /// Gain that [`wavelet_reconstruct`] applies to a component of the data at
    /// frequency `freq` (cycles per time unit) when it sums the chosen bands.
    ///
    /// This is the response of the sampled, truncated filters, so it includes
    /// the effect of the window length and of aliasing. One at every frequency
    /// means the bands reconstruct the data exactly; a custom bank is as good
    /// a reconstruction as this is close to one where the data have content.
    ///
    /// # Errors
    /// [`DmdError::InvalidInput`] if the bank is inconsistent, `freq` is not
    /// finite, or `bands` is empty, repeats an index, or holds one that is out
    /// of range.
    pub fn response(&self, freq: f64, bands: Option<&[usize]>) -> Result<f64, DmdError> {
        self.validate()?;
        if !freq.is_finite() {
            return Err(DmdError::InvalidInput(format!(
                "frequency must be finite, got {freq}"
            )));
        }
        let indices = select_bands(bands, self.n_bands())?;
        let m = wavelet::half_window_samples(&self.config)?;
        let envelope = wavelet::sample_envelope(&self.config, m)?;
        let taps = self.combined_taps(&envelope, &indices);
        let omega = 2.0 * PI * freq;
        Ok(taps
            .iter()
            .enumerate()
            .map(|(j, &tap)| tap * (omega * (j as f64 - m as f64) * self.config.dt).cos())
            .sum())
    }

    /// The fields are public, so a bank can arrive here hand-made.
    fn validate(&self) -> Result<(), DmdError> {
        wavelet::check_config(&self.config)?;
        if self.freqs.is_empty() {
            return Err(DmdError::InvalidInput("filter bank has no bands".into()));
        }
        if self.weights.len() != self.freqs.len() {
            return Err(DmdError::InvalidInput(format!(
                "filter bank has {} frequencies but {} weights",
                self.freqs.len(),
                self.weights.len()
            )));
        }
        let nyquist = 0.5 / self.config.dt;
        for (&freq, &weight) in self.freqs.iter().zip(&self.weights) {
            if !(freq.is_finite() && freq >= 0.0 && freq <= nyquist * (1.0 + 1e-12)) {
                return Err(DmdError::InvalidInput(format!(
                    "band frequency {freq} is outside 0..={nyquist} (the Nyquist frequency)"
                )));
            }
            if !weight.is_finite() {
                return Err(DmdError::InvalidInput(format!(
                    "band weight must be finite, got {weight}"
                )));
            }
        }
        Ok(())
    }

    /// Taps of the one real filter that equals the weighted sum of the real
    /// parts of the chosen bands: `envelope[j] · Σ_k w_k · cos(ω_k·τ_j)`.
    ///
    /// The data are real, so the real part of a band's output needs only the
    /// real part of its kernel, and the sum over bands can be taken on the
    /// kernels once instead of on the outputs for every row.
    fn combined_taps(&self, envelope: &[f64], indices: &[usize]) -> Vec<f64> {
        let m = (envelope.len() - 1) / 2;
        envelope
            .par_iter()
            .enumerate()
            .map(|(j, &e)| {
                let tau = (j as f64 - m as f64) * self.config.dt;
                let carrier: f64 = indices
                    .iter()
                    .map(|&k| self.weights[k] * (2.0 * PI * self.freqs[k] * tau).cos())
                    .sum();
                e * carrier
            })
            .collect()
    }
}

/// Build a filter bank whose bands tile the frequency axis and sum to one.
///
/// The `n_bands` centre frequencies are evenly spaced from zero to the Nyquist
/// frequency `1/(2·dt)`, both included, and the bandwidth is half the spacing.
/// With the triangular B-spline filter neighbouring bands overlap and cross at
/// half height; with the Shannon filter they are adjacent and disjoint. Either
/// way the filters sum to one at every frequency, so
/// [`wavelet_reconstruct`] over all bands returns the data exactly. This holds
/// for any kernel length, because the kernels vanish at the lags where the
/// sum over bands does not.
///
/// The exactness is lost if `config.unit_discrete_gain` is switched on, which
/// rescales every band. A shorter `config.half_window` keeps it, and makes
/// each band less selective.
///
/// # Errors
/// [`DmdError::InvalidInput`] if `n_bands` is less than 2, `dt` is not positive
/// and finite, or `kernel` is Gabor or Laplace, whose filters do not sum to
/// one.
///
/// # Example
/// ```
/// use koopman_dmd::{wavelet_filter_bank, wavelet_reconstruct, WaveletKernel};
///
/// // A chirp riding on an offset
/// let n = 1500;
/// let mut y = faer::Mat::<f64>::zeros(1, n);
/// for k in 0..n {
///     y[(0, k)] = 0.3 + (0.001 * (k * k) as f64).sin();
/// }
///
/// // Nine bands from zero to the Nyquist frequency
/// let bank = wavelet_filter_bank(9, WaveletKernel::BSpline, 1.0).unwrap();
///
/// // All of them together give the data back,
/// let all = wavelet_reconstruct(&y, &bank, None).unwrap();
/// for column in 0..all.data.ncols() {
///     let sample = all.sample_index(column);
///     assert!((all.data[(0, column)] - y[(0, sample)]).abs() < 1e-10);
/// }
/// // and a subset gives the part of the data in those bands.
/// let low = wavelet_reconstruct(&y, &bank, Some(&[1, 2])).unwrap();
/// assert_eq!(low.data.ncols(), all.data.ncols());
/// ```
pub fn wavelet_filter_bank(
    n_bands: usize,
    kernel: WaveletKernel,
    dt: f64,
) -> Result<FilterBank, DmdError> {
    if n_bands < 2 {
        return Err(DmdError::InvalidInput(format!(
            "a tiling filter bank needs at least 2 bands (zero and Nyquist), got {n_bands}"
        )));
    }
    if !(dt.is_finite() && dt > 0.0) {
        return Err(DmdError::InvalidInput(format!(
            "dt must be positive and finite, got {dt}"
        )));
    }
    if !matches!(kernel, WaveletKernel::BSpline | WaveletKernel::Shannon) {
        return Err(DmdError::InvalidInput(format!(
            "{} filters do not sum to one, so they cannot tile the frequency axis; \
             use `WaveletKernel::BSpline` or `WaveletKernel::Shannon`",
            kernel.name()
        )));
    }

    let nyquist = 0.5 / dt;
    let spacing = nyquist / (n_bands - 1) as f64;
    let mut freqs: Vec<f64> = (0..n_bands).map(|j| j as f64 * spacing).collect();
    freqs[n_bands - 1] = nyquist;
    let mut weights = vec![2.0; n_bands];
    weights[0] = 1.0;
    weights[n_bands - 1] = 1.0;

    Ok(FilterBank {
        freqs,
        weights,
        config: WaveletConfig {
            kernel,
            dt,
            ..WaveletConfig::new(0.5 * spacing)
        },
    })
}

/// Result of [`wavelet_reconstruct`].
#[derive(Debug, Clone)]
pub struct WaveletReconstruction {
    /// Sum of the chosen band components (n_obs × n_out).
    pub data: Mat<f64>,
    /// Indices of the bands that were summed.
    pub bands: Vec<usize>,
    /// Input sample index that output column 0 belongs to.
    pub first_index: usize,
    /// Input samples between consecutive output columns.
    pub stride: usize,
    /// Kernel half-window in samples.
    pub half_window_samples: usize,
    /// Half-open range of output columns whose whole window lies inside the
    /// record. Everything, for [`Boundary::Valid`].
    pub valid_columns: (usize, usize),
}

impl WaveletReconstruction {
    /// Input sample index of an output column.
    pub fn sample_index(&self, column: usize) -> usize {
        self.first_index + column * self.stride
    }
}

/// Sum the band-filtered data over some or all bands of a filter bank.
///
/// For each row this is `Σ_k w_k · Re φ_k`, where `φ_k` is the row filtered
/// onto band `k` (as [`wavelet_filter`](crate::wavelet_filter) computes it)
/// and `w_k` the band's weight. The sum is evaluated as a single real filter,
/// so its cost does not grow with the number of bands.
///
/// The mean of a row is zero-frequency content. With `bank.config.center` on
/// it is removed before filtering, so that it cannot leak into other bands,
/// and added back if a band centred at zero is among those chosen.
///
/// # Arguments
/// * `y` - Trajectory data (n_obs × n_time), uniformly sampled.
/// * `bank` - The bands.
/// * `bands` - Indices of the bands to include; `None` for all.
///
/// # Errors
/// [`DmdError::InvalidInput`] if the bank is inconsistent, `bands` is empty,
/// repeats an index or holds one that is out of range, or (with
/// [`Boundary::Valid`]) the record is shorter than the kernel.
pub fn wavelet_reconstruct(
    y: &Mat<f64>,
    bank: &FilterBank,
    bands: Option<&[usize]>,
) -> Result<WaveletReconstruction, DmdError> {
    validate_matrix(y, 1, 1)?;
    bank.validate()?;
    let indices = select_bands(bands, bank.n_bands())?;
    let config = &bank.config;
    let n = y.ncols();
    let plan = FilterPlan::new(n, config)?;

    let taps: Vec<C64> = bank
        .combined_taps(plan.envelope(), &indices)
        .into_iter()
        .map(|tap| C64::new(tap, 0.0))
        .collect();
    let kernel = plan.prepare(taps);
    let restore_mean = config.center && indices.iter().any(|&k| bank.freqs[k] == 0.0);

    let rows: Vec<Vec<f64>> = (0..y.nrows())
        .into_par_iter()
        .map(|a| {
            let mut x: Vec<f64> = (0..n).map(|t| y[(a, t)]).collect();
            let mean = wavelet::remove_mean(&mut x, config.center);
            let offset = if restore_mean { mean } else { 0.0 };
            plan.filter(&x, None, &kernel)
                .iter()
                .map(|value| value.re + offset)
                .collect()
        })
        .collect();

    Ok(WaveletReconstruction {
        data: matrix_from_rows(&rows, plan.grid.n_out),
        bands: indices,
        first_index: plan.grid.first_index,
        stride: plan.grid.stride,
        half_window_samples: plan.m,
        valid_columns: plan.grid.valid_columns,
    })
}

// ----------------------------------------------------------------------------
// Internals
// ----------------------------------------------------------------------------

/// Weight of a band's real part when a real signal is rebuilt from it: a band
/// at a positive frequency also stands for its mirror image.
fn band_weight(freq: f64) -> f64 {
    if freq == 0.0 {
        1.0
    } else {
        2.0
    }
}

/// A band frequency supplied by the user: zero or positive, with the band
/// inside the Nyquist interval.
fn check_band_frequency(freq: f64, config: &WaveletConfig) -> Result<(), DmdError> {
    wavelet::check_frequency(freq, config)?;
    if freq < 0.0 {
        return Err(DmdError::InvalidInput(format!(
            "band frequencies must be zero or positive, got {freq}; the negative-frequency \
             mirror of each band is included automatically"
        )));
    }
    Ok(())
}

/// Resolve a band selection: all bands for `None`; otherwise the indices as
/// given, which must be in range and distinct.
fn select_bands(bands: Option<&[usize]>, n_bands: usize) -> Result<Vec<usize>, DmdError> {
    let Some(bands) = bands else {
        return Ok((0..n_bands).collect());
    };
    if bands.is_empty() {
        return Err(DmdError::InvalidInput("no bands selected".into()));
    }
    let mut seen = vec![false; n_bands];
    for &k in bands {
        if k >= n_bands {
            return Err(DmdError::InvalidInput(format!(
                "band index {k} out of range (n_bands={n_bands})"
            )));
        }
        if seen[k] {
            return Err(DmdError::InvalidInput(format!(
                "band index {k} is listed more than once"
            )));
        }
        seen[k] = true;
    }
    Ok(bands.to_vec())
}

fn matrix_from_rows(rows: &[Vec<f64>], n_cols: usize) -> Mat<f64> {
    let mut matrix = Mat::<f64>::zeros(rows.len(), n_cols);
    for (a, row) in rows.iter().enumerate() {
        for (c, &value) in row.iter().enumerate() {
            matrix[(a, c)] = value;
        }
    }
    matrix
}

fn mean_square(values: &[C64]) -> f64 {
    values.iter().map(|v| v.norm_sqr()).sum::<f64>() / values.len() as f64
}

/// `Σ_a coefficients[a] · rows[a][t]` for every `t`.
fn combine(rows: &[Vec<C64>], coefficients: &[C64]) -> Vec<C64> {
    let n_out = rows[0].len();
    let mut out = vec![C64::zero(); n_out];
    out.par_chunks_mut(COMBINE_CHUNK)
        .enumerate()
        .for_each(|(chunk_index, chunk)| {
            let start = chunk_index * COMBINE_CHUNK;
            for (row, &coefficient) in rows.iter().zip(coefficients) {
                for (o, &v) in chunk.iter_mut().zip(&row[start..]) {
                    *o += coefficient * v;
                }
            }
        });
    out
}

/// Scale to unit Euclidean length; `false` if the vector is zero or not finite.
fn normalize(vector: &mut [C64]) -> bool {
    let norm = vector.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return false;
    }
    for v in vector.iter_mut() {
        *v = *v / norm;
    }
    true
}

/// Unit weights `u` for which `φ = Σ_a conj(u[a]) · F[a]` has the largest mean
/// square: the leading left singular vector of the filtered data `F`, by power
/// iteration on `F·Fᴴ` without forming it.
///
/// The captured energy never decreases from one step to the next, and the
/// iteration stops when it has stopped growing. If two patterns carry nearly
/// the same energy the result is a mixture of them that captures essentially
/// as much as either. The free phase is fixed by making the largest weight
/// real and positive, which puts `φ` in phase with that observable.
fn dominant_weights(filtered: &[Vec<C64>]) -> Vec<C64> {
    let n_obs = filtered.len();
    if n_obs == 1 {
        return vec![C64::new(1.0, 0.0)];
    }

    // A fixed pseudo-random start: generic enough not to be orthogonal to the
    // leading pattern, which a structured start (all ones, one row) can be.
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut draw = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let mut weights: Vec<C64> = (0..n_obs).map(|_| C64::new(draw(), draw())).collect();
    normalize(&mut weights);

    let mut previous = 0.0;
    for iteration in 0..MAX_POWER_ITERATIONS {
        let conjugated: Vec<C64> = weights.iter().map(|w| w.conj()).collect();
        let phi = combine(filtered, &conjugated);
        let captured = mean_square(&phi);
        // (F·Fᴴ·u)[a] is proportional to ⟨F[a], φ⟩.
        let mut next: Vec<C64> = filtered
            .par_iter()
            .map(|row| {
                let mut sum = C64::zero();
                for (&f, &p) in row.iter().zip(&phi) {
                    sum += f * p.conj();
                }
                sum
            })
            .collect();
        if !normalize(&mut next) {
            break;
        }
        weights = next;
        if iteration > 0 && (captured - previous).abs() <= POWER_TOLERANCE * captured {
            break;
        }
        previous = captured;
    }

    let largest =
        weights.iter().copied().fold(
            C64::zero(),
            |best, w| if w.norm() > best.norm() { w } else { best },
        );
    if largest.norm() > 0.0 {
        let phase = largest.conj() / largest.norm();
        for w in weights.iter_mut() {
            *w = *w * phase;
        }
    }
    weights
}

/// Coefficients of the least-squares fit of every observable by all the
/// pseudo-eigenfunctions and their mirror images.
///
/// For real data, band `k` contributes `w_k·Re(σ_k·φ̂_k) = Re σ_k · p_k + Im σ_k
/// · q_k` with the real regressors `p_k = w_k·Re φ̂_k` and `q_k = -w_k·Im φ̂_k`.
/// The normal equations of the fit are solved with a pseudo-inverse, so
/// regressors that vanish (the imaginary part of a zero-frequency band, an
/// empty band) or repeat are left out instead of making the system singular.
/// The right-hand sides are the plain projections: `⟨y, p_k⟩ = w_k·Re σ_k` and
/// `⟨y, q_k⟩ = w_k·Im σ_k`.
///
/// This is the paper's dual-family coefficient (A237) for the family made of
/// the pseudo-eigenfunctions and their complex conjugates.
fn dual_coefficients(
    pseudo_eigenfunctions: &[Vec<C64>],
    freqs: &[f64],
    modes: &[Vec<C64>],
) -> Result<Vec<Vec<C64>>, DmdError> {
    let n_bands = pseudo_eigenfunctions.len();
    let columns = pseudo_eigenfunctions[0].len() as f64;
    let weights: Vec<f64> = freqs.iter().map(|&freq| band_weight(freq)).collect();

    // Means of Re·Re, Re·Im, Im·Re and Im·Im for every pair of bands.
    let pairs: Vec<(usize, usize)> = (0..n_bands)
        .flat_map(|i| (i..n_bands).map(move |j| (i, j)))
        .collect();
    let products: Vec<[f64; 4]> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let mut sums = [0.0; 4];
            for (a, b) in pseudo_eigenfunctions[i]
                .iter()
                .zip(&pseudo_eigenfunctions[j])
            {
                sums[0] += a.re * b.re;
                sums[1] += a.re * b.im;
                sums[2] += a.im * b.re;
                sums[3] += a.im * b.im;
            }
            sums.map(|s| s / columns)
        })
        .collect();

    // Gram matrix of the regressors, ordered p_0..p_{L-1}, q_0..q_{L-1}.
    let mut gram = Mat::<f64>::zeros(2 * n_bands, 2 * n_bands);
    for (&(i, j), sums) in pairs.iter().zip(&products) {
        let w = weights[i] * weights[j];
        let (pp, pq, qp, qq) = (w * sums[0], -w * sums[1], -w * sums[2], w * sums[3]);
        gram[(i, j)] = pp;
        gram[(j, i)] = pp;
        gram[(i, n_bands + j)] = pq;
        gram[(n_bands + j, i)] = pq;
        gram[(n_bands + i, j)] = qp;
        gram[(j, n_bands + i)] = qp;
        gram[(n_bands + i, n_bands + j)] = qq;
        gram[(n_bands + j, n_bands + i)] = qq;
    }
    let trace: f64 = (0..2 * n_bands).map(|k| gram[(k, k)]).sum();
    if trace.is_nan() || trace <= 0.0 {
        // Every band is empty: nothing to fit with.
        return Ok(vec![vec![C64::zero(); n_bands]; modes.len()]);
    }
    let inverse = pinv(&gram, Some(DUAL_RCOND * trace))?;
    let inverse: Vec<Vec<f64>> = (0..2 * n_bands)
        .map(|r| (0..2 * n_bands).map(|c| inverse[(r, c)]).collect())
        .collect();

    Ok(modes
        .par_iter()
        .map(|sigma| {
            let rhs: Vec<f64> = (0..2 * n_bands)
                .map(|r| {
                    if r < n_bands {
                        weights[r] * sigma[r].re
                    } else {
                        weights[r - n_bands] * sigma[r - n_bands].im
                    }
                })
                .collect();
            let solve = |r: usize| -> f64 { inverse[r].iter().zip(&rhs).map(|(a, b)| a * b).sum() };
            (0..n_bands)
                .map(|k| C64::new(solve(k), solve(n_bands + k)))
                .collect()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wavelet::{wavelet_filter, ConvMethod};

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

    fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
        matrix_from_rows(rows, rows[0].len())
    }

    fn polar(r: f64, angle: f64) -> C64 {
        C64::new(r * angle.cos(), r * angle.sin())
    }

    /// `Re(pattern · exp(i·2π·freq·t))` sampled at `t = 0, 1, …`.
    fn tone(pattern: C64, freq: f64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|k| (pattern * polar(1.0, 2.0 * PI * freq * k as f64)).re)
            .collect()
    }

    fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
        a.iter().zip(b).map(|(x, y)| x + y).collect()
    }

    fn mean_inner(a: &[C64], b: &[C64]) -> C64 {
        let mut sum = C64::zero();
        for (&x, &y) in a.iter().zip(b) {
            sum += x * y.conj();
        }
        sum / a.len() as f64
    }

    /// The Lorenz system (σ=10, ρ=28, β=8/3) sampled every `dt` by classical
    /// RK4 after a transient; rows are x, y, z.
    fn lorenz(n: usize, dt: f64) -> Mat<f64> {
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
        let mut data = Mat::<f64>::zeros(3, n);
        for k in 0..n {
            for i in 0..3 {
                data[(i, k)] = s[i];
            }
            for _ in 0..substeps {
                s = rk4(s, h);
            }
        }
        data
    }

    /// Largest difference between a reconstruction and the data it should
    /// equal, with `offsets[a]` added to row `a` of the reconstruction.
    fn max_error(
        data: &Mat<f64>,
        y: &Mat<f64>,
        first: usize,
        stride: usize,
        offsets: &[f64],
    ) -> f64 {
        let mut worst = 0.0_f64;
        for a in 0..data.nrows() {
            for c in 0..data.ncols() {
                let want = y[(a, first + c * stride)];
                worst = worst.max((data[(a, c)] + offsets[a] - want).abs());
            }
        }
        worst
    }

    // ---- Filter banks ---------------------------------------------------

    #[test]
    fn test_tiling_bank_layout() {
        let bank = wavelet_filter_bank(9, WaveletKernel::BSpline, 0.2).unwrap();
        assert_eq!(bank.n_bands(), 9);
        for (j, &freq) in bank.freqs.iter().enumerate() {
            assert!((freq - 0.3125 * j as f64).abs() < 1e-12);
        }
        assert_eq!(bank.freqs[8], 2.5); // the Nyquist frequency, exactly
        assert!((bank.config.bandwidth - 0.15625).abs() < 1e-12);
        assert_eq!(bank.weights, [1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0]);
        assert_eq!(bank.config.kernel, WaveletKernel::BSpline);
        assert_eq!(bank.config.dt, 0.2);

        assert!(wavelet_filter_bank(1, WaveletKernel::BSpline, 0.2).is_err());
        assert!(wavelet_filter_bank(9, WaveletKernel::BSpline, 0.0).is_err());
        assert!(wavelet_filter_bank(9, WaveletKernel::BSpline, f64::NAN).is_err());
        for kernel in [WaveletKernel::Gabor, WaveletKernel::Laplace] {
            let err = wavelet_filter_bank(9, kernel, 0.2).unwrap_err().to_string();
            assert!(err.contains("do not sum to one"), "{err}");
        }
    }

    #[test]
    fn test_tiling_bank_reconstructs_exactly() {
        // Rows with different, large offsets.
        let n = 2000;
        let rows = vec![
            noise(n, 1).iter().map(|v| v + 30.0).collect::<Vec<f64>>(),
            noise(n, 2).iter().map(|v| 2.0 * v - 7.5).collect(),
        ];
        let y = matrix(&rows);
        let dt = 0.2;

        for kernel in [WaveletKernel::BSpline, WaveletKernel::Shannon] {
            // (bands, half-window in samples): long, very short, and odd sizes.
            for (n_bands, half_window) in [(9, 300), (9, 37), (14, 211), (2, 5)] {
                for boundary in [Boundary::Valid, Boundary::ZeroPad] {
                    for method in [ConvMethod::Direct, ConvMethod::Fft] {
                        for center in [true, false] {
                            let mut bank = wavelet_filter_bank(n_bands, kernel, dt).unwrap();
                            bank.config.half_window = Some(half_window as f64 * dt);
                            bank.config.boundary = boundary;
                            bank.config.method = method;
                            bank.config.center = center;
                            let all = wavelet_reconstruct(&y, &bank, None).unwrap();
                            assert_eq!(all.half_window_samples, half_window);
                            let expected_columns = match boundary {
                                Boundary::Valid => n - 2 * half_window,
                                Boundary::ZeroPad => n,
                            };
                            assert_eq!(all.data.ncols(), expected_columns);
                            let error = max_error(&all.data, &y, all.first_index, 1, &[0.0, 0.0]);
                            assert!(
                                error < 1e-10,
                                "{} {n_bands} bands, window {half_window}, {boundary:?}, \
                                 {method:?}, center {center}: {error}",
                                kernel.name()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_tiling_bank_default_window_and_stride() {
        let n = 3000;
        let y = matrix(&[noise(n, 3)]);
        let mut bank = wavelet_filter_bank(9, WaveletKernel::BSpline, 1.0).unwrap();
        bank.config.stride = 7;
        let all = wavelet_reconstruct(&y, &bank, None).unwrap();
        // Default B-spline half-window: 100/η with η = π/16.
        assert_eq!(all.half_window_samples, 509);
        assert_eq!(all.first_index, 509);
        assert_eq!(all.stride, 7);
        assert_eq!(all.data.ncols(), (n - 2 * 509_usize).div_ceil(7));
        assert_eq!(all.valid_columns, (0, all.data.ncols()));
        assert_eq!(all.bands, (0..9).collect::<Vec<usize>>());
        assert_eq!(all.sample_index(3), 509 + 21);
        assert!(max_error(&all.data, &y, all.first_index, 7, &[0.0]) < 1e-10);
    }

    #[test]
    fn test_tiling_bank_response() {
        for kernel in [WaveletKernel::BSpline, WaveletKernel::Shannon] {
            let mut bank = wavelet_filter_bank(9, kernel, 0.2).unwrap();
            bank.config.half_window = Some(60.0);
            // All bands: unit gain at every frequency, on or off a centre.
            for freq in [0.0, 0.1, 0.3125, 0.777, 1.9, 2.4, 2.5] {
                let gain = bank.response(freq, None).unwrap();
                assert!(
                    (gain - 1.0).abs() < 1e-10,
                    "{} at {freq}: {gain}",
                    kernel.name()
                );
            }
            // One band: close to one at its centre, close to zero two centres away.
            for band in [0, 3, 8] {
                let centre = bank.freqs[band];
                let gain = bank.response(centre, Some(&[band])).unwrap();
                assert!(
                    (gain - 1.0).abs() < 0.02,
                    "{} band {band}: {gain}",
                    kernel.name()
                );
                let other = if band >= 2 { band - 2 } else { band + 2 };
                let leak = bank.response(bank.freqs[other], Some(&[band])).unwrap();
                assert!(
                    leak.abs() < 0.02,
                    "{} band {band}: leak {leak}",
                    kernel.name()
                );
            }
        }

        // Halfway between two centres the B-spline bands share the gain equally.
        let bank = wavelet_filter_bank(9, WaveletKernel::BSpline, 0.2).unwrap();
        let midway = 0.5 * (bank.freqs[3] + bank.freqs[4]);
        assert!((bank.response(midway, Some(&[3])).unwrap() - 0.5).abs() < 0.01);
        assert!((bank.response(midway, Some(&[4])).unwrap() - 0.5).abs() < 0.01);
        assert!((bank.response(midway, Some(&[3, 4])).unwrap() - 1.0).abs() < 1e-3);

        // Rescaling every band breaks the identity, as documented.
        let mut rescaled = wavelet_filter_bank(9, WaveletKernel::Shannon, 0.2).unwrap();
        rescaled.config.unit_discrete_gain = true;
        assert!((rescaled.response(0.777, None).unwrap() - 1.0).abs() > 1e-3);
    }

    #[test]
    fn test_band_selection_isolates_components() {
        let n = 3000;
        let bank = wavelet_filter_bank(9, WaveletKernel::BSpline, 0.2).unwrap();
        let (f3, f6) = (bank.freqs[3], bank.freqs[6]);
        let component = |amplitude: f64, freq: f64, phase: f64| -> Vec<f64> {
            (0..n)
                .map(|k| amplitude * (2.0 * PI * freq * k as f64 * 0.2 + phase).cos())
                .collect()
        };
        let (a, b) = (component(2.0, f3, 0.4), component(0.7, f6, -1.1));
        let signal: Vec<f64> = add(&a, &b).iter().map(|v| v + 5.0).collect();
        let y = matrix(&[signal]);

        let check = |bands: &[usize], want: &dyn Fn(usize) -> f64| {
            let part = wavelet_reconstruct(&y, &bank, Some(bands)).unwrap();
            assert_eq!(part.bands, bands);
            for c in 0..part.data.ncols() {
                let k = part.sample_index(c);
                let got = part.data[(0, c)];
                assert!(
                    (got - want(k)).abs() < 0.03,
                    "bands {bands:?} at {k}: {got}"
                );
            }
        };
        check(&[3], &|k| a[k]);
        check(&[6], &|k| b[k]);
        check(&[6, 3], &|k| a[k] + b[k]);
        // The mean belongs to the zero-frequency band, and only to it.
        check(&[0], &|_| 5.0);
        check(&[0, 3], &|k| 5.0 + a[k]);
        check(&[1, 2, 4, 5, 7, 8], &|_| 0.0);
    }

    #[test]
    fn test_custom_bank_matches_sum_of_filters() {
        let n = 1500;
        let rows = vec![
            noise(n, 5).iter().map(|v| v + 4.0).collect::<Vec<f64>>(),
            noise(n, 6).iter().map(|v| v - 2.0).collect(),
        ];
        let y = matrix(&rows);
        let config = WaveletConfig::new(0.01);
        let freqs = [0.0, 0.07, 0.2];
        let bank = FilterBank::new(&freqs, config.clone()).unwrap();
        assert_eq!(bank.weights, [1.0, 2.0, 2.0]);

        let filtered: Vec<_> = freqs
            .iter()
            .map(|&freq| wavelet_filter(&y, freq, &config).unwrap())
            .collect();

        let all = wavelet_reconstruct(&y, &bank, None).unwrap();
        let upper = wavelet_reconstruct(&y, &bank, Some(&[1, 2])).unwrap();
        assert_eq!(all.first_index, filtered[0].first_index);
        for a in 0..2 {
            for c in 0..all.data.ncols() {
                let bands: Vec<f64> = filtered.iter().map(|f| f.coefficients[a][c].re).collect();
                let want_upper = 2.0 * bands[1] + 2.0 * bands[2];
                let want_all = filtered[0].means[a] + bands[0] + want_upper;
                assert!((all.data[(a, c)] - want_all).abs() < 1e-12);
                assert!((upper.data[(a, c)] - want_upper).abs() < 1e-12);
            }
        }

        // Gabor bands this far apart leave most of the spectrum uncovered.
        assert!((bank.response(0.07, None).unwrap() - 1.0).abs() < 1e-6);
        assert!(bank.response(0.135, None).unwrap().abs() < 1e-6);
    }

    #[test]
    fn test_bank_validation() {
        let config = WaveletConfig::new(0.01);
        assert!(FilterBank::new(&[], config.clone()).is_err());
        assert!(FilterBank::new(&[-0.1], config.clone()).is_err());
        assert!(FilterBank::new(&[0.49], config.clone()).is_err());
        assert!(FilterBank::new(&[f64::NAN], config.clone()).is_err());
        let bad_config = WaveletConfig {
            bandwidth: -1.0,
            ..config.clone()
        };
        assert!(FilterBank::new(&[0.1], bad_config).is_err());

        let y = matrix(&[noise(800, 1)]);
        let bank = FilterBank::new(&[0.1, 0.2], config).unwrap();
        assert!(wavelet_reconstruct(&y, &bank, Some(&[])).is_err());
        assert!(wavelet_reconstruct(&y, &bank, Some(&[2])).is_err());
        assert!(wavelet_reconstruct(&y, &bank, Some(&[1, 1])).is_err());
        assert!(bank.response(0.1, Some(&[5])).is_err());
        assert!(bank.response(f64::INFINITY, None).is_err());

        // Hand-made banks are checked before use.
        let mut broken = bank.clone();
        broken.weights.pop();
        assert!(wavelet_reconstruct(&y, &broken, None).is_err());
        let mut broken = bank.clone();
        broken.freqs[0] = 0.6; // above the Nyquist frequency of 0.5
        assert!(wavelet_reconstruct(&y, &broken, None).is_err());
        let mut broken = bank.clone();
        broken.freqs.clear();
        broken.weights.clear();
        assert!(wavelet_reconstruct(&y, &broken, None).is_err());

        // A record shorter than the kernel.
        let short = matrix(&[noise(100, 1)]);
        assert!(wavelet_reconstruct(&short, &bank, None).is_err());
        let mut with_nan = y.clone();
        with_nan[(0, 4)] = f64::NAN;
        assert!(wavelet_reconstruct(&with_nan, &bank, None).is_err());
    }

    // ---- Koopman Wavelet Modes ------------------------------------------

    #[test]
    fn test_modes_recover_amplitude_ratio_and_phase_lag() {
        // Two observables share one burst, with amplitudes 1.5 and 0.6 and
        // phases 0.3 and -0.9, each in its own noise.
        let n = 6000;
        let freq = 0.08;
        let burst = |amplitude: f64, phase: f64, seed: u64| -> Vec<f64> {
            let mut state = seed;
            (0..n)
                .map(|k| {
                    let t = k as f64 - 3000.0;
                    let envelope = (-t * t / (2.0 * 400.0 * 400.0)).exp();
                    amplitude * envelope * (2.0 * PI * freq * k as f64 + phase).cos()
                        + 0.05 * lcg(&mut state)
                })
                .collect()
        };
        let y = matrix(&[burst(1.5, 0.3, 11), burst(0.6, -0.9, 12)]);
        let expected = polar(0.6 / 1.5, -0.9 - 0.3);

        for reference in [KwmReference::Row(0), KwmReference::Dominant] {
            let config = KwmConfig {
                reference: reference.clone(),
                ..KwmConfig::new(WaveletConfig::new(0.005))
            };
            let result = kwm(&y, &[freq], &config).unwrap();
            let ratio = result.modes[1][0] / result.modes[0][0];
            let error = (ratio - expected).norm() / expected.norm();
            assert!(error < 0.02, "{reference:?}: ratio off by {error}");
            assert!(result.rank_one_fraction[0] > 0.99);
        }
    }

    #[test]
    fn test_rank_one_data_gives_one_mode_whatever_the_reference() {
        // Every observable is the same narrow-band signal z(t), with slowly
        // varying amplitude and phase, times its own complex factor. The
        // 10,000 valid samples hold whole cycles of the carrier and of both
        // modulations, so the signal does not correlate with its own mirror
        // image and the mode is the pattern exactly.
        let n = 10_400;
        let freq = 0.11;
        let pattern = [
            polar(1.0, 0.0),
            polar(0.8, 0.5),
            polar(0.3, -2.0),
            polar(1.7, 1.1),
        ];
        let rows: Vec<Vec<f64>> = pattern
            .iter()
            .map(|&factor| {
                (0..n)
                    .map(|k| {
                        let t = k as f64;
                        let amplitude = 1.0 + 0.5 * (2.0 * PI * 0.0007 * t).cos();
                        let phase = 2.0 * PI * freq * t + 0.8 * (2.0 * PI * 0.0004 * t).sin();
                        (factor * polar(amplitude, phase)).re
                    })
                    .collect()
            })
            .collect();
        let y = matrix(&rows);
        let run = |reference: KwmReference| {
            let config = KwmConfig {
                reference,
                ..KwmConfig::new(WaveletConfig {
                    half_window: Some(200.0),
                    ..WaveletConfig::new(0.006)
                })
            };
            kwm(&y, &[freq], &config).unwrap()
        };

        let dominant = run(KwmReference::Dominant);
        assert_eq!(dominant.n_out, 10_000);
        assert!(dominant.rank_one_fraction[0] > 0.99);
        assert!(dominant.rank_one_fraction[0] <= 1.0 + 1e-12);
        // The mode is the pattern, up to one complex factor.
        for a in 0..4 {
            let got = dominant.modes[a][0] / dominant.modes[3][0];
            let want = pattern[a] / pattern[3];
            assert!((got - want).norm() < 1e-6, "observable {a}");
        }
        // The dominant pseudo-eigenfunction is in phase with the largest
        // observable, so that observable's coefficient is real and positive.
        assert!(dominant.modes[3][0].re > 0.0);
        assert!(dominant.modes[3][0].arg().abs() < 1e-6);
        assert_eq!(dominant.mode(0).len(), 4);
        assert!((dominant.mode(0)[1] - dominant.modes[1][0]).norm() == 0.0);

        // A row reference gives the same mode up to a unit phase.
        for row in [0, 2, 3] {
            let by_row = run(KwmReference::Row(row));
            assert!(by_row.rank_one_fraction[0] > 0.99);
            let phase = by_row.modes[3][0] / dominant.modes[3][0];
            assert!((phase.norm() - 1.0).abs() < 1e-6, "row {row}");
            for a in 0..4 {
                let difference = by_row.modes[a][0] - dominant.modes[a][0] * phase;
                assert!(difference.norm() < 1e-6, "row {row}, observable {a}");
            }
        }
    }

    #[test]
    fn test_dominant_reference_captures_the_most() {
        // Two correlated noise rows: the band is not a single pattern, and the
        // largest share any pseudo-eigenfunction can capture is the leading
        // eigenvalue of the 2 × 2 matrix of inner products of the filtered rows.
        let n = 3000;
        let (first, second) = (noise(n, 21), noise(n, 22));
        let mixed: Vec<f64> = first
            .iter()
            .zip(&second)
            .map(|(a, b)| 0.6 * a + 0.8 * b)
            .collect();
        let y = matrix(&[first, mixed]);
        let wavelet_config = WaveletConfig::new(0.01);
        let freq = 0.1;

        let filtered = wavelet_filter(&y, freq, &wavelet_config).unwrap();
        let (f0, f1) = (&filtered.coefficients[0], &filtered.coefficients[1]);
        let (a, d) = (mean_inner(f0, f0).re, mean_inner(f1, f1).re);
        let b = mean_inner(f0, f1).norm_sqr();
        let largest = 0.5 * (a + d) + (0.25 * (a - d).powi(2) + b).sqrt();

        let run = |reference: KwmReference| {
            let config = KwmConfig {
                reference,
                ..KwmConfig::new(wavelet_config.clone())
            };
            kwm(&y, &[freq], &config).unwrap().rank_one_fraction[0]
        };
        let dominant = run(KwmReference::Dominant);
        assert!((dominant - largest / (a + d)).abs() < 1e-9);
        assert!(dominant < 0.99);
        // A single row as reference captures its own energy plus what the
        // other row shares with it, and never more than the dominant one.
        let row0 = run(KwmReference::Row(0));
        let row1 = run(KwmReference::Row(1));
        assert!((row0 - (a * a + b) / (a * (a + d))).abs() < 1e-12);
        assert!((row1 - (d * d + b) / (d * (a + d))).abs() < 1e-12);
        assert!(row0 < dominant && row1 < dominant);
    }

    #[test]
    fn test_reference_defines_the_pseudo_eigenfunction() {
        let n = 2000;
        let rows = vec![noise(n, 31), noise(n, 32), noise(n, 33)];
        let y = matrix(&rows);
        let wavelet_config = WaveletConfig::new(0.01);
        let freqs = [0.06, 0.21];
        let run = |reference: KwmReference| {
            let config = KwmConfig {
                reference,
                ..KwmConfig::new(wavelet_config.clone())
            };
            kwm(&y, &freqs, &config).unwrap()
        };

        let by_row = run(KwmReference::Row(1));
        assert_eq!(by_row.n_bands(), 2);
        assert_eq!((by_row.n_obs, by_row.n_out), (3, n - 2 * 97));
        assert_eq!(by_row.first_index, 97);
        assert_eq!(by_row.half_window_samples, 97);
        assert_eq!(by_row.sample_index(10), 107);
        assert_eq!(by_row.time(10), 107.0);
        assert_eq!(by_row.kernel, WaveletKernel::Gabor);
        assert!((by_row.effective_width - 0.01 / 2.0_f64.sqrt()).abs() < 1e-15);
        assert!(
            (by_row.coherence_time(0.1) - 0.1 / (2.0 * PI * by_row.effective_width)).abs() < 1e-12
        );

        for (k, &freq) in freqs.iter().enumerate() {
            let filtered = wavelet_filter(&y, freq, &wavelet_config).unwrap();
            let reference = &filtered.coefficients[1];
            let amplitude = mean_inner(reference, reference).re.sqrt();
            assert!((by_row.amplitudes[k] - amplitude).abs() < 1e-14);
            // The pseudo-eigenfunction is the filtered row at unit mean square.
            let phi = &by_row.pseudo_eigenfunctions[k];
            assert!((mean_inner(phi, phi).re - 1.0).abs() < 1e-12);
            for (got, &want) in phi.iter().zip(reference) {
                assert!((*got - want / amplitude).norm() < 1e-12);
            }
            // Modes are time averages of the centred data against it.
            for a in 0..3 {
                let mut want = C64::zero();
                for (c, p) in phi.iter().enumerate() {
                    let value = rows[a][by_row.sample_index(c)] - by_row.means[a];
                    want += p.conj() * value;
                }
                want = want / by_row.n_out as f64;
                assert!((by_row.modes[a][k] - want).norm() < 1e-13);
            }
            // Its own row projects onto it with a real, positive coefficient.
            assert!(by_row.modes[1][k].re > 0.0);
            assert!(by_row.modes[1][k].im.abs() < 1e-3);
        }

        // Unit weights on one row are that row.
        let by_unit_weights = run(KwmReference::Weights(vec![0.0, 1.0, 0.0]));
        for k in 0..2 {
            for a in 0..3 {
                assert!((by_unit_weights.modes[a][k] - by_row.modes[a][k]).norm() < 1e-14);
            }
        }

        // A weighted sum of rows filters to the same sum of the filtered rows.
        let weights = [0.5, -1.0, 2.0];
        let by_weights = run(KwmReference::Weights(weights.to_vec()));
        let filtered = wavelet_filter(&y, freqs[0], &wavelet_config).unwrap();
        let combined: Vec<C64> = (0..by_weights.n_out)
            .map(|c| {
                let mut sum = C64::zero();
                for a in 0..3 {
                    sum += filtered.coefficients[a][c] * weights[a];
                }
                sum
            })
            .collect();
        let amplitude = mean_inner(&combined, &combined).re.sqrt();
        for (got, &want) in by_weights.pseudo_eigenfunctions[0].iter().zip(&combined) {
            assert!((*got - want / amplitude).norm() < 1e-12);
        }
    }

    /// Three observables made of three persistent tones, each tone with its
    /// own complex spatial pattern, plus constant offsets.
    fn three_tones(n: usize) -> (Mat<f64>, [f64; 3], [[C64; 3]; 3], [f64; 3]) {
        let freqs = [0.03, 0.08, 0.17];
        let patterns = [
            [polar(1.0, 0.2), polar(0.5, -1.0), polar(0.8, 2.5)],
            [polar(0.4, 1.3), polar(1.2, 0.7), polar(0.1, -0.4)],
            [polar(0.9, -2.1), polar(0.3, 0.0), polar(0.6, 1.9)],
        ];
        let offsets = [2.0, -1.0, 0.5];
        let rows: Vec<Vec<f64>> = (0..3)
            .map(|a| {
                let mut row = vec![offsets[a]; n];
                for k in 0..3 {
                    row = add(&row, &tone(patterns[k][a], freqs[k], n));
                }
                row
            })
            .collect();
        (matrix(&rows), freqs, patterns, offsets)
    }

    #[test]
    fn test_persistent_tones_give_classical_koopman_modes() {
        // 5,500 samples with a 250-sample half-window leave 5,000 output
        // columns, a whole number of cycles of every tone and of every sum and
        // difference of two tones. Time averages are then exactly orthogonal,
        // and the modes are the patterns themselves.
        let (y, freqs, patterns, offsets) = three_tones(5500);
        let wavelet_config = WaveletConfig {
            half_window: Some(250.0),
            ..WaveletConfig::new(0.004)
        };
        let config = KwmConfig {
            dual: true,
            ..KwmConfig::new(wavelet_config)
        };
        let result = kwm(&y, &freqs, &config).unwrap();
        assert_eq!(result.n_out, 5000);

        for k in 0..3 {
            assert!(result.rank_one_fraction[k] > 1.0 - 1e-9);
            // A persistent tone is an exact eigenfunction.
            assert!(result.evolution_error(k, 1).unwrap() < 1e-6);
            assert!(result.evolution_error(k, 500).unwrap() < 1e-6);
            // |σ| is half the tone's amplitude in each observable, and ratios
            // of coefficients are ratios of the pattern.
            for a in 0..3 {
                assert!((result.modes[a][k].norm() - 0.5 * patterns[k][a].norm()).abs() < 1e-6);
                let got = result.modes[a][k] / result.modes[0][k];
                let want = patterns[k][a] / patterns[k][0];
                assert!((got - want).norm() < 1e-6);
            }
        }
        for a in 0..3 {
            assert!((result.means[a] - offsets[a]).abs() < 1e-12);
        }
        // Band energies are the tones' shares of the variance.
        let power = |k: usize| -> f64 { patterns[k].iter().map(|p| 0.5 * p.norm_sqr()).sum() };
        let total: f64 = (0..3).map(power).sum();
        for k in 0..3 {
            assert!((result.band_energy[k] - power(k) / total).abs() < 1e-6);
        }
        assert!((result.band_energy.iter().sum::<f64>() - 1.0).abs() < 1e-6);

        // Acceptance: with orthogonal bands the dual coefficients are the
        // plain projections.
        let dual = result.dual_modes.as_ref().unwrap();
        for a in 0..3 {
            for k in 0..3 {
                assert!((dual[a][k] - result.modes[a][k]).norm() < 1e-8);
            }
        }

        // All modes together rebuild the data; one mode rebuilds its tone.
        let rebuilt = kwm_reconstruct(&result, None).unwrap();
        assert!(max_error(&rebuilt, &y, result.first_index, 1, &result.means) < 1e-6);
        let second = kwm_reconstruct(&result, Some(&[1])).unwrap();
        for a in 0..3 {
            let want = tone(patterns[1][a], freqs[1], 5500);
            for c in 0..result.n_out {
                assert!((second[(a, c)] - want[result.sample_index(c)]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_dual_coefficients_remove_finite_record_cross_talk() {
        // The same tones over a record that holds no whole number of cycles.
        // Plain time averages then pick up a little of the other tones, and
        // the record mean is no longer the offset, which leaves a small
        // constant in the centred data. With a zero-frequency band to hold
        // that constant, the data lie exactly in the span of the
        // pseudo-eigenfunctions and the least-squares coefficients rebuild
        // them exactly.
        let (y, tone_freqs, patterns, _) = three_tones(2437);
        let freqs = [0.0, tone_freqs[0], tone_freqs[1], tone_freqs[2]];
        let run = |dual: bool| {
            let config = KwmConfig {
                dual,
                ..KwmConfig::new(WaveletConfig::new(0.004))
            };
            let result = kwm(&y, &freqs, &config).unwrap();
            let rebuilt = kwm_reconstruct(&result, None).unwrap();
            let error = max_error(&rebuilt, &y, result.first_index, 1, &result.means);
            (result, error)
        };
        let (plain, plain_error) = run(false);
        let (dual, dual_error) = run(true);
        assert!(plain.dual_modes.is_none());
        assert!(plain_error > 1e-4, "plain error {plain_error}");
        assert!(plain_error < 0.05, "plain error {plain_error}");
        assert!(dual_error < 1e-6, "dual error {dual_error}");
        // The dual coefficients are the patterns; the plain ones are close.
        let coefficients = dual.dual_modes.as_ref().unwrap();
        for k in 0..3 {
            for a in 0..3 {
                let size = 0.5 * patterns[k][a].norm();
                assert!((coefficients[a][k + 1].norm() - size).abs() < 1e-6);
                assert!((plain.modes[a][k + 1].norm() - size).abs() < 0.02);
            }
        }
    }

    #[test]
    fn test_dual_coefficients_are_the_least_squares_fit() {
        // Three heavily overlapping bands on noise.
        let n = 3000;
        let rows = vec![noise(n, 41), noise(n, 42)];
        let y = matrix(&rows);
        let freqs = [0.10, 0.11, 0.12];
        let run = |dual: bool| {
            let config = KwmConfig {
                dual,
                ..KwmConfig::new(WaveletConfig::new(0.01))
            };
            let result = kwm(&y, &freqs, &config).unwrap();
            let rebuilt = kwm_reconstruct(&result, None).unwrap();
            // Residual of the centred data on the output columns.
            let residual: Vec<Vec<f64>> = (0..2)
                .map(|a| {
                    (0..result.n_out)
                        .map(|c| {
                            rows[a][result.sample_index(c)] - result.means[a] - rebuilt[(a, c)]
                        })
                        .collect()
                })
                .collect();
            (result, residual)
        };
        let energy = |residual: &[Vec<f64>]| -> f64 {
            residual.iter().flatten().map(|v| v * v).sum::<f64>()
        };

        let (dual, dual_residual) = run(true);
        // The residual of a least-squares fit is orthogonal to every regressor.
        for row in &dual_residual {
            for phi in &dual.pseudo_eigenfunctions {
                let (mut with_re, mut with_im) = (0.0, 0.0);
                for (r, p) in row.iter().zip(phi) {
                    with_re += r * p.re;
                    with_im += r * p.im;
                }
                assert!(with_re.abs() / (dual.n_out as f64) < 1e-10);
                assert!(with_im.abs() / (dual.n_out as f64) < 1e-10);
            }
        }
        // The fit explains part of the data: three narrow bands of white noise.
        let data_energy: f64 = (0..2)
            .map(|a| {
                (0..dual.n_out)
                    .map(|c| (rows[a][dual.sample_index(c)] - dual.means[a]).powi(2))
                    .sum::<f64>()
            })
            .sum();
        let explained = 1.0 - energy(&dual_residual) / data_energy;
        assert!(explained > 0.03 && explained < 0.2, "explained {explained}");
        // Plain projections count the content the bands share once per band,
        // and leave a larger residual than the fit does.
        let (_, plain_residual) = run(false);
        assert!(energy(&dual_residual) < 0.97 * energy(&plain_residual));
    }

    #[test]
    fn test_zero_frequency_band_counts_once() {
        // A slow oscillation inside the zero-frequency band, a tone, and
        // offsets. 5,000 samples and a 500-sample half-window make every
        // average exact, as in the three-tone test.
        let n = 5000;
        let slow = [0.5, -0.25];
        let fast = [polar(1.2, 0.5), polar(0.4, -1.0)];
        let offsets = [3.0, -1.0];
        let rows: Vec<Vec<f64>> = (0..2)
            .map(|a| {
                let row = add(&tone(polar(slow[a], 0.0), 0.002, n), &tone(fast[a], 0.1, n));
                row.iter().map(|v| v + offsets[a]).collect()
            })
            .collect();
        let y = matrix(&rows);
        let wavelet_config = WaveletConfig {
            half_window: Some(500.0),
            ..WaveletConfig::new(0.01)
        };

        for reference in [KwmReference::Row(0), KwmReference::Dominant] {
            let config = KwmConfig {
                reference: reference.clone(),
                dual: true,
                ..KwmConfig::new(wavelet_config.clone())
            };
            let result = kwm(&y, &[0.0, 0.1], &config).unwrap();
            // The zero-frequency pseudo-eigenfunction and its modes are real.
            for value in &result.pseudo_eigenfunctions[0] {
                assert!(value.im.abs() < 1e-12);
            }
            for a in 0..2 {
                assert!(result.modes[a][0].im.abs() < 1e-12);
            }
            assert!((result.modes[1][0] / result.modes[0][0]).re + 0.5 < 1e-9);
            // Counted once, the two bands rebuild the data; counted twice,
            // the slow part would come out doubled.
            let rebuilt = kwm_reconstruct(&result, None).unwrap();
            let error = max_error(&rebuilt, &y, result.first_index, 1, &result.means);
            assert!(error < 1e-6, "{reference:?}: {error}");
            // The imaginary part of the zero band is no regressor at all, and
            // the dual solve leaves it out instead of failing.
            let dual = result.dual_modes.as_ref().unwrap();
            for a in 0..2 {
                for k in 0..2 {
                    assert!((dual[a][k] - result.modes[a][k]).norm() < 1e-8);
                }
            }
        }
    }

    #[test]
    fn test_empty_band_is_reported_as_empty() {
        // One row is constant: centred, it is exactly zero, and as reference
        // it leaves every band empty.
        let n = 1500;
        let y = matrix(&[vec![4.0; n], noise(n, 51)]);
        let config = KwmConfig {
            reference: KwmReference::Row(0),
            dual: true,
            ..KwmConfig::new(WaveletConfig::new(0.01))
        };
        let result = kwm(&y, &[0.1, 0.2], &config).unwrap();
        for k in 0..2 {
            assert_eq!(result.amplitudes[k], 0.0);
            assert_eq!(result.rank_one_fraction[k], 0.0);
            assert!(result.band_energy[k] > 0.0); // the other row is not empty
            assert!(result.pseudo_eigenfunctions[k]
                .iter()
                .all(|v| v.norm() == 0.0));
            assert!(result.evolution_error(k, 1).is_none());
            for a in 0..2 {
                assert_eq!(result.modes[a][k].norm(), 0.0);
                assert_eq!(result.dual_modes.as_ref().unwrap()[a][k].norm(), 0.0);
            }
        }
        let rebuilt = kwm_reconstruct(&result, None).unwrap();
        assert_eq!(rebuilt[(1, 10)], 0.0);

        // Data that are constant in every row: nothing anywhere, no NaN.
        let flat = matrix(&[vec![1.0; n], vec![-2.0; n]]);
        let result = kwm(&flat, &[0.1], &KwmConfig::new(WaveletConfig::new(0.01))).unwrap();
        assert_eq!(result.amplitudes[0], 0.0);
        assert_eq!(result.band_energy[0], 0.0);
        assert_eq!(result.rank_one_fraction[0], 0.0);
    }

    #[test]
    fn test_memory_budget_and_method_do_not_change_the_result() {
        let n = 2500;
        let y = matrix(&[noise(n, 61), noise(n, 62), noise(n, 63)]);
        let freqs = [0.05, 0.1, 0.2, 0.33];
        let largest_difference = |a: &KwmResult, b: &KwmResult| -> f64 {
            let pairs = a
                .modes
                .iter()
                .zip(&b.modes)
                .chain(a.pseudo_eigenfunctions.iter().zip(&b.pseudo_eigenfunctions))
                .chain(
                    a.dual_modes
                        .as_ref()
                        .unwrap()
                        .iter()
                        .zip(b.dual_modes.as_ref().unwrap()),
                );
            pairs
                .flat_map(|(x, y)| x.iter().zip(y))
                .map(|(&x, &y)| (x - y).norm())
                .fold(0.0, f64::max)
        };

        for reference in [KwmReference::Dominant, KwmReference::Row(2)] {
            let config = KwmConfig {
                reference: reference.clone(),
                dual: true,
                ..KwmConfig::new(WaveletConfig::new(0.01))
            };
            // The default budget keeps row spectra and runs bands together; a
            // zero budget recomputes spectra and takes one band at a time.
            let roomy = kwm(&y, &freqs, &config).unwrap();
            let tight = kwm_with_budget(&y, &freqs, &config, 0).unwrap();
            assert!(largest_difference(&roomy, &tight) < 1e-13, "{reference:?}");

            let mut direct_config = config.clone();
            direct_config.wavelet.method = ConvMethod::Direct;
            let direct = kwm(&y, &freqs, &direct_config).unwrap();
            let mut fft_config = config.clone();
            fft_config.wavelet.method = ConvMethod::Fft;
            let fft = kwm(&y, &freqs, &fft_config).unwrap();
            assert!(largest_difference(&direct, &fft) < 1e-10, "{reference:?}");
        }
    }

    #[test]
    fn test_stride_thins_the_output_not_the_averages() {
        // On every fifth sample the 0.17 tone is indistinguishable from the
        // mirror image of the 0.03 tone (0.17 × 5 = 1 - 0.03 × 5). Averages
        // taken on the thinned grid would mix the two; taken on every sample
        // they do not, and the stride changes nothing but what is stored.
        let (y, freqs, patterns, _) = three_tones(5500);
        for dual in [false, true] {
            let run = |stride: usize| {
                let config = KwmConfig {
                    dual,
                    ..KwmConfig::new(WaveletConfig {
                        half_window: Some(250.0),
                        stride,
                        ..WaveletConfig::new(0.004)
                    })
                };
                kwm(&y, &freqs, &config).unwrap()
            };
            let (full, thinned) = (run(1), run(5));
            assert_eq!((full.n_out, full.stride), (5000, 1));
            assert_eq!((thinned.n_out, thinned.stride), (1000, 5));
            assert_eq!(thinned.first_index, full.first_index);
            assert_eq!(thinned.sample_index(3), full.sample_index(15));

            for k in 0..3 {
                for a in 0..3 {
                    assert!((thinned.modes[a][k] - full.modes[a][k]).norm() == 0.0);
                    let size = 0.5 * patterns[k][a].norm();
                    assert!((thinned.modes[a][k].norm() - size).abs() < 1e-6);
                }
                assert_eq!(thinned.amplitudes[k], full.amplitudes[k]);
                assert_eq!(thinned.band_energy[k], full.band_energy[k]);
                assert_eq!(thinned.rank_one_fraction[k], full.rank_one_fraction[k]);
                assert_eq!(thinned.pseudo_eigenfunctions[k].len(), 1000);
                for c in 0..1000 {
                    let difference =
                        thinned.pseudo_eigenfunctions[k][c] - full.pseudo_eigenfunctions[k][5 * c];
                    assert!(difference.norm() == 0.0);
                }
                // One column is now five samples: the tone still rotates exactly.
                assert!(thinned.evolution_error(k, 1).unwrap() < 1e-6);
            }
            if dual {
                let (a, b) = (thinned.dual_modes.unwrap(), full.dual_modes.unwrap());
                for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                    assert!((*x - *y).norm() == 0.0);
                }
            }
        }

        let config = KwmConfig::new(WaveletConfig {
            half_window: Some(250.0),
            stride: 5,
            ..WaveletConfig::new(0.004)
        });
        let result = kwm(&y, &freqs, &config).unwrap();
        let rebuilt = kwm_reconstruct(&result, None).unwrap();
        assert_eq!(rebuilt.ncols(), 1000);
        assert!(max_error(&rebuilt, &y, result.first_index, 5, &result.means) < 1e-6);

        // A stride that does not divide the valid range keeps its last column.
        let config = KwmConfig::new(WaveletConfig {
            half_window: Some(250.0),
            stride: 7,
            ..WaveletConfig::new(0.004)
        });
        let result = kwm(&y, &freqs, &config).unwrap();
        assert_eq!(result.n_out, 5000_usize.div_ceil(7));
        assert_eq!(result.pseudo_eigenfunctions[0].len(), result.n_out);
        assert_eq!(
            kwm_reconstruct(&result, None).unwrap().ncols(),
            result.n_out
        );
    }

    #[test]
    fn test_lorenz_modes() {
        // A chaotic attractor: no band is a single pattern, the dominant
        // reference captures at least as much as any coordinate, and the
        // evolution error of the pseudo-eigenfunction is close to the nominal
        // bound (just under it in the first band, 2% over in the second, where
        // the spectrum is far from flat across the band).
        let dt = 0.2;
        let y = lorenz(20_001, dt);
        let freq = 1.0 / 1.558652210716;
        let bandwidth = WaveletKernel::Gabor.bandwidth_from_hwhm(0.025 / dt);
        let run = |reference: KwmReference| {
            let config = KwmConfig {
                reference,
                ..KwmConfig::new(WaveletConfig {
                    dt,
                    ..WaveletConfig::new(bandwidth)
                })
            };
            kwm(&y, &[freq, 0.3], &config).unwrap()
        };
        let dominant = run(KwmReference::Dominant);
        for k in 0..2 {
            let fraction = dominant.rank_one_fraction[k];
            assert!(fraction > 0.3 && fraction < 1.0, "band {k}: {fraction}");
            for row in 0..3 {
                let by_row = run(KwmReference::Row(row)).rank_one_fraction[k];
                assert!(by_row <= fraction + 1e-9, "band {k}, row {row}");
            }
            assert!(dominant.band_energy[k] > 0.0 && dominant.band_energy[k] < 1.0);
            let bound = dt * 2.0 * PI * dominant.effective_width;
            let error = dominant.evolution_error(k, 1).unwrap();
            assert!(
                error > 0.5 * bound && error < 1.1 * bound,
                "band {k}: {error}"
            );
        }
    }

    #[test]
    fn test_kwm_validation() {
        let y = matrix(&[noise(800, 1), noise(800, 2)]);
        let good = KwmConfig::new(WaveletConfig::new(0.01));
        assert!(kwm(&y, &[0.1], &good).is_ok());

        assert!(kwm(&y, &[], &good).is_err());
        let err = kwm(&y, &[-0.1], &good).unwrap_err().to_string();
        assert!(err.contains("zero or positive"), "{err}");
        assert!(kwm(&y, &[0.1, 0.49], &good).is_err());
        assert!(kwm(&y, &[f64::NAN], &good).is_err());

        let padded = KwmConfig::new(WaveletConfig {
            boundary: Boundary::ZeroPad,
            ..WaveletConfig::new(0.01)
        });
        let err = kwm(&y, &[0.1], &padded).unwrap_err().to_string();
        assert!(err.contains("Boundary::Valid"), "{err}");

        let bad_references = [
            KwmReference::Row(2),
            KwmReference::Weights(vec![1.0]),
            KwmReference::Weights(vec![0.0, 0.0]),
            KwmReference::Weights(vec![1.0, f64::NAN]),
        ];
        for reference in bad_references {
            let config = KwmConfig {
                reference: reference.clone(),
                ..good.clone()
            };
            assert!(kwm(&y, &[0.1], &config).is_err(), "{reference:?}");
        }

        let bad_wavelet = KwmConfig::new(WaveletConfig::new(0.0));
        assert!(kwm(&y, &[0.1], &bad_wavelet).is_err());
        let short = matrix(&[noise(100, 1)]);
        assert!(kwm(&short, &[0.1], &good).is_err());
        let mut with_nan = y.clone();
        with_nan[(1, 7)] = f64::NAN;
        assert!(kwm(&with_nan, &[0.1], &good).is_err());

        let result = kwm(&y, &[0.1, 0.2], &good).unwrap();
        assert!(kwm_reconstruct(&result, Some(&[])).is_err());
        assert!(kwm_reconstruct(&result, Some(&[2])).is_err());
        assert!(kwm_reconstruct(&result, Some(&[0, 0])).is_err());
        assert!(kwm_reconstruct(&result, Some(&[1, 0])).is_ok());
        assert!(result.evolution_error(2, 1).is_none());
        assert!(result.evolution_error(0, result.n_out).is_none());
    }
}
