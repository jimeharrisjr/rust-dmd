# koopman-dmd

[![Crates.io](https://img.shields.io/crates/v/koopman-dmd.svg)](https://crates.io/crates/koopman-dmd)
[![Documentation](https://docs.rs/koopman-dmd/badge.svg)](https://docs.rs/koopman-dmd)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Dynamic Mode Decomposition (DMD) with Koopman operator theory extensions, in pure Rust.

DMD extracts spatiotemporal coherent structures from time-series data, giving a linear
operator that approximates the dynamics of a possibly nonlinear system. This crate
implements the core method plus the Koopman-theoretic extensions used for analyzing
nonlinear and area-preserving systems.

Linear algebra is provided by [`faer`](https://crates.io/crates/faer); no external
BLAS/LAPACK installation is required.

## Features

- **Core DMD** — standard DMD with truncated SVD and optional mean centering
- **DMDc** — DMD with control (Proctor, Brunton & Kutz 2016): identifies `x_{t+1} = A x_t + B u_t` from explicit snapshot pairs, with a known-B variant and optional reduced-order output projection
- **Extended DMD** — polynomial, trigonometric, and delay-coordinate lifting for nonlinear systems
- **Hankel-DMD** — time-delay embedding via Krylov subspace, for scalar or low-dimensional signals
- **GLA** — Generalized Laplace Analysis for direct Koopman eigenfunction computation
- **Harmonic time averages** — phase space analysis and orbit classification via HTA
- **Mesochronic plots** — grid-based HTA visualization of mixed dynamics, parallelized with rayon
- **Wavelet filtering** — frequency-localized Koopman pseudo-eigenfunctions computed from trajectory data (Mezić 2026), for chaotic and broadband signals where single-frequency averages vanish; Gabor, Laplace, Shannon, and B-spline kernels, single-band filter and time–frequency scalogram
- **Koopman Wavelet Modes** — the spatial pattern that goes with each frequency band, with a pseudo-eigenfunction that carries its amplitude and phase in time; least-squares (dual) coefficients for overlapping bands, and B-spline or Shannon filter banks that split data into bands which sum back to it exactly
- **Initial condition–frequency analysis** — wavelet coefficients as a function of state: along a trajectory, at the crossings of a section, or on a grid of initial conditions of an invertible map; on a chaotic attractor the strong responses mark the neighbourhoods of unstable periodic orbits
- **Built-in systems** — Chirikov standard, Froeschlé, extended standard, Hénon, and logistic maps, with inverses where they exist; the Lorenz flow, and a Runge–Kutta wrapper that turns any vector field into a sampled map
- **Prediction** — mode-based and matrix-based forecasting with lifting-aware back-projection
- **Analysis** — stability, spectrum, residuals, pseudospectrum, error metrics, dominant modes

## Installation

```toml
[dependencies]
koopman-dmd = "0.3"
```

Requires Rust 1.85 or later.

## Quick start

```rust
use koopman_dmd::{dmd, DmdConfig, dmd_spectrum, predict_modes};

// A 2-variable oscillating signal, as a 2 x 100 matrix
let n = 100;
let mut data = faer::Mat::<f64>::zeros(2, n);
for j in 0..n {
    let t = j as f64 * 0.1;
    data[(0, j)] = t.sin();
    data[(1, j)] = t.cos();
}

let result = dmd(&data, &DmdConfig::default()).unwrap();

// Inspect the spectrum
for m in &dmd_spectrum(&result, 0.1) {
    println!("freq={:.3} Hz, mag={:.3}, stability={:?}",
        m.frequency, m.magnitude, m.stability);
}

// Forecast 10 steps ahead
let pred = predict_modes(&result, 10, None).unwrap();
```

## DMD with control (DMDc)

When the system is driven by a known input, plain DMD folds the forcing into a biased
`A`. `dmdc` identifies the forced system `x_{t+1} = A x_t + B u_t` instead. It takes
explicit snapshot-pair matrices — `x1` (states at time `t`), `x2` (one step later), and
`u` (the input during each transition) — so columns may come from many concatenated
trajectories:

```rust
use koopman_dmd::{dmdc, DmdcConfig, stability_from_eigenvalues};

// Simulate x_{t+1} = A0 x_t + B0 u_t with
// A0 = [[0.9, 0.1], [0.0, 0.8]], B0 = [0.5, 1.0]
let m = 120;
let mut x1 = faer::Mat::<f64>::zeros(2, m);
let mut x2 = faer::Mat::<f64>::zeros(2, m);
let mut u = faer::Mat::<f64>::zeros(1, m);
let mut x = [1.0, -0.5];
for t in 0..m {
    // The input must be persistently exciting to identify A and B jointly
    let ut = (0.7 * t as f64).sin() + 0.5 * (2.3 * t as f64 + 1.0).cos();
    x1[(0, t)] = x[0];
    x1[(1, t)] = x[1];
    u[(0, t)] = ut;
    x = [0.9 * x[0] + 0.1 * x[1] + 0.5 * ut, 0.8 * x[1] + ut];
    x2[(0, t)] = x[0];
    x2[(1, t)] = x[1];
}

// Jointly recover A and B from the pairs
let config = DmdcConfig { rank_input: Some(3), ..Default::default() };
let result = dmdc(&x1, &x2, &u, &config).unwrap();
assert!((result.a[(0, 0)] - 0.9).abs() < 1e-8);
assert!((result.b[(1, 0)] - 1.0).abs() < 1e-8);

// Analyze the unforced dynamics via the eigenvalues of A
let stab = stability_from_eigenvalues(&result.eigenvalues, 1e-6);
assert!(stab.is_stable);
```

When the input coupling is known by construction, pin it with
`DmdcConfig { known_b: Some(b), .. }` and only `A` is estimated — this also avoids the
bias inherent in jointly fitting `A` and `B` from closed-loop (state-feedback) data.
With a zero-row `u`, `dmdc` performs autonomous multi-trajectory identification from
explicit pairs, which `dmd` cannot do. `DmdcConfig::rank_output` optionally projects
onto the leading SVD basis of `x2` for model reduction, and
`spectrum_from_eigenvalues` / `stability_from_eigenvalues` apply the standard analysis
tools to the identified spectrum.

## Extended DMD with lifting

Lifting maps observables into a higher-dimensional space where nonlinear dynamics become
approximately linear:

```rust
use koopman_dmd::{dmd, DmdConfig, LiftingConfig};

let n = 100;
let mut data = faer::Mat::<f64>::zeros(2, n);
for j in 0..n {
    let t = j as f64 * 0.05;
    data[(0, j)] = t.sin();
    data[(1, j)] = t.sin() * t.sin();
}

let config = DmdConfig {
    lifting: Some(LiftingConfig::Polynomial { degree: 2 }),
    ..Default::default()
};
let result = dmd(&data, &config).unwrap();
```

## Hankel-DMD

Time-delay embedding, for scalar signals or systems with limited measurements:

The signal is a `1 x n` matrix (one row per measured variable):

```rust
use koopman_dmd::{hankel_dmd, HankelConfig};

let n = 200;
let mut signal = faer::Mat::<f64>::zeros(1, n);
for j in 0..n {
    signal[(0, j)] = (j as f64 * 0.1).sin();
}

let config = HankelConfig { delays: Some(20), rank: Some(4), dt: 0.01 };
let result = hankel_dmd(&signal, &config).unwrap();
```

## Generalized Laplace Analysis

Direct computation of Koopman eigenfunctions via weighted time averages:

```rust
use koopman_dmd::{gla, GlaConfig};

let n = 200;
let mut data = faer::Mat::<f64>::zeros(2, n);
for j in 0..n {
    let t = j as f64 * 0.05;
    data[(0, j)] = t.sin();
    data[(1, j)] = t.cos();
}

let config = GlaConfig {
    eigenvalues: None,   // auto-detect
    n_eigenvalues: 4,
    tol: 1e-6,
    max_iter: None,
};
let result = gla(&data, &config).unwrap();
```

## Harmonic time averages and mesochronic plots

Phase space analysis of area-preserving maps:

```rust
use koopman_dmd::{harmonic_time_average, mesochronic_compute, Observable, StandardMap};

let map = StandardMap { epsilon: 0.12 };

// HTA at a single initial condition
let hta = harmonic_time_average(&[0.5, 0.3], &map, &Observable::SinPi, 0.5, 1000).unwrap();

// Mesochronic plot over a grid (parallelized with rayon)
let mhp = mesochronic_compute(
    &map, (0.0, 1.0), (0.0, 1.0), 32, &Observable::SinPi, 0.5, 1000,
).unwrap();
```

## Wavelet filtering

A chaotic or broadband signal has no Koopman eigenfunctions at nonzero frequency, so a
harmonic average at a single frequency tends to zero. Filtering onto a narrow *band* of
frequencies instead gives an observable that behaves like an eigenfunction for a finite
time (Mezić 2026). The filter is a complex wavelet correlated with the data along the
trajectory; no operator matrix is built.

```rust
use koopman_dmd::{wavelet_filter, wavelet_scalogram, WaveletConfig};

// One observable sampled at 100 Hz: a 5 Hz oscillation that switches on at t = 10 s
let dt = 0.01;
let n = 2000;
let mut y = faer::Mat::<f64>::zeros(1, n);
for k in n / 2..n {
    y[(0, k)] = (2.0 * std::f64::consts::PI * 5.0 * k as f64 * dt).cos();
}

// Band centred on 5 Hz with a 0.5 Hz bandwidth (Gabor kernel by default)
let config = WaveletConfig { dt, ..WaveletConfig::new(0.5) };
let result = wavelet_filter(&y, 5.0, &config).unwrap();

// |φ| is half the oscillation's amplitude while it is present, and zero before
let phi = &result.coefficients[0];
assert!(phi[100].norm() < 1e-3);
assert!((phi[result.n_out - 100].norm() - 0.5).abs() < 1e-3);

// Output column c belongs to input sample `first_index + c * stride`
let t_end = result.time(result.n_out - 1);

// How long φ keeps evolving as exp(iωt): nominal time for 10% error, and the
// error measured on this record one sample ahead
let t_coherent = result.coherence_time(0.1);
let measured = result.evolution_error(0, 1).unwrap();

// Time–frequency picture: the signal is transformed once for all frequencies
let signal: Vec<f64> = (0..n).map(|k| y[(0, k)]).collect();
let freqs = [3.0, 4.0, 5.0, 6.0, 7.0];
let scalogram = wavelet_scalogram(&signal, &freqs, &config).unwrap();
assert_eq!(scalogram.coefficients.len(), freqs.len());
```

Frequencies and bandwidths are in cycles per time unit. The bandwidth is required: a
narrow band stays coherent for longer (time proportional to `1/bandwidth`) and resolves
frequency more finely, but needs a longer record. For a real signal `2·Re φ` is the
band-limited component, and `|φ|` its envelope. `WaveletConfig` also selects the kernel
(`WaveletKernel::{Gabor, Laplace, Shannon, BSpline}`), the window length, the treatment
of the record ends, and an output stride. Long kernels are evaluated with an FFT, so the
cost does not grow with the window.

## Koopman Wavelet Modes

For several observables at once (sensors, grid points of a field), a Koopman Wavelet Mode
is the spatial pattern that goes with one frequency band: one complex coefficient per
observable, multiplying a single scalar pseudo-eigenfunction that carries the band's
amplitude and phase in time. It is the counterpart, for chaotic and broadband data, of a
Koopman mode.

```rust
use koopman_dmd::{
    kwm, kwm_reconstruct, wavelet_filter_bank, wavelet_reconstruct, KwmConfig, WaveletConfig,
    WaveletKernel,
};

// Three sensors sampled at 100 Hz see one 5 Hz oscillation, each with its own
// amplitude and phase. It stops at t = 30 s.
let dt = 0.01;
let n = 4000;
let (amplitude, phase) = ([1.0, 0.5, 2.0], [0.0, 1.0, -0.5]);
let mut y = faer::Mat::<f64>::zeros(3, n);
for a in 0..3 {
    for k in 0..3000 {
        let angle = 2.0 * std::f64::consts::PI * 5.0 * k as f64 * dt + phase[a];
        y[(a, k)] = amplitude[a] * angle.cos();
    }
}

// One band at 5 Hz, 0.5 Hz wide
let wavelet = WaveletConfig { dt, ..WaveletConfig::new(0.5) };
let result = kwm(&y, &[5.0], &KwmConfig::new(wavelet)).unwrap();

// The band is a single spatial pattern ...
assert!(result.rank_one_fraction[0] > 0.99);
// ... whose mode gives each sensor's amplitude and phase relative to the others,
let ratio = result.modes[1][0] / result.modes[0][0];
assert!((ratio.norm() - 0.5).abs() < 0.01);
assert!((ratio.arg() - 1.0).abs() < 0.01);
// and whose pseudo-eigenfunction says when the oscillation is there.
let phi = &result.pseudo_eigenfunctions[0];
assert!(phi[1000].norm() > 1.0 && phi[result.n_out - 100].norm() < 1e-6);

// Mode times pseudo-eigenfunction is the band's part of the data
let rebuilt = kwm_reconstruct(&result, None).unwrap();
assert_eq!((rebuilt.nrows(), rebuilt.ncols()), (3, result.n_out));

// A filter bank splits the data into bands that sum back to it exactly
let bank = wavelet_filter_bank(17, WaveletKernel::BSpline, dt).unwrap();
let two_bands = wavelet_reconstruct(&y, &bank, Some(&[1, 2])).unwrap();
assert_eq!(two_bands.data.nrows(), 3);
```

By default each band's pseudo-eigenfunction is the combination of observables that
carries most of the band's energy; `KwmReference::Row` or `Weights` filter a chosen
observable instead. `band_energy` is the share of the data's variance in each band and
`rank_one_fraction` the share of the band that one pattern captures, so the two together
say which modes matter. Bands that overlap share content: set `KwmConfig::dual` to get
coefficients whose sum over all bands is the least-squares fit of the data.

## Initial condition–frequency analysis

A filtered observable is a function on state space: its value at a state says how
strongly the chosen frequency is expressed on the trajectory through that state. Mapping
it over states and frequencies shows which initial conditions resonate with which
frequencies. There are three ways to choose the states.

```rust
use koopman_dmd::{
    generate_trajectory, iconfa_grid, iconfa_section, wavelet_scalogram, CrossingDirection,
    LorenzFlow, Observable, Section, StandardMap, WaveletConfig,
};

// A Lorenz trajectory sampled every 0.02 time units, and its x coordinate
let dt = 0.02;
let flow = LorenzFlow { dt, ..LorenzFlow::default() };
let states = generate_trajectory(&[1.0, 1.0, 1.0], &flow, 10_000);
let x: Vec<f64> = (0..states.ncols()).map(|k| states[(0, k)]).collect();
let config = WaveletConfig { dt, ..WaveletConfig::new(0.05) };

// 1. Every state of the trajectory: column c of a scalogram belongs to the
//    state at sample `sample_index(c)`
let along = wavelet_scalogram(&x, &[0.64], &config).unwrap();
let k = along.sample_index(0);
let (z, response) = (states[(2, k)], along.coefficients[0][0].norm());
assert!(z > 0.0 && response > 0.0);

// 2. The states where the trajectory passes down through the plane z = 27
let section = Section {
    coordinate: 2,
    level: 27.0,
    direction: CrossingDirection::Decreasing,
};
let freqs: Vec<f64> = (0..13).map(|j| 0.25 + 0.05 * j as f64).collect();
let crossings = iconfa_section(&states, &x, &section, &freqs, &config).unwrap();
// One row per frequency, one column per crossing
assert_eq!(crossings.coefficients.len(), 13);
assert_eq!(crossings.coefficients[0].len(), crossings.n_points);
assert_eq!(crossings.states[(2, 0)], 27.0);

// 3. A grid of initial conditions of an invertible map: where in the phase
//    space of the standard map is there motion near one turn every three steps?
let map = StandardMap { epsilon: 0.12 };
let grid = iconfa_grid(
    &map, (0.0, 1.0), (0.2, 0.45), 16, &Observable::Sin2Pi, 1.0 / 3.0,
    &WaveletConfig::new(0.01),
).unwrap();
assert_eq!(grid.magnitude.len(), 16);
```

`iconfa_map` does the same for any list of initial conditions. It and `iconfa_grid`
iterate the map backward as well as forward (`MapFn::step_back`), which is sound for
area-preserving maps and conservative flows. A dissipative system cannot be followed
backward for long, so for those use the trajectory forms, where each state's past is
already in the record.

The example `lorenz_wavelet` runs the section analysis at full size
(`cargo run --release --example lorenz_wavelet`): over 4,019 initial conditions on the
section and 301 frequencies, the strongest response is at frequency 0.638 and section
position 0.291, where the shortest unstable periodic orbit has frequency 0.642 and
crosses at 0.288. The orbit is not an input to the calculation.

## Other languages

Python and R bindings live in the same repository:

- **Python** — [`koopman-dmd` on PyPI](https://pypi.org/project/koopman-dmd/) (PyO3 + maturin)
- **R** — `koopman.dmd` (extendr)

## Benchmarks

```bash
cargo bench
```

Representative results (Apple Silicon):

| Operation | Size | Time |
|-----------|------|------|
| DMD | 5 × 100 | ~80 µs |
| DMD | 50 × 1000 | ~8.5 ms |
| Predict (modes) | 2 vars, 100 steps | ~215 µs |
| Predict (matrix) | 2 vars, 100 steps | ~36 µs |
| Hankel-DMD | 1 × 200, 20 delays | ~130 µs |
| GLA | 2 × 200 | ~344 µs |
| Wavelet filter | 1 × 240,001, 1,201-tap kernel | ~11 ms |
| Wavelet filter | 1 × 240,001, 16,001-tap kernel | ~11 ms |
| Wavelet scalogram | 240,001 samples, 32 frequencies | ~33 ms (18 threads) |
| Koopman Wavelet Modes | 3 × 240,001, 8 bands | ~37 ms (18 threads) |
| Filter-bank reconstruction | 1 × 240,001, 33 bands | ~12 ms |
| ICON-FA on a section | 60,001 states, 32 frequencies | ~7 ms (18 threads) |
| ICON-FA on a grid | 64 × 64 initial conditions, 195-step orbits | ~2 ms (18 threads) |

## References

- Schmid, P.J. (2010). Dynamic mode decomposition of numerical and experimental data.
  *Journal of Fluid Mechanics*, 656, 5–28. [doi:10.1017/S0022112010001217](https://doi.org/10.1017/S0022112010001217)
- Kutz, J.N., Brunton, S.L., Brunton, B.W., & Proctor, J.L. (2016).
  *Dynamic Mode Decomposition: Data-Driven Modeling of Complex Systems*. SIAM.
  [doi:10.1137/1.9781611974508](https://doi.org/10.1137/1.9781611974508)
- Mezić, I. (2020). Spectrum of the Koopman operator, spectral expansions in functional
  spaces, and state-space geometry. [arXiv:2009.05883](https://arxiv.org/abs/2009.05883)
- Levnajić, Z. & Mezić, I. (2014). Ergodic theory and visualization.
  [arXiv:0808.2182v2](https://arxiv.org/abs/0808.2182)
- Mezić, I. (2026). Fleeting coherence in chaotic dynamics.
  [arXiv:2612.16325](https://arxiv.org/abs/2612.16325)

## License

MIT — see [LICENSE](LICENSE).
