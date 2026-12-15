# Changelog

All notable changes to the `koopman-dmd` Rust crate are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The Python (`koopman-dmd` on PyPI) and R (`koopman.dmd`) packages version independently;
see their respective changelogs.

## [Unreleased]

## [0.3.0] - 2026-12-14

### Added

- **Wavelet filtering** (`wavelet` module; Mezić 2026, arXiv:2612.16325) —
  frequency-localized Koopman pseudo-eigenfunctions computed directly from
  trajectory data, for chaotic and broadband signals where single-frequency
  harmonic averages vanish. `wavelet_filter()` filters every row of a data
  matrix onto a band around one frequency, `wavelet_scalogram()` filters one
  signal at many frequencies, and `wavelet_kernel()` returns the sampled
  kernel. Four kernels (`WaveletKernel::{Gabor, Laplace, Shannon, BSpline}`),
  valid-only or zero-padded record ends, an output stride, optional unit
  discrete gain, and direct or FFT evaluation chosen automatically. Results
  report the nominal effective spectral width and coherence time, and
  `evolution_error()` measures how well the eigenfunction relation holds on
  the data. No new dependencies: the FFT is a private in-crate radix-2 routine.
- **Koopman Wavelet Modes** (`kwm` module) — `kwm()` computes, for each of a
  set of frequency bands, a scalar pseudo-eigenfunction and the spatial
  pattern that goes with it (Mezić 2026, equation 16). The pseudo-eigenfunction
  is the filtered version of a chosen row, of a weighted sum of rows, or of
  the combination of rows that carries most of the band's energy, found by
  power iteration (`KwmReference`). Results report each band's share of the
  variance and how much of the band a single pattern captures. Optional dual
  coefficients (`KwmConfig::dual`) make the sum over overlapping bands a
  least-squares fit. `kwm_reconstruct()` rebuilds the data from chosen modes.
- **Wavelet filter banks** — `wavelet_filter_bank()` builds B-spline or
  Shannon bands that tile the frequency axis from zero to the Nyquist
  frequency and sum to the identity, so all bands together return the data
  exactly at any kernel length. `wavelet_reconstruct()` sums any subset of a
  `FilterBank`'s bands, evaluated as a single real filter per row, and
  `FilterBank::response()` gives the combined gain at a frequency.
- **Initial condition–frequency analysis** (`iconfa` module; Mezić 2026,
  sections 3.4–3.5) — wavelet coefficients as a function of state instead of
  time. `iconfa_section()` finds where a trajectory crosses a coordinate plane
  (`Section`, `CrossingDirection`) and returns the crossing states with a
  frequency × crossing array of coefficients, both interpolated with a cubic
  through the four surrounding samples. `iconfa_map()` evaluates the
  coefficients at any initial conditions of an invertible map by iterating it
  both ways, and `iconfa_grid()` does so on a 2D grid, the finite-bandwidth
  counterpart of `mesochronic_compute()`. New example `lorenz_wavelet`.
- **Inverse maps and flows** — `MapFn::step_back()` (a defaulted method, so
  existing implementations are unaffected) is implemented in closed form for
  the standard, Froeschlé, extended standard and Hénon maps;
  `ClosureMap::with_inverse()` supplies one for a closure. `Rk4Flow` turns any
  vector field into a sampled map by fourth-order Runge–Kutta integration, and
  `LorenzFlow` is the Lorenz system.

### Changed

- The `faer` dependency is built without its default `npy`, `rand` and
  `sparse-linalg` features, none of which the crate uses. This removes about
  thirty transitive crates from a downstream build, among them `pest`, whose
  current releases need Rust 1.88: a fresh `cargo add koopman-dmd` builds on
  the declared minimum, Rust 1.85, again.

## [0.2.0] - 2026-08-14

### Added

- **DMDc** — Dynamic Mode Decomposition with control (`dmdc()`, Proctor,
  Brunton & Kutz 2016): identifies `x_{t+1} = A·x_t + B·u_t` from explicit
  snapshot-pair matrices `(X₁, X₂, U)`, so callers can concatenate and mask
  trajectories. Includes a known-B variant (`DmdcConfig::known_b`) that solves
  only for `A` on the input-subtracted residual, an optional reduced-order
  output projection (`rank_output`), and real `faer::Mat<f64>` results ready
  for stepping loops.
- **Eigenvalue-slice analysis** — `stability_from_eigenvalues` and
  `spectrum_from_eigenvalues` generalize `dmd_stability` / `dmd_spectrum` to
  raw eigenvalue slices (e.g. from a `DmdcResult`).

### Fixed

- `compute_full_a` no longer falls back to a mis-scaled pseudo-inverse when
  the mode Gram matrix is singular (every column was normalized by mode 0's
  norm); it now returns `DmdError::SolveFailed`.
- Removed the dead `if config.center` branch in the amplitude computation and
  added a regression test that centered amplitudes plus stored means
  reconstruct the first snapshot.

## [0.1.0] - 2026-08-05

Initial release.

### Added

- **Core DMD** — standard Dynamic Mode Decomposition with truncated SVD and optional mean centering
- **Extended DMD** — polynomial, polynomial-with-cross-terms, trigonometric, and
  delay-coordinate lifting for nonlinear systems
- **Hankel-DMD** — time-delay embedding via Krylov subspace
- **GLA** — Generalized Laplace Analysis for direct Koopman eigenfunction computation
- **Harmonic time averages** — phase space analysis and orbit classification
- **Mesochronic plots** — grid-based HTA visualization, parallelized with rayon
- **Built-in maps** — Chirikov standard, Froeschlé, extended standard, Hénon, and logistic
- **Prediction** — mode-based and matrix-based forecasting with lifting-aware back-projection
- **Analysis** — stability, spectrum, residuals, pseudospectrum, error metrics, dominant modes

[Unreleased]: https://github.com/jimeharrisjr/rust-dmd/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/jimeharrisjr/rust-dmd/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jimeharrisjr/rust-dmd/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jimeharrisjr/rust-dmd/releases/tag/v0.1.0
