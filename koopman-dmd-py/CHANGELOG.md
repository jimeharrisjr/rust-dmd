# Changelog

Notable changes to the `koopman-dmd` Python package.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this package adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
It versions independently of the [Rust crate](../CHANGELOG.md) and the R package.

## [Unreleased]

## [0.3.0] - 2026-12-14

### Added

- **Wavelet filtering** (Mezić 2026) — frequency-localized Koopman
  pseudo-eigenfunctions computed from trajectory data, for chaotic and
  broadband signals on which single-frequency averages vanish.
  `wavelet_filter` filters every row of an array onto a band around one
  frequency, `wavelet_scalogram` filters one signal at many frequencies, and
  `wavelet_kernel` returns the sampled kernel. Gabor, Laplace, Shannon and
  B-spline kernels; coefficients are returned as `complex128` arrays.
- `wavelet_reconstruct` — splits data into B-spline or Shannon bands that sum
  back to it exactly, and returns the sum of any subset of them.
- `KWM` — Koopman Wavelet Modes: for each frequency band, the spatial pattern
  across observables and the scalar pseudo-eigenfunction that carries its
  amplitude and phase in time. Includes `band_energy`, `rank_one_fraction`,
  optional least-squares (`dual`) coefficients for overlapping bands,
  `reconstruct`, `evolution_error` and `coherence_time`.
- **Initial condition–frequency analysis** — `iconfa_section` gives wavelet
  coefficients where a trajectory crosses a plane, `iconfa_map` at chosen
  initial conditions of an invertible map, and `iconfa_grid` over a grid of
  them (the finite-bandwidth counterpart of `mesochronic_compute`).
- `"lorenz"` in `generate_trajectory` and the other functions that take a map
  name: the Lorenz system, integrated by fourth-order Runge–Kutta and sampled
  at a fixed interval (`params`: `sigma`, `rho`, `beta`, `dt`, `substeps`).

### Changed

- `generate_trajectory` raises `ValueError` when the initial condition has a
  different number of values than the map has coordinates, rather than failing
  inside the map.
- The bundled Rust backend is updated to `koopman-dmd` 0.3.0.

## [0.2.0] - 2026-08-19

### Added

- `DMDc` — Dynamic Mode Decomposition with control (Proctor, Brunton & Kutz
  2016): identifies `x_{t+1} = A x_t + B u_t` from explicit snapshot-pair
  matrices `(x1, x2, u)`. Supports joint estimation of `A` and `B`, a known-B
  mode that estimates only `A`, an optional reduced-order output projection
  (`rank_output`), and autonomous multi-trajectory fits from pairs (`u=None`).
  Includes `predict` (stepping the identified system under a control input
  sequence), `spectrum`, and `stability`.

### Changed

- The bundled Rust backend is updated to `koopman-dmd` 0.2.0, which fixes the
  full-A fallback on singular mode Gram matrices and the centered-amplitude
  computation in core DMD.

## [0.1.0] - 2026-08-05

Initial release.

### Added

- `DMD` — core Dynamic Mode Decomposition, with optional Extended DMD lifting
  (`polynomial`, `polynomial_cross`, `trigonometric`, `delay`)
- `HankelDMD` — time-delay embedding for scalar or low-dimensional signals
- `GLA` — Generalized Laplace Analysis for Koopman eigenfunctions
- `generate_trajectory`, `harmonic_time_average`, `hta_convergence`,
  `mesochronic_compute`, `classify_phase_space` — phase space analysis for the
  Chirikov standard, Froeschlé, extended standard, Hénon, and logistic maps
- Prebuilt `abi3` wheels for Linux (x86_64, aarch64), macOS (x86_64, arm64), and
  Windows (x86_64), covering Python 3.9 and later with a single wheel per platform

[Unreleased]: https://github.com/jimeharrisjr/rust-dmd/compare/py-v0.3.0...HEAD
[0.3.0]: https://github.com/jimeharrisjr/rust-dmd/compare/py-v0.2.0...py-v0.3.0
[0.2.0]: https://github.com/jimeharrisjr/rust-dmd/compare/py-v0.1.0...py-v0.2.0
[0.1.0]: https://github.com/jimeharrisjr/rust-dmd/releases/tag/py-v0.1.0
