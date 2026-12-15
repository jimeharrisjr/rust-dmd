# koopman-dmd

[![PyPI](https://img.shields.io/pypi/v/koopman-dmd.svg)](https://pypi.org/project/koopman-dmd/)
[![Python versions](https://img.shields.io/pypi/pyversions/koopman-dmd.svg)](https://pypi.org/project/koopman-dmd/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Dynamic Mode Decomposition (DMD) with Koopman operator theory extensions, with a Rust core.

DMD extracts spatiotemporal coherent structures from time-series data, giving a linear
operator that approximates the dynamics of a possibly nonlinear system. This package wraps
the [`koopman-dmd`](https://crates.io/crates/koopman-dmd) Rust crate via PyO3, so the
numerics run at native speed with no BLAS/LAPACK installation required.

## Installation

```bash
pip install koopman-dmd
```

The distribution is named `koopman-dmd`; the import name is `koopman_dmd`:

```python
import koopman_dmd
```

Prebuilt wheels are published for Linux (x86_64, aarch64), macOS (x86_64, arm64), and
Windows (x86_64) on Python 3.9+. Installing from source requires a Rust toolchain.

## Quick start

Data is passed as a NumPy array with **one row per variable and one column per time step**.

```python
import numpy as np
import koopman_dmd

# A 2-variable oscillating signal, shape (2, 100)
t = np.linspace(0, 10, 100)
x = np.vstack([np.sin(t), np.cos(t)])

d = koopman_dmd.DMD(x, rank=2, dt=t[1] - t[0])

print(d.eigenvalues)      # (r, 2) array of [real, imag]
print(d.modes)            # DMD modes
print(d.singular_values)

# Forecast 10 steps beyond the input
future = d.predict(10)

# Per-mode frequency, growth rate, amplitude, and stability
for mode in d.spectrum():
    print(mode)
```

Note that the data is passed to the constructor — there is no separate `fit()` step.

## `DMD`

```python
koopman_dmd.DMD(x, rank=None, center=False, dt=1.0, lifting=None, lifting_param=None)
```

`rank=None` selects a truncation rank automatically (99% of variance). `lifting` enables
Extended DMD and accepts `"polynomial"`, `"polynomial_cross"`, `"trigonometric"`, or
`"delay"`, with the degree / harmonic count / delay count given by `lifting_param`.

**Properties:** `rank`, `data_dim`, `center`, `dt`, `eigenvalues`, `modes`, `amplitudes`,
`singular_values`

**Methods:**

| Method | Returns |
|---|---|
| `predict(n_ahead, x0=None, method="modes")` | forecast array; `method` is `"modes"` or `"matrix"` |
| `reconstruct(n_steps, modes_subset=None)` | reconstruction from all or selected modes |
| `spectrum()` | per-mode frequency, growth rate, amplitude, stability — uses the `dt` given at construction |
| `stability()` | `(is_stable, is_unstable, is_marginal, spectral_radius)` |
| `error()` | `(rmse, mae, mape, rel_err)` |
| `dominant_modes(n, criterion="amplitude")` | indices of the `n` most significant modes |
| `residual()` | `(absolute, relative)` |

### Extended DMD with lifting

```python
d = koopman_dmd.DMD(x, lifting="polynomial", lifting_param=2)
```

## `DMDc`

DMD with control (Proctor, Brunton & Kutz 2016) — identifies the forced linear system
`x_{t+1} = A x_t + B u_t` from snapshot pairs and control inputs.

```python
koopman_dmd.DMDc(x1, x2, u=None, rank_input=None, rank_output=None, dt=1.0, known_b=None)
```

Unlike `DMD`, which takes one contiguous trajectory, `DMDc` takes explicit pair
matrices: `x1` holds states at time `t`, `x2` the states one step later, and `u` the
input applied during each transition, so columns may come from many concatenated
trajectories. `u=None` fits an autonomous multi-trajectory model from the pairs.
Passing `known_b` pins the input matrix and estimates only `A` — preferred whenever the
input coupling is known by construction, and required for closed-loop (state-feedback)
data, where joint identification is biased. `rank_output` optionally projects onto the
leading SVD basis of `x2`, giving reduced operators `a_tilde`, `b_tilde` for model
reduction.

**Properties:** `a`, `b`, `a_tilde`, `b_tilde`, `basis`, `eigenvalues`,
`singular_values`, `rank_input`, `rank_output`, `dt`, `n_states`, `n_inputs`

**Methods:**

| Method | Returns |
|---|---|
| `predict(u=None, x0=None, n_ahead=None)` | states from stepping `x_{t+1} = A x_t + B u_t`; the columns of `u` set the horizon, or `n_ahead` steps of zero input |
| `spectrum()` | per-mode frequency, growth rate, stability of the identified operator |
| `stability()` | `(is_stable, is_unstable, is_marginal, spectral_radius)` |

```python
# Recover A and B from a forced linear system driven by a probe input
d = koopman_dmd.DMDc(x1, x2, u, rank_input=3)
print(d.a)                     # state-transition matrix
print(d.b)                     # input matrix
pred = d.predict(u=u_future)   # simulate under a new input sequence
```

The input must be persistently exciting (and not pure state feedback) for the joint
identification to be well-posed.

## `HankelDMD`

Time-delay embedding, for scalar signals or systems with few measured variables.

```python
koopman_dmd.HankelDMD(y, delays=None, rank=None, dt=1.0)
```

**Properties:** `rank`, `delays`, `n_obs`, `residual`, `eigenvalues`
**Methods:** `predict(n_ahead)`, `reconstruct(n_steps)`

```python
y = np.sin(np.linspace(0, 4 * np.pi, 200)).reshape(1, -1)
h = koopman_dmd.HankelDMD(y, delays=20)
print(h.rank)          # 2 — chosen automatically
print(h.predict(10))
```

Leaving `rank=None` is usually right. Requesting a rank higher than the signal actually
supports (a pure sinusoid is rank 2) leaves the reduced operator near-singular, and the
eigendecomposition can fail with `NoConvergence`.

## `GLA`

Generalized Laplace Analysis — computes Koopman eigenfunctions directly via weighted
time averages.

```python
koopman_dmd.GLA(y, eigenvalues=None, n_eigenvalues=5, tol=1e-6, max_iter=None)
```

**Properties:** `n_obs`, `n_time`, `eigenvalues`, `convergence`, `residuals`
**Methods:** `predict(n_ahead)`, `reconstruct(modes_to_use=None)`

## Phase space analysis

For area-preserving and chaotic maps.

**Maps** and their `params` keys — `params` is a dict, and omitting it uses defaults:

| `map_name` | State dim | Parameters |
|---|---|---|
| `"standard"` (Chirikov) | 2 | `epsilon` |
| `"froeschle"` | 4 | `epsilon1`, `epsilon2`, `eta` |
| `"extended_standard"` | 3 | `epsilon`, `delta` |
| `"henon"` | 2 | `a`, `b` |
| `"logistic"` | 1 | `r` |
| `"lorenz"` (flow) | 3 | `sigma`, `rho`, `beta`, `dt`, `substeps` |

`"lorenz"` is the Lorenz system integrated by fourth-order Runge–Kutta and sampled every
`dt` time units (default 0.01, in `substeps` = 10 steps), so one "iteration" is one sample.

**Observables:** `"identity"`, `"sin_pi"`, `"cos_pi"`, `"sin_pi_xy"`, `"cos_pi_xy"`,
`"sin_2pi"`, `"cos_2pi"`, `"trig_product"`

Initial conditions are NumPy arrays, not lists.

```python
ic = np.array([0.5, 0.3])

# Iterate a map from an initial condition
traj = koopman_dmd.generate_trajectory("standard", ic, 1000, {"epsilon": 0.12})

# Harmonic time average at a single initial condition
mag, phase, hta_re, hta_im = koopman_dmd.harmonic_time_average(
    "standard", ic, "sin_pi", 0.5, 10000, {"epsilon": 0.12}
)

# Mesochronic plot over a grid (parallelized in Rust).
# Returns (hta_magnitude, phase, x_coords, y_coords).
hta, phase, x_coords, y_coords = koopman_dmd.mesochronic_compute(
    "standard", (0.0, 1.0), (0.0, 1.0), 100, "sin_pi", 0.5, 10000, {"epsilon": 0.12}
)

# Classify orbits as regular, resonating, or chaotic from HTA magnitudes
labels = koopman_dmd.classify_phase_space(hta.ravel())

# Convergence history of the time average
conv = koopman_dmd.hta_convergence("standard", ic, "sin_pi", 0.5, 10000, {"epsilon": 0.12})
```

## Wavelet filtering

On a chaotic or broadband signal no single frequency carries energy, so a harmonic time
average tends to zero and DMD eigenvalues do not settle. Filtering the signal onto a
narrow band around a frequency gives a Koopman *pseudo-eigenfunction* (Mezić 2026)
instead: a complex signal that rotates at the band frequency, with a magnitude that rises
and falls as that oscillation appears and fades.

```python
koopman_dmd.wavelet_filter(y, freq, bandwidth, *, kernel="gabor", dt=1.0, half_window=None,
                           center=True, boundary="valid", method="auto", stride=1,
                           unit_gain=False)
koopman_dmd.wavelet_scalogram(signal, freqs, bandwidth, ...)    # one signal, many frequencies
koopman_dmd.wavelet_reconstruct(y, n_bands, *, bands=None, kernel="bspline", dt=1.0, ...)
koopman_dmd.wavelet_kernel(freq, bandwidth, *, kernel="gabor", dt=1.0, ...)   # the taps
```

`freq` and `bandwidth` are in cycles per time unit, with `dt` the time between samples.
`kernel` is `"gabor"` (Gaussian filter, the default), `"laplace"`, `"shannon"`, or
`"bspline"`. Each function returns a dict; `coefficients` is a `complex128` array with one
column per output sample, and `sample_index` and `times` say which input sample each
column belongs to. With the default `boundary="valid"` the output covers only samples
whose whole kernel window lies inside the record, so it is shorter than the input by
`2 * half_window_samples`.

```python
dt = 0.01
t = np.arange(6000) * dt
# A 5 Hz tone that is present only between t = 20 and t = 40
signal = np.where((t > 20) & (t < 40), np.cos(2 * np.pi * 5 * t), 0.0)

result = koopman_dmd.wavelet_filter(signal, 5.0, 0.5, dt=dt)
phi = result["coefficients"][0]
at = lambda time: np.argmin(np.abs(result["times"] - time))
print(abs(phi[at(30.0)]))   # 0.5: a real tone of amplitude A gives |phi| = A/2
print(abs(phi[at(10.0)]))   # 0.0: the tone is not there

# Several frequencies at once: a time–frequency picture, shape (33, n_out)
scalogram = koopman_dmd.wavelet_scalogram(signal, np.linspace(1, 9, 33), 0.5, dt=dt)

# Split the data into 17 bands that sum back to it exactly, and keep three of them
band = koopman_dmd.wavelet_reconstruct(signal, 17, bands=[1, 2, 3], dt=dt)
band["data"]                # real, shape (1, n_out)
```

## `KWM`

Koopman Wavelet Modes. For several observables at once (sensors, grid points of a field),
a mode is the spatial pattern that goes with one frequency band: one complex coefficient
per observable, multiplying a single scalar pseudo-eigenfunction that carries the band's
amplitude and phase in time. It is the counterpart, for chaotic and broadband data, of a
Koopman mode.

```python
koopman_dmd.KWM(y, freqs, bandwidth, *, kernel="gabor", dt=1.0, half_window=None,
                center=True, method="auto", stride=1, unit_gain=False, reference=None,
                dual=False)
```

**Properties:** `modes` (`complex128`, n_obs × n_bands), `dual_modes`,
`pseudo_eigenfunctions` (`complex128`, n_bands × n_out), `amplitudes`, `band_energy`,
`rank_one_fraction`, `freqs`, `bandwidth`, `kernel`, `dt`, `sample_index`, `times`,
`means`, `half_window_samples`, `effective_width`, `n_obs`, `n_out`, `n_bands`
**Methods:** `reconstruct(bands=None)`, `evolution_error(band, lag=1)`,
`coherence_time(delta)`

```python
# Three sensors sampled at 100 Hz see one 5 Hz oscillation, each with its own
# amplitude and phase. It stops at t = 30.
dt = 0.01
t = np.arange(4000) * dt
amplitude = np.array([1.0, 0.5, 2.0])[:, None]
phase = np.array([0.0, 1.0, -0.5])[:, None]
y = amplitude * np.cos(2 * np.pi * 5 * t + phase) * (t < 30)

kwm = koopman_dmd.KWM(y, [5.0], 0.5, dt=dt)       # one band at 5 Hz, 0.5 Hz wide

print(kwm.rank_one_fraction)                 # [1.]: the band is a single pattern
ratio = kwm.modes[1, 0] / kwm.modes[0, 0]
print(abs(ratio), np.angle(ratio))           # 0.5, 1.0: sensor 1 relative to sensor 0
print(np.abs(kwm.pseudo_eigenfunctions[0]))  # above 1 while it lasts, then 0

rebuilt = kwm.reconstruct() + kwm.means[:, None]   # compare with y[:, kwm.sample_index]
```

`reference` chooses the scalar observable whose filtered version is each band's
pseudo-eigenfunction: by default the combination of rows that carries most of the band's
energy, or a row index, or an array of weights. `band_energy` is the share of the data's
variance in each band and `rank_one_fraction` the share of the band that one pattern
captures; together they say which modes matter. Bands that overlap share content: pass
`dual=True` for coefficients whose sum over all bands is the least-squares fit of the
data.

## Initial condition–frequency analysis

A filtered observable is a function on state space: its value at a state says how
strongly the chosen frequency is expressed on the trajectory through that state. Mapping
it over states and frequencies shows which initial conditions resonate with which
frequencies. On a chaotic attractor the strong responses mark the neighbourhoods of
unstable periodic orbits.

```python
koopman_dmd.iconfa_section(states, signal, coordinate, level, freqs, bandwidth,
                           *, direction="either", kernel="gabor", dt=1.0, half_window=None, ...)
koopman_dmd.iconfa_map(map_name, initial_conditions, observable, freqs, bandwidth,
                       *, params=None, kernel="gabor", dt=None, half_window=None, ...)
koopman_dmd.iconfa_grid(map_name, x_range, y_range, resolution, observable, freq, bandwidth,
                        *, params=None, ...)
```

```python
# A Lorenz trajectory sampled every 0.02 time units
dt = 0.02
states = koopman_dmd.generate_trajectory(
    "lorenz", np.array([1.0, 1.0, 1.0]), 50_000, {"dt": dt}
)[:, 1000:]

# The states where it passes down through the plane z = 27, and how strongly each
# of 13 frequencies is expressed in x at each of them
freqs = np.linspace(0.25, 0.85, 13)
section = koopman_dmd.iconfa_section(
    states, states[0], 2, 27.0, freqs, 0.05, direction="decreasing", dt=dt
)
section["coefficients"].shape   # (13, n_crossings), complex128
section["states"]               # (3, n_crossings): the crossing points, z = 27
section["times"]                # when each crossing happens

# A grid of initial conditions of an invertible map: where in the phase space of
# the standard map is there motion near one turn every three steps?
magnitude, phase, x_coords, y_coords = koopman_dmd.iconfa_grid(
    "standard", (0.0, 1.0), (0.2, 0.45), 100, "sin_2pi", 1 / 3, 0.01,
    params={"epsilon": 0.12},
)
```

`iconfa_map` does the same for any array of initial conditions (one per column). It and
`iconfa_grid` iterate the map backward as well as forward, which is sound for the
area-preserving maps (`"standard"`, `"froeschle"`, `"extended_standard"`). A dissipative
system (`"henon"`, `"lorenz"`) cannot be followed backward for long, so for those use the
trajectory forms — `wavelet_scalogram` along a trajectory, or `iconfa_section` — where
each state's past is already in the record.

`iconfa_grid` is the finite-bandwidth counterpart of `mesochronic_compute`: it responds to
a band of frequencies from an orbit only as long as the kernel, where a harmonic time
average needs the frequency to match and the orbit to be long.

## Other languages

- **Rust** — [`koopman-dmd` on crates.io](https://crates.io/crates/koopman-dmd)
- **R** — [`koopman.dmd` on CRAN](https://cran.r-project.org/package=koopman.dmd)

## Development

```bash
pip install maturin pytest numpy
maturin develop --release
pytest tests/
```

## References

- Schmid, P.J. (2010). Dynamic mode decomposition of numerical and experimental data.
  *Journal of Fluid Mechanics*, 656, 5–28.
- Kutz, J.N., Brunton, S.L., Brunton, B.W., & Proctor, J.L. (2016).
  *Dynamic Mode Decomposition: Data-Driven Modeling of Complex Systems*. SIAM.
- Mezić, I. (2020). Spectrum of the Koopman operator, spectral expansions in functional
  spaces, and state-space geometry. [arXiv:2009.05883](https://arxiv.org/abs/2009.05883)
- Levnajić, Z. & Mezić, I. (2014). Ergodic theory and visualization.
  [arXiv:0808.2182v2](https://arxiv.org/abs/0808.2182)
- Mezić, I. (2026). Fleeting coherence in chaotic dynamics.
  [arXiv:2612.16325](https://arxiv.org/abs/2612.16325)

## License

MIT — see [LICENSE](LICENSE).
