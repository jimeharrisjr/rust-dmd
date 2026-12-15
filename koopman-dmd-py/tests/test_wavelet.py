"""Tests for the wavelet, Koopman Wavelet Mode and ICON-FA bindings."""

import numpy as np
import pytest

import koopman_dmd


def gabor_taps(freq, bandwidth, dt, half_window_samples):
    """The sampled Gabor kernel dt * psi(l * dt), written out from its formula."""
    eta = 2 * np.pi * bandwidth
    omega = 2 * np.pi * freq
    tau = np.arange(-half_window_samples, half_window_samples + 1) * dt
    envelope = eta / np.sqrt(2 * np.pi) * np.exp(-0.5 * (eta * tau) ** 2)
    return dt * envelope * np.exp(-1j * omega * tau)


def two_tone(n=4000, dt=0.01):
    """Two observables that share a 3-cycle tone; the first also has a 7-cycle tone."""
    t = np.arange(n) * dt
    y = np.vstack(
        [
            1.5 * np.cos(2 * np.pi * 3 * t + 0.4) + 0.8 * np.cos(2 * np.pi * 7 * t),
            0.5 * np.sin(2 * np.pi * 3 * t),
        ]
    )
    return t, y


# With a 2-time-unit half-window the part of the `two_tone` record that has a
# complete window spans 36 time units: whole cycles of both tones. Time averages
# of products of different tones are then zero, as they are for a long record,
# and the modes can be compared with their exact values.
WHOLE_CYCLES = 2.0


# ============================================================================
# Wavelet filtering
# ============================================================================


class TestWaveletKernel:
    def test_matches_the_formula(self):
        taps = koopman_dmd.wavelet_kernel(3.0, 0.5, dt=0.01, half_window=1.2)
        assert taps.dtype == np.complex128
        assert taps.shape == (241,)
        np.testing.assert_allclose(taps, gabor_taps(3.0, 0.5, 0.01, 120), atol=1e-15)

    def test_unit_gain_at_the_centre(self):
        dt, freq = 0.01, 3.0
        for kernel in ["gabor", "laplace", "shannon", "bspline"]:
            taps = koopman_dmd.wavelet_kernel(
                freq, 0.5, kernel=kernel, dt=dt, unit_gain=True
            )
            m = (len(taps) - 1) // 2
            lags = np.arange(-m, m + 1) * dt
            gain = np.sum(taps * np.exp(2j * np.pi * freq * lags))
            assert abs(gain - 1.0) < 1e-12

    def test_unknown_kernel(self):
        with pytest.raises(ValueError, match="unknown kernel"):
            koopman_dmd.wavelet_kernel(3.0, 0.5, kernel="morlet")


class TestWaveletFilter:
    def test_matches_a_direct_sum(self):
        """Cross-check against phi[n] = dt * sum_l psi(l dt) * y[n + l] in NumPy."""
        rng = np.random.default_rng(7)
        dt, freq, bandwidth = 0.05, 2.0, 0.4
        y = rng.standard_normal((3, 600))
        for method in ["direct", "fft"]:
            result = koopman_dmd.wavelet_filter(
                y, freq, bandwidth, dt=dt, half_window=2.0, method=method
            )
            m = result["half_window_samples"]
            assert m == 40
            assert result["method"] == method
            taps = gabor_taps(freq, bandwidth, dt, m)
            centred = y - y.mean(axis=1, keepdims=True)
            windows = np.lib.stride_tricks.sliding_window_view(
                centred, 2 * m + 1, axis=1
            )
            expected = windows @ taps
            assert result["coefficients"].shape == expected.shape == (3, 600 - 2 * m)
            np.testing.assert_allclose(result["coefficients"], expected, atol=1e-12)
            np.testing.assert_array_equal(
                result["sample_index"], np.arange(m, 600 - m)
            )
            np.testing.assert_allclose(result["means"], y.mean(axis=1))

    def test_cosine_gives_half_amplitude_phasor(self):
        t, y = two_tone()
        result = koopman_dmd.wavelet_filter(y, 3.0, 0.5, dt=0.01)
        times = result["times"]
        np.testing.assert_allclose(times, result["sample_index"] * 0.01)
        expected = 0.75 * np.exp(1j * (2 * np.pi * 3 * times + 0.4))
        assert np.abs(result["coefficients"][0] - expected).max() < 1e-6
        expected = 0.25 * np.exp(1j * (2 * np.pi * 3 * times - np.pi / 2))
        assert np.abs(result["coefficients"][1] - expected).max() < 1e-6

    def test_one_dimensional_input_is_one_row(self):
        t, y = two_tone()
        one = koopman_dmd.wavelet_filter(y[0], 3.0, 0.5, dt=0.01)
        two = koopman_dmd.wavelet_filter(y, 3.0, 0.5, dt=0.01)
        assert one["coefficients"].shape == (1, two["coefficients"].shape[1])
        np.testing.assert_array_equal(one["coefficients"][0], two["coefficients"][0])

    def test_boundary_and_stride(self):
        t, y = two_tone(n=1000)
        valid = koopman_dmd.wavelet_filter(y, 3.0, 0.5, dt=0.01)
        m = valid["half_window_samples"]
        padded = koopman_dmd.wavelet_filter(y, 3.0, 0.5, dt=0.01, boundary="zero_pad")
        assert padded["coefficients"].shape == (2, 1000)
        assert padded["valid_columns"] == (m, 1000 - m)
        np.testing.assert_allclose(
            padded["coefficients"][:, m : 1000 - m], valid["coefficients"], atol=1e-12
        )

        thinned = koopman_dmd.wavelet_filter(y, 3.0, 0.5, dt=0.01, stride=7)
        np.testing.assert_allclose(
            thinned["coefficients"], valid["coefficients"][:, ::7], atol=1e-12
        )
        np.testing.assert_array_equal(
            thinned["sample_index"], valid["sample_index"][::7]
        )

    def test_kernels(self):
        t, y = two_tone()
        for kernel in ["gabor", "laplace", "shannon", "bspline"]:
            result = koopman_dmd.wavelet_filter(
                y, 3.0, 0.5, kernel=kernel, dt=0.01, half_window=8.0
            )
            assert result["kernel"] == kernel
            assert result["effective_width"] > 0
            # Every kernel passes a tone at its centre at close to unit gain
            assert abs(np.abs(result["coefficients"][0]).mean() - 0.75) < 0.02

    def test_invalid_input(self):
        t, y = two_tone(n=1000)
        with pytest.raises(ValueError, match="unknown boundary"):
            koopman_dmd.wavelet_filter(y, 3.0, 0.5, dt=0.01, boundary="reflect")
        with pytest.raises(ValueError, match="unknown method"):
            koopman_dmd.wavelet_filter(y, 3.0, 0.5, dt=0.01, method="slow")
        with pytest.raises(ValueError, match="Nyquist"):
            koopman_dmd.wavelet_filter(y, 49.5, 0.5, dt=0.01)
        with pytest.raises(ValueError):
            koopman_dmd.wavelet_filter(y[:, :50], 3.0, 0.5, dt=0.01)
        with pytest.raises(TypeError):
            koopman_dmd.wavelet_filter("not an array", 3.0, 0.5)


class TestWaveletScalogram:
    def test_rows_are_single_frequency_filters(self):
        t, y = two_tone()
        freqs = [1.0, 3.0, 7.0]
        scalogram = koopman_dmd.wavelet_scalogram(y[0], freqs, 0.5, dt=0.01)
        assert scalogram["coefficients"].dtype == np.complex128
        assert scalogram["coefficients"].shape == (3, len(scalogram["times"]))
        np.testing.assert_allclose(scalogram["freqs"], freqs)
        for row, freq in enumerate(freqs):
            single = koopman_dmd.wavelet_filter(y[0], freq, 0.5, dt=0.01)
            np.testing.assert_allclose(
                scalogram["coefficients"][row], single["coefficients"][0], atol=1e-12
            )
        assert abs(scalogram["mean"] - y[0].mean()) < 1e-15

    def test_finds_when_a_tone_is_present(self):
        """A tone that is switched on for part of the record shows up only there."""
        dt, n = 0.01, 6000
        t = np.arange(n) * dt
        signal = np.where((t > 20) & (t < 40), np.cos(2 * np.pi * 5 * t), 0.0)
        signal = signal + 0.3 * np.cos(2 * np.pi * 2 * t)
        scalogram = koopman_dmd.wavelet_scalogram(signal, [2.0, 5.0], 0.5, dt=dt)
        times = scalogram["times"]
        steady, fleeting = np.abs(scalogram["coefficients"])
        inside = (times > 23) & (times < 37)
        outside = (times < 17) | (times > 43)
        # Away from the two instants at which the tone is switched, which put
        # energy at every frequency:
        np.testing.assert_allclose(steady[inside | outside], 0.15, atol=1e-6)
        np.testing.assert_allclose(fleeting[inside], 0.5, atol=1e-6)
        assert fleeting[outside].max() < 1e-6


class TestWaveletReconstruct:
    @staticmethod
    def _chirp(n=1500):
        k = np.arange(n)
        return np.vstack([0.3 + np.sin(0.001 * k * k), np.cos(0.0007 * k * k) - 1.0])

    def test_all_bands_return_the_data(self):
        y = self._chirp()
        for kernel in ["bspline", "shannon"]:
            result = koopman_dmd.wavelet_reconstruct(y, 9, kernel=kernel)
            assert result["kernel"] == kernel
            assert result["bands"] == list(range(9))
            np.testing.assert_allclose(result["freqs"], np.linspace(0.0, 0.5, 9))
            columns = result["sample_index"]
            np.testing.assert_allclose(result["data"], y[:, columns], atol=1e-10)

    def test_bands_add_up(self):
        y = self._chirp()
        everything = koopman_dmd.wavelet_reconstruct(y, 9)
        low = koopman_dmd.wavelet_reconstruct(y, 9, bands=[0, 1, 2])
        high = koopman_dmd.wavelet_reconstruct(y, 9, bands=[3, 4, 5, 6, 7, 8])
        assert low["bands"] == [0, 1, 2]
        np.testing.assert_allclose(
            low["data"] + high["data"], everything["data"], atol=1e-10
        )
        # The two parts are different things
        assert np.abs(low["data"] - high["data"]).max() > 0.1

    def test_one_dimensional_input(self):
        y = self._chirp()[0]
        result = koopman_dmd.wavelet_reconstruct(y, 5)
        assert result["data"].shape == (1, len(result["sample_index"]))
        np.testing.assert_allclose(
            result["data"][0], y[result["sample_index"]], atol=1e-10
        )

    def test_invalid_input(self):
        y = self._chirp()
        with pytest.raises(ValueError, match="sum to one"):
            koopman_dmd.wavelet_reconstruct(y, 9, kernel="gabor")
        with pytest.raises(ValueError):
            koopman_dmd.wavelet_reconstruct(y, 1)
        with pytest.raises(ValueError):
            koopman_dmd.wavelet_reconstruct(y, 9, bands=[9])
        with pytest.raises(ValueError):
            koopman_dmd.wavelet_reconstruct(y, 9, bands=[])


# ============================================================================
# Koopman Wavelet Modes
# ============================================================================


class TestKWM:
    def test_modes_of_two_tones(self):
        t, y = two_tone()
        kwm = koopman_dmd.KWM(y, [3.0, 7.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference=0)
        assert kwm.n_bands == 2
        assert kwm.n_obs == 2
        assert kwm.modes.shape == (2, 2)
        assert kwm.modes.dtype == np.complex128
        assert kwm.dual_modes is None
        assert kwm.pseudo_eigenfunctions.shape == (2, kwm.n_out)
        np.testing.assert_allclose(kwm.freqs, [3.0, 7.0])
        assert kwm.kernel == "gabor"
        assert kwm.bandwidth == 0.5
        assert kwm.dt == 0.01

        # Band 0: the second observable has a third of the amplitude and lags
        # the first by a quarter cycle plus its phase offset.
        ratio = kwm.modes[1, 0] / kwm.modes[0, 0]
        assert abs(ratio - (1 / 3) * np.exp(-1j * (np.pi / 2 + 0.4))) < 1e-6
        assert abs(abs(kwm.modes[0, 0]) - 0.75) < 1e-6
        # Band 1: only the first observable takes part.
        assert abs(abs(kwm.modes[0, 1]) - 0.4) < 1e-6
        assert abs(kwm.modes[1, 1]) < 1e-6

        # One pattern explains each band, and the bands hold all the variance.
        np.testing.assert_allclose(kwm.rank_one_fraction, 1.0, atol=1e-9)
        assert abs(kwm.band_energy.sum() - 1.0) < 1e-3
        assert kwm.band_energy[0] > kwm.band_energy[1] > 0.1

        # Pseudo-eigenfunctions have unit mean square and rotate at the band frequency.
        np.testing.assert_allclose(
            (np.abs(kwm.pseudo_eigenfunctions) ** 2).mean(axis=1), 1.0, atol=1e-12
        )
        assert kwm.evolution_error(0) < 1e-6
        assert kwm.evolution_error(1, lag=5) < 1e-6
        assert kwm.coherence_time(0.1) > 0
        np.testing.assert_allclose(kwm.times, kwm.sample_index * 0.01)
        np.testing.assert_allclose(kwm.means, y.mean(axis=1), atol=1e-14)
        assert kwm.effective_width > 0
        assert kwm.half_window_samples == (len(t) - kwm.n_out) // 2

    def test_reconstruct(self):
        t, y = two_tone()
        kwm = koopman_dmd.KWM(y, [3.0, 7.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES)
        centred = (y - kwm.means[:, None])[:, kwm.sample_index]
        np.testing.assert_allclose(kwm.reconstruct(), centred, atol=1e-6)

        slow = kwm.reconstruct(bands=[0])
        fast = kwm.reconstruct(bands=[1])
        np.testing.assert_allclose(slow + fast, kwm.reconstruct(), atol=1e-12)
        expected = 0.8 * np.cos(2 * np.pi * 7 * kwm.times)
        np.testing.assert_allclose(fast[0], expected, atol=1e-6)
        with pytest.raises(ValueError):
            kwm.reconstruct(bands=[2])

    def test_reference_choices(self):
        t, y = two_tone()
        dominant = koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES)
        named = koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference="dominant")
        np.testing.assert_array_equal(dominant.modes, named.modes)

        first = koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference=0)
        weighted = koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference=[1.0, 0.0])
        np.testing.assert_allclose(first.modes, weighted.modes, atol=1e-12)
        weighted = koopman_dmd.KWM(
            y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference=np.array([1.0, 0.0])
        )
        np.testing.assert_allclose(first.modes, weighted.modes, atol=1e-12)

        # The reference fixes the phase of the mode, not its size.
        np.testing.assert_allclose(
            np.abs(first.modes), np.abs(dominant.modes), atol=1e-6
        )
        # With row 0 as reference, its own coefficient is real and positive.
        assert abs(first.modes[0, 0].imag) < 1e-12
        assert first.modes[0, 0].real > 0

        with pytest.raises(ValueError, match="unknown reference"):
            koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference="largest")
        with pytest.raises(ValueError):
            koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference=5)
        with pytest.raises(ValueError):
            koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, reference=[1.0, 0.0, 0.0])

    def test_dual_modes_fit_overlapping_bands(self):
        rng = np.random.default_rng(3)
        n, dt = 6000, 0.05
        t = np.arange(n) * dt
        y = np.vstack(
            [
                np.cos(2 * np.pi * 1.0 * t) + 0.3 * rng.standard_normal(n),
                np.sin(2 * np.pi * 1.2 * t) + 0.3 * rng.standard_normal(n),
            ]
        )
        # Bands 0.2 apart with bandwidth 0.2 overlap heavily
        freqs = [0.8, 1.0, 1.2, 1.4]
        plain = koopman_dmd.KWM(y, freqs, 0.2, dt=dt)
        dual = koopman_dmd.KWM(y, freqs, 0.2, dt=dt, dual=True)
        assert plain.dual_modes is None
        assert dual.dual_modes.shape == (2, 4)
        np.testing.assert_allclose(dual.modes, plain.modes, atol=1e-12)

        centred = (y - dual.means[:, None])[:, dual.sample_index]
        plain_error = np.linalg.norm(plain.reconstruct() - centred)
        dual_error = np.linalg.norm(dual.reconstruct() - centred)
        assert dual_error < plain_error

    def test_stride_thins_the_output_only(self):
        t, y = two_tone()
        full = koopman_dmd.KWM(y, [3.0, 7.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES)
        thin = koopman_dmd.KWM(y, [3.0, 7.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, stride=8)
        np.testing.assert_allclose(thin.modes, full.modes, atol=1e-12)
        np.testing.assert_array_equal(thin.sample_index, full.sample_index[::8])
        np.testing.assert_allclose(
            thin.reconstruct(), full.reconstruct()[:, ::8], atol=1e-12
        )

    def test_repr_and_errors(self):
        t, y = two_tone()
        kwm = koopman_dmd.KWM(y, [3.0, 7.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES)
        text = repr(kwm)
        assert text.startswith("KWM(")
        assert "n_bands=2" in text
        with pytest.raises(ValueError):
            koopman_dmd.KWM(y, [], 0.5, dt=0.01, half_window=WHOLE_CYCLES)
        with pytest.raises(ValueError):
            koopman_dmd.KWM(y, [-3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES)
        with pytest.raises(ValueError, match="unknown kernel"):
            koopman_dmd.KWM(y, [3.0], 0.5, dt=0.01, half_window=WHOLE_CYCLES, kernel="haar")


# ============================================================================
# Lorenz flow
# ============================================================================


class TestLorenzFlow:
    @staticmethod
    def _rk4(state, dt, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
        def field(s):
            x, y, z = s
            return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])

        k1 = field(state)
        k2 = field(state + 0.5 * dt * k1)
        k3 = field(state + 0.5 * dt * k2)
        k4 = field(state + dt * k3)
        return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    def test_matches_runge_kutta(self):
        start = np.array([1.0, 2.0, 20.0])
        traj = koopman_dmd.generate_trajectory("lorenz", start, 20)
        assert traj.shape == (3, 21)
        np.testing.assert_array_equal(traj[:, 0], start)
        state = start.copy()
        for sample in range(1, 21):
            for _ in range(10):  # default: 10 steps of 0.001 per sample
                state = self._rk4(state, 0.001)
            np.testing.assert_allclose(traj[:, sample], state, rtol=1e-11)

    def test_parameters(self):
        start = np.array([1.0, 2.0, 20.0])
        coarse = koopman_dmd.generate_trajectory(
            "lorenz", start, 5, params={"dt": 0.02, "substeps": 1}
        )
        state = start.copy()
        for sample in range(1, 6):
            state = self._rk4(state, 0.02)
            np.testing.assert_allclose(coarse[:, sample], state, rtol=1e-11)

        # Below the first bifurcation every orbit decays to the origin
        quiet = koopman_dmd.generate_trajectory(
            "lorenz", start, 3000, params={"rho": 0.5}
        )
        assert np.abs(quiet[:, -1]).max() < 1e-6

    def test_stays_on_the_attractor(self):
        traj = koopman_dmd.generate_trajectory(
            "lorenz", np.array([1.0, 1.0, 1.0]), 20000
        )
        late = traj[:, 2000:]
        assert np.isfinite(late).all()
        assert 0 < late[2].min() and late[2].max() < 50
        assert np.abs(late[0]).max() < 21

    def test_invalid_input(self):
        with pytest.raises(ValueError, match="dimension"):
            koopman_dmd.generate_trajectory("lorenz", np.array([1.0, 1.0]), 5)
        with pytest.raises(ValueError, match="substeps"):
            koopman_dmd.generate_trajectory(
                "lorenz", np.array([1.0, 1.0, 1.0]), 5, params={"substeps": 0}
            )


# ============================================================================
# Initial condition-frequency analysis
# ============================================================================


class TestIconfaSection:
    def test_rotation(self):
        """On a circle the crossing times and coefficients are known exactly."""
        dt, n, f0, phase = 0.01, 6000, 0.7, 0.9
        t = np.arange(n) * dt
        states = np.vstack([np.cos(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * t)])
        signal = 1.4 * np.cos(2 * np.pi * f0 * t + phase)
        result = koopman_dmd.iconfa_section(
            states, signal, 1, 0.0, [f0, 2 * f0], 0.1, direction="increasing", dt=dt
        )
        times = result["times"]
        # sin crosses zero going up once per period
        periods = times * f0
        np.testing.assert_allclose(periods, np.round(periods), atol=1e-6)
        assert len(times) == result["coefficients"].shape[1] == result["states"].shape[1]
        assert len(times) == 29
        assert result["states"].shape[0] == 2
        np.testing.assert_allclose(result["states"][0], 1.0, atol=1e-6)
        np.testing.assert_array_equal(result["states"][1], 0.0)
        # At the crossing the carrier phase is a whole number of turns
        np.testing.assert_allclose(
            result["coefficients"][0], 0.7 * np.exp(1j * phase), atol=1e-6
        )
        assert np.abs(result["coefficients"][1]).max() < 1e-6
        np.testing.assert_allclose(result["freqs"], [f0, 2 * f0])
        assert result["kernel"] == "gabor"
        assert abs(result["mean"] - signal.mean()) < 1e-12

    def test_directions(self):
        dt, n, f0 = 0.01, 3000, 0.7
        t = np.arange(n) * dt
        states = np.vstack([np.cos(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * t)])
        counts = {}
        for direction in ["increasing", "decreasing", "either"]:
            result = koopman_dmd.iconfa_section(
                states, states[0], 1, 0.0, [f0], 0.2, direction=direction, dt=dt
            )
            counts[direction] = len(result["times"])
            sign = {"increasing": 1.0, "decreasing": -1.0}.get(direction)
            if sign is not None:
                np.testing.assert_allclose(result["states"][0], sign, atol=1e-6)
        assert counts["either"] == counts["increasing"] + counts["decreasing"]
        # Every crossing is the default
        result = koopman_dmd.iconfa_section(states, states[0], 1, 0.0, [f0], 0.2, dt=dt)
        assert len(result["times"]) == counts["either"]
        with pytest.raises(ValueError, match="unknown direction"):
            koopman_dmd.iconfa_section(
                states, states[0], 1, 0.0, [f0], 0.2, direction="up", dt=dt
            )

    def test_lorenz_section(self):
        dt = 0.02
        traj = koopman_dmd.generate_trajectory(
            "lorenz", np.array([1.0, 1.0, 1.0]), 20000, params={"dt": dt}
        )[:, 1000:]
        freqs = [0.64, 1.3, 2.0]
        result = koopman_dmd.iconfa_section(
            traj, traj[2], 2, 27.0, freqs, 0.05, direction="decreasing", dt=dt
        )
        n_points = len(result["times"])
        assert n_points > 100
        assert result["coefficients"].shape == (3, n_points)
        assert result["states"].shape == (3, n_points)
        np.testing.assert_array_equal(result["states"][2], 27.0)
        assert np.all(np.diff(result["times"]) > 0)
        # Each crossing lies between two samples on either side of the plane
        before = np.floor(result["times"] / dt).astype(int)
        assert np.all(traj[2, before] >= 27.0)
        assert np.all(traj[2, before + 1] < 27.0)
        # z goes round once per loop about either lobe, near 1.3 cycles per
        # time unit: twice the frequency of a left-right pair of loops.
        strength = np.abs(result["coefficients"]).mean(axis=1)
        assert strength[1] > 3 * strength[0]
        assert strength[1] > 3 * strength[2]

    def test_invalid_input(self):
        dt, n, f0 = 0.01, 3000, 0.7
        t = np.arange(n) * dt
        states = np.vstack([np.cos(2 * np.pi * f0 * t), np.sin(2 * np.pi * f0 * t)])
        with pytest.raises(ValueError):  # no crossings
            koopman_dmd.iconfa_section(states, states[0], 1, 5.0, [f0], 0.2, dt=dt)
        with pytest.raises(ValueError):  # no such coordinate
            koopman_dmd.iconfa_section(states, states[0], 2, 0.0, [f0], 0.2, dt=dt)
        with pytest.raises(ValueError):  # signal of another length
            koopman_dmd.iconfa_section(
                states, states[0, :-1], 1, 0.0, [f0], 0.2, dt=dt
            )


class TestIconfaMap:
    def test_island_and_its_surroundings(self):
        """The period-3 island chain of the standard map answers at 1/3."""
        initial = np.array([[0.5, 0.5], [0.36, 0.15]])
        result = koopman_dmd.iconfa_map(
            "standard", initial, "sin_2pi", [1 / 3], 0.01, params={"epsilon": 0.12}
        )
        magnitude = np.abs(result["coefficients"][0])
        assert result["coefficients"].shape == (1, 2)
        assert magnitude[0] > 0.4
        assert magnitude[1] < 0.001
        np.testing.assert_array_equal(result["states"], initial)
        assert result["dt"] == 1.0
        assert result["means"].shape == (2,)

    def test_matches_a_scalogram_along_the_orbit(self):
        """The coefficient at a state is the scalogram value at that sample."""
        start = np.array([0.3, 0.35])
        freqs = [0.1, 0.25, 1 / 3]
        m = 60
        traj = koopman_dmd.generate_trajectory(
            "standard", start, 400, params={"epsilon": 0.12}
        )
        signal = np.sin(2 * np.pi * traj[0])
        scalogram = koopman_dmd.wavelet_scalogram(
            signal, freqs, 0.02, half_window=m, center=False
        )
        picks = [0, 100, 250]  # columns of the scalogram
        samples = scalogram["sample_index"][picks]
        result = koopman_dmd.iconfa_map(
            "standard",
            traj[:, samples],
            "sin_2pi",
            freqs,
            0.02,
            params={"epsilon": 0.12},
            half_window=m,
            center=False,
        )
        assert result["half_window_samples"] == m
        np.testing.assert_allclose(
            result["coefficients"], scalogram["coefficients"][:, picks], atol=1e-9
        )

    def test_one_state(self):
        one = koopman_dmd.iconfa_map(
            "standard", np.array([0.5, 0.36]), "sin_2pi", [1 / 3], 0.01
        )
        assert one["coefficients"].shape == (1, 1)
        assert one["states"].shape == (2, 1)
        assert abs(one["coefficients"][0, 0]) > 0.4

    def test_maps_without_a_usable_inverse(self):
        with pytest.raises(ValueError, match="wavelet_scalogram"):
            koopman_dmd.iconfa_map(
                "logistic", np.array([0.3]), "identity", [0.2], 0.02
            )
        with pytest.raises(ValueError, match="backward"):
            koopman_dmd.iconfa_map(
                "henon", np.array([0.1, 0.1]), "identity", [0.2], 0.02
            )
        with pytest.raises(ValueError, match="unknown map"):
            koopman_dmd.iconfa_map(
                "tent", np.array([0.1, 0.1]), "identity", [0.2], 0.02
            )
        with pytest.raises(ValueError):
            koopman_dmd.iconfa_map(
                "standard", np.array([0.1, 0.1]), "cube", [0.2], 0.02
            )


class TestIconfaGrid:
    def test_is_the_map_form_on_a_grid(self):
        params = {"epsilon": 0.12}
        magnitude, phase, x, y = koopman_dmd.iconfa_grid(
            "standard", (0.0, 1.0), (0.0, 0.5), 12, "sin_2pi", 1 / 3, 0.01,
            params=params,
        )
        assert magnitude.shape == phase.shape == (12, 12)
        np.testing.assert_allclose(x, np.linspace(0.0, 1.0, 12))
        np.testing.assert_allclose(y, np.linspace(0.0, 0.5, 12))

        gx, gy = np.meshgrid(x, y, indexing="ij")
        initial = np.vstack([gx.ravel(), gy.ravel()])
        result = koopman_dmd.iconfa_map(
            "standard", initial, "sin_2pi", [1 / 3], 0.01, params=params
        )
        coefficients = result["coefficients"][0].reshape(12, 12)
        np.testing.assert_allclose(magnitude, np.abs(coefficients), atol=1e-12)
        strong = magnitude > 1e-6
        np.testing.assert_allclose(
            phase[strong], np.angle(coefficients)[strong], atol=1e-9
        )

    def test_shows_the_island_chain(self):
        magnitude, _, x, y = koopman_dmd.iconfa_grid(
            "standard", (0.0, 1.0), (0.0, 0.5), 41, "sin_2pi", 1 / 3, 0.01,
            params={"epsilon": 0.12},
        )
        i = np.argmin(np.abs(x - 0.5))
        inside = np.argmin(np.abs(y - 0.3625))
        outside = np.argmin(np.abs(y - 0.15))
        assert magnitude[i, inside] > 0.4
        assert magnitude[i, outside] < 0.001

    def test_invalid_input(self):
        with pytest.raises(ValueError):
            koopman_dmd.iconfa_grid(
                "logistic", (0.0, 1.0), (0.0, 1.0), 8, "identity", 0.2, 0.02
            )
        with pytest.raises(ValueError):
            koopman_dmd.iconfa_grid(
                "standard", (0.0, 1.0), (0.0, 1.0), 0, "sin_2pi", 0.2, 0.02
            )
