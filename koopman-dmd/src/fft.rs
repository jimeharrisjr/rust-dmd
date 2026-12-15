//! Minimal radix-2 FFT, private to the crate.
//!
//! The wavelet module needs fast correlation of a long record with a long
//! kernel, and nothing else in the crate needs a Fourier transform. A small
//! in-crate routine keeps the dependency tree (and the vendored tree shipped
//! in the R package) unchanged.
//!
//! Only power-of-two lengths are supported; callers zero-pad.

use std::f64::consts::PI;

use crate::types::C64;

/// Precomputed tables for an in-place FFT of one fixed power-of-two length.
pub(crate) struct Fft {
    n: usize,
    /// `exp(-2πi·k/n)` for `k` in `0..n/2`.
    twiddles: Vec<C64>,
}

impl Fft {
    /// Plan a transform of length `n`, which must be a power of two.
    pub(crate) fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "FFT length must be a power of two");
        let twiddles = (0..n / 2)
            .map(|k| {
                let angle = -2.0 * PI * k as f64 / n as f64;
                C64::new(angle.cos(), angle.sin())
            })
            .collect();
        Self { n, twiddles }
    }

    /// Transform length.
    pub(crate) fn len(&self) -> usize {
        self.n
    }

    /// In-place forward transform: `X[k] = Σ_j x[j]·exp(-2πi·jk/n)`.
    pub(crate) fn forward(&self, a: &mut [C64]) {
        self.transform(a, false);
    }

    /// In-place inverse transform, including the `1/n` factor.
    pub(crate) fn inverse(&self, a: &mut [C64]) {
        self.transform(a, true);
        let scale = 1.0 / self.n as f64;
        for v in a.iter_mut() {
            v.re *= scale;
            v.im *= scale;
        }
    }

    fn transform(&self, a: &mut [C64], inverse: bool) {
        let n = self.n;
        assert_eq!(a.len(), n, "buffer length must equal the planned length");

        // Bit-reversal permutation.
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                a.swap(i, j);
            }
        }

        // Iterative Cooley-Tukey butterflies.
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let w = if inverse {
                        self.twiddles[k * step].conj()
                    } else {
                        self.twiddles[k * step]
                    };
                    let u = a[start + k];
                    let v = a[start + k + half] * w;
                    a[start + k] = u + v;
                    a[start + k + half] = u - v;
                }
            }
            len <<= 1;
        }
    }

    /// Forward transform of real samples, zero-padded to the planned length.
    pub(crate) fn spectrum_of_real(&self, x: &[f64]) -> Vec<C64> {
        assert!(x.len() <= self.n, "signal longer than the planned length");
        let mut buf = vec![C64::zero(); self.n];
        for (b, &v) in buf.iter_mut().zip(x) {
            b.re = v;
        }
        self.forward(&mut buf);
        buf
    }

    /// Forward transform of a kernel reversed in time and zero-padded.
    ///
    /// Correlating a signal with `kernel` equals convolving it with the
    /// reversed kernel, which is what [`Fft::convolve`] then computes.
    pub(crate) fn spectrum_of_reversed(&self, kernel: &[C64]) -> Vec<C64> {
        assert!(
            kernel.len() <= self.n,
            "kernel longer than the planned length"
        );
        let mut buf = vec![C64::zero(); self.n];
        for (b, &v) in buf.iter_mut().zip(kernel.iter().rev()) {
            *b = v;
        }
        self.forward(&mut buf);
        buf
    }

    /// Circular convolution from two spectra; overwrites and returns `b_hat`.
    ///
    /// With a `K`-tap kernel, entries `K-1..n` of the result equal the linear
    /// convolution; entries below `K-1` are also free of wrap-around when the
    /// planned length is at least `signal length + K - 1`.
    pub(crate) fn convolve(&self, a_hat: &[C64], mut b_hat: Vec<C64>) -> Vec<C64> {
        assert_eq!(a_hat.len(), self.n);
        assert_eq!(b_hat.len(), self.n);
        for (b, &a) in b_hat.iter_mut().zip(a_hat) {
            *b = *b * a;
        }
        self.inverse(&mut b_hat);
        b_hat
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values in [-0.5, 0.5).
    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    }

    /// O(n²) reference transform.
    fn naive_dft(x: &[C64], inverse: bool) -> Vec<C64> {
        let n = x.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        (0..n)
            .map(|k| {
                let mut sum = C64::zero();
                for (j, &v) in x.iter().enumerate() {
                    let angle = sign * 2.0 * PI * (j * k % n) as f64 / n as f64;
                    sum += v * C64::new(angle.cos(), angle.sin());
                }
                if inverse {
                    sum / n as f64
                } else {
                    sum
                }
            })
            .collect()
    }

    fn max_diff(a: &[C64], b: &[C64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(&p, &q)| (p - q).norm())
            .fold(0.0, f64::max)
    }

    #[test]
    fn test_fft_matches_naive_dft() {
        let mut seed = 7;
        let mut n = 1;
        while n <= 1024 {
            let x: Vec<C64> = (0..n)
                .map(|_| C64::new(lcg(&mut seed), lcg(&mut seed)))
                .collect();
            let plan = Fft::new(n);

            let mut fwd = x.clone();
            plan.forward(&mut fwd);
            assert!(
                max_diff(&fwd, &naive_dft(&x, false)) < 1e-12,
                "forward mismatch at n={n}"
            );

            let mut inv = x.clone();
            plan.inverse(&mut inv);
            assert!(
                max_diff(&inv, &naive_dft(&x, true)) < 1e-12,
                "inverse mismatch at n={n}"
            );
            n *= 2;
        }
    }

    #[test]
    fn test_fft_round_trip() {
        let mut seed = 11;
        let n = 4096;
        let x: Vec<C64> = (0..n)
            .map(|_| C64::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();
        let plan = Fft::new(n);
        let mut y = x.clone();
        plan.forward(&mut y);
        plan.inverse(&mut y);
        assert!(max_diff(&x, &y) < 1e-13);
    }

    #[test]
    fn test_convolve_matches_direct_correlation() {
        let mut seed = 3;
        let n: usize = 300;
        let taps: usize = 41;
        let half = taps / 2;
        let x: Vec<f64> = (0..n).map(|_| lcg(&mut seed)).collect();
        let kernel: Vec<C64> = (0..taps)
            .map(|_| C64::new(lcg(&mut seed), lcg(&mut seed)))
            .collect();

        let plan = Fft::new((n + taps - 1).next_power_of_two());
        let conv = plan.convolve(
            &plan.spectrum_of_real(&x),
            plan.spectrum_of_reversed(&kernel),
        );

        // Correlation at sample k (zero outside the record) sits at index k + half.
        for k in 0..n {
            let mut want = C64::zero();
            for (j, &t) in kernel.iter().enumerate() {
                let idx = k as isize + j as isize - half as isize;
                if idx >= 0 && (idx as usize) < n {
                    want += t * C64::new(x[idx as usize], 0.0);
                }
            }
            assert!((conv[k + half] - want).norm() < 1e-13, "mismatch at k={k}");
        }
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn test_fft_rejects_non_power_of_two() {
        let _ = Fft::new(12);
    }
}
