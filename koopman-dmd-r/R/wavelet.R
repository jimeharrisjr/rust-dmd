# Wavelet filtering, Koopman Wavelet Modes and initial condition-frequency
# analysis. The numerics are in the Rust crate; these wrappers check and shape
# the arguments, and join the real and imaginary parts that come back into
# complex matrices.

# One observable per row. A plain vector is a single observable.
as_row_matrix <- function(y, name = "y") {
  if (!is.numeric(y)) {
    stop(sprintf("`%s` must be numeric", name), call. = FALSE)
  }
  if (!is.matrix(y)) y <- matrix(y, nrow = 1L)
  storage.mode(y) <- "double"
  y
}

complex_matrix <- function(re, im) {
  matrix(complex(real = re, imaginary = im), nrow = nrow(re), ncol = ncol(re))
}

# Input sample (counted from one) of each output column.
output_samples <- function(res) {
  res$first_index + (seq_len(res$n_out) - 1L) * res$stride
}

check_bands <- function(bands, n_bands) {
  if (is.null(bands)) return(NULL)
  if (!is.numeric(bands) || length(bands) == 0L || anyNA(bands) ||
      any(bands != round(bands)) || any(bands < 1 | bands > n_bands) ||
      anyDuplicated(bands) > 0L) {
    stop(sprintf("`bands` must be distinct band indices between 1 and %d",
                 n_bands), call. = FALSE)
  }
  as.integer(bands)
}

#' Wavelet filtering onto a frequency band
#'
#' Filters every row of `y` onto a band around one frequency. Each row of the
#' result is a Koopman pseudo-eigenfunction evaluated along the trajectory
#' (Mezic, 2026): a complex signal that rotates approximately as
#' `exp(2i * pi * freq * t)`, with a magnitude that rises and falls as the
#' selected oscillation appears and fades. It is the tool for chaotic and
#' broadband signals, on which no single frequency carries energy and a
#' harmonic time average tends to zero.
#'
#' The coefficient at sample `n` is
#' `dt * sum(psi(l * dt) * y[n + l])` over `l = -M..M`, where
#' `psi(tau) = env(tau) * exp(-2i * pi * freq * tau)` and `env` is the
#' envelope of the chosen kernel. A row `A * cos(2 * pi * freq * t + p)` gives
#' `(A / 2) * exp(1i * (2 * pi * freq * t + p))`.
#'
#' `bandwidth` is the standard deviation of the Gaussian filter for
#' `"gabor"`, the half-width at half-maximum for `"laplace"` and `"bspline"`,
#' and the half-width of the pass band for `"shannon"`. The filter must stay
#' clear of the Nyquist frequency `1 / (2 * dt)`.
#'
#' @param y Numeric matrix with one row per observable and one column per
#'   time step, uniformly sampled; a vector is one observable.
#' @param freq Centre frequency, in cycles per time unit.
#' @param bandwidth Filter width, in cycles per time unit (see Details).
#' @param kernel Shape of the filter: `"gabor"` (Gaussian, the default),
#'   `"laplace"`, `"shannon"` or `"bspline"`.
#' @param dt Time between samples.
#' @param half_window Half-length of the kernel in time units, or `NULL` to
#'   choose it from the kernel and bandwidth.
#' @param center Logical; subtract each row's mean before filtering.
#' @param boundary `"valid"` (default) returns only samples whose whole kernel
#'   window lies inside the record, so the output is shorter than the input
#'   by `2 * half_window_samples`. `"zero_pad"` returns every sample and
#'   treats the missing ones as zero.
#' @param method `"auto"` (default), `"direct"` or `"fft"`. Both give the
#'   same values; `"auto"` picks the faster.
#' @param stride Keep every `stride`-th output sample.
#' @param unit_gain Logical; rescale the sampled kernel to exactly unit gain
#'   at its centre frequency.
#' @return A list with
#'   \item{coefficients}{complex matrix, one row per observable and one
#'     column per output sample}
#'   \item{sample_index}{column of `y` that each output column belongs to}
#'   \item{times}{time of each output column, from zero at the first sample}
#'   \item{freq, bandwidth, kernel, dt}{the settings used}
#'   \item{half_window_samples}{kernel half-length `M` in samples}
#'   \item{valid_columns}{first and last output column with a complete
#'     kernel window}
#'   \item{effective_width}{nominal effective spectral width; the
#'     coefficients evolve as a pure oscillation over a time `t` to within a
#'     relative error of about `2 * pi * effective_width * t`}
#'   \item{means}{row means that were removed}
#'   \item{method}{the method that was used}
#' @references Mezic, I. (2026). Fleeting coherence in chaotic dynamics.
#'   \doi{10.48550/arXiv.2612.16325}
#' @seealso [wavelet_scalogram()] for many frequencies, [kwm()] for the
#'   pattern across observables.
#'
#' @examples
#' # A 5 Hz tone that is present only for the middle third of the record
#' dt <- 0.01
#' t <- (0:2999) * dt
#' signal <- ifelse(t > 10 & t < 20, cos(2 * pi * 5 * t), 0)
#'
#' w <- wavelet_filter(signal, freq = 5, bandwidth = 0.5, dt = dt)
#' dim(w$coefficients)
#'
#' # |coefficient| is half the amplitude while the tone is there, zero otherwise
#' round(Mod(w$coefficients[1, which.min(abs(w$times - 15))]), 3)
#' round(Mod(w$coefficients[1, which.min(abs(w$times - 5))]), 3)
#' @export
wavelet_filter <- function(y, freq, bandwidth, kernel = "gabor", dt = 1,
                           half_window = NULL, center = TRUE,
                           boundary = "valid", method = "auto", stride = 1L,
                           unit_gain = FALSE) {
  y <- as_row_matrix(y)
  res <- rust_wavelet_filter(y, freq, bandwidth, kernel, dt, half_window,
                             center, boundary, method, as.integer(stride),
                             unit_gain)
  index <- output_samples(res)
  list(
    coefficients = complex_matrix(res$re, res$im),
    sample_index = index,
    times = (index - 1) * res$dt,
    freq = res$freq,
    bandwidth = res$bandwidth,
    kernel = res$kernel,
    dt = res$dt,
    half_window_samples = res$half_window_samples,
    valid_columns = res$valid_columns,
    effective_width = res$effective_width,
    means = res$means,
    method = res$method
  )
}

#' Wavelet scalogram of one signal
#'
#' Filters one signal onto bands around each of several frequencies, all with
#' the same bandwidth: a time-frequency picture of where each frequency is
#' expressed. Row `k` of the result is what [wavelet_filter()] gives for
#' `freqs[k]`.
#'
#' @param signal Numeric vector, uniformly sampled.
#' @param freqs Numeric vector of centre frequencies, in cycles per time unit.
#' @inheritParams wavelet_filter
#' @return A list with
#'   \item{coefficients}{complex matrix, one row per frequency and one column
#'     per output sample}
#'   \item{freqs}{the centre frequencies}
#'   \item{sample_index, times}{sample of `signal` and time of each output
#'     column}
#'   \item{bandwidth, kernel, dt, half_window_samples, valid_columns,
#'     effective_width, method}{as for [wavelet_filter()]}
#'   \item{mean}{mean of the signal that was removed}
#' @references Mezic, I. (2026). Fleeting coherence in chaotic dynamics.
#'   \doi{10.48550/arXiv.2612.16325}
#'
#' @examples
#' # A tone whose frequency steps from 3 Hz to 6 Hz halfway through
#' dt <- 0.01
#' t <- (0:2999) * dt
#' signal <- ifelse(t < 15, cos(2 * pi * 3 * t), cos(2 * pi * 6 * t))
#'
#' s <- wavelet_scalogram(signal, freqs = seq(1, 8, by = 0.25),
#'                        bandwidth = 0.4, dt = dt, stride = 10)
#' image(s$times, s$freqs, t(Mod(s$coefficients)),
#'       xlab = "time", ylab = "frequency")
#' @export
wavelet_scalogram <- function(signal, freqs, bandwidth, kernel = "gabor",
                              dt = 1, half_window = NULL, center = TRUE,
                              boundary = "valid", method = "auto",
                              stride = 1L, unit_gain = FALSE) {
  if (!is.numeric(signal) || (is.matrix(signal) && min(dim(signal)) != 1L)) {
    stop("`signal` must be a numeric vector", call. = FALSE)
  }
  res <- rust_wavelet_scalogram(as.numeric(signal), as.numeric(freqs),
                                bandwidth, kernel, dt, half_window, center,
                                boundary, method, as.integer(stride),
                                unit_gain)
  index <- output_samples(res)
  list(
    coefficients = complex_matrix(res$re, res$im),
    freqs = res$freqs,
    sample_index = index,
    times = (index - 1) * res$dt,
    bandwidth = res$bandwidth,
    kernel = res$kernel,
    dt = res$dt,
    half_window_samples = res$half_window_samples,
    valid_columns = res$valid_columns,
    effective_width = res$effective_width,
    mean = res$mean,
    method = res$method
  )
}

#' Sampled wavelet kernel
#'
#' The filter taps that [wavelet_filter()] applies: `dt * psi(l * dt)` for
#' `l = -M..M`. The coefficient at sample `n` is
#' `sum(taps * y[(n - M):(n + M)])`.
#'
#' @inheritParams wavelet_filter
#' @return A complex vector of length `2 * M + 1`.
#'
#' @examples
#' taps <- wavelet_kernel(freq = 5, bandwidth = 0.5, dt = 0.01)
#' length(taps)
#' plot(Re(taps), type = "l", ylab = "real part")
#' @export
wavelet_kernel <- function(freq, bandwidth, kernel = "gabor", dt = 1,
                           half_window = NULL, unit_gain = FALSE) {
  res <- rust_wavelet_kernel(freq, bandwidth, kernel, dt, half_window,
                             unit_gain)
  complex(real = res$re, imaginary = res$im)
}

#' Split data into frequency bands and sum some of them
#'
#' Filters the data with `n_bands` bands whose centres are evenly spaced from
#' zero to the Nyquist frequency `1 / (2 * dt)`, both included, and returns
#' the sum of the chosen bands. All bands together return the data exactly,
#' whatever the kernel length; a subset returns the part of the data in those
#' bands. Band 1 is centred at zero frequency and carries the mean.
#'
#' Only `"bspline"` and `"shannon"` filters sum to one across the frequency
#' axis, so only they can be used here.
#'
#' @inheritParams wavelet_filter
#' @param n_bands Number of bands, at least 2.
#' @param bands Integer vector of the bands to sum, counted from 1, or `NULL`
#'   for all of them.
#' @param kernel `"bspline"` (default) or `"shannon"`.
#' @param center Logical; remove each row's mean before filtering. It is added
#'   back when band 1 is among those chosen.
#' @return A list with
#'   \item{data}{numeric matrix, one row per observable and one column per
#'     output sample}
#'   \item{bands}{the bands that were summed}
#'   \item{freqs}{centre frequency of every band}
#'   \item{bandwidth}{half-width at half-maximum of each band}
#'   \item{sample_index, times}{column of `y` and time of each output column}
#'   \item{kernel, dt, half_window_samples, valid_columns}{as for
#'     [wavelet_filter()]}
#'
#' @examples
#' # A slow and a fast oscillation on an offset
#' t <- 0:1499
#' y <- 0.3 + sin(2 * pi * 0.02 * t) + 0.5 * sin(2 * pi * 0.31 * t)
#'
#' # All nine bands together give the data back
#' all_bands <- wavelet_reconstruct(y, n_bands = 9)
#' max(abs(all_bands$data[1, ] - y[all_bands$sample_index]))
#'
#' # The first two hold the offset and the slow oscillation
#' slow <- wavelet_reconstruct(y, n_bands = 9, bands = 1:2)
#' plot(slow$times, slow$data[1, ], type = "l", xlab = "time", ylab = "")
#' @export
wavelet_reconstruct <- function(y, n_bands, bands = NULL, kernel = "bspline",
                                dt = 1, half_window = NULL, center = TRUE,
                                boundary = "valid", method = "auto",
                                stride = 1L) {
  y <- as_row_matrix(y)
  bands <- check_bands(bands, n_bands)
  res <- rust_wavelet_reconstruct(y, as.integer(n_bands), bands, kernel, dt,
                                  half_window, center, boundary, method,
                                  as.integer(stride))
  index <- output_samples(res)
  list(
    data = res$data,
    bands = res$bands,
    freqs = res$freqs,
    bandwidth = res$bandwidth,
    sample_index = index,
    times = (index - 1) * res$dt,
    kernel = res$kernel,
    dt = res$dt,
    half_window_samples = res$half_window_samples,
    valid_columns = res$valid_columns
  )
}

#' Koopman Wavelet Modes
#'
#' For several observables at once (sensors, grid points of a field), finds
#' the spatial pattern that goes with each frequency band. A mode holds one
#' complex coefficient per observable, its amplitude and phase relative to the
#' others, and multiplies a single scalar pseudo-eigenfunction that carries
#' the band's amplitude and phase in time. It is the counterpart, for chaotic
#' and broadband data, of a Koopman mode (Mezic, 2026).
#'
#' The pseudo-eigenfunction of a band is the reference observable filtered
#' onto the band (see [wavelet_filter()]) and scaled to unit mean square. The
#' mode coefficient of an observable is the time average of that observable
#' times the conjugate of the pseudo-eigenfunction.
#'
#' A mode means something only if its band holds something. `band_energy`
#' near zero, or an `evolution_error` of order one, marks a band whose
#' pseudo-eigenfunction is leakage from other frequencies.
#' `rank_one_fraction` well below one means the band holds more than one
#' spatial pattern, of which the mode is the largest.
#'
#' Time averages over a finite record are not exactly orthogonal between
#' bands: expect cross-talk of order
#' `1 / (record length * frequency separation)` in `modes`. Bands that
#' overlap share content as well. `dual = TRUE` removes both, by solving for
#' the coefficients whose sum over all bands is the least-squares fit of the
#' data.
#'
#' @inheritParams wavelet_filter
#' @param y Numeric matrix with one row per observable and one column per
#'   time step, uniformly sampled.
#' @param freqs Numeric vector with the centre frequency of each band, in
#'   cycles per time unit, zero or positive.
#' @param stride Keep every `stride`-th sample of the pseudo-eigenfunctions
#'   and of reconstructions. Time averages always use every sample.
#' @param reference The scalar observable that defines each
#'   pseudo-eigenfunction: `"dominant"` (default) for the combination of rows
#'   that carries most of the band's energy, a single row number, or a numeric
#'   vector with one weight per row.
#' @param dual Logical; also compute dual coefficients.
#' @return An S3 object of class `"kwm"`: a list with
#'   \item{modes}{complex matrix, one row per observable and one column per
#'     band}
#'   \item{dual_modes}{dual coefficients in the same layout, or `NULL`}
#'   \item{pseudo_eigenfunctions}{complex matrix, one row per band and one
#'     column per output sample}
#'   \item{amplitudes}{root-mean-square size of each pseudo-eigenfunction
#'     before it was scaled}
#'   \item{band_energy}{share of the data's variance in each band}
#'   \item{rank_one_fraction}{share of each band's filtered energy that its
#'     one pattern captures}
#'   \item{evolution_error}{relative error of the eigenfunction relation over
#'     one output step, for each band; `NA` for an empty band}
#'   \item{freqs, bandwidth, kernel, dt}{the settings used}
#'   \item{sample_index, times}{column of `y` and time of each output column}
#'   \item{means}{row means that were removed}
#'   \item{half_window_samples, effective_width}{as for [wavelet_filter()]}
#'   \item{n_obs, n_out, n_bands}{numbers of observables, output samples and
#'     bands}
#' @references Mezic, I. (2026). Fleeting coherence in chaotic dynamics.
#'   \doi{10.48550/arXiv.2612.16325}
#' @seealso [kwm_reconstruct()]
#'
#' @examples
#' # Three sensors see one 5 Hz oscillation, each with its own amplitude and
#' # phase. It stops two thirds of the way through the record.
#' dt <- 0.01
#' t <- (0:2999) * dt
#' amplitude <- c(1, 0.5, 2)
#' phase <- c(0, 1, -0.5)
#' y <- t(sapply(1:3, function(a) {
#'   amplitude[a] * cos(2 * pi * 5 * t + phase[a]) * (t < 20)
#' }))
#'
#' k <- kwm(y, freqs = 5, bandwidth = 0.5, dt = dt)
#' print(k)
#'
#' # The mode gives each sensor's amplitude and phase relative to the others
#' ratio <- k$modes[2, 1] / k$modes[1, 1]
#' round(c(Mod(ratio), Arg(ratio)), 2)
#'
#' # and the pseudo-eigenfunction says when the oscillation is there
#' plot(k$times, Mod(k$pseudo_eigenfunctions[1, ]), type = "l",
#'      xlab = "time", ylab = "|pseudo-eigenfunction|")
#' @export
kwm <- function(y, freqs, bandwidth, kernel = "gabor", dt = 1,
                half_window = NULL, center = TRUE, method = "auto",
                stride = 1L, unit_gain = FALSE, reference = "dominant",
                dual = FALSE) {
  if (!is.matrix(y)) {
    stop("`y` must be a matrix with one row per observable", call. = FALSE)
  }
  y <- as_row_matrix(y)

  reference_row <- NULL
  reference_weights <- NULL
  if (is.character(reference)) {
    if (!identical(reference, "dominant")) {
      stop("`reference` must be \"dominant\", a row number, or one weight per row",
           call. = FALSE)
    }
  } else if (is.numeric(reference) && length(reference) == 1L) {
    if (is.na(reference) || reference != round(reference) ||
        reference < 1 || reference > nrow(y)) {
      stop(sprintf("`reference` row must be between 1 and %d", nrow(y)),
           call. = FALSE)
    }
    reference_row <- as.integer(reference)
  } else if (is.numeric(reference) && length(reference) == nrow(y)) {
    reference_weights <- as.numeric(reference)
  } else {
    stop("`reference` must be \"dominant\", a row number, or one weight per row",
         call. = FALSE)
  }

  res <- rust_kwm(y, as.numeric(freqs), bandwidth, kernel, dt, half_window,
                  center, method, as.integer(stride), unit_gain,
                  reference_row, reference_weights, dual)

  index <- res$first_index + (seq_len(res$n_out) - 1L) * res$stride
  evolution_error <- res$evolution_error
  evolution_error[is.nan(evolution_error)] <- NA_real_
  structure(
    list(
      modes = complex_matrix(res$modes_re, res$modes_im),
      dual_modes = if (is.null(res$dual_re)) NULL else
        complex_matrix(res$dual_re, res$dual_im),
      pseudo_eigenfunctions = complex_matrix(res$pe_re, res$pe_im),
      amplitudes = res$amplitudes,
      band_energy = res$band_energy,
      rank_one_fraction = res$rank_one_fraction,
      evolution_error = evolution_error,
      freqs = res$freqs,
      bandwidth = res$bandwidth,
      kernel = res$kernel,
      dt = res$dt,
      sample_index = index,
      times = (index - 1) * res$dt,
      means = res$means,
      half_window_samples = res$half_window_samples,
      effective_width = res$effective_width,
      n_obs = res$n_obs,
      n_out = res$n_out,
      n_bands = length(res$freqs)
    ),
    class = "kwm"
  )
}

#' @export
print.kwm <- function(x, ...) {
  cat(sprintf("KWM(n_bands=%d, n_obs=%d, n_out=%d, kernel=%s, bandwidth=%g)\n",
              x$n_bands, x$n_obs, x$n_out, x$kernel, x$bandwidth))
  bands <- data.frame(
    freq = x$freqs,
    band_energy = x$band_energy,
    rank_one_fraction = x$rank_one_fraction,
    evolution_error = x$evolution_error
  )
  print(bands, digits = 4)
  invisible(x)
}

#' Reconstruct data from Koopman Wavelet Modes
#'
#' Sums, over the chosen bands, twice the real part of mode times
#' pseudo-eigenfunction (once for a band at zero frequency, which is its own
#' mirror image). The result is the part of the centred data in those bands.
#'
#' Dual coefficients are used when the object has them. They make the sum
#' over all bands the least-squares fit of the data; a subset of bands then
#' gives part of that fit, not the best fit by the subset.
#'
#' @param object A `kwm` object.
#' @param bands Integer vector of the bands to include, counted from 1, or
#'   `NULL` for all of them.
#' @return Numeric matrix with one row per observable and one column per
#'   output sample: the columns `object$sample_index` of the data. Add
#'   `object$means` to each row to compare with the data as given.
#'
#' @examples
#' # Two sensors, a slow and a fast oscillation
#' dt <- 0.01
#' t <- (0:2999) * dt
#' y <- rbind(cos(2 * pi * 2 * t) + 0.5 * cos(2 * pi * 9 * t),
#'            sin(2 * pi * 2 * t))
#' k <- kwm(y, freqs = c(2, 9), bandwidth = 0.5, dt = dt)
#'
#' # Both bands together are close to the data,
#' recon <- kwm_reconstruct(k)
#' max(abs(recon - y[, k$sample_index]))
#'
#' # and one band alone is the oscillation at that frequency
#' fast <- kwm_reconstruct(k, bands = 2)
#' max(abs(fast[1, ] - 0.5 * cos(2 * pi * 9 * k$times)))
#' @export
kwm_reconstruct <- function(object, bands = NULL) {
  if (!inherits(object, "kwm")) {
    stop("`object` must be a kwm object", call. = FALSE)
  }
  bands <- check_bands(bands, object$n_bands)
  if (is.null(bands)) bands <- seq_len(object$n_bands)
  coefficients <- if (is.null(object$dual_modes)) object$modes else
    object$dual_modes
  # A band and its negative-frequency mirror image are complex conjugates, so
  # together they give twice the real part. A band at zero is its own mirror.
  weight <- ifelse(object$freqs[bands] == 0, 1, 2)
  Re(coefficients[, bands, drop = FALSE] %*%
       (weight * object$pseudo_eigenfunctions[bands, , drop = FALSE]))
}

#' Wavelet coefficients where a trajectory crosses a plane
#'
#' Initial condition-frequency analysis on a section. The observable `signal`
#' is filtered along the trajectory at each of `freqs` (see
#' [wavelet_filter()]), and the coefficients are interpolated to the instants
#' at which the trajectory passes through the plane
#' `states[coordinate, ] == level`. The result says, for each state on the
#' section, how strongly each frequency is expressed on the trajectory through
#' it. On a chaotic attractor the strong responses mark the neighbourhoods of
#' unstable periodic orbits (Mezic, 2026).
#'
#' Crossing times, states and coefficients are found by cubic interpolation
#' between samples, so the sampling must resolve the motion: a few tens of
#' samples per oscillation. Only crossings whose whole kernel window lies
#' inside the record are returned.
#'
#' @inheritParams wavelet_filter
#' @param states Numeric matrix with one row per state coordinate and one
#'   column per time step, uniformly sampled.
#' @param signal Numeric vector: the observable along the same trajectory, one
#'   value per column of `states`.
#' @param coordinate Row of `states` that defines the plane.
#' @param level Value of that coordinate on the plane.
#' @param freqs Numeric vector of centre frequencies, in cycles per time unit.
#' @param direction Which crossings to keep: `"either"` (default), or only
#'   those at which the coordinate is `"increasing"` or `"decreasing"`. A
#'   Poincare section takes one direction.
#' @param center Logical; subtract the mean of `signal` before filtering.
#' @return A list with
#'   \item{coefficients}{complex matrix, one row per frequency and one column
#'     per crossing}
#'   \item{states}{numeric matrix with the state at each crossing, one column
#'     per crossing in order of time}
#'   \item{times}{time of each crossing, from zero at the first sample}
#'   \item{freqs, bandwidth, kernel, dt, half_window_samples,
#'     effective_width}{as for [wavelet_scalogram()]}
#'   \item{mean}{mean of the signal that was removed}
#' @references Mezic, I. (2026). Fleeting coherence in chaotic dynamics.
#'   \doi{10.48550/arXiv.2612.16325}
#'
#' @examples
#' # A Lorenz trajectory sampled every 0.02 time units
#' dt <- 0.02
#' traj <- generate_trajectory("lorenz", c(1, 1, 1), 6000, dt = dt)
#'
#' # Where it passes down through the plane z = 27, how strongly are three
#' # frequencies expressed in x?
#' sec <- iconfa_section(traj, traj[1, ], coordinate = 3, level = 27,
#'                       freqs = c(0.4, 0.64, 0.9), bandwidth = 0.1,
#'                       direction = "decreasing", dt = dt)
#' dim(sec$coefficients)
#' plot(sec$states[1, ], Mod(sec$coefficients[2, ]),
#'      xlab = "x on the section", ylab = "|coefficient| at 0.64")
#' @export
iconfa_section <- function(states, signal, coordinate, level, freqs,
                           bandwidth, direction = "either", kernel = "gabor",
                           dt = 1, half_window = NULL, center = TRUE,
                           method = "auto", unit_gain = FALSE) {
  if (!is.matrix(states)) {
    stop("`states` must be a matrix with one row per coordinate", call. = FALSE)
  }
  states <- as_row_matrix(states, "states")
  if (!is.numeric(coordinate) || length(coordinate) != 1L ||
      is.na(coordinate) || coordinate != round(coordinate) ||
      coordinate < 1 || coordinate > nrow(states)) {
    stop(sprintf("`coordinate` must be a row of `states`, between 1 and %d",
                 nrow(states)), call. = FALSE)
  }
  res <- rust_iconfa_section(states, as.numeric(signal),
                             as.integer(coordinate), level, direction,
                             as.numeric(freqs), bandwidth, kernel, dt,
                             half_window, center, method, unit_gain)
  list(
    coefficients = complex_matrix(res$re, res$im),
    states = res$states,
    times = res$times,
    freqs = res$freqs,
    bandwidth = res$bandwidth,
    kernel = res$kernel,
    dt = res$dt,
    half_window_samples = res$half_window_samples,
    effective_width = res$effective_width,
    mean = res$mean
  )
}

#' Wavelet coefficients at initial conditions of a map
#'
#' Initial condition-frequency analysis for a built-in map. From each initial
#' condition the map is iterated forward and backward by the kernel
#' half-window, and the kernel is applied to the observable along that orbit
#' with the initial condition at its centre.
#'
#' The map must have an inverse that can be followed stably, which the
#' area-preserving maps have: `"standard"`, `"froeschle"` and
#' `"extended_standard"`. A dissipative system (`"henon"`, `"lorenz"`) expands
#' backward in time and leaves its attractor after a short backward orbit; for
#' those, filter a forward trajectory with [wavelet_scalogram()] or
#' [iconfa_section()], where each state's past is already in the record.
#' `"logistic"` has no inverse.
#'
#' @inheritParams wavelet_filter
#' @param map_name Character map name; see [generate_trajectory()].
#' @param initial_conditions Numeric matrix with one initial condition per
#'   column; a vector is one initial condition.
#' @param observable Character observable name; see
#'   [harmonic_time_average()].
#' @param freqs Numeric vector of centre frequencies, in cycles per time unit.
#' @param dt Time that one step of the map advances. `NULL` (default) means
#'   1 for a discrete map, so that frequencies are in cycles per iteration,
#'   and the sampling interval for a flow.
#' @param center Logical; remove the mean of the observable over each orbit
#'   window.
#' @param ... Map parameters.
#' @return A list with
#'   \item{coefficients}{complex matrix, one row per frequency and one column
#'     per initial condition}
#'   \item{states}{the initial conditions}
#'   \item{freqs, bandwidth, kernel, dt, half_window_samples,
#'     effective_width}{as for [wavelet_scalogram()]}
#'   \item{means}{mean of the observable over each orbit window}
#' @references Mezic, I. (2026). Fleeting coherence in chaotic dynamics.
#'   \doi{10.48550/arXiv.2612.16325}
#' @seealso [iconfa_grid()]
#'
#' @examples
#' # The standard map has a chain of three islands around (0.5, 0.36). Orbits
#' # inside it turn once every three steps; orbits elsewhere do not.
#' initial <- cbind(c(0.5, 0.36), c(0.5, 0.15))
#' res <- iconfa_map("standard", initial, "sin_2pi", freqs = 1 / 3,
#'                   bandwidth = 0.01, epsilon = 0.12)
#' round(Mod(res$coefficients), 3)
#' @export
iconfa_map <- function(map_name, initial_conditions, observable, freqs,
                       bandwidth, kernel = "gabor", dt = NULL,
                       half_window = NULL, center = TRUE, unit_gain = FALSE,
                       ...) {
  params <- list(...)
  if (!is.numeric(initial_conditions)) {
    stop("`initial_conditions` must be numeric", call. = FALSE)
  }
  if (!is.matrix(initial_conditions)) {
    initial_conditions <- matrix(initial_conditions, ncol = 1L)
  }
  storage.mode(initial_conditions) <- "double"
  res <- rust_iconfa_map(map_name, initial_conditions, observable,
                         as.numeric(freqs), bandwidth, kernel, dt,
                         half_window, center, unit_gain, params)
  list(
    coefficients = complex_matrix(res$re, res$im),
    states = res$states,
    freqs = res$freqs,
    bandwidth = res$bandwidth,
    kernel = res$kernel,
    dt = res$dt,
    half_window_samples = res$half_window_samples,
    effective_width = res$effective_width,
    means = res$means
  )
}

#' Wavelet coefficients over a grid of initial conditions
#'
#' [iconfa_map()] for one frequency on a regular grid over the first two
#' coordinates of a map. It is the finite-bandwidth counterpart of
#' [mesochronic_compute()]: it responds to a band of frequencies around
#' `freq`, from an orbit only as long as the kernel, where a harmonic time
#' average needs the frequency to match and the orbit to be long. See
#' [iconfa_map()] for which maps it suits.
#'
#' For an orbit on which the observable is `A * cos(2 * pi * freq * k + p)`
#' the coefficient is `(A / 2) * exp(1i * p)`; a harmonic time average gives
#' the complex conjugate.
#'
#' @inheritParams iconfa_map
#' @param x_range,y_range Numeric vectors `c(min, max)`; the end points are
#'   on the grid.
#' @param resolution Number of grid points per dimension.
#' @param freq Centre frequency, in cycles per time unit.
#' @return A list with
#'   \item{magnitude, phase}{numeric matrices; entry `[i, j]` belongs to the
#'     initial condition `(x_coords[i], y_coords[j])`, the layout that
#'     [graphics::image()] expects}
#'   \item{x_coords, y_coords}{the grid}
#'   \item{freq, bandwidth, kernel, dt, half_window_samples,
#'     effective_width}{as for [wavelet_filter()]}
#' @references Mezic, I. (2026). Fleeting coherence in chaotic dynamics.
#'   \doi{10.48550/arXiv.2612.16325}
#'
#' @examples
#' # Where in the phase space of the standard map is there motion near one
#' # turn every three steps? Raise `resolution` for a finer picture.
#' grid <- iconfa_grid("standard", c(0, 1), c(0.2, 0.45), resolution = 24,
#'                     observable = "sin_2pi", freq = 1 / 3, bandwidth = 0.01,
#'                     epsilon = 0.12)
#' image(grid$x_coords, grid$y_coords, grid$magnitude, xlab = "x", ylab = "y")
#' @export
iconfa_grid <- function(map_name, x_range = c(0, 1), y_range = c(0, 1),
                        resolution = 100, observable = "sin_2pi", freq,
                        bandwidth, kernel = "gabor", dt = NULL,
                        half_window = NULL, center = TRUE, unit_gain = FALSE,
                        ...) {
  params <- list(...)
  rust_iconfa_grid(map_name, as.numeric(x_range), as.numeric(y_range),
                   as.integer(resolution), observable, freq, bandwidth,
                   kernel, dt, half_window, center, unit_gain, params)
}
