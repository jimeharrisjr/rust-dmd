# The sampled Gabor kernel dt * psi(l * dt), written out from its formula.
gabor_taps <- function(freq, bandwidth, dt, m) {
  eta <- 2 * pi * bandwidth
  tau <- (-m:m) * dt
  envelope <- eta / sqrt(2 * pi) * exp(-0.5 * (eta * tau)^2)
  dt * envelope * exp(-2i * pi * freq * tau)
}

# Two observables that share a 3-cycle tone; the first also has a 7-cycle tone.
two_tone <- function(n = 4000, dt = 0.01) {
  t <- (seq_len(n) - 1) * dt
  rbind(1.5 * cos(2 * pi * 3 * t + 0.4) + 0.8 * cos(2 * pi * 7 * t),
        0.5 * sin(2 * pi * 3 * t))
}

# With a 2-time-unit half-window the part of the `two_tone` record that has a
# complete window spans 36 time units: whole cycles of both tones. Time
# averages of products of different tones are then zero, as they are for a
# long record, and the modes can be compared with their exact values.
whole_cycles <- 2

test_that("wavelet_kernel matches the formula", {
  taps <- wavelet_kernel(3, 0.5, dt = 0.01, half_window = 1.2)
  expect_true(is.complex(taps))
  expect_length(taps, 241)
  expect_equal(taps, gabor_taps(3, 0.5, 0.01, 120), tolerance = 1e-14)

  for (kernel in c("gabor", "laplace", "shannon", "bspline")) {
    taps <- wavelet_kernel(3, 0.5, kernel = kernel, dt = 0.01, unit_gain = TRUE)
    m <- (length(taps) - 1) / 2
    gain <- sum(taps * exp(2i * pi * 3 * (-m:m) * 0.01))
    expect_lt(Mod(gain - 1), 1e-12)
  }
  expect_error(wavelet_kernel(3, 0.5, kernel = "morlet"), "Unknown kernel")
})

test_that("wavelet_filter matches a direct sum", {
  set.seed(7)
  dt <- 0.05
  y <- matrix(rnorm(3 * 600), nrow = 3)
  centred <- y - rowMeans(y)
  for (method in c("direct", "fft")) {
    w <- wavelet_filter(y, 2, 0.4, dt = dt, half_window = 2, method = method)
    m <- w$half_window_samples
    expect_equal(m, 40L)
    expect_equal(w$method, method)
    taps <- gabor_taps(2, 0.4, dt, m)
    expected <- sapply((m + 1):(600 - m), function(n) {
      centred[, (n - m):(n + m)] %*% taps
    })
    expect_equal(dim(w$coefficients), c(3L, 600L - 2L * m))
    expect_equal(w$coefficients, expected, tolerance = 1e-11)
    expect_equal(w$sample_index, (m + 1):(600 - m))
    expect_equal(w$means, rowMeans(y))
  }
})

test_that("a cosine gives a phasor of half its amplitude", {
  y <- two_tone()
  w <- wavelet_filter(y, 3, 0.5, dt = 0.01)
  expect_equal(w$times, (w$sample_index - 1) * 0.01)
  expected <- 0.75 * exp(1i * (2 * pi * 3 * w$times + 0.4))
  expect_lt(max(Mod(w$coefficients[1, ] - expected)), 1e-6)
  expected <- 0.25 * exp(1i * (2 * pi * 3 * w$times - pi / 2))
  expect_lt(max(Mod(w$coefficients[2, ] - expected)), 1e-6)

  # A vector is one observable
  one <- wavelet_filter(y[1, ], 3, 0.5, dt = 0.01)
  expect_equal(dim(one$coefficients), c(1L, ncol(w$coefficients)))
  expect_identical(one$coefficients[1, ], w$coefficients[1, ])
})

test_that("wavelet_filter boundary, stride and kernels", {
  y <- two_tone(n = 1000)
  valid <- wavelet_filter(y, 3, 0.5, dt = 0.01)
  m <- valid$half_window_samples
  expect_equal(valid$valid_columns, c(1L, 1000L - 2L * m))

  padded <- wavelet_filter(y, 3, 0.5, dt = 0.01, boundary = "zero_pad")
  expect_equal(dim(padded$coefficients), c(2L, 1000L))
  expect_equal(padded$valid_columns, c(m + 1L, 1000L - m))
  inside <- padded$valid_columns[1]:padded$valid_columns[2]
  expect_equal(padded$coefficients[, inside], valid$coefficients,
               tolerance = 1e-11)

  thinned <- wavelet_filter(y, 3, 0.5, dt = 0.01, stride = 7)
  keep <- seq(1, ncol(valid$coefficients), by = 7)
  expect_equal(thinned$coefficients, valid$coefficients[, keep],
               tolerance = 1e-11)
  expect_equal(thinned$sample_index, valid$sample_index[keep])

  long <- two_tone()
  for (kernel in c("gabor", "laplace", "shannon", "bspline")) {
    w <- wavelet_filter(long, 3, 0.5, kernel = kernel, dt = 0.01,
                        half_window = 8)
    expect_equal(w$kernel, kernel)
    expect_gt(w$effective_width, 0)
    expect_lt(abs(mean(Mod(w$coefficients[1, ])) - 0.75), 0.02)
  }
})

test_that("wavelet_filter rejects bad input", {
  y <- two_tone(n = 1000)
  expect_error(wavelet_filter(y, 3, 0.5, dt = 0.01, boundary = "reflect"),
               "Unknown boundary")
  expect_error(wavelet_filter(y, 3, 0.5, dt = 0.01, method = "slow"),
               "Unknown method")
  expect_error(wavelet_filter(y, 49.5, 0.5, dt = 0.01), "Nyquist")
  expect_error(wavelet_filter(y[, 1:50], 3, 0.5, dt = 0.01))
  expect_error(wavelet_filter(y, 3, 0.5, dt = 0.01, stride = -1), "stride")
  expect_error(wavelet_filter("a", 3, 0.5), "numeric")
})

test_that("wavelet_scalogram rows are single-frequency filters", {
  y <- two_tone()
  freqs <- c(1, 3, 7)
  s <- wavelet_scalogram(y[1, ], freqs, 0.5, dt = 0.01)
  expect_true(is.complex(s$coefficients))
  expect_equal(dim(s$coefficients), c(3L, length(s$times)))
  expect_equal(s$freqs, freqs)
  for (k in seq_along(freqs)) {
    w <- wavelet_filter(y[1, ], freqs[k], 0.5, dt = 0.01)
    expect_equal(s$coefficients[k, ], w$coefficients[1, ], tolerance = 1e-11)
  }
  expect_equal(s$mean, mean(y[1, ]))
  expect_error(wavelet_scalogram(y, freqs, 0.5, dt = 0.01), "vector")
})

test_that("wavelet_scalogram finds when a tone is present", {
  dt <- 0.01
  t <- (0:5999) * dt
  signal <- ifelse(t > 20 & t < 40, cos(2 * pi * 5 * t), 0) +
    0.3 * cos(2 * pi * 2 * t)
  s <- wavelet_scalogram(signal, c(2, 5), 0.5, dt = dt)
  steady <- Mod(s$coefficients[1, ])
  fleeting <- Mod(s$coefficients[2, ])
  inside <- s$times > 23 & s$times < 37
  outside <- s$times < 17 | s$times > 43
  # Away from the two instants at which the tone is switched, which put
  # energy at every frequency:
  expect_equal(steady[inside | outside], rep(0.15, sum(inside | outside)),
               tolerance = 1e-6)
  expect_equal(fleeting[inside], rep(0.5, sum(inside)), tolerance = 1e-6)
  expect_lt(max(fleeting[outside]), 1e-6)
})

test_that("wavelet_reconstruct bands sum to the data", {
  k <- 0:1499
  y <- rbind(0.3 + sin(0.001 * k * k), cos(0.0007 * k * k) - 1)
  for (kernel in c("bspline", "shannon")) {
    all_bands <- wavelet_reconstruct(y, 9, kernel = kernel)
    expect_equal(all_bands$kernel, kernel)
    expect_equal(all_bands$bands, 1:9)
    expect_equal(all_bands$freqs, seq(0, 0.5, length.out = 9))
    expect_equal(all_bands$data, y[, all_bands$sample_index],
                 tolerance = 1e-10)
  }

  everything <- wavelet_reconstruct(y, 9)
  low <- wavelet_reconstruct(y, 9, bands = 1:3)
  high <- wavelet_reconstruct(y, 9, bands = 4:9)
  expect_equal(low$bands, 1:3)
  expect_equal(low$data + high$data, everything$data, tolerance = 1e-10)
  expect_gt(max(abs(low$data - high$data)), 0.1)

  # A vector is one observable
  one <- wavelet_reconstruct(y[1, ], 5)
  expect_equal(dim(one$data), c(1L, length(one$sample_index)))
  expect_equal(one$data[1, ], y[1, one$sample_index], tolerance = 1e-10)

  expect_error(wavelet_reconstruct(y, 9, kernel = "gabor"), "sum to one")
  expect_error(wavelet_reconstruct(y, 1))
  expect_error(wavelet_reconstruct(y, 9, bands = 10), "between 1 and 9")
  expect_error(wavelet_reconstruct(y, 9, bands = 0), "between 1 and 9")
  expect_error(wavelet_reconstruct(y, 9, bands = c(2, 2)), "distinct")
  expect_error(wavelet_reconstruct(y, 9, bands = integer(0)))
})

test_that("kwm finds the modes of two tones", {
  y <- two_tone()
  k <- kwm(y, c(3, 7), 0.5, dt = 0.01, half_window = whole_cycles,
           reference = 1)
  expect_s3_class(k, "kwm")
  expect_equal(k$n_bands, 2L)
  expect_equal(k$n_obs, 2L)
  expect_true(is.complex(k$modes))
  expect_equal(dim(k$modes), c(2L, 2L))
  expect_null(k$dual_modes)
  expect_equal(dim(k$pseudo_eigenfunctions), c(2L, k$n_out))
  expect_equal(k$freqs, c(3, 7))
  expect_equal(k$kernel, "gabor")

  # Band 1: the second observable has a third of the amplitude and lags the
  # first by a quarter cycle plus its phase offset.
  ratio <- k$modes[2, 1] / k$modes[1, 1]
  expect_lt(Mod(ratio - (1 / 3) * exp(-1i * (pi / 2 + 0.4))), 1e-6)
  expect_lt(abs(Mod(k$modes[1, 1]) - 0.75), 1e-6)
  # With row 1 as reference its own coefficient is real and positive.
  expect_lt(abs(Im(k$modes[1, 1])), 1e-12)
  expect_gt(Re(k$modes[1, 1]), 0)
  # Band 2: only the first observable takes part.
  expect_lt(abs(Mod(k$modes[1, 2]) - 0.4), 1e-6)
  expect_lt(Mod(k$modes[2, 2]), 1e-6)

  expect_equal(k$rank_one_fraction, c(1, 1), tolerance = 1e-9)
  expect_lt(abs(sum(k$band_energy) - 1), 1e-3)
  expect_gt(k$band_energy[1], k$band_energy[2])
  expect_equal(rowMeans(Mod(k$pseudo_eigenfunctions)^2), c(1, 1),
               tolerance = 1e-12)
  expect_true(all(k$evolution_error < 1e-6))
  expect_equal(k$times, (k$sample_index - 1) * 0.01)
  expect_equal(k$half_window_samples, 200L)
  expect_equal(k$sample_index[1], 201L)
  expect_output(print(k), "KWM\\(n_bands=2")
})

test_that("kwm_reconstruct rebuilds the data", {
  y <- two_tone()
  k <- kwm(y, c(3, 7), 0.5, dt = 0.01, half_window = whole_cycles)
  centred <- (y - k$means)[, k$sample_index]
  expect_equal(kwm_reconstruct(k), centred, tolerance = 1e-6)

  slow <- kwm_reconstruct(k, bands = 1)
  fast <- kwm_reconstruct(k, bands = 2)
  expect_equal(slow + fast, kwm_reconstruct(k), tolerance = 1e-12)
  expect_equal(fast[1, ], 0.8 * cos(2 * pi * 7 * k$times), tolerance = 1e-6)

  expect_error(kwm_reconstruct(k, bands = 3), "between 1 and 2")
  expect_error(kwm_reconstruct(list()), "kwm object")
})

test_that("a band at zero frequency is counted once", {
  dt <- 0.01
  t <- (0:3999) * dt
  # A slow drift well inside a band centred at zero, and a 5-cycle tone
  y <- rbind(0.6 * cos(2 * pi * 0.05 * t) + cos(2 * pi * 5 * t),
             -0.3 * cos(2 * pi * 0.05 * t) + 0.5 * sin(2 * pi * 5 * t))
  k <- kwm(y, c(0, 5), 0.5, dt = dt, half_window = 2, center = FALSE,
           dual = TRUE)
  recon <- kwm_reconstruct(k)
  expect_lt(max(abs(recon - y[, k$sample_index])), 0.02)
  drift <- kwm_reconstruct(k, bands = 1)
  expect_lt(max(abs(drift[1, ] - 0.6 * cos(2 * pi * 0.05 * k$times))), 0.02)
})

test_that("kwm reference choices", {
  y <- two_tone()
  dominant <- kwm(y, 3, 0.5, dt = 0.01, half_window = whole_cycles)
  first <- kwm(y, 3, 0.5, dt = 0.01, half_window = whole_cycles, reference = 1)
  weighted <- kwm(y, 3, 0.5, dt = 0.01, half_window = whole_cycles,
                  reference = c(1, 0))
  expect_equal(first$modes, weighted$modes, tolerance = 1e-12)
  # The reference fixes the phase of the mode, not its size.
  expect_equal(Mod(first$modes), Mod(dominant$modes), tolerance = 1e-6)

  expect_error(kwm(y, 3, 0.5, dt = 0.01, reference = "largest"), "reference")
  expect_error(kwm(y, 3, 0.5, dt = 0.01, reference = 3), "between 1 and 2")
  expect_error(kwm(y, 3, 0.5, dt = 0.01, reference = c(1, 0, 0)), "reference")
  expect_error(kwm(y[1, ], 3, 0.5, dt = 0.01), "matrix")
  expect_error(kwm(y, numeric(0), 0.5, dt = 0.01))
  expect_error(kwm(y, -3, 0.5, dt = 0.01))
})

test_that("kwm dual modes fit overlapping bands", {
  set.seed(3)
  n <- 6000
  dt <- 0.05
  t <- (0:(n - 1)) * dt
  y <- rbind(cos(2 * pi * 1.0 * t) + 0.3 * rnorm(n),
             sin(2 * pi * 1.2 * t) + 0.3 * rnorm(n))
  freqs <- c(0.8, 1.0, 1.2, 1.4)
  plain <- kwm(y, freqs, 0.2, dt = dt)
  dual <- kwm(y, freqs, 0.2, dt = dt, dual = TRUE)
  expect_null(plain$dual_modes)
  expect_equal(dim(dual$dual_modes), c(2L, 4L))
  expect_equal(dual$modes, plain$modes, tolerance = 1e-12)

  centred <- (y - dual$means)[, dual$sample_index]
  plain_error <- sqrt(sum((kwm_reconstruct(plain) - centred)^2))
  dual_error <- sqrt(sum((kwm_reconstruct(dual) - centred)^2))
  expect_lt(dual_error, plain_error)

  # A stride thins the output, not the averages
  thin <- kwm(y, freqs, 0.2, dt = dt, stride = 8)
  keep <- seq(1, plain$n_out, by = 8)
  expect_equal(thin$modes, plain$modes, tolerance = 1e-12)
  expect_equal(thin$sample_index, plain$sample_index[keep])
  expect_equal(kwm_reconstruct(thin), kwm_reconstruct(plain)[, keep],
               tolerance = 1e-12)
})

test_that("Lorenz flow matches Runge-Kutta", {
  field <- function(s) {
    c(10 * (s[2] - s[1]), s[1] * (28 - s[3]) - s[2], s[1] * s[2] - 8 / 3 * s[3])
  }
  rk4 <- function(s, h) {
    k1 <- field(s)
    k2 <- field(s + 0.5 * h * k1)
    k3 <- field(s + 0.5 * h * k2)
    k4 <- field(s + h * k3)
    s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
  }
  start <- c(1, 2, 20)
  traj <- generate_trajectory("lorenz", start, 20)
  expect_equal(dim(traj), c(3L, 21L))
  expect_equal(traj[, 1], start)
  state <- start
  for (sample in 2:21) {
    for (i in 1:10) state <- rk4(state, 0.001)
    expect_equal(traj[, sample], state, tolerance = 1e-11)
  }

  # Parameters, given as doubles or as integers
  coarse <- generate_trajectory("lorenz", start, 5, dt = 0.02, substeps = 1L)
  state <- start
  for (sample in 2:6) {
    state <- rk4(state, 0.02)
    expect_equal(coarse[, sample], state, tolerance = 1e-11)
  }
  expect_equal(lorenz_flow(start, dt = 0.02, substeps = 1), coarse[, 2])
  expect_equal(lorenz_flow(start), traj[, 2])

  # Below the first bifurcation every orbit decays to the origin
  quiet <- generate_trajectory("lorenz", start, 3000, rho = 0.5)
  expect_lt(max(abs(quiet[, 3001])), 1e-6)

  expect_error(generate_trajectory("lorenz", c(1, 1), 5), "dimension")
  expect_error(generate_trajectory("lorenz", c(1, 1, 1), 5, substeps = 0),
               "substeps")
  expect_error(generate_trajectory("lorenz", c(1, 1, 1), -1), "n_iter")
})

test_that("iconfa_section on a rotation", {
  dt <- 0.01
  f0 <- 0.7
  phase <- 0.9
  t <- (0:5999) * dt
  states <- rbind(cos(2 * pi * f0 * t), sin(2 * pi * f0 * t))
  signal <- 1.4 * cos(2 * pi * f0 * t + phase)
  res <- iconfa_section(states, signal, coordinate = 2, level = 0,
                        freqs = c(f0, 2 * f0), bandwidth = 0.1,
                        direction = "increasing", dt = dt)
  # sin crosses zero going up once per period
  periods <- res$times * f0
  expect_equal(periods, round(periods), tolerance = 1e-6)
  expect_length(res$times, 29)
  expect_equal(dim(res$coefficients), c(2L, 29L))
  expect_equal(dim(res$states), c(2L, 29L))
  expect_equal(res$states[1, ], rep(1, 29), tolerance = 1e-6)
  expect_identical(res$states[2, ], rep(0, 29))
  # At the crossing the carrier phase is a whole number of turns
  expect_lt(max(Mod(res$coefficients[1, ] - 0.7 * exp(1i * phase))), 1e-6)
  expect_lt(max(Mod(res$coefficients[2, ])), 1e-6)
  expect_equal(res$mean, mean(signal))

  counts <- sapply(c("increasing", "decreasing", "either"), function(d) {
    length(iconfa_section(states, signal, 2, 0, f0, 0.1, direction = d,
                          dt = dt)$times)
  })
  expect_equal(counts[["either"]],
               counts[["increasing"]] + counts[["decreasing"]])
  default <- iconfa_section(states, signal, 2, 0, f0, 0.1, dt = dt)
  expect_length(default$times, counts[["either"]])

  expect_error(iconfa_section(states, signal, 2, 0, f0, 0.1, direction = "up",
                              dt = dt), "Unknown direction")
  expect_error(iconfa_section(states, signal, 2, 5, f0, 0.1, dt = dt))
  expect_error(iconfa_section(states, signal, 3, 0, f0, 0.1, dt = dt),
               "between 1 and 2")
  expect_error(iconfa_section(states, signal[-1], 2, 0, f0, 0.1, dt = dt))
})

test_that("iconfa_section on the Lorenz attractor", {
  dt <- 0.02
  traj <- generate_trajectory("lorenz", c(1, 1, 1), 20000, dt = dt)
  traj <- traj[, -(1:1000)]
  res <- iconfa_section(traj, traj[3, ], coordinate = 3, level = 27,
                        freqs = c(0.64, 1.3, 2), bandwidth = 0.05,
                        direction = "decreasing", dt = dt)
  n_points <- length(res$times)
  expect_gt(n_points, 100)
  expect_equal(dim(res$coefficients), c(3L, n_points))
  expect_equal(dim(res$states), c(3L, n_points))
  expect_identical(res$states[3, ], rep(27, n_points))
  expect_true(all(diff(res$times) > 0))
  # Each crossing lies between two samples on either side of the plane
  before <- floor(res$times / dt) + 1
  expect_true(all(traj[3, before] >= 27))
  expect_true(all(traj[3, before + 1] < 27))
  # z goes round once per loop about either lobe, near 1.3 cycles per time
  # unit: twice the frequency of a left-right pair of loops.
  strength <- rowMeans(Mod(res$coefficients))
  expect_gt(strength[2], 3 * strength[1])
  expect_gt(strength[2], 3 * strength[3])
})

test_that("iconfa_map separates an island from its surroundings", {
  # The period-3 island chain of the standard map answers at 1/3
  initial <- cbind(c(0.5, 0.36), c(0.5, 0.15))
  res <- iconfa_map("standard", initial, "sin_2pi", 1 / 3, 0.01,
                    epsilon = 0.12)
  expect_equal(dim(res$coefficients), c(1L, 2L))
  expect_gt(Mod(res$coefficients[1, 1]), 0.4)
  expect_lt(Mod(res$coefficients[1, 2]), 0.001)
  expect_equal(res$states, initial)
  expect_equal(res$dt, 1)
  expect_length(res$means, 2)

  # A vector is one initial condition
  one <- iconfa_map("standard", c(0.5, 0.36), "sin_2pi", 1 / 3, 0.01,
                    epsilon = 0.12)
  expect_equal(dim(one$states), c(2L, 1L))
  expect_equal(one$coefficients[1, 1], res$coefficients[1, 1])
})

test_that("iconfa_map matches a scalogram along the orbit", {
  freqs <- c(0.1, 0.25, 1 / 3)
  m <- 60
  traj <- generate_trajectory("standard", c(0.3, 0.35), 400, epsilon = 0.12)
  signal <- sin(2 * pi * traj[1, ])
  s <- wavelet_scalogram(signal, freqs, 0.02, half_window = m, center = FALSE)
  picks <- c(1, 101, 251)
  res <- iconfa_map("standard", traj[, s$sample_index[picks]], "sin_2pi",
                    freqs, 0.02, half_window = m, center = FALSE,
                    epsilon = 0.12)
  expect_equal(res$half_window_samples, m)
  expect_equal(res$coefficients, s$coefficients[, picks], tolerance = 1e-9)
})

test_that("iconfa_map needs an inverse that can be followed", {
  expect_error(iconfa_map("logistic", 0.3, "identity", 0.2, 0.02),
               "wavelet_scalogram")
  expect_error(iconfa_map("henon", c(0.1, 0.1), "identity", 0.2, 0.02),
               "backward")
  expect_error(iconfa_map("tent", c(0.1, 0.1), "identity", 0.2, 0.02),
               "Unknown map")
  expect_error(iconfa_map("standard", c(0.1, 0.1), "cube", 0.2, 0.02),
               "Unknown observable")
})

test_that("iconfa_grid is the map form on a grid", {
  grid <- iconfa_grid("standard", c(0, 1), c(0, 0.5), resolution = 12,
                      observable = "sin_2pi", freq = 1 / 3, bandwidth = 0.01,
                      epsilon = 0.12)
  expect_equal(dim(grid$magnitude), c(12L, 12L))
  expect_equal(dim(grid$phase), c(12L, 12L))
  expect_equal(grid$x_coords, seq(0, 1, length.out = 12))
  expect_equal(grid$y_coords, seq(0, 0.5, length.out = 12))

  # Entry [i, j] belongs to (x_coords[i], y_coords[j])
  initial <- rbind(rep(grid$x_coords, times = 12),
                   rep(grid$y_coords, each = 12))
  res <- iconfa_map("standard", initial, "sin_2pi", 1 / 3, 0.01,
                    epsilon = 0.12)
  coefficients <- matrix(res$coefficients[1, ], nrow = 12)
  expect_equal(grid$magnitude, Mod(coefficients), tolerance = 1e-12)
  strong <- grid$magnitude > 1e-6
  expect_equal(grid$phase[strong], Arg(coefficients)[strong], tolerance = 1e-9)

  fine <- iconfa_grid("standard", c(0, 1), c(0, 0.5), resolution = 41,
                      observable = "sin_2pi", freq = 1 / 3, bandwidth = 0.01,
                      epsilon = 0.12)
  i <- which.min(abs(fine$x_coords - 0.5))
  expect_gt(fine$magnitude[i, which.min(abs(fine$y_coords - 0.3625))], 0.4)
  expect_lt(fine$magnitude[i, which.min(abs(fine$y_coords - 0.15))], 0.001)

  expect_error(iconfa_grid("logistic", c(0, 1), c(0, 1), 8, "identity", 0.2,
                           0.02))
  expect_error(iconfa_grid("standard", c(0, 1), 1, 8, "sin_2pi", 0.2, 0.02),
               "c\\(min, max\\)")
})
