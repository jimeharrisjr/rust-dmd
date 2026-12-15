#' Generate a trajectory from a built-in map
#'
#' @param map_name Character: "standard", "froeschle", "extended_standard",
#'   "henon", "logistic", or "lorenz".
#' @param initial_condition Numeric vector.
#' @param n_iter Integer number of iterations. For "lorenz", the number of
#'   samples after the first, each `dt` apart.
#' @param ... Map parameters passed as named arguments. See the single-step
#'   functions, such as [standard_map()] and [lorenz_flow()], for the
#'   parameters of each map and their defaults.
#' @return Numeric matrix (n_dim x n_iter+1).
#'
#' @examples
#' # Chirikov standard map with default parameters
#' traj <- generate_trajectory("standard", c(0.1, 0.2), 100)
#' dim(traj)
#'
#' # Map parameters are passed through `...`
#' henon <- generate_trajectory("henon", c(0, 0), 100, a = 1.4, b = 0.3)
#' logistic <- generate_trajectory("logistic", 0.5, 100, r = 3.9)
#'
#' # The Lorenz system, sampled every 0.02 time units
#' lorenz <- generate_trajectory("lorenz", c(1, 1, 1), 2000, dt = 0.02)
#' plot(lorenz[1, ], lorenz[3, ], type = "l", xlab = "x", ylab = "z")
#' @export
generate_trajectory <- function(map_name, initial_condition, n_iter, ...) {
  params <- list(...)
  rust_generate_trajectory(map_name, as.numeric(initial_condition),
                           as.integer(n_iter), params)
}

#' Standard map (Chirikov)
#' @param state Numeric vector c(x, y).
#' @param epsilon Perturbation parameter.
#' @return Updated state vector.
#'
#' @examples
#' # One iteration from a given state
#' standard_map(c(0.1, 0.2))
#'
#' # Stronger nonlinearity
#' standard_map(c(0.1, 0.2), epsilon = 0.5)
#' @export
standard_map <- function(state, epsilon = 0.12) {
  traj <- rust_generate_trajectory("standard", state, 1L, list(epsilon = epsilon))
  traj[, 2]
}

#' Froeschle map (4D coupled standard maps)
#' @param state Numeric vector of length 4.
#' @param epsilon1 First perturbation.
#' @param epsilon2 Second perturbation.
#' @param eta Coupling parameter.
#' @return Updated state vector.
#'
#' @examples
#' froeschle_map(c(0.1, 0.2, 0.3, 0.4))
#' @export
froeschle_map <- function(state, epsilon1 = 0.02, epsilon2 = 0.02, eta = 0.01) {
  traj <- rust_generate_trajectory("froeschle", state, 1L,
                                    list(epsilon1 = epsilon1, epsilon2 = epsilon2, eta = eta))
  traj[, 2]
}

#' Extended standard map (3D)
#' @param state Numeric vector of length 3.
#' @param epsilon Perturbation parameter.
#' @param delta Coupling parameter.
#' @return Updated state vector.
#'
#' @examples
#' extended_standard_map(c(0.1, 0.2, 0.3))
#' @export
extended_standard_map <- function(state, epsilon = 0.01, delta = 0.001) {
  traj <- rust_generate_trajectory("extended_standard", state, 1L,
                                    list(epsilon = epsilon, delta = delta))
  traj[, 2]
}

#' Henon map (2D dissipative)
#' @param state Numeric vector c(x, y).
#' @param a Parameter a.
#' @param b Parameter b.
#' @return Updated state vector.
#'
#' @examples
#' henon_map(c(0, 0))
#'
#' # Classic chaotic parameters
#' henon_map(c(0, 0), a = 1.4, b = 0.3)
#' @export
henon_map <- function(state, a = 1.4, b = 0.3) {
  traj <- rust_generate_trajectory("henon", state, 1L, list(a = a, b = b))
  traj[, 2]
}

#' Logistic map (1D)
#' @param state Numeric scalar.
#' @param r Growth rate parameter.
#' @return Updated state value.
#'
#' @examples
#' logistic_map(0.5)
#'
#' # In the chaotic regime
#' logistic_map(0.5, r = 3.9)
#' @export
logistic_map <- function(state, r = 3.9) {
  traj <- rust_generate_trajectory("logistic", state, 1L, list(r = r))
  traj[, 2]
}

#' Lorenz flow (3D, continuous time)
#'
#' Advances a state of the Lorenz system
#' `dx/dt = sigma * (y - x)`, `dy/dt = x * (rho - z) - y`,
#' `dz/dt = x * y - beta * z` by a time `dt`, using fourth-order Runge-Kutta
#' steps. With [generate_trajectory()] it gives the trajectory sampled every
#' `dt` time units.
#'
#' @param state Numeric vector c(x, y, z).
#' @param sigma,rho,beta Parameters of the system. The defaults are the
#'   classic chaotic values.
#' @param dt Time advanced, the interval between samples of a trajectory.
#' @param substeps Number of Runge-Kutta steps that `dt` is divided into.
#' @return Updated state vector.
#'
#' @examples
#' lorenz_flow(c(1, 1, 1))
#'
#' # A longer interval, in more steps
#' lorenz_flow(c(1, 1, 1), dt = 0.05, substeps = 50)
#' @export
lorenz_flow <- function(state, sigma = 10, rho = 28, beta = 8 / 3, dt = 0.01,
                        substeps = 10) {
  traj <- rust_generate_trajectory("lorenz", as.numeric(state), 1L,
                                   list(sigma = sigma, rho = rho, beta = beta,
                                        dt = dt, substeps = substeps))
  traj[, 2]
}
